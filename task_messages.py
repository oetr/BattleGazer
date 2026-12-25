"""Desktop-thread messaging. Only the host owns routes and chooses the sender and inbox."""

from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
import hashlib
from itertools import islice
import json
import re
import time
import uuid

from permissions import AGENT
from session_authority import Privacy


MAX_PENDING = 64
MAX_BYTES = 65536
MAX_BATCH = 16
TTL = 60
MAX_HOPS = 8
WAKE = ('inbox', 'batched', 'immediate')
NATIVE_EVENTS = dict(countdown=('expired',), region_watcher=('changed',), color_watcher=('matched', 'unmatched'),
                     progress_watcher=('completed', 'stalled', 'lost_tracking'))


def identifier(value):
    return isinstance(value, str) and bool(re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,63}', value))


def address(value):
    return isinstance(value, str) and 0 < len(value) <= 80 and value.isprintable() and bool(value.strip())


def reserved_address(value):
    return value == AGENT or bool(re.fullmatch('[a-fA-F0-9]{32}', value))


def encode(value, *, sort_keys=False):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False, allow_nan=False, sort_keys=sort_keys).encode()


def validate_send(item, *, agent=False):
    fields = {'id', 'channel', 'message', 'latest', 'reply_to'}
    if agent and isinstance(item, dict):
        fields.update(('key', 'wait_for_reply', 'timeout_ms'))
        wait = item.get('wait_for_reply', False)
        timeout = item.get('timeout_ms', 1000)
        if (type(wait) is not bool or wait and 'channel' in item or not wait and 'timeout_ms' in item
                or type(timeout) is not int or not 1 <= timeout <= 10000):
            raise ValueError('Direct replies only; use wait_for_reply and timeout_ms 1..10000')
    if (not isinstance(item, dict) or set(item) - fields or ('id' in item) == ('channel' in item)
            or 'reply_to' in item and 'channel' in item
            or not all(address(v) if k == 'id' else identifier(v) for k, v in item.items()
                       if k not in ('message', 'wait_for_reply', 'timeout_ms'))):
        raise ValueError('Specify one id or channel, and optional short identifiers')
    msg = item.get('message')
    if not isinstance(msg, dict) or not identifier(msg.get('type', 'message')) or len(encode(msg)) > 4096:
        raise ValueError('Expected JSON message up to 4096 bytes with optional short type')


def validate_outbox(items):
    if not isinstance(items, list) or len(items) > MAX_BATCH:
        raise ValueError('Expected up to 16 outgoing messages')
    for item in items:
        validate_send(item)


@dataclass(frozen=True, eq=False)
class Route:
    sender: str
    recipient: str
    channel: str | None = None
    alias: str | None = None
    delivery: str = 'local'
    event: str | None = None
    message: bytes | None = None

    def describe(self, active):
        info = dict(sender=self.sender, recipient=self.recipient, channel=self.channel, alias=self.alias,
                    delivery=self.delivery, active=active)
        if self.event:
            info.update(event=self.event, operation=json.loads(self.message)['type'])
        return info

    @classmethod
    def parse(cls, args):
        if (not isinstance(args, dict) or not {'sender', 'recipient'} <= set(args) <= set(cls.__annotations__)
                or not all(address(v) if k in ('sender', 'recipient') else identifier(v)
                           for k, v in args.items() if k != 'message')):
            raise ValueError('Specify sender and recipient IDs and optional channel, alias or delivery')
        if 'event' in args or 'message' in args:
            message = args.get('message')
            validate_send(dict(id=args['recipient'], message=message))
            if ('event' not in args or 'type' not in message or 'channel' in args
                    or AGENT in (args['sender'], args['recipient'])):
                raise ValueError('Specify event and typed message on a direct task-to-task link')
            args = dict(args, message=encode(message, sort_keys=True))
        route = cls(**args)
        if route.sender == route.recipient:
            raise ValueError('Choose two different endpoints')
        if route.alias and (route.channel or reserved_address(route.alias)):
            raise ValueError('Only direct routes may use an alias distinct from endpoint IDs')
        if route.recipient == AGENT:
            if route.delivery not in WAKE:
                raise ValueError('To agent, specify inbox, batched or immediate delivery')
        elif route.delivery != 'local':
            raise ValueError('Task recipients use local delivery')
        return route


@dataclass(frozen=True)
class Deferred:
    scope: object
    routes: tuple
    at: float
    key: str | None
    body: bytes


@dataclass(frozen=True)
class Dispatch:
    graph: object
    scope: object
    epoch: int
    sources: tuple
    hops: int
    aliases: dict[str, Route]


@dataclass(frozen=True)
class Letter:
    route: Route
    reverse: Route | None
    at: float
    since: float
    body: bytes
    hops: int


@dataclass
class ReplyWait:
    forward: Route
    reverse: Route
    callback: Callable[[str, dict | None, bool], None]
    delivered: bool = False


class Inbox:
    def __init__(self, waiters):
        self.waiters = waiters
        # A replaceable slot moves to the tail, keeping expiry and delivery in arrival order.
        self.pending = OrderedDict()
        self.size = 0
        self.counts = Counter()
        self.receipts = OrderedDict()

    def remove(self, slot, reason):
        self.size -= len(self.pending.pop(slot).body)
        self.counts[reason] += 1

    def expire(self, now):
        while self.pending:
            first = next(iter(self.pending))
            if now - self.pending[first].at < TTL:
                break
            self.remove(first, 'expired')

    def push(self, route, reverse, now, body, hops, latest):
        self.expire(now)
        slot = (route, latest) if latest else object()
        prior = self.pending.get(slot)
        if (not prior and len(self.pending) >= MAX_PENDING or
                self.size + len(body) - (len(prior.body) if prior else 0) > MAX_BYTES):
            self.counts['rejected'] += 1
            return False
        if prior:
            self.remove(slot, 'replaced')
        # Replacing a value refreshes expiry, but must not postpone a batched wake forever.
        self.pending[slot] = Letter(route, reverse, now, prior.since if prior else now, body, hops)
        self.size += len(body)
        self.counts['accepted'] += 1
        return True

    def cancel(self, route):
        for slot, letter in list(self.pending.items()):
            if letter.route is route or letter.reverse is route:
                self.remove(slot, 'cancelled')
        for mid, (source, _, _) in list(self.receipts.items()):
            if source is route:
                del self.receipts[mid]

    def _commit(self, batch, now):
        for slot, letter, message in batch:
            if self.pending.get(slot) is letter:
                self.remove(slot, 'delivered')
                # Receipts can be evicted or revoked while the caller still awaits a reply.
                waiter = self.waiters.get(message['id'])
                if waiter and waiter.forward is letter.route:
                    waiter.delivered = True
                self.receipts[message['id']] = letter.route, letter.hops, now
                if len(self.receipts) > MAX_PENDING:
                    self.receipts.popitem(last=False)

    def read(self, now, on_delivery, waking):
        self.expire(now)
        items = self.pending.items()
        if waking:
            batched = [v for v in self.pending.values() if v.route.delivery == 'batched']
            ready = len(batched) >= 10 or any(now - v.since >= 5 for v in batched)
            items = ((k, v) for k, v in items if v.route.delivery == 'immediate'
                     or ready and v.route.delivery == 'batched')
        batch = [(k, v, json.loads(v.body)) for k, v in islice(items, MAX_BATCH)]
        if batch:
            if on_delivery is None:
                self._commit(batch, now)
            else:
                on_delivery.append(partial(self._commit, batch, now))
        return [message for _, _, message in batch]

    def stats(self, now):
        self.expire(now)
        return dict(self.counts, pending=len(self.pending), bytes=self.size)


class Rate:
    def __init__(self):
        self.sent = deque()
        self.blocked_until = 0

    def allow(self, now, limit):
        if now < self.blocked_until:
            return False
        while self.sent and self.sent[0] <= now - 1:
            self.sent.popleft()
        if len(self.sent) >= limit:
            self.blocked_until = now + 1
            return False
        self.sent.append(now)
        return True


class MessageBus:
    def __init__(self, clock=time.monotonic, on_ready=None, *, authority=None, local_only=None):
        self.on_ready = on_ready
        self.local_only = local_only
        self.clock = clock
        self.graph = object()
        self.authority = authority
        self.privacy = authority.store.privacy if authority else Privacy()
        self.scope = self.privacy.scope
        self.waiters = {}
        self.boxes = defaultdict(partial(Inbox, self.waiters))
        self.routes = {}
        self.aliases = {}
        self.rates = defaultdict(Rate)
        self.epoch = 0
        self.approved = {}
        self.retries = OrderedDict()

    def sync_main(self):
        """Only the main endpoint changes lifetime at a Focus boundary."""
        if self.scope is self.privacy.scope:
            return
        self.scope = self.privacy.scope
        self.forget(AGENT)
        self.retries.clear()
        for route in self.approved:
            if AGENT in (route.sender, route.recipient):
                self.rates.pop(route, None)
            if route.sender == AGENT and (box := self.boxes.get(route.recipient)):
                box.cancel(route)
        waiting = tuple(self.waiters.values())
        self.waiters.clear()
        for waiter in waiting:
            waiter.callback('blocked', None, waiter.delivered)

    @property
    def revoked(self):
        return self.authority is not None and self.authority.store.authority is not self.authority

    def reserve_alias(self, route):
        if not route.alias:
            return
        aliases = self.aliases.get(route.sender, {})
        if route.alias in aliases:
            if aliases[route.alias] is not route:
                raise ValueError('Alias already requested by this sender')
            return
        # Replace rather than mutate the map retained by in-flight callbacks.
        self.aliases[route.sender] = {**aliases, route.alias: route}

    def alias_target(self, sender, name, dispatch=None):
        route = self.aliases.get(sender, {}).get(name)
        if dispatch is not None and dispatch.aliases.get(name) is not route:
            raise ValueError('Message alias changed during callback')
        return route.recipient if route else None

    def connect(self, route):
        targets = self.routes.setdefault((route.sender, route.channel), {})
        if route.recipient in targets:
            raise ValueError('Message route already in use')
        self.reserve_alias(route)
        targets[route.recipient] = route
        self.epoch += 1
        self.approved[route] = self.epoch

    def disconnect(self, route):
        # Pending offers also reserve aliases, without granting a route.
        if route.alias and self.aliases.get(route.sender, {}).get(route.alias) is route:
            aliases = self.aliases[route.sender].copy()
            del aliases[route.alias]
            if aliases:
                self.aliases[route.sender] = aliases
            else:
                del self.aliases[route.sender]
        key = route.sender, route.channel
        targets = self.routes.get(key)
        if not targets or targets.get(route.recipient) is not route:
            return
        del targets[route.recipient]
        if not targets:
            del self.routes[key]
        self.rates.pop(route, None)
        if box := self.boxes.get(route.recipient):
            box.cancel(route)
        # Undelivered requests still require the reply route, even after a timeout.
        if route.recipient == AGENT and not route.channel and (box := self.boxes.get(route.sender)):
            box.cancel(route)
        del self.approved[route]
        for mid, waiter in list(self.waiters.items()):
            if route in (waiter.forward, waiter.reverse):
                self.complete(mid, 'blocked')

    def wait(self, mid, recipient, callback):
        self.sync_main()
        if self.revoked or self.privacy.private:
            callback('blocked', None, False)
            return
        self.waiters[mid] = ReplyWait(self.routes[AGENT, None][recipient], self.routes[recipient, None][AGENT], callback)

    def complete(self, mid, status, reply=None):
        self.sync_main()
        waiter = self.waiters.pop(mid, None)
        if waiter:
            if self.revoked:
                status, reply = 'blocked', None
            waiter.callback(status, reply, waiter.delivered)

    def forget(self, owner):
        self.boxes.pop(owner, None)
        self.rates.pop(owner, None)

    def read(self, recipient, *, on_delivery=None, waking=False):
        self.sync_main()
        if self.revoked or recipient == AGENT and self.privacy.private:
            return []
        box = self.boxes.get(recipient)
        if not box or not box.pending:
            return []
        return box.read(self.clock(), on_delivery, waking)

    def dispatch(self, owner, messages):
        # A worker may forward the whole batch, even without explicitly replying.
        receipts = [self.boxes[owner].receipts[m['id']] for m in messages or ()]
        return Dispatch(self.graph, self.privacy.scope, self.epoch, tuple(r[0] for r in receipts),
                        max((r[1] + 1 for r in receipts), default=0), self.aliases.get(owner, {}))

    def has_retry(self, key):
        self.sync_main()
        now = self.clock()
        while self.retries and now - next(iter(self.retries.values()))[0] >= TTL:
            self.retries.popitem(last=False)
        return key in self.retries

    def send(self, sender, item, *, hops=0, dispatch=None):
        self.sync_main()
        if self.revoked or sender == AGENT and self.privacy.private:
            raise ValueError('Message endpoint unavailable')
        validate_send(item, agent=sender == AGENT)
        now = self.clock()
        channel = item.get('channel')
        targets = self.routes.get((sender, channel), {})
        if not channel:
            target = self.alias_target(sender, item['id'], dispatch) or item['id']
            targets = (targets[target],) if target in targets else ()
            if 'reply_to' in item:
                receipt = self.boxes[sender].receipts.get(item['reply_to'])
                if not receipt or receipt[0].sender != target or now - receipt[2] >= TTL:
                    raise ValueError('Unknown or expired reply')
                hops = max(hops, receipt[1] + 1)
        else:
            targets = targets.values()
        recipients = len(targets)
        if self.local_only:
            local = self.local_only(sender)
            targets = tuple(r for r in targets if self.local_only(r.recipient) == local)
        if dispatch:
            if dispatch.graph is not self.graph or any(
                    r not in self.approved or self.approved[r] > dispatch.epoch for r in dispatch.sources):
                raise ValueError('Message source withdrawn')
            targets = tuple(r for r in targets if self.approved[r] <= dispatch.epoch
                            and (r.recipient != AGENT or dispatch.scope is self.scope))
            hops = max(hops, dispatch.hops)
        if not targets:
            raise ValueError('No approved message route')
        reverse = None
        if item.get('wait_for_reply'):
            reverse = self.routes.get((target, None), {}).get(sender)
            if not reverse:
                raise ValueError('No approved reply route')
        key = item.get('key')
        if key:
            # Bind retries to the actual approvals, not just a reusable alias or channel name.
            digest = hashlib.sha256(encode(item, sort_keys=True))
            for route in targets:
                digest.update(self.approved[route].to_bytes(8, 'big'))
            if reverse:
                digest.update(self.approved[reverse].to_bytes(8, 'big'))
            signature = digest.digest()
            if self.has_retry(key):
                _, original, result = self.retries[key]
                if original != signature:
                    raise ValueError('Message key already used; choose a fresh key')
                return dict(result, duplicate=True)
        if hops > MAX_HOPS or not self.rates[sender].allow(now, 720):
            raise ValueError('Message rate or forwarding chain limit')
        data = item['message'].copy()
        if not channel and targets[0].event:
            route = targets[0]
            if 'reply_to' in item or data.get('type') != route.event:
                raise ValueError('Link allows only the configured event')
            data = json.loads(route.message)
        mid = uuid.uuid4().hex
        message = dict(id=mid, sender=sender, type=data.pop('type', 'message'), data=data,
                       channel=channel, reply_to=item.get('reply_to'))
        if reverse:
            message['reply_requested'] = True
        body = encode(message)
        queued = 0
        for route in targets:
            if not self.rates[route].allow(now, 360):
                continue
            box = self.boxes[route.recipient]
            if box.push(route, reverse, now, body, hops, item.get('latest')):
                queued += 1
                waiter = self.waiters.get(message['reply_to'])
                if waiter and waiter.reverse is route:
                    # The exact slot just appended, not any other mail or agent wake.
                    slot = next(reversed(box.pending))
                    box._commit([(slot, box.pending[slot], message)], now)
                    self.complete(message['reply_to'], 'delivered', message)
                elif self.on_ready and len(box.pending) == 1 and not (route.recipient == AGENT and self.privacy.private):
                    self.on_ready(route.recipient)
        if not queued:
            raise ValueError('Mailbox full or route rate limited')
        result = dict(message_id=mid, status='queued', queued=queued, rejected=recipients - queued)
        if key:
            self.retries[key] = now, signature, result.copy()
        return result
