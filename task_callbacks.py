"""One disposable sandbox per task callback, with no desktop RPC capability."""

import json
import re

from python_sandbox import MAX_REQUEST, SandboxJob, validate_script
from task_messages import validate_outbox


HOOKS = ("on_tick", "on_frame", "on_event", "on_message")
DRIVER = """
packet = bg.call('task_data')
scope = {'__name__': '__task__'}
exec(compile(packet['code'], '<task>', 'exec'), scope)
context = bg._TaskContext(packet['context'])
if 'image' in packet:
    context['frame'] = packet['image']
result = scope[packet['hook']](context)
if context._outbox:
    result['outbox'] = context._outbox
bg.call('task_result', value=result)
"""


def validate_state(state):
    if not isinstance(state, dict) or len(json.dumps(state, allow_nan=False)) > 4096:
        raise ValueError("Expected a JSON state object up to 4096 bytes")


def validate_result(result):
    if not isinstance(result, dict) or set(result) - {"state", "elements", "event", "outbox"}:
        raise ValueError("Expected callback result with optional state, elements, event and outbox")
    validate_outbox(result.get('outbox', []))
    validate_state(result.get("state", {}))
    if "event" in result and (not isinstance(result["event"], str)
                              or not re.fullmatch("[a-z][a-z0-9_]{0,31}", result["event"])):
        raise ValueError("Expected a short lowercase event identifier")
    elements = result.get("elements", [])
    if (not isinstance(elements, list) or len(elements) > 100 or any(
            not isinstance(item, dict) or item.get("type") == "image" for item in elements)):
        raise ValueError("Callbacks can return up to 100 text, shape and erase elements")
    json.dumps(result, allow_nan=False)


class TaskCallback(SandboxJob):
    # Up to 16 messages with routing metadata, in addition to the drawing result.
    request_limit = MAX_REQUEST + 72 * 1024

    def __init__(self, code, hook, context, frame=None):
        validate_script(code, 1)
        if hook not in HOOKS or (hook == "on_frame") != (frame is not None):
            raise ValueError("Invalid callback hook or frame")
        validate_state(context["state"])
        super().__init__(DRIVER, timeout=1)
        self.packet = dict(ok=True, code=code, hook=hook, context=context)
        if frame is not None:
            self.packet.update({k: frame[k] for k in ("pixels", "pixel_format", "width", "height")})

    def invoke(self):
        response = None
        calls = iter(("task_data", "task_result"))

        def dispatch(name, args):
            nonlocal response
            if name != next(calls, None):
                raise ValueError("Unexpected task RPC")
            if name == "task_data" and not args:
                return self.packet.copy()
            if name == "task_result" and set(args) == {"value"}:
                validate_result(args["value"])
                response = args["value"]
                return {"ok": True}
            raise ValueError("Invalid task RPC")

        status = self.run(dispatch)
        if not status.get("ok") or response is None:
            raise RuntimeError(status.get("error", "Missing or cancelled task result"))
        self.check()
        return response
