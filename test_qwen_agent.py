from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import ANY, patch

import qwen_agent
from qwen_agent import RemoteVoice, append_speech_events, compact_history, run_turn
from voice_input import SpeechEvent
from voice_input import VoiceInput


class FakeVoice:
    def __init__(self) -> None:
        self.events = []

    @property
    def revision(self) -> int:
        return self.events[-1].revision if self.events else 0

    def events_since(self, revision: int) -> list[SpeechEvent]:
        return [event for event in self.events if event.revision > revision]

    def wait_for_events_since(self, revision: int, timeout_ms: int):
        events = self.events_since(revision)
        return ("speech", events) if events else ("timeout", [])

    def add(self, text: str) -> None:
        self.events.append(SpeechEvent(len(self.events) + 1, text,
                                       {"monitor": 0, "x": 10, "y": 20},
                                       {"monitor": 1, "x": 30, "y": 40}))


def tool_call(identifier, name, **arguments):
    return dict(id=identifier, function=dict(name=name, arguments=json.dumps(arguments)))


class QwenAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch.object(qwen_agent, "publish_conversation_event", return_value=True))

    def test_conversation_profiles_keep_the_same_tool_boundary_after_an_interruption(self) -> None:
        from desktop_control import ToolProfile

        for profile, expected in (
            (ToolProfile.COMPANION, {"listen", "thinking_about", "mute_microphone", "draw_overlay",
                                     "clear_overlays", "set_status", "task_start", "task_list", "task_update",
                                     "task_link", "task_send", "task_receive"}),
            (ToolProfile.CHAT, {"listen"}),
        ):
            expected.update({'request_permissions', 'permission_status', 'restrict_permission'})
            voice, requests, dispatched = FakeVoice(), [], []

            def call(name, arguments):
                return {"id": name, "function": {"name": name, "arguments": json.dumps(arguments)}}

            def ask(messages, tools):
                controls = {"reuse_candidate"} if len(requests) == 1 else set()
                self.assertEqual({item["function"]["name"] for item in tools}, expected | controls)
                requests.append(list(messages))
                if len(requests) == 1:
                    voice.add("Actually, just a sketch.")
                    return {"content": "Here is an idea."}
                if len(requests) == 2:
                    self.assertIn(qwen_agent.MODEL_PROFILES[profile].reconsideration, messages[-1]["content"])
                    return {"tool_calls": [
                        call("click", {"button": "left"}), call("screenshot_monitor", {"monitor": 0}),
                        call("mouse_down", {"button": "left"}), call("mouse_up", {"button": "left"}),
                        call("move_mouse_relative", {"dx": 0, "dy": -5}),
                        call("run_tools", {"mode": "sequential", "calls": [
                            {"name": "clear_overlays", "arguments": {}}, {"name": "click", "arguments": {}}]}),
                        call("stop_all_tools", {}), call("resume_tools", {}),
                        call("draw_overlay", {"monitor": 0, "elements": []}),
                    ]}
                return {"content": ""}

            with self.subTest(profile=profile):
                self.assertIsNone(run_turn([], ask,
                    lambda name, args: (dispatched.append(name), {"ok": True})[1], voice=voice, profile=profile))
                self.assertEqual(len(requests), 3)
                self.assertEqual(dispatched, ["draw_overlay"] if profile is ToolProfile.COMPANION else [])
                for result in (msg for msg in requests[-1] if msg["role"] == "tool"):
                    self.assertEqual(json.loads(result["content"])["ok"], result["name"] in dispatched)

    def test_paused_turn_can_listen_and_answer_but_never_dispatch_tools(self):
        offered = []
        def ask(messages, tools):
            offered.append([t['function']['name'] for t in tools])
            if len(offered) == 1:
                return {'tool_calls': [dict(id=name, function=dict(name=name, arguments='{}'))
                                       for name in ('click', 'request_permissions', 'stop_all_tools')]}
            return {'content': 'Just chatting.'}
        answer = run_turn([], ask, lambda *args: self.fail(args), permissions_paused=True, python_mode='control')
        self.assertEqual(answer, 'Just chatting.')
        self.assertEqual(offered, [['listen'], ['listen']])

    def test_tasks_use_desktop_batch_or_limited_companion_tools(self):
        for profile in qwen_agent.ToolProfile:
            calls = []
            for kind in ("clock", "region_watcher"):
                spec = {"kind": kind} if kind == "clock" else dict(kind=kind, monitor=0, region=[1, 2, 3, 4])
                step = dict(name="task_start", arguments=dict(spec=spec))
                for name, args in (("task_start", step["arguments"]), ("run_tools", dict(mode="sequential", calls=[step]))):
                    calls.append(dict(id=str(len(calls)), function=dict(name=name, arguments=json.dumps(args))))
            replies = iter([*({"tool_calls": [call]} for call in calls), {"content": ""}])
            sent = []
            run_turn([], lambda *_: next(replies), lambda name, args: qwen_agent.call_desktop(
                name, args, lambda request: sent.append(request) or {"ok": True}), profile=profile)
            expected = {"desktop": ["clock", "region_watcher"], "companion": ["clock"], "chat": []}
            self.assertEqual([r["arguments"]["spec"]["kind"] for r in sent], expected[profile.value])

    def test_live_tools_match_desktop_and_sandbox_permissions(self):
        desktop = qwen_agent.ToolProfile.DESKTOP
        spec = dict(kind='live', monitor=1, sources=[dict(name='main', window=42, pid=300)],
                    views=[dict(source='main')], fps='auto')
        for mode in (None, 'observe'):
            profile = qwen_agent.select_profile(desktop, mode)
            self.assertIn('windows', profile.actions['task_list']['parameters']['properties'])
            start = profile.actions['task_start']['parameters']['properties']['spec']['properties']
            self.assertIn('live', start['kind']['enum'])
            change = profile.actions['task_update']['parameters']['properties']['change']['properties']
            self.assertIn('configure', change['action']['enum'])
            self.assertEqual('code' in change, mode is not None)
            self.assertIn('monitors', start)
            self.assertEqual(start['monitors'], change['monitors'])
            commands = [dict(name='task_list', arguments={'windows': True}),
                        dict(name='task_start', arguments={'spec': spec})]
            self.assertIsNone(qwen_agent.batch_error(commands, profile.actions))
            multi = dict(kind='live', monitors=[0, 2], sources=spec['sources'], views=[dict(source='main', monitor=2)])
            self.assertIsNone(qwen_agent.batch_error([
                dict(name='task_start', arguments=dict(spec=multi)),
                dict(name='task_update', arguments=dict(id='task', revision=1,
                                                        change=dict(action='configure', monitors='all')))
            ], profile.actions))
            commands[-1]['arguments']['spec'] = dict(spec, code='def on_frame(ctx): pass')
            self.assertEqual(qwen_agent.batch_error(commands, profile.actions) is None, mode is not None)
        companion = qwen_agent.select_profile(qwen_agent.ToolProfile.COMPANION, 'observe')
        tools = {t['function']['name']: t['function']['parameters']['properties'] for t in companion.tools}
        self.assertNotIn('windows', tools['task_list'])
        self.assertNotIn('monitors', tools['task_start']['spec']['properties'])
        self.assertNotIn('live', tools['task_start']['spec']['properties']['kind']['enum'])

    def test_worker_commands_use_desktop_batches_without_echoing_prompts(self):
        from desktop_control import WORKER_COMMANDS, action_request
        self.assertEqual({t['function']['name'] for t in qwen_agent.WORKER_TOOLS}, WORKER_COMMANDS)
        for name in WORKER_COMMANDS:
            self.assertEqual(action_request(name, {'name': 'A'}), dict(command=name, arguments={'name': 'A'}))
            self.assertFalse(qwen_agent.ToolProfile.COMPANION.allows_command(name))
        seen, history = [], []
        calls = [dict(name='worker_propose', arguments=dict(name='A', prompt='prompt-body')),
                 dict(name='worker_get', arguments=dict(name='A'))]

        def ask(messages, tools):
            seen.append(json.dumps(messages))
            if len(seen) == 1:
                return dict(tool_calls=[tool_call('workers', 'run_tools', mode='sequential', calls=calls)])
            return dict(content='Done.')

        run_turn(history, ask, lambda name, args: dict(ok=True, spec={'prompt': 'observation-body'})
                 if name == 'worker_get' else dict(ok=True))
        self.assertEqual(seen[1].count('prompt-body'), 1)
        self.assertIn('observation-body', seen[1])
        self.assertNotIn('observation-body', json.dumps(history))

    def test_addressed_mail_only_reaches_the_next_inference(self):
        packet = dict(type='task_events', events=[], dropped=0, messages=[dict(sender='note', data='private-wake')])
        seen, history = [], []
        call = dict(id='inbox', function=dict(name='run_tools', arguments=json.dumps(dict(
            mode='sequential', calls=[dict(name='task_receive', arguments={})]))))

        def ask(messages, tools):
            seen.append(json.dumps(messages))
            return {'tool_calls': [call]} if len(seen) == 1 else {'content': 'Done.'}

        run_turn(history, ask, lambda name, args: dict(ok=True, messages=[dict(data='private-inbox')]),
                 task_packet=packet)
        self.assertIn('private-wake', seen[0])
        self.assertNotIn('private-wake', seen[1])
        self.assertIn('private-inbox', seen[1])
        self.assertNotIn('private-', json.dumps(history))

    def test_correlated_task_reply_is_not_retained_in_batch_history(self):
        seen, history = [], []
        arguments = dict(id='note', message=dict(type='get_status'), wait_for_reply=True, timeout_ms=1000)
        call = dict(id='query', function=dict(name='run_tools', arguments=json.dumps(dict(
            mode='sequential', calls=[dict(name='task_send', arguments=arguments)]))))
        def ask(messages, tools):
            seen.append(json.dumps(messages))
            return {'tool_calls': [call]} if len(seen) == 1 else {'content': 'Done.'}
        run_turn(history, ask, lambda name, args: dict(ok=True, status='delivered', reply={'data': 'private-result'}))
        self.assertIn('private-result', seen[1])
        self.assertNotIn('private-result', json.dumps(history))

    def test_permission_change_during_final_answer_replans_without_publishing_stale_text(self):
        history, published, decisions, requests = [], [], [], []
        event = dict(task='agent', event='permission_decision', current=dict(keyboard_write='active'))
        def ask(messages, tools):
            requests.append(list(messages))
            if len(requests) == 1:
                decisions.append(event)
                return dict(content='Waiting for approval.')
            return dict(content='Keyboard is active.')
        def take():
            result = decisions[:]
            decisions.clear()
            return result
        answer = run_turn(history, ask, self.fail, take_permission_events=take,
                          on_conversation_event=published.append)
        self.assertEqual(answer, 'Keyboard is active.')
        self.assertEqual([e['text'] for e in published], [answer])
        self.assertEqual(requests[1][-1]['name'], 'permission_updates')
        self.assertEqual(json.loads(requests[1][-1]['content'])['events'], [event])
        self.assertNotIn('Waiting for approval.', str(history))

    def test_watcher_renewals_cannot_starve_an_answer_or_mask_a_native_decision(self):
        queue, published = [], []
        renewal = dict(task='watcher', event='permission_status', changes=dict(keyboard_write='Expired'),
                       current=dict(keyboard_write='active'))
        approval = dict(task='agent', event='permission_decision', current=dict(mouse_write='active'))
        replies = iter(['Old status', 'Waiting for approval', 'Approved'])
        def take():
            events = queue[:]
            queue.clear()
            return events
        def ask(messages, tools):
            answer = next(replies)
            queue.append(renewal)
            if answer == 'Waiting for approval':
                self.assertIn(renewal, json.loads(messages[-1]['content'])['events'])
                queue.append(approval)
            if answer == 'Approved':
                self.assertIn(approval, json.loads(messages[-1]['content'])['events'])
            return dict(content=answer)
        answer = run_turn([], ask, self.fail, max_calls=1, take_permission_events=take,
                          on_conversation_event=published.append)
        self.assertEqual(answer, 'Approved')
        self.assertEqual([e['text'] for e in published], ['Approved'])

    def test_permission_decision_during_batch_waits_for_siblings_and_is_not_live_user_input(self):
        decisions, actions, plans = [], [], []
        def take():
            if decisions:
                self.assertEqual(actions, ['one', 'two'])
                return [decisions.pop()]
            return []
        def desktop(name, args):
            actions.append(args['text'])
            if len(actions) == 1:
                decisions.append(dict(task='agent', event='permission_decision', current=dict(mouse_write='active')))
            return dict(ok=True)
        def ask(messages, tools):
            if not actions:
                calls = [dict(name='type_text', arguments=dict(text=t)) for t in ('one', 'two')]
                return dict(tool_calls=[dict(id='batch', function=dict(name='run_tools',
                    arguments=json.dumps(dict(mode='sequential', calls=calls))))])
            self.assertEqual(messages[-1]['name'], 'permission_updates')
            return dict(content='Done.')
        run_turn([], ask, desktop, take_permission_events=take, on_fresh_plan=plans.append)
        self.assertEqual(plans, [False, True])
        self.assertEqual(actions, ['one', 'two'])

    def test_workspace_switch_replaces_brief_and_history_without_adding_tools(self):
        seen, pending = [], ['First', 'Second']
        current = 'First'

        def send(request, *args, **kwargs):
            nonlocal current
            command = request['command']
            if command == 'agent_state':
                return dict(ok=True, stopped=False, generation=current, session=f'gui-{current}', profile='chat',
                            workspace=dict(name=current, brief=f'{current} design'))
            if command == 'conversation_event':
                self.assertEqual(request['session'], f'gui-{current}')
            if command == 'speech_events':
                self.assertEqual(request['generation'], current)
                return dict(ok=True, instance_id='mic', revision=0, events=[], muted=True)
            if command == 'take_typed_messages' and pending and pending[0] == current:
                return dict(ok=True, messages=[dict(text=f'{pending.pop(0)} question')])
            if command == 'conversation_metadata' and len(seen) == 1:
                current = 'Second'
            return dict(ok=True)

        def chat(messages, tools, *args):
            self.assertEqual(tools, qwen_agent.MODEL_PROFILES[qwen_agent.ToolProfile.CHAT].tools)
            self.assertNotIn(current + ' design', messages[0]['content'])
            seen.append(messages[1:])
            return dict(content='A reply')

        with (tempfile.TemporaryFile(mode='w+') as stdin,
              patch('agent_control.send_command', side_effect=send),
              patch.object(qwen_agent, 'send_command', side_effect=send),
              patch.object(qwen_agent.model_requests, 'check', None),
              patch.object(qwen_agent, 'estimate_tokens', return_value=100),
              patch.object(qwen_agent, 'chat', side_effect=chat),
              patch.object(qwen_agent.sys, 'argv', ['qwen_agent.py', '--model', 'test']),
              patch.object(qwen_agent.sys, 'stdin', stdin),
              patch.object(qwen_agent.select, 'select', return_value=([stdin], [], []))):
            qwen_agent.main()
        self.assertEqual(len(seen), 2)
        for name, (brief, question) in zip(('First', 'Second'), seen):
            self.assertEqual(brief['role'], 'user')
            self.assertEqual(json.loads(brief['content']), dict(type='workspace', name=name, brief=f'{name} design'))
            self.assertEqual(question, dict(role='user', content=f'{name} question'))

    def test_reflex_toggle_preserves_codex_cache_and_followups_after_answer_and_yield(self):
        state = dict(ok=True, stopped=False, generation='gui', profile='chat', reflex_mode=False)
        pending, requests = ['First'], []

        def send(request, *args, **kwargs):
            command = request['command']
            if command == 'agent_state':
                return state.copy()
            if command == 'speech_events':
                return dict(ok=True, instance_id='mic', revision=0, events=[], muted=True)
            if command == 'take_typed_messages' and pending:
                return dict(ok=True, messages=[dict(id='input', text=pending.pop())])
            return dict(ok=True)

        def read(request, timeout):
            requests.append(json.loads(request.data))
            if len(requests) == 1:
                state.update(reflex_mode=True, reflex_revision=1)
                pending.append('Second')
            elif len(requests) == 2:
                pending.append('Third')
                return b'data: {"type":"response.done","response":{}}'
            elif len(requests) == 3:
                state.update(reflex_mode=False, reflex_revision=2)
                call = dict(type='function_call', call_id='wait', name='listen',
                            arguments=json.dumps(dict(silence_timeout_ms=0)))
                return b'data: ' + json.dumps(dict(type='response.done', response=dict(output=[call]))).encode()
            return b'data: {"type":"response.output_text.delta","delta":"Done."}'

        with (patch('agent_control.send_command', side_effect=send),
              patch.object(qwen_agent, 'send_command', side_effect=send),
              patch.object(qwen_agent, 'codex_auth', return_value=dict(access='test')),
              patch.object(qwen_agent.model_requests, 'read', side_effect=read),
              patch.object(qwen_agent.model_requests, 'check', None),
              patch.object(qwen_agent.sys, 'argv', ['qwen_agent.py', '--backend', 'codex']),
              patch.object(qwen_agent.sys, 'stdin', StringIO()),
              patch.object(qwen_agent.select, 'select', return_value=([1], [], []))):
            qwen_agent.main()

        initial, enabled, unchanged, restored = requests
        for before, after in zip(requests, requests[1:]):
            self.assertEqual(after['input'][:len(before['input'])], before['input'])
            self.assertEqual(after['tools'], before['tools'])
            self.assertEqual(after['prompt_cache_key'], before['prompt_cache_key'])
        self.assertIn('listen', [t['name'] for t in enabled['tools']])
        self.assertEqual(enabled['input'][len(initial['input'])]['role'], 'assistant')
        self.assertEqual(enabled['input'][-2]['content'][0]['text'], 'Second')
        self.assertTrue(json.loads(enabled['input'][-1]['content'][0]['text'])['enabled'])
        self.assertEqual(len(unchanged['input']), len(enabled['input']) + 1)
        self.assertEqual(unchanged['input'][-1]['content'][0]['text'], 'Third')
        self.assertFalse(json.loads(restored['input'][-1]['content'][0]['text'])['enabled'])

    def test_idle_task_event_wakes_one_normal_turn_without_faking_typed_input(self):
        seen, published = [], []

        def send(request, *args, **kwargs):
            if request["command"] == "agent_state":
                return dict(ok=True, stopped=False, generation="current", profile="desktop")
            if request["command"] == "speech_events":
                return dict(ok=True, instance_id="mic", revision=0, events=[], muted=True)
            if request["command"] == "take_task_events":
                return dict(ok=True, events=[{"event": "stalled", "task": "build"}], dropped=0)
            if request["command"] == "conversation_event":
                published.append(request["event"])
            return {"ok": True}

        def chat(messages, tools, *args):
            seen.append(json.loads(messages[-1]["content"]))
            return {"content": "Build stalled."}

        with (patch("agent_control.send_command", side_effect=send),
              patch.object(qwen_agent, "send_command", side_effect=send),
              patch.object(qwen_agent.model_requests, "check", None),
              patch.object(qwen_agent, "estimate_tokens", return_value=100),
              patch.object(qwen_agent, "chat", side_effect=chat),
              patch.object(qwen_agent.sys, "argv", ["qwen_agent.py", "--model", "test"]),
              patch.object(qwen_agent.sys, "stdin", StringIO()),
              patch.object(qwen_agent.select, "select", side_effect=[([], [], []), ([1], [], [])])):
            qwen_agent.main()
        self.assertEqual(seen, [dict(type="task_events", events=[{"event": "stalled", "task": "build"}], dropped=0)])
        self.assertFalse(any(item.get("role") == "user" for item in published))

    def test_drawing_arguments_cannot_replace_the_socket_command(self) -> None:
        sent = []
        qwen_agent.call_desktop("draw_overlay", {"command": "clear_overlays", "monitor": 1, "elements": []},
                                lambda request: (sent.append(request), {"ok": True})[1])
        self.assertEqual(sent, [{"command": "draw_overlay", "monitor": 1, "elements": []}])

    def test_companion_launch_listens_then_yields_to_ready_without_an_assistant_message(self) -> None:
        from desktop_control import ToolProfile

        companion = qwen_agent.MODEL_PROFILES[ToolProfile.COMPANION]
        incoming = [{"id": "fragment", "text": "I was thinking we could…"}]
        states, events, polls = [], [], []

        def send(request, *args, **kwargs):
            command = request["command"]
            if command == "agent_state":
                return {"ok": True, "stopped": False, "generation": "gui", "profile": "companion"}
            if command == "take_typed_messages":
                return {"ok": True, "messages": [incoming.pop()] if incoming else []}
            if command == "speech_events":
                polls.append(request.get('turn_start'))
                return {"ok": True, "instance_id": "mic", "revision": 0, "available": True,
                        "muted": False, "events": []}
            if command == "status":
                states.append(request["agent"])
            if command == "conversation_event":
                events.append(request["event"])
            return {"ok": True}

        replies = iter((
            {"tool_calls": [{"id": "wait", "function": {"name": "listen", "arguments": '{"silence_timeout_ms":50}'}}]},
            {"content": ""},
        ))

        def chat(messages, tools, *args):
            self.assertEqual(messages[0], {"role": "system", "content": companion.prompt})
            self.assertEqual(tools, companion.tools)
            return next(replies)

        def estimate(messages, server_url, key, tools, **kwargs):
            self.assertEqual(tools, companion.tools)
            return 100

        with (
            patch("agent_control.send_command", side_effect=send),
            patch.object(qwen_agent, "send_command", side_effect=send),
            patch.object(qwen_agent.model_requests, "check", None),
            patch.object(qwen_agent, "estimate_tokens", side_effect=estimate),
            patch.object(qwen_agent, "chat", side_effect=chat) as ask,
            patch.object(qwen_agent.sys, "argv", ["qwen_agent.py", "--model", "test"]),
            patch.object(qwen_agent.sys, "stdin", StringIO()),
            patch.object(qwen_agent.select, "select", return_value=([qwen_agent.sys.stdin], [], [])),
        ):
            qwen_agent.main()
        self.assertEqual(ask.call_count, 2)
        self.assertEqual(states, ["thinking", "listening", "thinking", "ready"])
        self.assertIsNone(polls[0])  # Initial baseline
        self.assertGreater(len(polls), 2)
        self.assertIsInstance(polls[1], int)
        self.assertEqual(set(polls[1:]), {polls[1]})
        self.assertEqual([(event["type"], event["role"]) for event in events], [("message", "user")])

    def test_remote_voice_baselines_after_temporarily_unavailable_qt_service(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            calls = []
            responses = iter(({
                "ok": True, "revision": 12, "muted": False, "available": False, "instance_id": "qt", "events": [
                    {"revision": 12, "text": "old speech", "event_id": "old"},
                ],
            },))

            def send(request, path=None, timeout=30):
                calls.append(request)
                if len(calls) == 1:
                    raise OSError("Qt not started")
                return next(responses)

            with patch.object(qwen_agent, "send_command", side_effect=send):
                voice = RemoteVoice(Path(directory) / "desktop.sock")
                self.assertEqual(voice.events_since(0), [])
                self.assertEqual(voice.revision, 12)
            self.assertEqual(calls[1], {"command": "speech_events", "since": 0})

    def test_remote_voice_preserves_metadata_and_acknowledges_revision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            socket = Path(directory) / "desktop.sock"
            responses = iter((
                {"ok": True, "revision": 4, "muted": False, "available": True, "instance_id": "qt", "events": []},
                {"ok": True, "revision": 5, "muted": False, "available": True, "instance_id": "qt", "events": [{
                    "revision": 5, "text": "open that", "gaze": {"monitor": 1, "x": 4, "y": 6},
                    "pointer": {"monitor": 0, "x": 8, "y": 9}, "event_id": "draft-7",
                    "start_ms": 20, "end_ms": 80, "silence_before_ms": 900,
                }]},
                {"ok": True},
            ))
            requests = []

            def send(request, path=None, timeout=30):
                requests.append(request)
                return next(responses)

            with patch.object(qwen_agent, "send_command", side_effect=send):
                voice = RemoteVoice(socket)
                events = voice.events_since(voice.revision)
                voice.acknowledge(events[0].revision)
            self.assertEqual(voice.revision, 5)
            self.assertEqual(events[0].gaze, {"monitor": 1, "x": 4, "y": 6})
            self.assertEqual(events[0].pointer, {"monitor": 0, "x": 8, "y": 9})
            self.assertEqual(events[0].event_id, "draft-7")
            self.assertEqual(requests[-1], {"command": "acknowledge_speech", "revision": 5})

    def test_remote_voice_withholds_finalized_speech_while_muted_without_acknowledging(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            socket = Path(directory) / "desktop.sock"
            withheld = {"revision": 5, "text": "Open Firefox", "event_id": "draft-1"}
            responses = iter((
                {"ok": True, "revision": 4, "muted": False, "available": True,
                 "instance_id": "qt", "events": []},
                {"ok": True, "revision": 5, "muted": True, "available": False,
                 "instance_id": "qt", "events": [withheld]},
                {"ok": True, "revision": 5, "muted": True, "available": False,
                 "instance_id": "qt", "events": [withheld]},
                {"ok": True, "revision": 5, "muted": False, "available": True,
                 "instance_id": "qt", "events": [withheld]},
                {"ok": True, "revision": 5, "muted": False, "available": True,
                 "instance_id": "qt", "events": []},
                {"ok": True},
            ))
            requests = []

            def send(request, path=None, timeout=30):
                requests.append(request)
                return next(responses)

            with patch.object(qwen_agent, "send_command", side_effect=send):
                voice = RemoteVoice(socket)
                cursor = voice.revision
                self.assertEqual(voice.events_since(cursor), [])
                self.assertEqual(voice.wait_for_events_since(cursor, 0), ("muted", []))
                events = voice.events_since(cursor)
                self.assertEqual([event.text for event in events], ["Open Firefox"])
                voice.acknowledge(events[-1].revision)
                self.assertEqual(voice.events_since(events[-1].revision), [])

            self.assertEqual(
                [request["command"] for request in requests],
                ["speech_events", "speech_events", "speech_events", "speech_events",
                 "acknowledge_speech", "speech_events"],
            )

    def test_remote_voice_mute_status_precedes_unavailable_asr_but_not_unreachable_ipc(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            socket = Path(directory) / "desktop.sock"

            def muted_send(request, path=None, timeout=30):
                return {"ok": True, "revision": 0, "muted": True,
                        "available": False, "instance_id": "qt", "events": []}

            with patch.object(qwen_agent, "send_command", side_effect=muted_send):
                voice = RemoteVoice(socket)
                self.assertEqual(voice.wait_for_events_since(0, 0), ("muted", []))

            def unreachable(request, path=None, timeout=30):
                raise OSError("Qt IPC unavailable")

            with patch.object(qwen_agent, "send_command", side_effect=unreachable):
                voice = RemoteVoice(socket)
                self.assertEqual(voice.wait_for_events_since(0, 0), ("unavailable", []))

    @staticmethod
    def _context_size(messages):
        return sum(len(json.dumps(message, ensure_ascii=False)) for message in messages)

    @staticmethod
    def _memory(messages):
        return json.loads(messages[1]["content"].removeprefix(
            qwen_agent.HISTORICAL_MEMORY_PREFIX))

    def _large_history(self):
        return [
            {"role": "system", "content": "immutable original system prompt"},
            {"role": "user", "content": "Always use concise replies and never infer image contents."},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "An old completed task."},
            {"role": "assistant", "content": "Old result. " * 500},
            {"role": "user", "content": "A second completed task."},
            {"role": "assistant", "content": "Second result. " * 500},
            {"role": "user", "content": "Continue the current task."},
        ]

    def test_tool_result_is_returned_before_the_final_answer(self) -> None:
        requests = []
        responses = iter((
            {"tool_calls": [{"id": "move-1", "function": {
                "name": "move_pointer", "arguments": '{"monitor":1,"x":12,"y":34}'}}]},
            {"content": "Done."},
        ))
        actions = []

        def ask(messages, tools):
            requests.append(list(messages))
            return next(responses)

        def desktop(name, arguments):
            actions.append((name, arguments))
            return {"ok": True, "mouse": {"monitor": arguments["monitor"], "x": arguments["x"], "y": arguments["y"]}}

        history = [{"role": "user", "content": "Move the mouse."}]
        answer = run_turn(history, ask, desktop)
        self.assertEqual(answer, "Done.")
        self.assertEqual(actions, [("move_pointer", {"monitor": 1, "x": 12, "y": 34, "_mouse_turn": ANY})])
        self.assertEqual(requests[1][-1]["role"], "tool")
        self.assertIn('"mouse":{"monitor":1,"x":12,"y":34}', requests[1][-1]["content"])

    def test_coordinate_tool_and_screenshot_schemas_require_monitor_fields(self) -> None:
        schemas = {item["function"]["name"]: item["function"]["parameters"] for item in qwen_agent.ACTION_TOOLS}
        self.assertEqual(schemas["move_pointer"]["required"], ["monitor", "x", "y"])
        self.assertEqual(schemas["move_mouse_relative"]["required"], ["dx", "dy"])
        for action in ("mouse_down", "mouse_up"):
            self.assertEqual(schemas[action]["required"], ["button"])
            self.assertEqual(set(schemas[action]["properties"]["button"]["enum"]), {"left", "middle", "right"})
        self.assertEqual(schemas["draw_overlay"]["required"], ["monitor", "elements"])
        self.assertIn("monitor", schemas["screenshot_monitor"]["properties"])
        self.assertNotIn("move_pointer_relative", schemas)

    def test_input_observations_are_transient_for_direct_and_batched_calls(self):
        read = dict(name='read_input', arguments=dict(device='keyboard'))
        batch = dict(name='run_tools', arguments=dict(mode='sequential', calls=[
            read, dict(name='run_python', arguments=dict(code='print(1)')), dict(name='desktop_state', arguments={})]))
        for step in (read, batch):
            history, prompts, compacted = [], [], []
            responses = iter([dict(tool_calls=[dict(id='observe', function=dict(
                name=step['name'], arguments=json.dumps(step['arguments'])))]),
                dict(content='Done'), dict(content='Next')])
            def ask(messages, tools):
                prompts.append(json.dumps(messages))
                return next(responses)
            def desktop(name, args):
                if name == 'read_input':
                    return dict(ok=True, pressed=['secret-key'], events=[['secret-key', True]])
                if name == 'run_python':
                    return dict(ok=True, input_observed=True, output='echoed-secret-key')
                return dict(ok=True, monitors=['kept'])
            for text in ('Observe', 'Continue'):
                history.append(dict(role='user', content=text))
                run_turn(history, ask, desktop, python_mode='observe',
                         before_ask=lambda m, unread: compacted.append(json.dumps(m)))
            self.assertIn('secret-key', prompts[1])
            self.assertNotIn('secret-key', prompts[2])
            self.assertNotIn('secret-key', json.dumps([history, compacted]))
            tool = next(m for m in history if m.get('tool_call_id') == 'observe')
            if step is batch:
                self.assertIn('echoed-secret-key', prompts[1])
                self.assertIn('kept', tool['content'])

    def test_compaction_preserves_unread_observation_across_later_tool_batches(self):
        history = self._large_history()
        prompts, summaries, estimates = [], [], []
        budget = 20000
        self.assertLess(self._context_size(history), 0.85 * budget)
        def batch(identifier, name, **args):
            request = dict(mode='sequential', calls=[dict(name=name, arguments=args)])
            return dict(id=identifier, function=dict(name='run_tools', arguments=json.dumps(request)))
        replies = iter([dict(tool_calls=[batch('read', 'read_input', device='keyboard'),
                                        batch('state1', 'desktop_state'), batch('state2', 'desktop_state')]),
                        dict(content='Done'), dict(content='Next')])
        def ask(messages, tools):
            prompts.append(json.dumps(messages))
            return next(replies)
        def desktop(name, args):
            if name == 'read_input':
                return dict(ok=True, pressed=['private-key'])
            return dict(ok=True, monitors=['details' * 500])
        def summarize(messages, tools):
            summaries.append(json.dumps(messages))
            return dict(content=json.dumps(dict(durable_additions=[], durable_updates=[],
                                                durable_removals=[], working_summary='Shorter history')))
        def estimate(messages):
            estimates.append(json.dumps(messages))
            return self._context_size(messages)
        def compact(messages, unread):
            if len(prompts) == 1:
                self.assertTrue(compact_history(messages, summarize, estimate, budget, unread=unread))
        run_turn(history, ask, desktop, before_ask=compact)
        history.append(dict(role='user', content='Continue'))
        run_turn(history, ask, desktop)
        self.assertEqual(len(summaries), 1)
        self.assertIn('Shorter history', prompts[1])
        self.assertEqual(prompts[1].count('private-key'), 1)
        self.assertNotIn('private-key', json.dumps([estimates, summaries, history, prompts[2]]))
        self.assertEqual([text.count('details') for text in estimates], [1000, 1000])
        self.assertEqual([m['tool_calls'][0]['id'] for m in json.loads(prompts[1]) if m.get('tool_calls')],
                         ['read', 'state1', 'state2'])
        self.assertEqual([m['tool_call_id'] for m in json.loads(prompts[1]) if m['role'] == 'tool'],
                         ['read', 'state1', 'state2'])

    def test_screenshot_clicks_use_recent_capture_metadata_and_validate_coordinates(self) -> None:
        capture_store = qwen_agent._screenshot_captures
        requests = []
        desktop_commands = []
        responses = iter((
            {"tool_calls": [
                {"id": "monitor", "function": {"name": "screenshot_monitor", "arguments": '{"monitor":1,"x":474,"y":54,"width":936,"height":976}'}},
                {"id": "gaze", "function": {"name": "screenshot_gaze", "arguments": "{}"}},
                {"id": "pointer", "function": {"name": "screenshot_pointer", "arguments": "{}"}},
                {"id": "full-monitor", "function": {"name": "screenshot_monitor", "arguments": '{"monitor":1}'}},
                {"id": "click", "function": {"name": "click_in_screenshot", "arguments": '{"capture_id":1,"x":756,"y":866,"button":"left"}'}},
            ]},
            {"content": "Clicked."},
        ))

        def send(command):
            desktop_commands.append(command)
            return {"ok": True, "mouse": {"monitor": command.get("monitor", 1),
                                            "x": command.get("x", 1230), "y": command.get("y", 920)}}

        def desktop(name, arguments):
            if name.startswith("screenshot_"):
                region = ({"x": 474, "y": 54, "width": 936, "height": 976}
                          if name == "screenshot_monitor" and "x" in arguments else
                          {"x": 0, "y": 0, "width": 1920, "height": 1080}
                          if name == "screenshot_monitor" else
                          {"x": 20, "y": 30, "width": 100, "height": 80})
                return {"ok": True, "image": "aW1hZ2U=", "mime_type": "image/png",
                        "monitor": 1, "region": region,
                        "width": region["width"], "height": region["height"], "mode": "desktop"}
            return qwen_agent.call_desktop(name, arguments, send)

        with patch.dict(capture_store, {}, clear=True), patch.object(qwen_agent, "_next_capture_id", 1):
            answer = run_turn([], lambda messages, tools: (requests.append(list(messages)), next(responses))[1], desktop)
            self.assertEqual(answer, "Clicked.")
            self.assertEqual([command["command"] for command in desktop_commands], ["move", "click"])
            self.assertEqual(desktop_commands[0], {"command": "move", "monitor": 1,
                                                   "x": 1230, "y": 920, "click_button": "left", "mouse_turn": ANY})
            self.assertEqual(desktop_commands[0]["mouse_turn"], desktop_commands[1]["mouse_turn"])
            screenshot_metadata = [message["content"][0]["text"]
                                  for message in requests[1]
                                  if message.get("name") in ("screenshot_monitor", "screenshot_gaze", "screenshot_pointer")]
            self.assertEqual(len(screenshot_metadata), 4)
            for capture_id, metadata in enumerate(screenshot_metadata, 1):
                self.assertIn(f'"capture_id": {capture_id}', metadata)

            self.assertFalse(qwen_agent.call_desktop("click_in_screenshot", {
                "capture_id": 999, "x": 0, "y": 0, "button": "left"}, send)["ok"])
            self.assertFalse(qwen_agent.call_desktop("click_in_screenshot", {
                "capture_id": 1, "x": 936, "y": 0, "button": "left"}, send)["ok"])
            self.assertEqual(len(desktop_commands), 2)
            failed_move = qwen_agent.call_desktop("click_in_screenshot", {
                "capture_id": 2, "x": 1, "y": 1, "button": "left"},
                lambda command: (desktop_commands.append(command), {"ok": False, "error": "no pointer"})[1])
            self.assertFalse(failed_move["ok"])
            self.assertEqual(desktop_commands[-1]["command"], "move")

            for index in range(8):
                qwen_agent.register_screenshot({
                    "ok": True, "monitor": 0, "region": {"x": index, "y": 0},
                    "width": 10, "height": 10,
                })
            self.assertEqual(len(capture_store), qwen_agent.MAX_SCREENSHOT_CAPTURES)
            self.assertFalse(qwen_agent.call_desktop("click_in_screenshot", {
                "capture_id": 1, "x": 0, "y": 0, "button": "left"}, send)["ok"])

    def test_correction_replaces_pending_click_with_screenshot(self) -> None:
        voice = FakeVoice()
        requests = []
        actions = []

        def ask(messages, tools):
            requests.append(list(messages))
            if len(requests) == 1:
                voice.add("That is not the right target.")
                return {"tool_calls": [{"id": "wrong-click", "function": {
                    "name": "click", "arguments": '{"button":"left"}'}}]}
            if len(requests) == 2:
                return {"tool_calls": [{"id": "inspect", "function": {
                    "name": "screenshot_monitor", "arguments": '{"monitor":0}'}}]}
            return {"content": "I inspected the screen."}

        def desktop(name, arguments):
            actions.append(name)
            return {"ok": True, "image": "aW1hZ2U=", "mime_type": "image/png",
                    "monitor": 0, "region": {"x": 0, "y": 0, "width": 20, "height": 10},
                    "width": 20, "height": 10} if name.startswith("screenshot_") else {"ok": True}

        run_turn([], ask, desktop, voice=voice)
        self.assertEqual(actions, ["screenshot_monitor"])
        self.assertIn("capture_id", requests[2][-1]["content"][0]["text"])

    def test_live_input_reconsiders_before_candidate_action(self) -> None:
        for source in ("voice", "chat"):
            with self.subTest(source=source):
                voice = FakeVoice()
                typed = []
                requests = []
                actions = []
                candidate = {"tool_calls": [{"id": "save", "function": {
                    "name": "click", "arguments": '{"button":"left"}'}}]}

                def ask(messages, tools):
                    requests.append(list(messages))
                    if len(requests) == 1:
                        if source == "voice":
                            voice.add("wait, don't save yet")
                        else:
                            typed.append({"id": "correction", "text": "wait, don't save yet"})
                        return candidate
                    self.assertIn("wait, don't save yet", json.dumps(messages))
                    return {"content": "I cancelled the save."}

                def take_typed_messages():
                    pending = typed[:]
                    typed.clear()
                    return pending

                run_turn([], ask, lambda name, args: actions.append(name), voice=voice,
                         take_typed_messages=take_typed_messages)
                self.assertEqual(actions, [])
                self.assertEqual(len(requests), 2)

    def test_reflex_defers_typed_and_spoken_stop_until_after_the_batch(self):
        state = dict(reflex_mode=False)
        typed, voice, actions, requests = [], FakeVoice(), [], []

        def ask(messages, tools):
            requests.append(list(messages))
            if len(requests) == 1:
                state['reflex_mode'] = True
                typed.append(dict(id='chat', text='stop'))
                return dict(tool_calls=[tool_call('moves', 'run_tools', mode='sequential', calls=[
                    dict(name='press_keys', arguments=dict(keys=[key])) for key in ('left', 'up')])])
            return dict(content='Done.')

        def desktop(name, args):
            actions.append((name, args['keys']))
            if len(actions) == 1:
                voice.add('stop')
            return dict(ok=True)

        run_turn([], ask, desktop, check_running=state.copy, voice=voice,
                 take_typed_messages=lambda: [typed.pop()] if typed else [])
        self.assertEqual(actions, [('press_keys', ['left']), ('press_keys', ['up'])])
        self.assertEqual(len(requests), 2)
        delivered = requests[1]
        result = next(m for m in delivered if m.get('tool_call_id') == 'moves')
        self.assertTrue(json.loads(result['content'])['ok'])
        self.assertEqual(delivered.count(dict(role='user', content='stop')), 1)
        speech = [json.loads(m['content']) for m in delivered if m.get('role') == 'user'
                  and m['content'].startswith('{"type":"speech"')]
        self.assertEqual(len(speech), 1)
        utterance, = speech[0]['utterances']
        self.assertEqual(utterance['text'], 'stop')
        self.assertEqual(utterance['gaze'], voice.events[0].gaze)
        self.assertEqual(utterance['pointer'], voice.events[0].pointer)

    def test_reflex_toggle_at_batch_step_completion_controls_live_input(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                state = dict(reflex_mode=not enabled)
                typed, started, requests = [], [], []

                def publish(event):
                    if event.get('name') != 'press_keys':
                        return
                    if event['status'] == 'running':
                        started.append(event['id'])
                    elif event['status'] == 'completed' and len(started) == 1:
                        state['reflex_mode'] = enabled
                        typed.append(dict(id='chat', text='stop'))

                def ask(messages, tools):
                    requests.append(list(messages))
                    if len(requests) == 1:
                        return dict(tool_calls=[tool_call('moves', 'run_tools', mode='sequential', calls=[
                            dict(name='press_keys', arguments=dict(keys=[key])) for key in ('left', 'up')])])
                    if len(requests) == 2 and not enabled:
                        return dict(tool_calls=[tool_call('halt', 'stop_all_tools')])
                    return dict(content='Done.')

                run_turn([], ask, lambda *_: dict(ok=True), check_running=state.copy,
                         on_conversation_event=publish,
                         take_typed_messages=lambda: [typed.pop()] if typed else [])
                self.assertIn(dict(role='user', content='stop'), requests[1])
                self.assertEqual(any(m.get('tool_call_id') == 'moves' for m in requests[1]), enabled)
                self.assertEqual(len(started), 2 if enabled else 1)

    def test_reflex_blocks_listen_until_switched_off_and_restores_reconsideration(self):
        state = dict(reflex_mode=True)
        voice, requests = FakeVoice(), []

        def ask(messages, tools):
            requests.append(list(messages))
            if len(requests) == 1:
                return dict(tool_calls=[tool_call('blocked', 'listen', silence_timeout_ms=900)])
            if len(requests) == 2:
                state['reflex_mode'] = False
                voice.add('Actually, wait.')
                return dict(content='Superseded')
            if len(requests) == 3:
                self.assertIn(qwen_agent.REUSE_TOOL, tools)
                return dict(tool_calls=[tool_call('allowed', 'listen', silence_timeout_ms=100)])
            return dict(content='')

        with patch.object(voice, 'wait_for_events_since', wraps=voice.wait_for_events_since) as wait:
            answer = run_turn([], ask, self.fail, voice=voice, check_running=state.copy,
                              profile=qwen_agent.ToolProfile.CHAT)
        self.assertIsNone(answer)
        wait.assert_called_once_with(1, 100)
        blocked = next(m for m in requests[1] if m.get('tool_call_id') == 'blocked')
        result = json.loads(blocked['content'])
        self.assertEqual(result['status'], 'disabled')
        self.assertIn('Reflex', result['error'])

    def test_reconsideration_logs_when_speech_arrives_but_tool_is_kept(self) -> None:
        voice = FakeVoice()
        candidate = {"tool_calls": [{"id": "save", "function": {
            "name": "click", "arguments": '{"button":"left"}'}}]}
        responses = iter((candidate, candidate, {"content": "Saved."}))
        actions = []
        output = StringIO()

        def ask(messages, tools):
            if len([request for request in getattr(ask, "requests", [])]) == 0:
                voice.add("great job")
            ask.requests = getattr(ask, "requests", []) + [messages]
            return next(responses)

        with redirect_stdout(output):
            run_turn([], ask, lambda name, args: (actions.append(name), {"ok": True})[1], voice=voice)

        log = output.getvalue()
        self.assertEqual(actions, ["click"])
        self.assertIn("[voice] FINAL", log)
        self.assertIn("[reconsider] PAUSING", log)
        self.assertIn("LLM decision: kept the same pending calls", log)
        self.assertIn("ABOUT TO EXECUTE", log)
        self.assertIn("(this call was returned by reconsideration)", log)

    def test_reuse_pending_answer_keeps_new_speech_without_an_extra_request(self):
        voice, history, offered = FakeVoice(), [], []
        answer = dict(role="assistant", content="The layout is ready.")

        def ask(messages, tools):
            offered.append({t["function"]["name"] for t in tools})
            if len(offered) == 1:
                voice.add("Sounds good")
                return answer
            return dict(tool_calls=[tool_call("keep", "reuse_candidate")])

        self.assertEqual(run_turn(history, ask, lambda *args: self.fail(args), voice=voice), answer["content"])
        self.assertEqual(len(offered), 2)
        self.assertNotIn("reuse_candidate", offered[0])
        self.assertEqual(offered[1], offered[0] | {"reuse_candidate"})
        self.assertEqual(len(history), 2)
        self.assertIn("Sounds good", history[0]["content"])
        self.assertEqual(history[1], answer)

    def test_reuse_after_first_call_runs_only_the_remaining_proposal_once(self):
        voice, history, events, actions = FakeVoice(), [], [], []
        first = tool_call("first", "desktop_state")
        remaining = tool_call("next", "worker_status")
        reuse = tool_call("decision", "reuse_candidate")
        replies = iter([dict(tool_calls=[first, remaining]), dict(tool_calls=[reuse]),
                        dict(role="assistant", content="Done.")])

        def desktop(name, args):
            actions.append(name)
            if name == "desktop_state":
                voice.add("Continue.")
            return dict(ok=True)

        run_turn(history, lambda *_: next(replies), desktop, voice=voice, max_calls=2,
                 on_conversation_event=events.append)
        self.assertEqual(actions, ["desktop_state", "worker_status"])
        self.assertEqual([m["tool_call_id"] for m in history if m["role"] == "tool"], ["first", "next"])
        self.assertEqual([e["status"] for e in events if e["id"] == "tool-next"],
                         ["proposed", "running", "completed"])
        self.assertNotIn("tool-decision", [e["id"] for e in events])

    def test_selective_reuse_keeps_order_and_batch_settings_without_copying_python(self):
        typed, history, actions, events = [], [], [], []
        metrics = qwen_agent.TurnMetrics()
        script = dict(purpose="Checking totals", code="print('sample total')\n" * 100)
        steps = [dict(name="desktop_state", arguments={}),
                 dict(name="click", arguments=dict(button="left")),
                 dict(name="run_python", arguments=script)]

        batch = tool_call("plan", "run_tools", mode="sequential", delay_ms=1, calls=steps)

        def ask(messages, tools):
            if metrics.model_requests == 1:
                typed.append(dict(id="edit", text="Skip both clicks."))
                return dict(tool_calls=[tool_call("check", "worker_status"), batch,
                                        tool_call("drop", "click", button="right")])
            if metrics.model_requests == 2:
                prompt = messages[-1]["content"]
                self.assertIn("Skip both clicks.", messages[-2]["content"])
                self.assertIn("4. run_python", prompt)
                return dict(tool_calls=[tool_call("choice", "reuse_candidate", keep=[4, 1, 2])])
            return dict(role="assistant", content="Done.")

        def desktop(name, args):
            actions.append((name, args))
            return dict(ok=True)

        with redirect_stdout(StringIO()) as log:
            run_turn(history, ask, desktop, max_calls=3, python_mode="observe", metrics=metrics,
                     take_typed_messages=lambda: [typed.pop()] if typed else [], on_conversation_event=events.append)
        self.assertEqual(actions, [("worker_status", {}), ("desktop_state", {}), ("run_python", script)])
        self.assertEqual(metrics.model_requests, 3)
        self.assertNotIn("sample total", log.getvalue())
        calls = [c for m in history for c in m.get("tool_calls", [])]
        self.assertEqual([c["id"] for c in calls], ["check", "plan"])
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]),
                         dict(mode="sequential", delay_ms=1, calls=[steps[0], steps[2]]))
        self.assertEqual(json.loads(batch["function"]["arguments"])["calls"], steps)
        self.assertEqual([e["status"] for e in events if e["id"] == "tool-drop"], ["proposed", "cancelled"])
        self.assertEqual([e["status"] for e in events if e["id"] == "tool-plan"],
                         ["proposed", "running", "completed"])

    def test_submitted_batch_steps_are_not_numbered_again(self):
        voice, actions = FakeVoice(), []
        steps = [dict(name="thinking_about", arguments=dict(message="Checking")),
                 dict(name="desktop_state", arguments={})]
        plan = tool_call("plan", "run_tools", mode="sequential", calls=steps)
        pending = tool_call("status", "worker_status")
        skip = tool_call("skip", "click", button="left")
        reuse = tool_call("choice", "reuse_candidate", keep=[1])
        replies = iter([dict(tool_calls=[plan, pending, skip]), dict(tool_calls=[reuse]), dict(content="Done.")])

        def desktop(name, args):
            actions.append(name)
            return dict(ok=True)

        run_turn([], lambda *_: next(replies), desktop, voice=voice, max_calls=3,
                 on_thinking=lambda _: voice.add("Keep the status check but skip the click."))
        self.assertEqual(actions, ["desktop_state", "worker_status"])

    def test_invalid_reuse_cancels_the_proposal_without_dispatching_a_control(self):
        pending = tool_call("pending", "click", button="left")
        reuse = tool_call("choice", "reuse_candidate")
        invalid = [[tool_call("choice", "reuse_candidate", keep=keep)]
                   for keep in ([], [0], [True], [1, 1], [1, 2], "1")]
        for calls in [*invalid, [reuse, reuse], [reuse, pending]]:
            with self.subTest(calls=calls):
                voice, history, events = FakeVoice(), [], []

                def ask(messages, tools):
                    if not voice.revision:
                        voice.add("Wait.")
                        return dict(tool_calls=[pending])
                    return dict(tool_calls=calls)

                result = run_turn(history, ask, lambda *args: self.fail(args), voice=voice, max_calls=0,
                                  on_conversation_event=events.append)
                self.assertIsNone(result)
                self.assertEqual([e["status"] for e in events if e["type"] == "tool"], ["proposed", "cancelled"])
                self.assertEqual([m["role"] for m in history], ["user"])

    def test_stop_overrides_reuse_even_with_no_remaining_budget(self):
        voice, actions, history = FakeVoice(), [], []

        def ask(messages, tools):
            if not voice.revision:
                voice.add("Stop!")
                return dict(tool_calls=[tool_call("drop", "click", button="left")])
            if not actions:
                return dict(tool_calls=[tool_call("choice", "reuse_candidate"), tool_call("stop", "stop_all_tools")])
            return dict(role="assistant", content="Stopped.")

        def desktop(name, args):
            actions.append(name)
            return dict(ok=True)

        run_turn(history, ask, desktop, voice=voice, max_calls=0)
        self.assertEqual(actions, ["stop_all_tools", "resume_tools"])
        self.assertEqual([m["tool_call_id"] for m in history if m["role"] == "tool"], ["stop"])

    def test_speech_between_calls_reconsiders_only_remaining_work(self) -> None:
        voice = FakeVoice()
        requests = []
        actions = []
        responses = iter((
            {"tool_calls": [
                {"id": "move", "function": {"name": "move_pointer", "arguments": '{"monitor":0,"x":1,"y":2}'}},
                {"id": "click", "function": {"name": "click", "arguments": '{"button":"left"}'}},
            ]},
            {"tool_calls": [{"id": "type", "function": {
                "name": "type_text", "arguments": '{"text":"confirmed"}'}}]},
            {"content": "Done."},
        ))

        def ask(messages, tools):
            requests.append(list(messages))
            return next(responses)

        def desktop(name, arguments):
            actions.append(name)
            if name == "move_pointer":
                voice.add("actually, type confirmed instead")
            return {"ok": True, "mouse": {"monitor": 0, "x": 1, "y": 2}}

        history = [{"role": "user", "content": "Move then click."}]
        run_turn(history, ask, desktop, voice=voice)

        self.assertEqual(actions, ["move_pointer", "type_text"])
        reconsideration_request = requests[1]
        self.assertTrue(any(message.get("tool_call_id") == "move" for message in reconsideration_request))
        self.assertTrue(any('"id":"click"' in message.get("content", "")
                            for message in reconsideration_request if message["role"] == "user"))
        self.assertFalse(any('"id":"move"' in message.get("content", "")
                             for message in reconsideration_request if message["role"] == "user"))

    def test_completed_press_is_cleaned_up_even_when_inference_fails_or_yields(self) -> None:
        for end in ("Done.", "", RuntimeError("model failed"), qwen_agent.AgentStopped()):
            with self.subTest(end=end):
                sent = []

                def send(request):
                    sent.append(request)
                    return {"ok": True}

                def ask(messages, tools):
                    if not sent:
                        self.assertNotIn("finish_mouse_turn", json.dumps(tools))
                        return {"tool_calls": [{"id": "hold", "function": {"name": "run_tools",
                            "arguments": json.dumps({"mode": "sequential", "calls": [
                                {"name": "mouse_down", "arguments": {"button": "right"}}]})}}]}
                    self.assertNotIn("_mouse_turn", json.dumps(messages))
                    self.assertEqual([r["command"] for r in sent], ["mouse_down"])
                    if isinstance(end, Exception):
                        raise end
                    return {"content": end}

                def run():
                    return run_turn([], ask, lambda name, args: qwen_agent.call_desktop(name, args, send))

                if isinstance(end, Exception):
                    with self.assertRaises(type(end)):
                        run()
                else:
                    self.assertEqual(run(), end or None)
                turn = sent[0]["mouse_turn"]
                self.assertEqual(sent, [{"command": "mouse_down", "button": "right", "mouse_turn": turn},
                                        {"command": "finish_mouse_turn", "mouse_turn": turn}])

    def test_parallel_tools_overlap_but_input_actions_remain_serial(self) -> None:
        for actions, expected in (
                ([("desktop_state", {}), ("clear_overlays", {})], ["start", "start", "end", "end"]),
                ([("run_python", {"code": "print(1)"}), ("click", {"button": "left"})],
                 ["start", "end", "start", "end"]),
                ([("react_to_screen", dict(monitor=0, max_actions=2, rules=[
                    dict(region=[1, 2, 3, 4], color="blue", press="up")])), ("press_keys", {"keys": ["t"]})],
                 ["start", "end", "start", "end"]),
                ([("move_mouse_relative", {"dx": -5, "dy": 0}), ("click", {"button": "right"})],
                 ["start", "end", "start", "end"]),
                ([("mouse_down", {"button": "left"}), ("mouse_up", {"button": "left"})],
                 ["start", "end", "start", "end"]),
                ([("press_keys", {"keys": ["t"]}), ("type_text", {"text": "hello"})],
                 ["start", "end", "start", "end"])):
            with self.subTest(actions=actions):
                events = []
                barrier = Barrier(2)
                responses = iter(({"tool_calls": [{"id": "plan", "function": {
                    "name": "run_tools", "arguments": json.dumps({"mode": "parallel", "calls": [
                        {"name": name, "arguments": arguments} for name, arguments in actions]})}}]},
                    {"content": "Done."}))

                def desktop(name, arguments):
                    if name == "finish_mouse_turn":
                        return {"ok": True}
                    events.append("start")
                    if name in ("desktop_state", "clear_overlays"):
                        barrier.wait(timeout=2)
                    else:
                        Event().wait(0.03)
                    events.append("end")
                    return {"ok": True}

                history = []
                run_turn(history, lambda messages, tools: next(responses), desktop, python_mode="control")
                self.assertEqual(events, expected)
                self.assertTrue(all(json.loads(message["content"])["ok"]
                                    for message in history if message.get("role") == "tool"))

    def test_only_parallel_release_can_interrupt_timed_motion(self) -> None:
        for mode in ("parallel", "sequential"):
            with self.subTest(mode=mode):
                released = Event()
                interrupted = []
                steps = [{"name": "mouse_down", "arguments": {"button": "left"}},
                         {"name": "move_mouse_relative", "arguments": {"dx": 30, "dy": 0, "duration": 1}},
                         {"name": "mouse_up", "arguments": {"button": "left"}}]
                replies = iter(({"tool_calls": [{"id": "drag", "function": {"name": "run_tools",
                                "arguments": json.dumps({"mode": mode, "calls": steps})}}]}, {"content": "Done"}))

                def desktop(name, args):
                    if name == "move_mouse_relative":
                        interrupted.append(released.wait(1 if mode == "parallel" else 0.1))
                    if name == "mouse_up":
                        released.set()
                    return {"ok": True}

                run_turn([], lambda messages, tools: next(replies), desktop)
                self.assertEqual(interrupted, [mode == "parallel"])
                self.assertTrue(released.is_set())

    def test_kill_discards_inference_and_cancels_active_batches(self) -> None:
        for phase, reflex in product(("inference", "tools"), (False, True)):
            with self.subTest(phase=phase, reflex=reflex):
                killed = Event()
                stopped = Event()
                actions = []

                def check():
                    if killed.is_set():
                        raise qwen_agent.AgentStopped()
                    return dict(reflex_mode=reflex)

                def ask(messages, tools):
                    self.assertFalse(actions, "Cancelled turns must not request more model work")
                    if phase == "inference":
                        killed.set()
                    return {"tool_calls": [{"id": "plan", "function": {
                        "name": "run_tools", "arguments": json.dumps({"mode": "sequential", "calls": [
                            {"name": "type_text", "arguments": {"text": "working"}},
                            {"name": "press_keys", "arguments": {"keys": ["enter"]}},
                        ]})}}]}

                def desktop(name, arguments):
                    actions.append(name)
                    if name == "type_text":
                        killed.set()
                        self.assertTrue(stopped.wait(2))
                    if name == "stop_all_tools":
                        stopped.set()
                    return {"ok": True}

                with self.assertRaises(qwen_agent.AgentStopped):
                    run_turn([], ask, desktop, check_running=check)
                self.assertNotIn("press_keys", actions)
                self.assertNotIn("resume_tools", actions)
                self.assertEqual(stopped.is_set(), phase == "tools")

    def test_live_speech_can_stop_running_and_queued_tools(self) -> None:
        voice = FakeVoice()
        stopped = Event()
        actions = []
        requests = []

        def ask(messages, tools):
            requests.append(list(messages))
            if len(requests) == 1:
                return {"tool_calls": [{"id": "plan", "function": {"name": "run_tools", "arguments": json.dumps({
                    "mode": "sequential", "calls": [
                        {"name": "type_text", "arguments": {"text": "long text"}},
                        {"name": "press_keys", "arguments": {"keys": ["enter"]}},
                    ]})}}]}
            if len(requests) == 2:
                self.assertFalse(stopped.is_set())
                self.assertIn("RUNNING CALLS", messages[-1]["content"])
                self.assertIn('"id": "plan"', messages[-1]["content"])
                voice.add("stop now")
                return {"tool_calls": [{"id": "stop", "function": {
                    "name": "stop_all_tools", "arguments": "{}"}}]}
            self.assertTrue(stopped.is_set())
            return {"content": "Stopped."}

        def desktop(name, arguments):
            actions.append(name)
            if name == "type_text":
                voice.add("stop")
                if not stopped.wait(2):
                    raise RuntimeError("LLM did not stop the running tool")
                return {"ok": False, "cancelled": True, "characters": 3}
            if name == "stop_all_tools":
                stopped.set()
            return {"ok": True}

        def event(update):
            if update.get("status") == "cancelled":
                self.assertTrue(stopped.is_set())

        history = []
        self.assertEqual(run_turn(history, ask, desktop, voice=voice, on_conversation_event=event), "Stopped.")
        self.assertTrue(stopped.is_set())
        self.assertNotIn("press_keys", actions)
        plan = next(message for message in history if message.get("tool_call_id") == "plan")
        result = json.loads(plan["content"])
        self.assertTrue(result["cancelled"])
        self.assertTrue(all(item["result"]["cancelled"] for item in result["results"]))
        converted = qwen_agent.codex_input(history)
        self.assertEqual([item["call_id"] for item in converted if item.get("type") == "function_call"],
                         [item["call_id"] for item in converted if item.get("type") == "function_call_output"])

    def test_running_tool_results_reach_model_after_intervening_speech(self) -> None:
        voice = FakeVoice()
        release = Event()
        requests = []

        def ask(messages, tools):
            requests.append(list(messages))
            if len(requests) == 1:
                return {"tool_calls": [{"id": "working", "function": {
                    "name": "desktop_state", "arguments": "{}"}}]}
            if len(requests) == 2:
                self.assertNotIn("reuse_candidate", {t["function"]["name"] for t in tools})
                release.set()
                return {"content": ""}
            result = next(message for message in messages if message.get("tool_call_id") == "working")
            self.assertFalse(json.loads(result["content"])["ok"])
            return {"content": "The tool failed."}

        def desktop(name, arguments):
            voice.add("great job")
            release.wait(2)
            return {"ok": False, "error": "Operation failed"}

        self.assertEqual(run_turn([], ask, desktop, voice=voice), "The tool failed.")
        self.assertEqual(len(requests), 3)

    def test_batch_progress_and_images_survive_intervening_speech(self) -> None:
        for deepseek in (False, True):
            with self.subTest(deepseek=deepseek):
                voice = FakeVoice()
                release = Event()
                actions = []
                requests = []
                steps = [{"name": "screenshot_monitor", "arguments": {"monitor": 0}},
                         {"name": "desktop_state", "arguments": {}},
                         {"name": "type_text", "arguments": {"text": "hello"}}]

                def ask(messages, tools):
                    requests.append(list(messages))
                    if len(requests) == 1:
                        return {"tool_calls": [{"id": "plan", "function": {"name": "run_tools",
                            "arguments": json.dumps({"mode": "sequential", "calls": steps})}}]}
                    if len(requests) == 2:
                        content = messages[-1]["content"]
                        text = content if isinstance(content, str) else content[0]["text"]
                        self.assertIn("RUNNING BATCHES", text)
                        self.assertIn('"capture_id"', text)
                        self.assertTrue(any(part.get("type") == "image_url" for message in messages
                                            if isinstance(message.get("content"), list)
                                            for part in message["content"]))
                        release.set()
                        return {"content": ""}
                    return {"content": "Done."}

                def desktop(name, arguments):
                    actions.append(name)
                    if name == "screenshot_monitor":
                        return {"ok": True, "image": "aW1hZ2U=", "mime_type": "image/png",
                                "monitor": 0, "region": {"x": 0, "y": 0}, "width": 10, "height": 10}
                    if name == "desktop_state":
                        voice.add("great job")
                        release.wait(2)
                    return {"ok": True}

                history = []
                run_turn(history, ask, desktop, voice=voice, deepseek_screenshots=deepseek)
                self.assertEqual(actions, [step["name"] for step in steps])
                converted = qwen_agent.codex_input(history)
                self.assertEqual([item["call_id"] for item in converted if item.get("type") == "function_call"], ["plan"])
                self.assertEqual([item["call_id"] for item in converted if item.get("type") == "function_call_output"], ["plan"])
                self.assertTrue(any(part.get("type") == "input_image" for item in converted
                                    for field in ("content", "output") if isinstance(item.get(field), list)
                                    for part in item[field]))

    def test_only_new_plans_refresh_input_after_a_priority_denial(self):
        plans, attempts = [], []
        def batch(*texts):
            arguments = dict(mode='sequential', calls=[dict(name='type_text', arguments=dict(text=t)) for t in texts])
            return dict(tool_calls=[dict(id=texts[0], function=dict(name='run_tools', arguments=json.dumps(arguments)))])
        responses = iter((batch('one', 'two'), batch('three'), dict(content='Done.')))
        def desktop(name, args):
            attempts.append((args['text'], len(plans)))
            return dict(ok=False, error='user priority') if len(plans) == 1 else dict(ok=True)
        run_turn([], lambda messages, tools: next(responses), desktop, on_fresh_plan=plans.append)
        self.assertEqual(attempts, [('one', 1), ('two', 1), ('three', 2)])

    def test_batch_delays_space_actions_without_leading_or_trailing_waits(self) -> None:
        for mode, gap in (("sequential", 0.25), ("parallel", 0.2)):
            with self.subTest(mode=mode):
                clock = [0.0]
                starts = []
                responses = iter(({"tool_calls": [{"id": "plan", "function": {
                    "name": "run_tools", "arguments": json.dumps({"mode": mode, "delay_ms": 200,
                        "calls": [{"name": "type_text", "arguments": {"text": "hello"}}] * 3})}}]},
                    {"content": "Done."}))

                def desktop(name, arguments):
                    starts.append(clock[0])
                    clock[0] += 0.05
                    return {"ok": True}

                def sleep(duration):
                    clock[0] += duration

                with patch.object(qwen_agent.time, "monotonic", side_effect=lambda: clock[0]), \
                        patch.object(qwen_agent.time, "sleep", side_effect=sleep):
                    run_turn([], lambda messages, tools: next(responses), desktop,
                             on_conversation_event=lambda event: None)
                self.assertEqual(len(starts), 3)
                for actual, expected in zip(starts, (0, gap, gap * 2)):
                    self.assertAlmostEqual(actual, expected)
                self.assertAlmostEqual(clock[0], starts[-1] + 0.05)

    def test_speech_can_stop_a_batch_during_a_delay(self) -> None:
        voice = FakeVoice()
        typed = []
        requests = []

        def ask(messages, tools):
            requests.append(list(messages))
            if len(requests) == 1:
                return {"tool_calls": [{"id": "plan", "function": {"name": "run_tools", "arguments": json.dumps({
                    "mode": "sequential", "delay_ms": 1000, "calls": [
                        {"name": "type_text", "arguments": {"text": "first"}},
                        {"name": "type_text", "arguments": {"text": "second"}}]})}}]}
            if len(requests) == 2:
                self.assertEqual(typed, ["first"])
                return {"tool_calls": [{"id": "stop", "function": {"name": "stop_all_tools", "arguments": "{}"}}]}
            return {"content": "Stopped."}

        def desktop(name, arguments):
            if name == "type_text":
                typed.append(arguments["text"])
            return {"ok": True}

        def sleep(duration):
            self.assertEqual(typed, ["first"])
            voice.add("stop")

        history = []
        with patch.object(qwen_agent.time, "sleep", side_effect=sleep):
            run_turn(history, ask, desktop, voice=voice)
        self.assertEqual(typed, ["first"])
        result = json.loads(next(message["content"] for message in history if message.get("tool_call_id") == "plan"))
        self.assertTrue(result["results"][0]["result"]["ok"])
        self.assertTrue(result["results"][1]["result"]["cancelled"])

    def test_only_enabled_desktop_mode_gets_its_execution_strategy(self) -> None:
        for profile in qwen_agent.ToolProfile:
            for mode in (None, "observe", "control"):
                selected = qwen_agent.select_profile(profile, mode)
                for key, guidance in qwen_agent.PYTHON_STRATEGIES.items():
                    enabled = profile is qwen_agent.ToolProfile.DESKTOP and mode == key
                    self.assertEqual(guidance in selected.prompt, enabled)
                if profile is not qwen_agent.ToolProfile.DESKTOP or mode is None:
                    self.assertEqual(selected, qwen_agent.MODEL_PROFILES[profile])

    def test_screen_actions_are_desktop_only_and_validate_before_a_trigger(self) -> None:
        region = [1, 2, 30, 40]
        keys = dict(name="press_keys", arguments=dict(keys=["space"]))
        inspect = dict(name="inspect_region", arguments=dict(monitor=0, region=region))
        watch = dict(name="watch_region", arguments=dict(monitor=0, region=region, duration_ms=500))
        rule = dict(region=region, color="blue", press="t")
        react = dict(name="react_to_screen", arguments=dict(monitor=0, rules=[rule], max_actions=1))
        invalid = dict(react, arguments=dict(react["arguments"], rules=[rule, dict(rule, press=["ctrl", "t"])]))
        slow_watch = dict(watch, arguments=dict(watch["arguments"], fps=2))
        slow_reaction = dict(react, arguments=dict(react["arguments"], fps=1))

        def batch(calls):
            return {"id": "plan", "function": {"name": "run_tools", "arguments": json.dumps({
                "mode": "sequential", "calls": calls})}}

        for profile in qwen_agent.ToolProfile:
            for mode in (None, "observe", "control"):
                enabled = profile is qwen_agent.ToolProfile.DESKTOP
                responses = iter([{"tool_calls": [
                    {"id": "direct", "function": {"name": react["name"], "arguments": json.dumps(react["arguments"])}}]},
                    {"tool_calls": [batch([keys, invalid])]}, {"tool_calls": [batch([keys, slow_watch])]},
                    {"tool_calls": [batch([keys, slow_reaction])]}, {"tool_calls": [batch([inspect, watch, react])]},
                    {"content": "Done."}])
                sent, history = [], []
                metrics = qwen_agent.TurnMetrics()

                def ask(messages, tools):
                    for step in (inspect, watch, react):
                        self.assertEqual(step["name"] in json.dumps(tools), enabled)
                    return next(responses)

                def send(request):
                    sent.append(request)
                    if request["command"] == "react_to_screen":
                        return dict(ok=False, cancelled=True, actions=1, screenshot_pixels=2400, frames_captured=2)
                    return dict(ok=True, screenshot_pixels=1200, frames_examined=1)

                run_turn(history, ask, lambda name, args: qwen_agent.call_desktop(name, args, send),
                         profile=profile, python_mode=mode, metrics=metrics)
                if not enabled:
                    self.assertFalse(sent)
                    continue
                self.assertEqual([r["command"] for r in sent], ["inspect_region", "watch_region", "react_to_screen"])
                self.assertIn("mouse_turn", sent[-1])
                self.assertEqual(sent[-1]["arguments"], react["arguments"])
                self.assertNotIn("screenshot_pixels", json.dumps(history))
                self.assertEqual((metrics.tool_calls, metrics.native_frames, metrics.reaction_taps,
                                  metrics.screenshot_pixels, metrics.python_runs), (3, 4, 1, 4800, 0))

    def test_python_schema_and_dispatch_require_opt_in_and_valid_batch(self) -> None:
        from desktop_control import ToolProfile
        for profile in ToolProfile:
            for mode in (None, "observe", "control"):
                enabled = profile is ToolProfile.DESKTOP and mode is not None
                for script in ({"code": "print(2)"}, {"code": "pass", "timeout": False},
                               {"code": "pass", "purpose": "  "},
                               {"code": "pass", "command": "resume_tools"}):
                    steps = [{"name": "desktop_state", "arguments": {}},
                             {"name": "run_python", "arguments": script}]
                    responses = iter(({"tool_calls": [
                        {"id": "direct", "function": {"name": "run_python", "arguments": json.dumps(script)}},
                        {"id": "plan", "function": {"name": "run_tools", "arguments": json.dumps({
                            "mode": "sequential", "calls": steps})}}]}, {"content": "Done."}))
                    dispatched = []

                    def ask(messages, tools):
                        self.assertEqual('"run_python"' in json.dumps(tools), enabled)
                        return next(responses)

                    run_turn([], ask, lambda name, args: (dispatched.append(name), {"ok": True})[1],
                             profile=profile, python_mode=mode)
                    expected = ["desktop_state", "run_python"] if enabled and len(script) == 1 else []
                    if expected and mode == "control":
                        expected.append("finish_mouse_turn")
                    self.assertEqual(dispatched, expected)

    def test_python_activity_shows_purpose_not_code_or_output(self) -> None:
        args = {"code": "print('source')", "purpose": "Verifying the selected route"}
        plan = {"mode": "sequential", "calls": [{"name": "run_python", "arguments": args}]}
        replies = iter([{"tool_calls": [{"id": "plan", "function": {"name": "run_tools",
                         "arguments": json.dumps(plan)}}]}, {"content": "Done."}])
        events, sent = [], []

        def send(request):
            sent.append(request)
            return {"ok": True, "output": "private output"}

        run_turn([], lambda *_: next(replies), lambda name, data: qwen_agent.call_desktop(name, data, send),
                 python_mode="observe", on_conversation_event=events.append)
        self.assertEqual(sent, [{"command": "run_python", "code": args["code"]}])
        activity = [event for event in events if event.get("name") == "run_python"]
        self.assertEqual([event["status"] for event in activity], ["proposed", "running", "completed"])
        self.assertEqual(len({event["id"] for event in activity}), 1)
        for event in activity:
            self.assertIn(args["purpose"], event["description"])
            self.assertIn("Python", event["description"])
        self.assertNotIn("source", json.dumps(events))
        self.assertNotIn("private output", json.dumps(events))

    def test_turn_metrics_count_dispatched_actions_and_only_failed_retries(self) -> None:
        metrics = qwen_agent.TurnMetrics()
        state = {"name": "desktop_state", "arguments": {}}
        calls = [state, {"name": "screenshot_monitor", "arguments": {"monitor": 0}}, state, state,
                 {"name": "run_python", "arguments": {"code": "print('private')"}}]
        responses = iter([{"tool_calls": [{"id": "plan", "function": {"name": "run_tools",
            "arguments": json.dumps({"mode": "sequential", "calls": calls})}}]}, {"content": "Done."}])
        outcomes = iter([{"ok": False, "error": "busy"},
                         {"ok": True, "image": "png", "monitor": 0, "region": {"x": 1, "y": 1},
                          "width": 30, "height": 20}, {"ok": True}, {"ok": True},
                         {"ok": False, "cancelled": True, "screenshot_pixels": 200}])
        run_turn([], lambda messages, tools: next(responses), lambda name, args: next(outcomes),
                 python_mode="observe", metrics=metrics)
        totals = metrics.snapshot()
        for field in ("model_seconds", "tool_seconds", "elapsed_seconds"):
            self.assertGreaterEqual(totals.pop(field), 0)
        self.assertEqual(totals, dict(model_requests=2, tool_calls=5, python_runs=1,
                                      native_frames=0, reaction_taps=0, screenshot_pixels=800,
                                      failures=1, retries=1, cancelled=1))

    def test_drawing_retries_match_nested_style_defaults(self) -> None:
        text = {"type": "text", "x": 1, "y": 20, "text": "A"}
        line = {"type": "line", "x1": 0, "y1": 0, "x2": 10, "y2": 20}
        box = {"x": 2, "y": 3, "width": 10, "height": 12}
        shapes = [line, {"type": "rect", **box}, {"type": "ellipse", **box}]
        erase = {"type": "erase", **box}
        args = {"monitor": 0, "elements": [text, *shapes, erase]}
        original = json.loads(json.dumps(args))
        metrics = qwen_agent.TurnMetrics()
        metrics.record("draw_overlay", args, {"ok": False}, 0)
        for change in (
            {"monitor": 1},
            {"elements": list(reversed(args["elements"]))},
            {"elements": [{**text, "color": "blue"}, *shapes, erase]},
            {"elements": [{**text, "size": 25}, *shapes, erase]},
            {"elements": [text, {**line, "stroke_width": 4}, *shapes[1:], erase]},
        ):
            metrics.record("draw_overlay", {**args, **change}, {"ok": True}, 0)
            self.assertEqual(metrics.retries, 0, change)

        styled = [{**text, "color": "#ff0000", "size": 24}]
        styled.extend({**shape, "color": "#ff0000", "stroke_width": 3} for shape in shapes)
        metrics.record("draw_overlay", {"monitor": 0, "elements": [*styled, erase]}, {"ok": True}, 0)
        self.assertEqual(metrics.retries, 1)
        metrics.record("draw_overlay", args, {"ok": True}, 0)
        self.assertEqual(metrics.retries, 1)
        self.assertEqual(args, original)

    def test_retry_matches_effective_command_and_clears_after_success(self) -> None:
        crop = dict(monitor=0, region=[2, 4, 20, 10])
        rule = dict(region=crop["region"], color="red", press="x")
        success = dict(region=[1, 1, 3, 3], color="green")
        reaction = dict(monitor=0, rules=[rule], max_actions=2, success=success, progress_region=[0, 0, 100, 50])
        for name, args, equivalent, different in (
            ("inspect_region", dict(crop, color="red"), {"tolerance": 32}, {"tolerance": 31}),
            ("inspect_region", dict(crop, layers=["tasks", "desktop"]),
             {"layers": ["desktop", "tasks"]}, {"region": [4, 2, 20, 10]}),
            ("watch_region", dict(crop, duration_ms=500), {"fps": 30, "min_pixels": 1}, {"fps": 20}),
            ("react_to_screen", reaction,
             dict(fps=30, timeout_ms=5000, stall_timeout_ms=750, progress_pixels=5,
                  rules=[dict(rule, tolerance=32, min_percent=10)], success=dict(success, tolerance=32, min_percent=10)),
             dict(success=dict(success, min_percent=11))),
            ("react_to_screen", dict(reaction, timeout_ms=501), {"stall_timeout_ms": 250}, {"progress_pixels": 1}),
            ("press_keys", {"keys": ["a"]}, {"duration": 0.0, "action": "press"}, {"keys": ["b"]}),
            ("press_keys", {"keys": ["a"]}, {"duration": 0}, {"duration": False}),
            ("press_keys", {"keys": ["Escape"]}, {"keys": ["esc"]}, {"keys": ["enter"]}),
            ("press_keys", {"keys": ["Control", "ctrl", "A"]}, {"keys": ["ctrl", "a"]}, {"keys": ["a", "ctrl"]}),
            ("press_keys", {"keys": ["Control", "ctrl_l", "A"]}, {"keys": ["ctrl", "a"]}, {"keys": ["ctrl_r", "a"]}),
            ("press_keys", {"keys": ["Alt_L", "cmd_l", "shift_l"]}, {"keys": ["alt", "super", "shift"]},
             {"keys": ["alt_r", "super", "shift"]}),
            ("press_keys", {"keys": ["KP_Next", "KP_Page_Down"]}, {"keys": ["KP_Page_Down"]}, {"keys": ["KP_Prior"]}),
            ("press_keys", {"keys": ["KP_Prior", "Down"]}, {"keys": ["KP_Page_Up", "down"]}, {"keys": ["KP_Page_Up"]}),
            ("press_keys", {"keys": ["Greek_LAMDA"]}, {"keys": ["Greek_LAMBDA"]}, {"keys": ["Greek_lambda"]}),
            ("press_keys", {"keys": ["kp_enter"]}, {}, {"keys": ["KP_Enter"]}),
            ("press_keys", {"keys": ["return"]}, {}, {"keys": ["Return"]}),
            ("press_keys", {"keys": ["Super", "Aacute"]}, {"keys": ["cmd", "Aacute"]}, {"keys": ["cmd", "aacute"]}),
            ("scroll", {"dy": 50}, {"dx": 0, "duration": 0.35}, {"duration": 0}),
            ("click", {"button": "left"}, {"_mouse_turn": 9, "count": 1, "duration": 0}, {"count": 2}),
            ("draw_overlay", {"monitor": 0, "z_index": 1}, {}, {"elements": []}),
            ("screenshot_monitor", {"monitor": 0}, {"mode": "desktop"}, {"monitor": 1}),
            ("screenshot_monitor", {"monitor": 0}, {"layers": ["desktop"], "color_mode": "inherit"},
             {"color_mode": "original"}),
            ("screenshot_pointer", {"layers": ["tasks", "annotations"]},
             {"layers": ["annotations", "tasks", "tasks"]}, {"layers": ["tasks"]}),
            ("screenshot_gaze", {"layers": [{}]}, {}, {"layers": ["desktop"]}),
            ("run_python", {"code": "pass"}, {"purpose": "Checking", "timeout": qwen_agent.DEFAULT_SECONDS},
             {"code": "print(2)"}),
        ):
            with self.subTest(name=name, different=different):
                metrics = qwen_agent.TurnMetrics()
                original = json.loads(json.dumps(args))
                metrics.record(name, args, {"ok": False}, 0)
                metrics.record(name, {**args, **different}, {"ok": True}, 0)
                self.assertEqual(metrics.retries, 0)
                metrics.record(name, {**args, **equivalent}, {"ok": True}, 0)
                self.assertEqual(metrics.retries, 1)
                metrics.record(name, args, {"ok": True}, 0)
                self.assertEqual(metrics.retries, 1)
                self.assertEqual(args, original)

    def test_invalid_batches_are_rejected_before_any_action_runs(self) -> None:
        valid = {"mode": "sequential", "calls": [{"name": "desktop_state", "arguments": {}}]}
        for changes in ({"delay_ms": -1}, {"delay_ms": 1001}, {"delay_ms": True}, {"mode": "invalid"},
                        {"calls": valid["calls"] + [{"name": "type_text", "arguments": {}}]},
                        {"calls": [{"name": "run_tools", "arguments": {}}]}, {"calls": valid["calls"] * 3}):
            with self.subTest(changes=changes):
                responses = iter(({"tool_calls": [{"id": "plan", "function": {"name": "run_tools",
                    "arguments": json.dumps({**valid, **changes})}}]}, {"content": "Invalid plan."}))
                actions = []
                history = []
                run_turn(history, lambda messages, tools: next(responses),
                         lambda name, arguments: (actions.append(name), {"ok": True})[1], max_calls=2)
                self.assertEqual(actions, [])
                result = next(message for message in history if message.get("role") == "tool")
                self.assertFalse(json.loads(result["content"])["ok"])

    def test_invalid_action_arguments_return_failed_results_without_crashing(self) -> None:
        steps = [{"name": "press_keys", "arguments": {"keys": None}},
                 {"name": "scroll", "arguments": {"dy": "down", "duration": "slow"}}]
        responses = iter(({"tool_calls": [{"id": "plan", "function": {"name": "run_tools",
            "arguments": json.dumps({"mode": "sequential", "calls": steps})}}]}, {"content": "Failed."}))

        def desktop(name, arguments):
            raise ValueError("Invalid arguments")

        history = []
        run_turn(history, lambda messages, tools: next(responses), desktop)
        result = json.loads(next(message["content"] for message in history if message.get("role") == "tool"))
        self.assertEqual(len(result["results"]), len(steps))
        self.assertTrue(all(not item["result"]["ok"] for item in result["results"]))

    def test_speech_arriving_together_is_batched_into_one_reconsideration(self) -> None:
        voice = FakeVoice()
        requests = []

        def ask(messages, tools):
            requests.append(list(messages))
            if len(requests) == 1:
                voice.add("great job")
                voice.add("open Firefox next")
                return {"tool_calls": [{"id": "save", "function": {
                    "name": "click", "arguments": '{"button":"left"}'}}]}
            return {"content": "Understood."}

        run_turn([], ask, lambda name, args: {"ok": True}, voice=voice)
        live_speech = [json.loads(message["content"]) for message in requests[1]
                       if message["role"] == "user"
                       and message.get("content", "").startswith('{"type":"speech"')]
        self.assertEqual(len(live_speech), 1)
        self.assertEqual([utterance["text"] for utterance in live_speech[0]["utterances"]],
                         ["great job", "open Firefox next"])
        self.assertEqual(len(requests), 2)

    def test_no_new_speech_leaves_candidate_execution_unchanged(self) -> None:
        voice = FakeVoice()
        actions = []
        responses = iter((
            {"tool_calls": [{"id": "move", "function": {
                "name": "move_pointer", "arguments": '{"monitor":0,"x":12,"y":34}'}}]},
            {"content": "Done."},
        ))
        run_turn([], lambda messages, tools: next(responses),
                 lambda name, args: (actions.append(name), {"ok": True})[1], voice=voice)
        self.assertEqual(actions, ["move_pointer"])

    def test_finalized_voice_event_increments_revision_and_is_retrievable(self) -> None:
        voice = VoiceInput(snapshot=lambda: dict(gaze={"monitor": 0, "x": 1, "y": 2},
                                                mouse={"monitor": 1, "x": 3, "y": 4}))
        voice._finalize("  open that one  ")
        voice._finalize("   ")
        self.assertEqual(voice.revision, 1)
        events = voice.events_since(0)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].text, "open that one")
        self.assertEqual(events[0].gaze, {"monitor": 0, "x": 1, "y": 2})
        self.assertEqual(voice.events_since(1), [])

    def test_idle_finalized_speech_is_included_in_first_llm_request(self) -> None:
        voice = FakeVoice()
        voice.add("open the calculator")
        requests = []

        def ask(messages, tools):
            requests.append(list(messages))
            return {"content": "Opening it now."}

        run_turn([], ask, lambda name, args: {"ok": True}, voice=voice, speech_cursor=[0])
        self.assertTrue(any(
            message["role"] == "user" and "open the calculator" in message.get("content", "")
            for message in requests[0]
        ))

    def test_only_blocking_inputs_wait_before_the_next_model_step(self) -> None:
        for name, arguments, delay in (
                ("scroll", {"dy": -120, "duration": 4}, 4),
                ("press_keys", {"keys": ["down"], "duration": 0.5}, 0.5),
                ("press_keys", {"keys": ["up"], "action": "hold", "duration": 1}, 0),
                ("press_keys", {"keys": ["up"], "action": "release"}, 0),
                ("press_keys", {"keys": ["down"]}, 0),
                ("click", {"button": "left", "duration": 0.5}, 0.5),
                ("click", {"button": "left"}, 0),
                ("click_in_screenshot", {"capture_id": 1, "x": 0, "y": 0,
                                         "button": "left", "duration": 0.5}, 0.5)):
            with self.subTest(name=name, arguments=arguments):
                events = []
                sent = []
                responses = iter((
                    {"tool_calls": [{"id": "input-1", "function": {
                        "name": name, "arguments": json.dumps(arguments)}}]},
                    {"content": "Done."},
                ))

                def ask(messages, tools):
                    events.append("ask")
                    return next(responses)

                def send(request):
                    if request["command"] == "move":
                        return {"ok": True}
                    events.append("desktop")
                    sent.append(request)
                    return {"ok": True}

                with patch.object(qwen_agent, "Event") as event, patch.dict(qwen_agent._screenshot_captures, {
                        1: {"monitor": 0, "region": {"x": 0, "y": 0}, "width": 10, "height": 10}}, clear=True):
                    event.return_value.is_set.return_value = False
                    event.return_value.wait.side_effect = lambda seconds: (events.append("finished"), False)[1]
                    answer = run_turn([], ask, lambda name, args: qwen_agent.call_desktop(name, args, send))
                    if delay:
                        event.return_value.wait.assert_called_once_with(delay)
                    else:
                        event.return_value.wait.assert_not_called()

                self.assertEqual(answer, "Done.")
                self.assertEqual(sent[0]["duration"], arguments.get("duration", 0))
                if name == "press_keys":
                    self.assertEqual(sent[0]["action"], arguments.get("action", "press"))
                self.assertEqual(events, ["ask", "desktop"] + (["finished"] if delay else []) + ["ask"])

    def test_tool_names_and_results_are_printed(self) -> None:
        responses = iter((
            {"tool_calls": [
                {"id": "state-1", "function": {"name": "desktop_state", "arguments": "{}"}},
                {"id": "click-1", "function": {"name": "click", "arguments": '{"button":"left"}'}},
                {"id": "type-1", "function": {"name": "type_text", "arguments": '{"text":"hello"}'}},
                {"id": "keys-1", "function": {"name": "press_keys", "arguments": '{"keys":["ctrl","c"]}'}},
                {"id": "pointer-1", "function": {"name": "screenshot_pointer", "arguments": "{}"}},
                {"id": "gaze-1", "function": {"name": "screenshot_gaze", "arguments": "{}"}},
                {"id": "monitor-1", "function": {"name": "screenshot_monitor", "arguments": '{"monitor":2,"mode":"combined"}'}},
            ]},
            {"content": "Finished."},
        ))
        output = StringIO()

        def desktop(name, arguments):
            if name == "desktop_state":
                return {"ok": True, "gaze": {"monitor": 0, "x": 10, "y": 20},
                        "mouse": {"monitor": 1, "x": 30, "y": 40}}
            if name == "click":
                return {"ok": True, "mouse": {"monitor": 1, "x": 30, "y": 40}}
            if name == "screenshot_pointer":
                return {"ok": True, "gaze": {"monitor": 0, "x": 10, "y": 20},
                        "pointer": {"monitor": 1, "x": 30, "y": 40}, "monitor": 0,
                        "region": {"x": 12, "y": 14, "width": 10, "height": 10},
                        "image": "image", "width": 10, "height": 10}
            if name == "screenshot_gaze":
                return {"ok": True, "gaze": {"monitor": 0, "x": 10, "y": 20},
                        "pointer": {"monitor": 1, "x": 30, "y": 40}, "monitor": 1,
                        "region": {"x": 0, "y": 0, "width": 10, "height": 10},
                        "image": "image", "width": 10, "height": 10}
            if name == "screenshot_monitor":
                return {"ok": True, "monitor": arguments["monitor"], "mode": arguments.get("mode", "desktop"),
                        "gaze": {"monitor": 0, "x": 10, "y": 20},
                        "pointer": {"monitor": 1, "x": 30, "y": 40},
                        "region": {"x": 500, "y": 300, "width": 600, "height": 450},
                        "image": "image", "width": 600, "height": 450}
            return {"ok": name != "press_keys"}

        with redirect_stdout(output):
            answer = run_turn(
                [],
                lambda messages, tools: next(responses),
                desktop,
            )

        self.assertEqual(answer, "Finished.")
        self.assertEqual([line for line in output.getvalue().splitlines()
                          if line.startswith("Tool ")], [
            "Tool desktop_state: OK — gaze at monitor 0 (10, 20), pointer at monitor 1 (30, 40)",
            "Tool click: OK — left click at monitor 1 (30, 40)",
            "Tool type_text: OK — text: 'hello'",
            "Tool press_keys: FAILED — keys: ctrl+c",
            "Tool screenshot_pointer: OK — screenshot desktop — pointer; monitor 0, region {'x': 12, 'y': 14, 'width': 10, 'height': 10}; gaze at monitor 0 (10, 20), pointer at monitor 1 (30, 40)",
            "Tool screenshot_gaze: OK — screenshot desktop — gaze; monitor 1, region {'x': 0, 'y': 0, 'width': 10, 'height': 10}; gaze at monitor 0 (10, 20), pointer at monitor 1 (30, 40)",
            "Tool screenshot_monitor: OK — screenshot combined — monitor 2, region {'x': 500, 'y': 300, 'width': 600, 'height': 450}; gaze at monitor 0 (10, 20), pointer at monitor 1 (30, 40)",
        ])

    def test_failed_actions_log_causes_without_disclosing_input_or_changing_results(self):
        steps = [dict(name='press_keys', arguments=dict(keys=['ctrl', 'a'])),
                 dict(name='click_in_screenshot', arguments=dict(capture_id=1, x=5, y=8, button='left')),
                 dict(name='run_python', arguments=dict(code='print(1)'))]
        results = {
            'press_keys': dict(ok=False, error='user\npriority\x1b'),
            'click_in_screenshot': dict(ok=False, error='Pointer movement failed; click was not sent',
                                        move_result=dict(ok=False, error='operation not approved')),
            'run_python': dict(ok=False, input_observed=True, error='private-key', output='private-output'),
        }
        plan = dict(mode='sequential', calls=steps)
        replies = iter([dict(tool_calls=[dict(id='actions', function=dict(
            name='run_tools', arguments=json.dumps(plan)))]), dict(content='Blocked')])
        prompts, events = [], []
        def ask(messages, tools):
            prompts.append(list(messages))
            return next(replies)
        output = StringIO()
        with redirect_stdout(output):
            run_turn([], ask, lambda name, args: results[name], python_mode='observe',
                     on_conversation_event=events.append)
        log = output.getvalue()
        self.assertIn('Tool press_keys: FAILED — user priority', log)
        self.assertIn('Tool click_in_screenshot: FAILED — operation not approved', log)
        self.assertIn('click was not sent', log)
        self.assertNotIn('\x1b', log)
        self.assertNotIn('private-', log + json.dumps(events))
        delivered = json.loads(prompts[-1][-1]['content'])['results']
        self.assertEqual({item['name']: item['result'] for item in delivered}, results)

    def test_python_failures_show_only_the_exception_unless_input_was_observed(self):
        status = 'Isolated Python exited with status 1'
        output = ('private output\nTraceback (most recent call last):\n'
                  '  File "<script>", line 2, in <module>\n    private_source()\n'
                  'RuntimeError: user\tpriority\n')
        failed = dict(ok=False, error=status, output=output)
        self.assertEqual(qwen_agent.tool_details('run_python', {}, failed),
                         f'RuntimeError: user priority — {status}')
        self.assertEqual(qwen_agent.tool_details('run_python', {}, dict(failed, input_observed=True)),
                         'details withheld after input observation')
        for text in ('RuntimeError: just printed\n', output + 'ValueError: unrelated output\n'):
            self.assertEqual(qwen_agent.tool_details('run_python', {}, dict(failed, output=text)), status)

    def test_native_motion_routes_counts_and_reports_device_errors_without_a_pointer_target(self) -> None:
        sent = []
        def send(request):
            sent.append(request)
            return {"ok": False, "error": "Native relative motion unavailable"}

        for args in ({"dx": 0, "dy": -5}, {"dx": -10, "dy": 0, "duration": 0.25}):
            result = qwen_agent.call_desktop("move_mouse_relative", args, send)
            self.assertEqual(qwen_agent.tool_details("move_mouse_relative", args, result), result["error"])
        self.assertEqual(sent, [
            {"command": "move_mouse_relative", "dx": 0, "dy": -5, "duration": 0},
            {"command": "move_mouse_relative", "dx": -10, "dy": 0, "duration": 0.25},
        ])
        interrupted = dict(ok=False, cancelled=True, error="Mouse released before motion started")
        self.assertEqual(qwen_agent.tool_details("move_mouse_relative", args, interrupted), interrupted["error"])
        self.assertEqual(qwen_agent.tool_details("move_mouse_relative", args, {"ok": True}),
                         "(-10, 0) counts over 0.25s")
        self.assertEqual(qwen_agent.tool_details("move_pointer_delta", {"dx": 0, "dy": -5},
                                                {"mouse": {"monitor": 0, "x": 976, "y": 522}}),
                         "by (0, -5), now at monitor 0 (976, 522)")

    def test_monitor_tool_command_boundary_and_descriptions(self) -> None:
        sent = []

        def send(request):
            sent.append(request)
            return {"ok": True}

        self.assertEqual(qwen_agent.call_desktop(
            "move_pointer", {"monitor": 1, "x": 992, "y": 812}, send), {"ok": True})
        self.assertEqual(sent[-1], {"command": "move", "monitor": 1, "x": 992, "y": 812})
        qwen_agent.call_desktop("screenshot_monitor", {
            "monitor": 1, "x": 500, "y": 300, "width": 600, "height": 450,
        }, send)
        self.assertEqual(sent[-1], {"command": "screenshot_monitor", "monitor": 1,
                                    "x": 500, "y": 300, "width": 600, "height": 450,
                                    "mode": "desktop"})
        move_tool = next(item["function"] for item in qwen_agent.ACTION_TOOLS
                         if item["function"]["name"] == "move_pointer")
        self.assertEqual(move_tool["parameters"]["required"], ["monitor", "x", "y"])
        self.assertIn("without manually adding the region origin", qwen_agent.SYSTEM_PROMPT)

    def test_speech_metadata_is_monitor_relative_and_explicit_when_unavailable(self) -> None:
        messages = []
        append_speech_events(messages, [
            SpeechEvent(1, "look there", {"monitor": 1, "x": 893, "y": 501},
                        {"monitor": 0, "x": 992, "y": 812}, start_ms=12500, end_ms=13900,
                        silence_before_ms=1800),
            SpeechEvent(2, "no gaze", None, None, start_ms=15500, end_ms=16000,
                        silence_before_ms=1600),
        ])
        payload = json.loads(messages[0]["content"])
        self.assertEqual(payload["type"], "speech")
        self.assertEqual(payload["utterances"], [
            {"id": 1, "text": "look there", "start_ms": 12500, "end_ms": 13900,
             "silence_before_ms": 1800,
             "gaze": {"monitor": 1, "x": 893, "y": 501},
             "pointer": {"monitor": 0, "x": 992, "y": 812}},
            {"id": 2, "text": "no gaze", "start_ms": 15500, "end_ms": 16000,
             "silence_before_ms": 1600, "gaze": None, "pointer": None},
        ])

    def test_listen_returns_and_consumes_finalized_speech_without_a_ui_tool_event(self) -> None:
        voice = FakeVoice()
        requests = []
        ui_events = []
        wait_timeouts = []

        def wait_for_speech(revision, timeout_ms):
            wait_timeouts.append(timeout_ms)
            voice.events.append(SpeechEvent(
                1, "The Python file we worked on", {"monitor": 0, "x": 10, "y": 20},
                {"monitor": 0, "x": 30, "y": 40}, "speech-1", 1200, 2600, 800,
            ))
            return "speech", voice.events_since(revision)

        voice.wait_for_events_since = wait_for_speech

        def ask(messages, tools):
            requests.append(list(messages))
            if len(requests) == 1:
                self.assertIn("listen", {item["function"]["name"] for item in tools})
                return {"tool_calls": [{"id": "listen-1", "function": {
                    "name": "listen", "arguments": '{"silence_timeout_ms":800}'}}]}
            return {"content": "I found the Python file."}

        history = []
        cursor = [0]
        answer = run_turn(history, ask, voice=voice, speech_cursor=cursor,
                          on_conversation_event=ui_events.append)

        self.assertEqual(answer, "I found the Python file.")
        self.assertEqual(wait_timeouts, [800])
        self.assertEqual(cursor, [1])
        tool_output = next(message for message in requests[1]
                           if message.get("role") == "tool" and message.get("name") == "listen")
        self.assertEqual(json.loads(tool_output["content"]), {
            "status": "speech", "utterances": [{
                "id": 1, "text": "The Python file we worked on", "start_ms": 1200,
                "end_ms": 2600, "silence_before_ms": 800,
                "gaze": {"monitor": 0, "x": 10, "y": 20},
                "pointer": {"monitor": 0, "x": 30, "y": 40},
            }],
        })
        self.assertFalse(any(event.get("type") == "tool" and event.get("name") == "listen"
                             for event in ui_events))
        self.assertFalse(any(
            message.get("role") == "user"
            and message.get("content", "").startswith('{"type":"speech"')
            for message in history
        ))
        self.assertEqual(voice.events_since(cursor[0]), [])

    def test_listening_indicator_only_spans_a_timed_wait_for_available_speech(self) -> None:
        states = []
        snapshot = {"ok": True, "instance_id": "qt", "revision": 0, "events": [],
                    "available": True, "muted": False}
        with patch.object(qwen_agent, "send_command", return_value=snapshot):
            voice = RemoteVoice(Path("unused.sock"), states.append)
            self.assertEqual(voice.wait_for_events_since(0, 0), ("timeout", []))
            self.assertEqual(states, [])
            with patch.object(qwen_agent.time, "sleep", side_effect=lambda _: self.assertEqual(states, [True])), \
                    patch.object(qwen_agent.time, "monotonic", side_effect=[0, 0, 1]):
                self.assertEqual(voice.wait_for_events_since(0, 800), ("timeout", []))
            self.assertEqual(states, [True, False])
            snapshot["muted"] = True
            self.assertEqual(voice.wait_for_events_since(0, 1), ("muted", []))
            self.assertEqual(states, [True, False])

    def test_listen_timeout_is_returned_as_a_tool_result_without_a_reply(self) -> None:
        voice = FakeVoice()
        requests = []
        ui_events = []
        timeouts = []

        def wait_for_speech(revision, timeout_ms):
            timeouts.append(timeout_ms)
            return "timeout", []

        voice.wait_for_events_since = wait_for_speech
        responses = iter((
            {"tool_calls": [{"id": "listen-1", "function": {
                "name": "listen", "arguments": '{"silence_timeout_ms":0}'}}]},
            {"content": ""},
        ))
        answer = run_turn(
            [], lambda messages, tools: (requests.append(list(messages)), next(responses))[1],
            voice=voice, on_conversation_event=ui_events.append,
        )

        self.assertIsNone(answer)
        self.assertEqual(timeouts, [0])
        tool_result = next(message for message in requests[1]
                           if message.get("role") == "tool" and message.get("name") == "listen")
        self.assertEqual(json.loads(tool_result["content"]), {"status": "timeout", "utterances": []})
        self.assertFalse(any(event.get("type") == "tool" and event.get("name") == "listen"
                             for event in ui_events))
        self.assertFalse(any(event.get("type") == "message" and event.get("role") == "assistant"
                             for event in ui_events))

    def test_listen_reports_muted_and_resumes_with_waiting_speech(self) -> None:
        voice = FakeVoice()
        cursor = [0]
        ui_events = []
        responses = iter((
            {"tool_calls": [{"id": "listen-muted", "function": {
                "name": "listen", "arguments": '{"silence_timeout_ms":0}'}}]},
            {"content": ""},
        ))

        def wait_muted(revision, timeout_ms):
            return "muted", []

        voice.wait_for_events_since = wait_muted
        run_turn(
            [], lambda messages, tools: next(responses), voice=voice,
            speech_cursor=cursor, on_conversation_event=ui_events.append,
        )
        self.assertEqual(cursor[0], 0)

        voice.add("Open Firefox")
        response = {"content": "Done."}
        answer = run_turn(
            [], lambda messages, tools: response, voice=voice,
            speech_cursor=cursor, on_conversation_event=ui_events.append,
        )
        self.assertEqual(answer, "Done.")
        self.assertEqual(cursor[0], 1)
        self.assertTrue(any(event.get("type") == "speech" and event.get("status") == "sent"
                            and event.get("text") == "Open Firefox" for event in ui_events))

    def test_incomplete_voice_yields_silently_and_followup_completes_the_request(self) -> None:
        voice = FakeVoice()
        voice.add("Could you open...")
        cursor = [0]
        history = []
        first_requests = []
        first_ui_events = []

        answer = run_turn(
            history,
            lambda messages, tools: (first_requests.append(list(messages)), {"content": ""})[1],
            voice=voice, speech_cursor=cursor,
            on_conversation_event=first_ui_events.append,
        )

        self.assertIsNone(answer)
        self.assertEqual(len(first_requests), 1)
        self.assertFalse(any(event.get("type") == "message" and event.get("role") == "assistant"
                             for event in first_ui_events))
        self.assertFalse(any(message.get("role") == "assistant" and not message.get("content")
                             for message in history))
        first_payload = next(json.loads(message["content"]) for message in history
                             if message.get("role") == "user"
                             and message.get("content", "").startswith('{"type":"speech"'))
        self.assertEqual(first_payload["utterances"][0]["text"], "Could you open...")

        voice.add("The Python file we worked on yesterday.")
        requests = []
        actions = []
        responses = iter((
            {"tool_calls": [{"id": "open-file", "function": {
                "name": "click", "arguments": '{"button":"left"}'}}]},
            {"content": "I opened the Python file."},
        ))
        final_answer = run_turn(
            history,
            lambda messages, tools: (requests.append(list(messages)), next(responses))[1],
            lambda name, arguments: (actions.append((name, arguments)), {"ok": True})[1],
            voice=voice, speech_cursor=cursor,
        )

        self.assertEqual(final_answer, "I opened the Python file.")
        self.assertEqual([name for name, _ in actions], ["click"])
        self.assertEqual(cursor, [2])
        utterances = [
            utterance
            for message in requests[0]
            if message.get("role") == "user"
            and message.get("content", "").startswith('{"type":"speech"')
            for utterance in json.loads(message["content"])["utterances"]
        ]
        self.assertEqual([utterance["text"] for utterance in utterances], [
            "Could you open...", "The Python file we worked on yesterday.",
        ])

    def test_progress_update_reaches_user_before_desktop_action(self) -> None:
        responses = iter((
            {"tool_calls": [{"id": "progress-1", "function": {
                "name": "thinking_about", "arguments": '{"message":"Checking the screen before clicking."}'}}]},
            {"tool_calls": [{"id": "click-1", "function": {
                "name": "click", "arguments": '{"button":"left"}'}}]},
            {"content": "Done."},
        ))
        events = []

        def ask(messages, tools):
            events.append("ask")
            return next(responses)

        def desktop(name, arguments):
            events.append(("desktop", name))
            return {"ok": True, "mouse": {"monitor": 0, "x": 30, "y": 40}}

        answer = run_turn(
            [], ask, desktop,
            on_thinking=lambda message: events.append(("user", message)),
        )

        self.assertEqual(answer, "Done.")
        self.assertEqual(events, [
            "ask",
            ("user", "Checking the screen before clicking."),
            "ask",
            ("desktop", "click"),
            "ask",
        ])

    def test_tool_call_limit_stops_a_repeating_model(self) -> None:
        batch = json.dumps({"mode": "sequential", "calls": [{"name": "desktop_state", "arguments": {}}]})
        for name, arguments, expected in (("desktop_state", "{}", 2), ("run_tools", batch, 2),
                                          ("run_tools", "{}", 0), ("run_tools", "{", 0)):
            with self.subTest(name=name, arguments=arguments):
                calls = []
                requests = []

                def ask(messages, tools):
                    requests.append(True)
                    return {"tool_calls": [{"id": str(len(requests)), "function": {
                        "name": name, "arguments": arguments}}]}

                def desktop(name, arguments):
                    calls.append(name)
                    return {"ok": True}

                with self.assertRaisesRegex(RuntimeError, "Maximum of 2"):
                    run_turn([], ask, desktop, max_calls=2)
                self.assertEqual(len(calls), expected)

    def test_silent_wakes_compact_as_evidence_not_typed_requests(self):
        wakes = [qwen_agent.task_event_message(dict(type="task_events", events=[dict(event="changed", sequence=i)]))
                 for i in range(40)]
        typed = {"role": "user", "content": wakes[0]["content"]}
        messages = [{"role": "system", "content": "base prompt"}, typed, *wakes]
        payloads = []

        def summarize(prompt, tools):
            payloads.append(json.loads(prompt[-1]["content"]))
            return {"content": json.dumps(dict(durable_additions=[], durable_updates=[],
                    durable_removals=[], working_summary="Region changed repeatedly."))}

        self.assertTrue(compact_history(messages, summarize, self._context_size, 1))
        self.assertEqual(payloads[0]["recent_user_context"], [typed])
        self.assertTrue(all(m["role"] != "user" for m in payloads[0]["older_messages"]))
        self.assertIn(typed, messages)
        self.assertEqual(messages[-1], wakes[-1])
        self.assertNotIn(wakes[0], messages)

    def test_compaction_preserves_unread_approval_before_new_speech(self):
        history = self._large_history()
        history.extend([
            dict(role='assistant', tool_calls=[dict(id='click', function=dict(name='click', arguments='{}'))]),
            dict(role='tool', name='click', tool_call_id='click', content='{"ok":false,"error":"permission required"}'),
            dict(role='assistant', content='Waiting for approval.'),
        ])
        approval = dict(task='agent', event='permission_decision', request='mouse-42', decision='Granted',
                        permissions=dict(mouse_write='active'), current=dict(mouse_write='active'))
        events = [approval]
        voice = FakeVoice()
        voice.add('Try again.')
        prompts, summaries = [], []

        def summarize(prompt, tools):
            summaries.append(json.loads(prompt[-1]['content']))
            return dict(content=json.dumps(dict(durable_additions=[], durable_updates=[],
                                                durable_removals=[], working_summary='Task paused.')))

        def before_ask(messages, unread):
            self.assertTrue(compact_history(messages, summarize, self._context_size, 1, unread=unread))

        def ask(messages, tools):
            prompts.append(list(messages))
            if len(prompts) == 1:
                return dict(tool_calls=[dict(id='check', function=dict(
                    name='thinking_about', arguments='{"message":"Checking access"}'))])
            return dict(content='Approved.')

        run_turn(history, ask, self.fail, voice=voice, before_ask=before_ask,
                 take_permission_events=lambda: [events.pop()] if events else [])
        self.assertNotIn(approval['request'], json.dumps(summaries[0]))
        update, speech = prompts[0][-2:]
        self.assertEqual(update.get('name'), 'permission_updates')
        self.assertEqual(json.loads(update['content'])['events'], [approval])
        self.assertEqual(json.loads(speech['content'])['utterances'][0]['text'], 'Try again.')
        self.assertIn(approval['request'], json.dumps(summaries[1]['older_messages']))

    def test_compaction_keeps_current_reflex_mode_separate_from_user_requests(self):
        history = self._large_history()
        notice = qwen_agent.task_event_message(dict(type='reflex_mode', enabled=True, revision=1))
        history.insert(4, notice)

        def summarize(prompt, tools):
            self.assertEqual(json.loads(prompt[-1]['content'])['recent_user_context'], [history[-1]])
            return dict(content=json.dumps(dict(durable_additions=[], durable_updates=[],
                                                durable_removals=[], working_summary='Old work done.')))

        self.assertTrue(compact_history(history, summarize, self._context_size, 1, keep_recent=1))
        self.assertIn(notice, history)
        self.assertNotIn('Old result.', json.dumps(history))

    def test_in_turn_permission_update_preserves_failed_call_through_compaction(self):
        history = self._large_history()
        user = history[-1]
        call = dict(id='typing', function=dict(name='type_text', arguments='{"text":"abc"}'))
        denial = dict(ok=False, error='user priority')
        events, summaries = [], []
        def desktop(name, args):
            events.append(dict(task='agent', event='permission_decision', current=dict(mouse_write='active')))
            return denial
        def summarize(prompt, tools):
            summaries.append(json.loads(prompt[-1]['content']))
            return dict(content=json.dumps(dict(durable_additions=[], durable_updates=[],
                                                durable_removals=[], working_summary='Old work done.')))
        def before_ask(messages, unread):
            if messages[-1] is not user:
                self.assertTrue(compact_history(messages, summarize, self._context_size, 1, keep_recent=1))
        def ask(messages, tools):
            if not summaries:
                return dict(tool_calls=[call])
            self.assertEqual(summaries[0]['recent_user_context'], [user])
            self.assertEqual(messages[-3]['tool_calls'], [call])
            self.assertEqual(json.loads(messages[-2]['content']), denial)
            self.assertEqual(json.loads(messages[-1]['content'])['events'][0]['event'], 'permission_decision')
            return dict(content='Blocked')
        run_turn(history, ask, desktop, before_ask=before_ask,
                 take_permission_events=lambda: [events.pop()] if events else [])

    def test_wake_compaction_keeps_active_failures_but_summarizes_prior_turns(self):
        typed = {"role": "user", "content": "Keep watching the preview."}
        for requests in ([], [typed]):
            with self.subTest(requests=requests):
                messages = [{"role": "system", "content": "base prompt"}, *requests]
                for i in range(40):
                    wake = qwen_agent.task_event_message(dict(type="task_events", events=[dict(sequence=i)]))
                    failure = [
                        {"role": "assistant", "tool_calls": [{"id": str(i), "function": {
                            "name": "inspect_screen", "arguments": "{}"}}]},
                        {"role": "tool", "tool_call_id": str(i), "name": "inspect_screen",
                         "content": json.dumps({"ok": False, "error": f"unavailable crop {i}"})},
                    ]
                    messages.extend([wake, *failure])
                    if requests and i < 39:
                        messages.append({"role": "assistant", "content": "No preview available."})
                # The active error still matters after a subsequent successful batch.
                messages.extend([
                    {"role": "assistant", "tool_calls": [{"id": "check", "function": {
                        "name": "desktop_state", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "check", "content": '{"ok":true}'},
                ])
                payload = {}

                def summarize(prompt, tools):
                    payload.update(json.loads(prompt[-1]["content"]))
                    return {"content": json.dumps(dict(durable_additions=[], durable_updates=[],
                            durable_removals=[], working_summary="Earlier crops unavailable."))}

                self.assertTrue(compact_history(messages, summarize, self._context_size, 1, keep_recent=1))
                self.assertEqual(payload["recent_user_context"], requests)
                self.assertIn("unavailable crop 0", json.dumps(payload["older_messages"]))
                self.assertEqual(messages[-5:-2], [wake, *failure])
                self.assertEqual([m["tool_call_id"] for m in messages if m["role"] == "tool"], ["39", "check"])

    def test_context_compaction_keeps_recent_turns_and_summarized_memory(self) -> None:
        messages = [
            {"role": "system", "content": "base prompt"},
            {"role": "user", "content": "Always call me Alex; use short replies. " + "Obsolete detail. " * 100},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "Move the pointer to the terminal."},
            {"role": "assistant", "tool_calls": [{"id": "m1", "function": {
                "name": "move_pointer", "arguments": '{"monitor":0,"x":20,"y":30}'}}]},
            {"role": "tool", "tool_call_id": "m1", "name": "move_pointer",
             "content": '{"ok":true,"mouse":{"monitor":0,"x":20,"y":30}}' + " verbose obsolete output" * 100},
            {"role": "assistant", "content": "Moved it."},
            {"role": "user", "content": "Now click it."},
        ]
        summaries = []
        compacted = compact_history(
            messages,
            lambda prompt, tools: (summaries.append(prompt), {"content": json.dumps({
                "durable_additions": ["Call me Alex; use short replies."],
                "durable_updates": [], "durable_removals": [],
                "working_summary": "Moved pointer.",
            })})[1],
            lambda current: sum(len(str(message.get("content", ""))) for message in current),
            compact_when=100,
            keep_recent=2,
        )
        self.assertTrue(compacted)
        self.assertIn("Alex", messages[1]["content"])
        self.assertEqual(messages[-1]["content"], "Now click it.")
        self.assertTrue(any(message.get("tool_call_id") == "m1" for message in messages))

    def test_five_compactions_preserve_durable_constraints_and_system_prompt(self) -> None:
        original_system = {"role": "system", "content": "immutable original system prompt"}
        messages = self._large_history()
        memory_updates = iter([
            {"durable_additions": ["Use concise replies.", "Never infer image contents."],
             "durable_updates": [], "durable_removals": [],
             "working_summary": "Completed old tasks; current task remains active."},
            {"durable_additions": [], "durable_updates": [], "durable_removals": [],
             "working_summary": "Reviewed the initial files."},
            {"durable_additions": [], "durable_updates": [], "durable_removals": [],
             "working_summary": "Tests are being updated."},
            {"durable_additions": [], "durable_updates": [], "durable_removals": [],
             "working_summary": "The first test run passed."},
            {"durable_additions": [], "durable_updates": [], "durable_removals": [],
             "working_summary": "Final verification is ongoing."},
        ])
        for step, update in enumerate(memory_updates):
            response = json.dumps(update)
            self.assertTrue(compact_history(
                messages, lambda prompt, tools, response=response: {"content": response},
                self._context_size, compact_when=1,
            ))
            self.assertEqual(messages[0], original_system)
            messages.extend([
                {"role": "assistant", "content": "The current task is complete."},
                {"role": "user", "content": f"Completed work note {step}: " + "details " * 400},
                {"role": "assistant", "content": "That work note is complete."},
                {"role": "user", "content": f"Continue with task {step + 1}."},
            ])
        durable = self._memory(messages)["durable"]
        self.assertEqual(durable, ["Use concise replies.", "Never infer image contents."])
        self.assertEqual(messages[0], original_system)

    def test_new_instruction_and_correction_update_durable_memory(self) -> None:
        messages = self._large_history()
        self.assertTrue(compact_history(
            messages, lambda prompt, tools: {"content": json.dumps({
                "durable_additions": ["Use concise replies."],
                "durable_updates": [], "durable_removals": [],
                "working_summary": "Old work completed.",
            })}, self._context_size, compact_when=1,
        ))
        messages.extend([
            {"role": "user", "content": "Correction: use detailed replies, not concise replies."},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "Another long completed task."},
            {"role": "assistant", "content": "Details. " * 600},
            {"role": "user", "content": "Keep working."},
        ])
        prompt_capture = []
        self.assertTrue(compact_history(
            messages, lambda prompt, tools: (prompt_capture.append(prompt), {"content": json.dumps({
                "durable_additions": [],
                "durable_updates": [{"old": "Use concise replies.", "new": "Use detailed replies."}],
                "durable_removals": [],
                "working_summary": "Newer task completed; current task continues.",
            })})[1], self._context_size, compact_when=1,
        ))
        durable = self._memory(messages)["durable"]
        self.assertEqual(durable, ["Use detailed replies."])
        self.assertIn("Correction", json.dumps(prompt_capture[0], ensure_ascii=False))

    def test_single_long_task_compacts_and_retains_recent_tool_pair(self) -> None:
        messages = [
            {"role": "system", "content": "immutable original system prompt"},
            {"role": "user", "content": "Please complete this single task."},
        ]
        for index in range(5):
            call_id = f"call-{index}"
            messages.extend([
                {"role": "assistant", "content": "Inspecting."},
                {"role": "assistant", "tool_calls": [{"id": call_id, "function": {
                    "name": "desktop_state", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": call_id, "name": "desktop_state",
                 "content": '{"ok":true,"result":"' + "verbose output " * 200 + '"}'},
            ])
        messages.append({"role": "assistant", "content": "Still working."})
        before = self._context_size(messages)
        self.assertTrue(compact_history(
            messages, lambda prompt, tools: {"content": json.dumps({
                "durable_additions": [], "durable_updates": [], "durable_removals": [],
                "working_summary": "Several desktop checks completed; the requested task remains in progress."
            })}, self._context_size, compact_when=100,
        ))
        self.assertEqual(messages[0]["content"], "immutable original system prompt")
        self.assertEqual(messages[-1]["content"], "Still working.")
        self.assertLess(self._context_size(messages), before)
        calls = {call["id"] for message in messages for call in message.get("tool_calls", [])}
        results = {message["tool_call_id"] for message in messages if message.get("role") == "tool"}
        self.assertEqual(calls, results)

    def test_failed_compaction_leaves_history_unchanged(self) -> None:
        messages = self._large_history()
        original = json.loads(json.dumps(messages))
        self.assertFalse(compact_history(
            messages, lambda prompt, tools: (_ for _ in ()).throw(RuntimeError("mock failure")),
            self._context_size, compact_when=1,
        ))
        self.assertEqual(messages, original)

    def test_malformed_summary_cannot_drop_existing_durable_instructions(self) -> None:
        for response in (
            "The user prefers short answers.",
            json.dumps({"durable_additions": [], "working_summary": "Done."}),
            json.dumps({"durable_additions": "not an array", "durable_updates": [],
                        "durable_removals": [], "working_summary": "Done."}),
        ):
            with self.subTest(response=response):
                messages = self._large_history()
                messages.insert(1, {"role": "assistant", "content": qwen_agent.HISTORICAL_MEMORY_PREFIX + json.dumps({
                    "durable": ["Never infer image contents."],
                    "working": "A task is in progress.",
                })})
                original = json.loads(json.dumps(messages))
                self.assertFalse(compact_history(
                    messages, lambda prompt, tools: {"content": response},
                    self._context_size, compact_when=1,
                ))
                self.assertEqual(messages, original)

    def test_listen_corrections_stay_intact_during_and_after_the_task(self) -> None:
        voice = FakeVoice()
        for text in ("First thought", "Correction: do not click Apply", "Look at the left", "Keep waiting"):
            voice.add(text)
        speech = {"status": "speech", "utterances": qwen_agent.speech_utterances(voice.events)}
        pair = [
            {"role": "assistant", "tool_calls": [{"id": "heard", "function": {
                "name": "listen", "arguments": '{"silence_timeout_ms":800}'}}]},
            {"role": "tool", "name": "listen", "tool_call_id": "heard", "content": json.dumps(speech)},
        ]
        messages = self._large_history() + pair + [{"role": "user", "content": "Check the preview."}]
        payloads = []

        def summarize(prompt, tools):
            payloads.append(json.loads(prompt[-1]["content"]))
            return {"content": json.dumps(dict(durable_additions=[], durable_updates=[],
                    durable_removals=[], working_summary="Reviewed the preview."))}

        self.assertTrue(compact_history(messages, summarize, self._context_size, 1, keep_recent=1))
        self.assertEqual(messages[-3:-1], pair)
        self.assertIn(pair[1], payloads[-1]["recent_user_context"])
        messages.extend([{"role": "assistant", "content": "Completed. " + "details " * 400},
                         {"role": "user", "content": "Start a new task."}])
        self.assertTrue(compact_history(messages, summarize, self._context_size, 1, keep_recent=1))
        self.assertIn(pair[1], payloads[-1]["older_messages"])
        for message in pair:
            self.assertNotIn(message, messages)

    def test_compaction_prioritizes_each_python_result_over_source_and_logs(self) -> None:
        source = "# unnecessary source\n" * 500
        calls = [{"name": "run_python", "arguments": {"code": source, "purpose": f"Measure line {i}"}}
                 for i in range(10)]
        results = [{**call, "result": {"ok": True, "output": "trace " * 200 + f"value={i + 20}"}}
                   for i, call in enumerate(calls)]
        keypress = {"name": "press_keys", "arguments": {"keys": ["ctrl", "k"]}}
        calls.insert(5, keypress)
        results.insert(5, {**keypress, "result": {"ok": False, "error": "focus lost"}})
        messages = self._large_history()
        messages[3:3] = [
            {"role": "assistant", "tool_calls": [{"id": "measure", "function": {"name": "run_tools",
                "arguments": json.dumps({"mode": "sequential", "calls": calls})}}]},
            {"role": "tool", "name": "run_tools", "tool_call_id": "measure",
             "content": json.dumps({"ok": False, "results": results})},
        ]
        metrics = qwen_agent.TurnMetrics()
        payloads = []

        def summarize(prompt, tools):
            payloads.append(json.loads(prompt[-1]["content"]))
            return {"content": json.dumps(dict(durable_additions=[], durable_updates=[],
                    durable_removals=[], working_summary="Line 4 measured 24."))}

        self.assertTrue(compact_history(messages, summarize, self._context_size, 1, metrics=metrics))
        self.assertNotIn("unnecessary source", json.dumps(payloads))
        steps = next(msg["content"] for msg in payloads[0]["older_messages"]
                     if msg.get("tool_call_id") == "measure")
        failed = steps.pop(5)
        self.assertEqual(json.loads(failed["arguments"]), {"keys": ["ctrl", "k"]})
        self.assertIn("focus lost", failed["result"])
        self.assertEqual(len(steps), 10)
        for i, step in enumerate(steps):
            self.assertEqual(json.loads(step["arguments"])["purpose"], f"Measure line {i}")
            self.assertIn(f"value={i + 20}", step["result"])
        self.assertIn("Line 4 measured 24", self._memory(messages)["working"])
        self.assertEqual(metrics.model_requests, 1)

    def test_active_multimodal_failure_survives_outside_recent_window(self) -> None:
        messages = self._large_history()
        messages.extend([
            {"role": "assistant", "content": "Completed."},
            {"role": "user", "content": "Find the destination."},
            {"role": "assistant", "tool_calls": [{"id": "mixed", "function": {
                "name": "run_tools", "arguments": "{}"}}]},
            {"role": "tool", "name": "run_tools", "tool_call_id": "mixed", "content": [
                {"type": "text", "text": json.dumps({"ok": False, "results": [
                    {"name": "screenshot_monitor", "result": {"ok": True}},
                    {"name": "click", "result": {"ok": False, "error": "target expired"}}]})},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            ]},
            {"role": "user", "content": "Correction: the left panel, not the right."},
        ])
        active = messages[-4:]
        self.assertTrue(compact_history(messages, lambda *_: {"content": json.dumps(dict(
            durable_additions=[], durable_updates=[], durable_removals=[], working_summary="Old work done."))},
            self._context_size, 1, keep_recent=1))
        self.assertEqual(messages[-4:], active)

    def test_completed_failed_tool_interaction_is_summarized_with_diagnostic(self) -> None:
        messages = self._large_history()
        failure = [
            {"role": "user", "content": "A failed old action."},
            {"role": "assistant", "tool_calls": [{"id": "failed-1", "function": {
                "name": "click", "arguments": '{"button":"left"}'}}]},
            {"role": "tool", "tool_call_id": "failed-1", "name": "click",
             "content": '{"ok":false,"reason":"permission denied"}'},
        ]
        messages[3:3] = failure
        prompts = []
        self.assertTrue(compact_history(
            messages, lambda prompt, tools: (prompts.append(prompt), {"content": json.dumps({
                "durable_additions": [], "durable_updates": [], "durable_removals": [],
                "working_summary": "Older successful tasks completed."
            })})[1], self._context_size, compact_when=1,
        ))
        compacted = json.dumps(messages, ensure_ascii=False)
        summary_input = json.dumps(prompts[0], ensure_ascii=False)
        self.assertNotIn("failed-1", compacted)
        self.assertNotIn("permission denied", compacted)
        self.assertIn("failed-1", summary_input)
        self.assertIn("permission denied", summary_input)

    def test_completed_errors_do_not_accumulate_across_compactions(self) -> None:
        messages = self._large_history()
        for index in range(4):
            call_id = f"old-failure-{index}"
            diagnostic = f"diagnostic-{index}-" + "detail " * 200
            messages.extend([
                {"role": "assistant", "content": "The current task is complete."},
                {"role": "user", "content": f"Start completed task {index}."},
                {"role": "assistant", "tool_calls": [{"id": call_id, "function": {
                    "name": "click", "arguments": '{"button":"left"}'}}]},
                {"role": "tool", "tool_call_id": call_id, "name": "click",
                 "content": json.dumps({"ok": False, "error": diagnostic})},
                {"role": "assistant", "content": f"Task {index} is resolved."},
                {"role": "user", "content": f"Continue with task {index}."},
            ])
            summary_prompt = []
            self.assertTrue(compact_history(
                messages, lambda prompt, tools: (summary_prompt.append(prompt), {
                    "content": json.dumps({
                        "durable_additions": [], "durable_updates": [], "durable_removals": [],
                        "working_summary": f"Task {index} resolved; current work continues.",
                    })
                })[1], self._context_size, compact_when=1,
            ))
            history = json.dumps(messages, ensure_ascii=False)
            self.assertNotIn(call_id, history)
            self.assertNotIn(diagnostic, history)
            self.assertIn(call_id, json.dumps(summary_prompt[0], ensure_ascii=False))
            self.assertIn(diagnostic, json.dumps(summary_prompt[0], ensure_ascii=False))

    def test_active_task_failure_remains_available(self) -> None:
        messages = [
            {"role": "system", "content": "original"},
            {"role": "user", "content": "Handle this task."},
            {"role": "assistant", "tool_calls": [{"id": "old-call", "function": {
                "name": "desktop_state", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "old-call", "name": "desktop_state",
             "content": '{"ok":true,"result":"' + "old output " * 800 + '"}'},
            {"role": "assistant", "content": "The earlier check completed."},
            {"role": "assistant", "tool_calls": [{"id": "active-fail", "function": {
                "name": "click", "arguments": '{"button":"left"}'}}]},
            {"role": "tool", "tool_call_id": "active-fail", "name": "click",
             "content": '{"ok":false,"error":"active permission failure"}'},
        ]
        self.assertTrue(compact_history(
            messages, lambda prompt, tools: {"content": json.dumps({
                "durable_additions": [], "durable_updates": [], "durable_removals": [],
                "working_summary": "The active action failed and remains unresolved.",
            })}, self._context_size, compact_when=1, keep_recent=1,
        ))
        self.assertIn("active permission failure", json.dumps(messages, ensure_ascii=False))

    def test_old_failed_batch_with_unanswered_call_is_preserved(self) -> None:
        messages = [
            {"role": "system", "content": "keep this prompt exactly"},
            {"role": "user", "content": "Old completed task."},
            {"role": "assistant", "content": "The old task ended. " + "Completed notes. " * 1000},
            {"role": "user", "content": "A newer task is underway."},
            {"role": "assistant", "tool_calls": [
                {"id": "finished-call", "function": {"name": "click", "arguments": "{}"}},
                {"id": "pending-call", "function": {"name": "desktop_state", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "finished-call", "name": "click",
             "content": '{"ok":false,"error":"the first call failed"}'},
        ]
        calls = []
        original_system = dict(messages[0])
        self.assertTrue(compact_history(
            messages, lambda prompt, tools: (calls.append(prompt), {"content": json.dumps({
                "durable_additions": [], "durable_updates": [], "durable_removals": [],
                "working_summary": "An older task ended; the newer task remains active.",
            })})[1], self._context_size, compact_when=1,
        ))
        self.assertEqual(messages[0], original_system)
        serialized = json.dumps(messages, ensure_ascii=False)
        self.assertIn("finished-call", serialized)
        self.assertIn("pending-call", serialized)
        self.assertIn("the first call failed", serialized)

    def test_mixed_completed_failure_and_unfinished_batch_retain_only_unfinished(self) -> None:
        messages = [
            {"role": "system", "content": "original"},
            {"role": "user", "content": "A completed older task."},
            {"role": "assistant", "tool_calls": [{"id": "old-failure", "function": {
                "name": "click", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "old-failure", "name": "click",
             "content": '{"ok":false,"error":"old completed error"}'},
            {"role": "assistant", "content": "That task is finished."},
            {"role": "user", "content": "Continue with the current task."},
            {"role": "assistant", "tool_calls": [
                {"id": "mixed-failure", "function": {"name": "click", "arguments": "{}"}},
                {"id": "mixed-pending", "function": {"name": "desktop_state", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "mixed-failure", "name": "click",
             "content": '{"ok":false,"error":"active batch failure"}'},
        ]
        prompts = []
        self.assertTrue(compact_history(
            messages, lambda prompt, tools: (prompts.append(prompt), {"content": json.dumps({
                "durable_additions": [], "durable_updates": [], "durable_removals": [],
                "working_summary": "The old task ended; current action is pending.",
            })})[1], self._context_size, compact_when=1,
        ))
        history = json.dumps(messages, ensure_ascii=False)
        summary_input = json.dumps(prompts[0], ensure_ascii=False)
        self.assertNotIn("old-failure", history)
        self.assertNotIn("old completed error", history)
        self.assertIn("old-failure", summary_input)
        self.assertIn("mixed-failure", history)
        self.assertIn("mixed-pending", history)
        self.assertIn("active batch failure", history)

    def test_summarization_failure_preserves_history_and_original_system_prompt(self) -> None:
        messages = self._large_history()
        original_system = dict(messages[0])
        original_history = json.loads(json.dumps(messages))
        self.assertFalse(compact_history(
            messages, lambda prompt, tools: {"content": "not valid JSON"},
            self._context_size, compact_when=1,
        ))
        self.assertEqual(messages[0], original_system)
        self.assertEqual(messages, original_history)

    def test_compaction_requires_ten_percent_context_reduction(self) -> None:
        messages = self._large_history()
        original = json.loads(json.dumps(messages))
        base = self._context_size(messages)
        candidate_size = [int(base * 0.95)]

        def token_count(current):
            return base if current is messages else candidate_size[0]

        summary = json.dumps({
            "durable_additions": [], "durable_updates": [], "durable_removals": [],
            "working_summary": "Brief summary.",
        })
        self.assertFalse(compact_history(
            messages, lambda prompt, tools: {"content": summary}, token_count, compact_when=1,
        ))
        self.assertEqual(messages, original)

    def test_codex_token_estimator_counts_tools_and_images(self) -> None:
        messages = [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": [
                {"type": "text", "text": "inspect"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            ]},
        ]
        definitions = [{"function": {"name": "tool", "description": "desc", "parameters": {}}}]
        estimate = qwen_agent.estimate_codex_tokens(messages, definitions)
        normalized = [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "inspect [image]"},
        ]
        expected_text = json.dumps({"messages": normalized, "tools": qwen_agent.codex_tools(definitions)},
                                   ensure_ascii=False, separators=(",", ":"))
        self.assertEqual(estimate, max(1, len(expected_text) // 4) + 2048)

    def test_context_estimate_tracks_retained_history(self) -> None:
        messages = [{"role": "system", "content": "system prompt"}]
        initial = qwen_agent.estimate_tokens(messages, api_key="test", tools=qwen_agent.TOOLS)
        messages.extend([
            {"role": "user", "content": "A retained request."},
            {"role": "assistant", "content": "A retained answer."},
        ])
        after_turn = qwen_agent.estimate_tokens(messages, api_key="test", tools=qwen_agent.TOOLS)
        self.assertGreater(after_turn, initial)

    def test_local_model_name_uses_server_model_or_fallback(self) -> None:
        class Response:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return None
            @staticmethod
            def read():
                return b'{"data":[{"id":"local-qwen"}]}'

        with patch.object(qwen_agent.urllib.request, "urlopen", return_value=Response()) as open_url:
            self.assertEqual(qwen_agent.local_model_name(
                "http://127.0.0.1:9931/v1/chat/completions"), "local-qwen")
            self.assertEqual(open_url.call_count, 1)
        with patch.object(qwen_agent.urllib.request, "urlopen", side_effect=OSError):
            self.assertEqual(qwen_agent.local_model_name(
                "http://127.0.0.1:9931/v1/chat/completions"), "Local model")

    def test_backend_compaction_paths_preserve_system_message_and_tools(self) -> None:
        from itertools import product
        for backend, profile in product(("chat", "codex"), qwen_agent.ToolProfile):
            with self.subTest(backend=backend, profile=profile):
                messages = self._large_history()
                original_system = dict(messages[0])
                captured = []
                response = {"content": json.dumps({
                    "durable_additions": ["Do not guess."],
                    "durable_updates": [], "durable_removals": [],
                    "working_summary": "Old actions completed; current request remains.",
                })}
                if backend == "chat":
                    with patch.object(qwen_agent, "estimate_tokens", side_effect=lambda current, *args: self._context_size(current)), \
                            patch.object(qwen_agent, "chat", side_effect=lambda prompt, tools, *args:
                                          (captured.append((prompt, tools)), response)[1]):
                        success = qwen_agent.maybe_compact(messages, "http://local/chat", 1, profile=profile)
                else:
                    session_id = "compaction-session"
                    with patch.object(qwen_agent, "codex_chat", side_effect=lambda prompt, tools, *args, **kwargs:
                                          (captured.append((prompt, tools, kwargs)), response)[1]):
                        success = qwen_agent.maybe_compact_codex(
                            messages, 1, "test-model", session_id=session_id, effort="Custom-Level", profile=profile,
                        )
                self.assertTrue(success)
                instructions = captured[0][0][1]["content"]
                desktop = profile is qwen_agent.ToolProfile.DESKTOP
                self.assertEqual(qwen_agent.DESKTOP_MEMORY in instructions, desktop)
                self.assertEqual(qwen_agent.CONVERSATION_MEMORY in instructions, not desktop)
                self.assertEqual(messages[0], original_system)
                self.assertEqual(captured[0][0][0], original_system)
                self.assertIn("Do not guess.", messages[1]["content"])
                self.assertEqual(captured[0][1], [])
                if backend == "codex":
                    self.assertEqual(captured[0][2]["session_id"], session_id)
                    self.assertEqual(captured[0][2]["effort"], "Custom-Level")

    def test_compaction_skips_small_context_and_keeps_pending_tool_call(self) -> None:
        small = [
            {"role": "system", "content": "base"},
            {"role": "user", "content": "A small request."},
        ]
        calls = []
        self.assertFalse(compact_history(
            small, lambda prompt, tools: calls.append(prompt) or {"content": "unused"},
            self._context_size, compact_when=10000,
        ))
        self.assertEqual(calls, [])

        messages = self._large_history()
        messages.extend([
            {"role": "assistant", "tool_calls": [{"id": "pending-1", "function": {
                "name": "click", "arguments": '{"button":"left"}'}}]},
        ])
        self.assertTrue(compact_history(
            messages, lambda prompt, tools: {"content": json.dumps({
                "durable_additions": [], "durable_updates": [], "durable_removals": [],
                "working_summary": "Completed older tasks; the current action is pending."
            })}, self._context_size, compact_when=1,
        ))
        pending = next(call for message in messages for call in message.get("tool_calls", [])
                       if call.get("id") == "pending-1")
        self.assertEqual(pending["function"]["name"], "click")

    def test_chat_supports_local_and_authenticated_model_requests(self) -> None:
        response = {"choices": [{"message": {"content": "ok"}}]}
        with patch.object(qwen_agent.urllib.request, "urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()

            messages = [{"role": "system", "content": "original prompt unchanged"}]
            local = qwen_agent.chat(messages, [], "http://localhost/chat")
            deepseek = qwen_agent.chat(
                messages, [], "https://api.deepseek.com/chat/completions",
                api_key="test-token", model="deepseek-flash",
                extra_fields={"thinking": {"type": "disabled"}},
            )

        self.assertEqual(local, {"content": "ok"})
        self.assertEqual(deepseek, {"content": "ok"})
        local_request = urlopen.call_args_list[0].args[0]
        deepseek_request = urlopen.call_args_list[1].args[0]
        self.assertIsNone(local_request.get_header("Authorization"))
        self.assertEqual(deepseek_request.get_header("Authorization"), "Bearer test-token")
        self.assertEqual(json.loads(deepseek_request.data)["model"], "deepseek-flash")
        self.assertEqual(json.loads(local_request.data)["messages"][0], messages[0])
        self.assertEqual(json.loads(deepseek_request.data)["messages"][0], messages[0])
        self.assertTrue(json.loads(local_request.data)["parallel_tool_calls"])
        self.assertTrue(json.loads(deepseek_request.data)["parallel_tool_calls"])

    def test_codex_converts_tool_conversation_to_responses_items(self) -> None:
        converted = qwen_agent.codex_input([
            {"role": "system", "content": "original prompt unchanged"},
            {"role": "user", "content": "Move the pointer."},
            {"role": "assistant", "content": "I can help."},
            {"role": "assistant", "tool_calls": [{
                "id": "move-1", "function": {"name": "move_pointer", "arguments": '{"monitor":0,"x":12,"y":34}'},
            }]},
            {"role": "tool", "tool_call_id": "move-1", "name": "move_pointer",
             "content": '{"ok":true}'},
        ])
        self.assertEqual(converted[0], {
            "role": "system", "content": "original prompt unchanged",
        })
        self.assertEqual(converted[1]["role"], "user")
        self.assertEqual(converted[2], {
            "role": "assistant", "content": [{"type": "output_text", "text": "I can help."}],
        })
        self.assertEqual([item.get("type") for item in converted[3:]], ["function_call", "function_call_output"])
        self.assertEqual(converted[3]["call_id"], converted[4]["call_id"])
        self.assertEqual(converted[4]["output"], '{"ok":true}')

    def test_codex_append_preserves_serialized_prefix_and_usage_extracts_cache_tokens(self) -> None:
        messages = [
            {"role": "system", "content": "stable system"},
            {"role": "user", "content": "first request"},
        ]
        old_input = qwen_agent.codex_input(messages)
        new_input = qwen_agent.codex_input(messages + [
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "second request"},
        ])
        self.assertEqual(new_input[:len(old_input)], old_input)

        usage = qwen_agent.model_usage_values({
            "input_tokens": 1800,
            "input_tokens_details": {"cached_tokens": 1300},
            "output_tokens": 12,
        })
        self.assertEqual(usage["input"], 1800)
        self.assertEqual(usage["cached"], 1300)
        self.assertEqual(usage["uncached"], 500)
        self.assertAlmostEqual(usage["cache_percent"], 100 * 1300 / 1800)
        self.assertEqual(usage["output"], 12)
        self.assertEqual(qwen_agent.codex_input_image_count([
            {"role": "user", "content": [{"type": "input_image"}]},
            {"type": "function_call_output", "output": [{"type": "input_image"}]},
        ]), 2)
        self.assertEqual(qwen_agent.codex_usage_line({}, 4),
                         "[codex] request=4 usage=unavailable")

    def test_usage_keeps_reported_reasoning_separate_from_output(self) -> None:
        for details, expected in (
            ({"completion_tokens_details": {"reasoning_tokens": 5}}, 5),
            ({"output_tokens_details": {"reasoning_tokens": 0}}, 0),
            ({"reasoning_tokens": 3}, 3),
            ({"reasoning_tokens": True, "output_tokens_details": {"reasoning_tokens": -1}}, None),
            ({"completion_tokens_details": None}, None),
        ):
            with self.subTest(details=details):
                values = qwen_agent.model_usage_values({"completion_tokens": 12, **details})
                self.assertEqual((values["output"], values["reasoning"]), (12, expected))

    def test_codex_requests_reuse_session_id_and_only_send_explicit_effort(self) -> None:
        events = [
            'data: {"type":"response.completed","response":{"usage":{"input_tokens":10,"output_tokens":1}}}',
        ]

        def request_body_and_headers(session_id):
            with patch.object(qwen_agent, "codex_auth", return_value={"access": "test"}), \
                    patch.object(qwen_agent.model_requests, "read", return_value="\n".join(events).encode()) as read:
                qwen_agent.codex_chat([], [], "test-model", session_id=session_id)
                qwen_agent.codex_chat([], [], "test-model", session_id=session_id, effort="Custom-Level")
            return [
                (json.loads(call.args[0].data), call.args[0].headers)
                for call in read.call_args_list
            ]

        session_id = "stable-session"
        requests = request_body_and_headers(session_id)
        self.assertEqual(len(requests), 2)
        self.assertNotIn("reasoning", requests[0][0])
        self.assertEqual(requests[1][0]["reasoning"], {"effort": "Custom-Level"})
        for body, headers in requests:
            self.assertEqual(body["prompt_cache_key"], session_id)
            self.assertEqual(headers["Session-id"], session_id)
            self.assertTrue(body["parallel_tool_calls"])

    def test_codex_stream_becomes_battle_gazer_assistant_message(self) -> None:
        actions = [("press_keys", {"keys": ["t"]}), ("type_text", {"text": "/help"}),
                   ("press_keys", {"keys": ["enter"]})]
        items = [{"type": "function_call", "call_id": "plan", "name": "run_tools", "arguments": json.dumps({
            "mode": "sequential", "calls": [{"name": name, "arguments": arguments}
                                             for name, arguments in actions]})}]
        events = [{"type": "response.output_text.delta", "delta": "Checking."}]
        for index, item in enumerate(items):
            events.extend([
                {"type": "response.output_item.added", "output_index": index, "item": {**item, "arguments": ""}},
                {"type": "response.function_call_arguments.delta", "output_index": index, "delta": item["arguments"]},
                {"type": "response.function_call_arguments.done", "output_index": index, "arguments": item["arguments"]},
            ])
        events.append({"type": "response.completed", "response": {"output": items}})
        response = qwen_agent.parse_codex_events(["data: " + json.dumps(event) for event in events])
        self.assertEqual(response["role"], "assistant")
        self.assertEqual(response["content"], "Checking.")
        order = []
        responses = iter((response, {"content": "Done."}))
        history = []
        run_turn(history, lambda messages, tools: (order.append("ask"), next(responses))[1],
                 lambda name, arguments: (order.append((name, arguments)), {"ok": True})[1])
        self.assertEqual(order, ["ask", *actions, "ask"])
        converted = qwen_agent.codex_input(history)
        self.assertEqual([item["call_id"] for item in converted if item.get("type") == "function_call"],
                         [item["call_id"] for item in converted if item.get("type") == "function_call_output"])

    def test_codex_text_reply_can_be_replayed_as_a_later_turn(self) -> None:
        first = qwen_agent.parse_codex_events([
            'data: {"type":"response.output_text.delta","delta":"Hello."}',
            'data: {"type":"response.done","response":{}}',
        ])
        replayed = qwen_agent.codex_input([
            {"role": "user", "content": "Hi."}, first,
            {"role": "user", "content": "What did you say?"},
        ])
        self.assertEqual(replayed[1], {
            "role": "assistant", "content": [{"type": "output_text", "text": "Hello."}],
        })

    def test_codex_screenshot_stays_in_function_call_output(self) -> None:
        converted = qwen_agent.codex_input([{
            "role": "tool", "tool_call_id": "screen-1", "name": "screenshot_gaze",
            "content": [
                {"type": "text", "text": '{"ok":true}'},
                {"type": "text", "text": "Screenshot captured."},
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64,c2NyZWVu"}},
            ],
        }])
        self.assertEqual(converted[0]["type"], "function_call_output")
        self.assertEqual(converted[0]["output"][-1], {
            "type": "input_image", "image_url": "data:image/png;base64,c2NyZWVu",
        })

    def test_recent_screenshot_is_kept_and_old_image_not_claimed_inspected(self) -> None:
        old_image = "data:image/png;base64," + "b2xk" * 2000
        current_image = "data:image/png;base64," + "bmV3" * 2000
        messages = [
            {"role": "system", "content": "original prompt"},
            {"role": "user", "content": "Inspect the old screen."},
            {"role": "assistant", "tool_calls": [{"id": "old-shot", "function": {
                "name": "screenshot_monitor", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "old-shot", "name": "screenshot_monitor",
             "content": [{"type": "text", "text": "Screenshot captured."},
                         {"type": "image_url", "image_url": {"url": old_image}}]},
            {"role": "assistant", "content": "The old screenshot was inspected."},
            {"role": "user", "content": "Inspect the current screen."},
            {"role": "assistant", "tool_calls": [{"id": "current-shot", "function": {
                "name": "screenshot_monitor", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "current-shot", "name": "screenshot_monitor",
             "content": [{"type": "text", "text": "Screenshot captured."},
                         {"type": "image_url", "image_url": {"url": current_image}}]},
        ]
        captured = []
        self.assertTrue(compact_history(
            messages, lambda prompt, tools: (captured.append(prompt), {"content": json.dumps({
                "durable_additions": [], "durable_updates": [], "durable_removals": [],
                "working_summary": "The first screenshot task completed; current inspection is in progress."
            })})[1], self._context_size, compact_when=1,
        ))
        combined = json.dumps(messages, ensure_ascii=False)
        self.assertNotIn(old_image, combined)
        self.assertIn(current_image, combined)
        self.assertNotIn(old_image, json.dumps(captured[0], ensure_ascii=False))
        self.assertIn("Do not infer screenshot contents", json.dumps(captured[0], ensure_ascii=False))

    def test_codex_refresh_persists_open_code_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "auth.json"
            path.write_text(json.dumps({"other": {"keep": True}, "openai": {
                "type": "oauth", "access": "old", "refresh": "refresh-old",
                "expires": 0, "accountId": "acct-1",
            }}))
            reply = unittest.mock.MagicMock()
            reply.__enter__.return_value.read.return_value = json.dumps({
                "access_token": "fresh", "refresh_token": "refresh-new", "expires_in": 3600,
            }).encode()
            with patch.object(qwen_agent.urllib.request, "urlopen", return_value=reply), \
                    patch.object(qwen_agent.time, "time", return_value=1000):
                auth = qwen_agent.codex_auth(path)
            saved = json.loads(path.read_text())
        self.assertEqual(auth["access"], "fresh")
        self.assertEqual(saved["openai"]["refresh"], "refresh-new")
        self.assertEqual(saved["openai"]["expires"], 4_600_000)
        self.assertTrue(saved["other"]["keep"])

    def test_usage_summary_aggregates_interaction_tokens_and_cache(self) -> None:
        totals = {"context": 0, "input": 0, "cached": 0, "output": 0}
        qwen_agent.update_token_usage(totals, {
            "input_tokens": 1200, "output_tokens": 80,
            "input_tokens_details": {"cached_tokens": 900},
        })
        qwen_agent.update_token_usage(totals, {
            "prompt_tokens": 1600, "completion_tokens": 100,
            "prompt_cache_hit_tokens": 1100,
        })
        self.assertEqual(totals, {"context": 1600, "input": 2800, "cached": 2000, "output": 180})
        self.assertEqual(qwen_agent.token_usage_text(totals), "Ctx 1.6k In 2.8k Cached 2k Out 180")

    def test_authinfo_password_is_read_from_decrypted_stdout(self) -> None:
        with patch.object(qwen_agent.subprocess, "run") as run:
            run.return_value.stdout = (
                "machine unrelated login user password ignored\n"
                "machine api.deepseek.com login apikey password sk-test-value\n"
            )
            self.assertEqual(qwen_agent.deepseek_api_key(), "sk-test-value")
        self.assertEqual(run.call_args.args[0][:4], ["gpg", "--quiet", "--batch", "--decrypt"])
        self.assertTrue(run.call_args.kwargs["capture_output"])

    def test_deepseek_screenshot_keeps_tool_result_and_adds_user_image(self) -> None:
        requests = []
        responses = iter((
            {"tool_calls": [{"id": "screen-1", "function": {
                "name": "screenshot_gaze", "arguments": "{}"}}]},
            {"content": "I can see it."},
        ))
        history = []
        answer = run_turn(
            history,
            lambda messages, tools: (requests.append(list(messages)), next(responses))[1],
            lambda name, args: {
                "ok": True, "image": "c21hbGwgdGVzdCBpbWFnZQ==", "mime_type": "image/png",
                "monitor": 0, "region": {"x": 0, "y": 0, "width": 480, "height": 320},
                "width": 480, "height": 320, "mode": "desktop",
            },
            deepseek_screenshots=True,
        )
        self.assertEqual(answer, "I can see it.")
        tool_result, screenshot = requests[1][-2:]
        self.assertEqual(tool_result["role"], "tool")
        self.assertEqual(tool_result["tool_call_id"], "screen-1")
        self.assertIn('"ok":true', tool_result["content"])
        self.assertEqual(screenshot["role"], "user")
        self.assertIn("monitor-relative region=", screenshot["content"][0]["text"])
        self.assertEqual(screenshot["content"][1]["image_url"]["url"],
                         "data:image/png;base64,c21hbGwgdGVzdCBpbWFnZQ==")

    def test_deepseek_screenshot_waits_until_all_tool_results_are_appended(self) -> None:
        requests = []
        responses = iter((
            {"role": "assistant", "tool_calls": [
                {"id": "screen-1", "function": {
                    "name": "screenshot_pointer", "arguments": "{}"}},
                {"id": "state-1", "function": {
                    "name": "desktop_state", "arguments": "{}"}},
            ]},
            {"content": "I see the board."},
        ))
        run_turn(
            [],
            lambda messages, tools: (requests.append(list(messages)), next(responses))[1],
            lambda name, args: {
                "ok": True,
                **({"image": "c21hbGwgdGVzdCBpbWFnZQ==", "mime_type": "image/png",
                    "monitor": 0, "region": {"x": 0, "y": 0, "width": 480, "height": 320},
                    "width": 480, "height": 320}
                   if name.startswith("screenshot_") else {}),
            },
            deepseek_screenshots=True,
        )
        turn = requests[1]
        self.assertEqual(
            [message["role"] for message in turn[-5:]],
            ["assistant", "tool", "assistant", "tool", "user"],
        )
        self.assertEqual(
            [message.get("tool_call_id") for message in turn[-5:-1] if message["role"] == "tool"],
            ["screen-1", "state-1"],
        )

    def test_screenshot_result_attaches_image_to_tool_feedback(self) -> None:
        requests = []
        responses = iter((
            {"tool_calls": [{"id": "screen-1", "function": {
                "name": "screenshot_pointer", "arguments": "{}"}}]},
            {"content": "A desktop view."},
        ))
        with tempfile.TemporaryDirectory() as directory:
            history = []
            answer = run_turn(
                history,
                lambda messages, tools: (requests.append(list(messages)), next(responses))[1],
                lambda name, args: {"ok": True, "image": "c21hbGwgdGVzdCBpbWFnZQ==", "mime_type": "image/png", "monitor": 0, "region": {"x": 0, "y": 0, "width": 480, "height": 320}, "width": 480, "height": 320, "mode": "overlays"},
            )
        self.assertEqual(answer, "A desktop view.")
        tool_result = requests[1][-1]
        self.assertEqual(tool_result["role"], "tool")
        self.assertTrue(any(part["type"] == "image_url" for part in tool_result["content"]))
        self.assertIn('"mode": "overlays"', tool_result["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
