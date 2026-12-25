"""One trusted model adapter per worker. No tool loop or desktop connection."""

import json
import os
import sys
import uuid

import qwen_agent as api


def answer(backend, model, messages, session):
    if backend == 'codex':
        reply = api.codex_chat(messages, [], model or api.CODEX_MODEL, session_id=session)
    elif backend == 'deepseek':
        reply = api.chat(messages, None, api.DEEPSEEK_SERVER_URL, api.deepseek_api_key(),
                         model or api.DEEPSEEK_MODEL, {'thinking': {'type': 'disabled'}})
    else:
        reply = api.chat(messages, None, os.environ.get('LLAMA_SERVER_URL', api.SERVER_URL), model=model or None)
    text = reply.get('content')
    if reply.get('tool_calls') or not isinstance(text, str) or not text.strip():
        raise ValueError('Expected a text response')
    return text.strip()[:65536]


if __name__ == '__main__':
    session = uuid.uuid4().hex
    for line in sys.stdin.buffer:
        try:
            result = dict(text=answer(**json.loads(line), session=session))
        except Exception as exc:
            # Provider errors can contain credentials and request bodies.
            result = dict(error=f'Model request failed: {type(exc).__name__}')
        print(json.dumps(result), flush=True)
