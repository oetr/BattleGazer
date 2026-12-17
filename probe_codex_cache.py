#!/usr/bin/env python3
"""Run a three-request Codex prompt-cache experiment."""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import qwen_agent


def stable_prompt() -> str:
    # Deterministic text, about 1,600 words, comfortably over 1,024 tokens.
    paragraphs = [
        f"Reference section {index:03d}. "
        "This fixed diagnostic passage provides stable context for measuring "
        "server-side prompt caching. It contains ordinary prose, no timestamps, "
        "random values, credentials, or request-specific information. The model "
        "should use the passage only as context and follow the short instruction "
        "that appears after it. Repeating this exact passage allows comparison "
        "between identical requests and a later request with an appended turn. "
        "No desktop actions or external tools are required for this experiment. "
        "Keep the response concise, deterministic in form, and limited to the "
        "requested confirmation. The experiment records only server-provided "
        "token usage; cache availability and cache percentages may vary."
        for index in range(16)
    ]
    return "\n\n".join(paragraphs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=qwen_agent.CODEX_MODEL)
    args = parser.parse_args()
    session_id = str(uuid.uuid4())

    base = [
        {"role": "system", "content": stable_prompt()},
        {"role": "user", "content": "Reply with OK."},
    ]
    requests = [
        base,
        base,
        base + [
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "Reply with OK again."},
        ],
    ]
    labels = ("Baseline", "Identical", "Appended")
    results: list[tuple[str, dict[str, int | float | None]]] = []
    try:
        for label, messages in zip(labels, requests):
            usage_events: list[dict[str, object]] = []
            qwen_agent.codex_chat(
                messages, qwen_agent.TOOLS, args.model, usage_events.append,
                session_id=session_id,
            )
            usage = usage_events[-1] if usage_events else {}
            results.append((label, qwen_agent.model_usage_values(usage)))
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"Live Codex cache experiment could not complete: {exc}", file=sys.stderr)
        return 1

    print("| Request | Input | Cached | Uncached | Cache % |")
    print("|---------|-------|--------|----------|---------|")
    for label, metrics in results:
        values = [metrics[key] for key in ("input", "cached", "uncached")]
        rendered = [str(value) if value is not None else "unavailable" for value in values]
        percentage = (f"{metrics['cache_percent']:.1f}%"
                      if metrics["cache_percent"] is not None else "unavailable")
        print(f"| {label} | {rendered[0]} | {rendered[1]} | {rendered[2]} | {percentage} |")
    for index, (_, metrics) in enumerate(results, start=1):
        input_text = str(metrics["input"]) if metrics["input"] is not None else "unavailable"
        cached_text = str(metrics["cached"]) if metrics["cached"] is not None else "unavailable"
        uncached_text = str(metrics["uncached"]) if metrics["uncached"] is not None else "unavailable"
        output_text = str(metrics["output"]) if metrics["output"] is not None else "unavailable"
        percentage = (f"{metrics['cache_percent']:.1f}%"
                      if metrics["cache_percent"] is not None else "unavailable")
        print(f"[codex] request={index} input={input_text} cached={cached_text} "
              f"uncached={uncached_text} output={output_text} cache={percentage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
