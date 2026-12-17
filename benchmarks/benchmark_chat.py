"""Measure an OpenAI-compatible chat completion endpoint over HTTP."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
from urllib.parse import urlsplit

import httpx


PROMPT = "Explain why polarizing sunglasses can reduce glare from water in two short sentences."


def sse_events(lines):
    """Yield complete SSE data events, handling comments and multiple data lines."""
    data = []
    for line in lines:
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
        elif line.startswith("data:"):
            value = line[5:]
            data.append(value[1:] if value.startswith(" ") else value)
    if data:
        yield "\n".join(data)


def measure(client, endpoint, payload, headers):
    started = perf_counter()
    first = last = None
    finished = False
    chunks = 0
    reported_tokens = None
    status = None
    error = None
    try:
        with client.stream("POST", endpoint, headers=headers, json=payload) as response:
            status = response.status_code
            if not response.is_success:
                error = f"http_{status}"
            elif not response.headers.get("content-type", "").lower().startswith("text/event-stream"):
                error = "unexpected_content_type"
            else:
                for event in sse_events(response.iter_lines()):
                    if event == "[DONE]":
                        finished = True
                        break
                    packet = json.loads(event)
                    if not isinstance(packet, dict) or packet.get("error"):
                        error = "stream_error"
                        break
                    usage = packet.get("usage")
                    if isinstance(usage, dict):
                        count = usage.get("completion_tokens")
                        if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                            reported_tokens = count
                    choices = packet.get("choices") or []
                    if not choices or not isinstance(choices[0], dict):
                        continue
                    choice = choices[0]
                    delta = choice.get("delta")
                    content = delta.get("content") if isinstance(delta, dict) else None
                    if isinstance(content, str) and content:
                        last = perf_counter()
                        if first is None:
                            first = last
                        chunks += 1
                    if choice.get("finish_reason") is not None:
                        finished = True
    except httpx.TimeoutException:
        error = "timeout"
    except httpx.RequestError:
        error = "transport_error"
    except (ValueError, TypeError):
        error = "invalid_sse_event"

    elapsed = perf_counter() - started
    if error is None:
        if first is None:
            error = "empty_content_stream"
        elif not finished:
            error = "incomplete_stream"

    content_span = last - first if first is not None and last is not None else 0
    return {
        "ok": error is None,
        "error": error,
        "http_status": status,
        "first_content_ms": (first - started) * 1000 if first is not None else None,
        "end_to_end_ms": elapsed * 1000,
        "content_chunks": chunks,
        "content_chunks_per_second": (chunks - 1) / content_span if content_span > 0 else None,
        "reported_completion_tokens": reported_tokens,
        "reported_tokens_per_second_end_to_end": reported_tokens / elapsed if reported_tokens is not None else None,
    }


def percentile(samples, q):
    values = sorted(samples)
    p = (len(values) - 1) * q
    lo, hi = math.floor(p), math.ceil(p)
    return values[lo] + (values[hi] - values[lo]) * (p - lo)


def summarize(results):
    success = [result for result in results if result["ok"]]
    stats = {
        "requests": len(results),
        "successes": len(success),
        "error_rate": 1 - len(success) / len(results),
        "errors": dict(Counter(result["error"] for result in results if not result["ok"])),
    }
    for key in ("first_content_ms", "end_to_end_ms", "content_chunks_per_second",
                "reported_tokens_per_second_end_to_end"):
        values = [result[key] for result in success if result[key] is not None]
        if values:
            stats[key] = {
                "n": len(values),
                "median": median(values),
                "p95": percentile(values, 0.95),
            }
    return stats


def run(endpoint, *, model, backend, hardware, repetitions, warmup,
        max_tokens=64, timeout=30.0, request_usage=False, api_key=None,
        api_key_header="X-API-Key", workload="model inference"):
    if repetitions < 1 or warmup < 0 or max_tokens < 1 or timeout <= 0:
        raise ValueError("Use positive samples, max tokens and timeout, with nonnegative warm-up.")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": True,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if request_usage:
        payload["stream_options"] = {"include_usage": True}
    headers = {"Accept": "text/event-stream"}
    if api_key:
        address = urlsplit(endpoint)
        if address.scheme != "https" and address.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("API-key credentials require HTTPS or a loopback endpoint.")
        headers[api_key_header] = (
            f"Bearer {api_key}" if api_key_header.lower() == "authorization" else api_key
        )
    with httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False) as client:
        warmups = [measure(client, endpoint, payload, headers) for _ in range(warmup)]
        results = [measure(client, endpoint, payload, headers) for _ in range(repetitions)]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "workload": workload,
        "backend": backend,
        "model": model,
        "hardware": hardware,
        "runtime": {
            "machine": platform.machine(),
            "os": platform.system(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "httpx": httpx.__version__,
        },
        "settings": {
            "prompt_id": "polarized-glare-v1",
            "prompt": PROMPT,
            "temperature": payload["temperature"],
            "max_tokens": max_tokens,
            "request_usage": request_usage,
            "timeout_seconds": timeout,
            "measured_requests": repetitions,
            "warmup_requests": warmup,
            "warmup_errors": sum(not result["ok"] for result in warmups),
            "concurrency": 1,
        },
        "summary": summarize(results),
        "requests": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="Full chat-completions URL.")
    parser.add_argument("--model", required=True, help="Public model name or route alias.")
    parser.add_argument("--backend", required=True, help="Backend name/version for the report.")
    parser.add_argument("--hardware", required=True, help="Inference hardware for the report.")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds.")
    parser.add_argument("--request-usage", action="store_true",
                        help="Request a completion token count when the backend supports it.")
    parser.add_argument("--api-key-header", default="X-API-Key",
                        help="Use Authorization for a bearer token.")
    parser.add_argument("--output", type=Path, default=Path("benchmark.json"))
    args = parser.parse_args()
    report = run(
        args.endpoint, model=args.model, backend=args.backend, hardware=args.hardware,
        repetitions=args.samples, warmup=args.warmup, max_tokens=args.max_tokens,
        timeout=args.timeout, request_usage=args.request_usage,
        api_key=os.environ.get("MODEL_GATEWAY_API_KEY"), api_key_header=args.api_key_header,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
