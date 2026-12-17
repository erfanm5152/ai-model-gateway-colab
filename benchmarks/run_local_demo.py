"""Benchmark the real notebook router against a deterministic local SSE fixture."""
from __future__ import annotations

import argparse
import ast
import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import socket
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

from benchmark_chat import run


MODEL = "loopback-fixture"
FRAGMENTS = ("Polarizing", " lenses", " filter", " reflected", " glare", " from", " water", ".")
FIRST_CONTENT_DELAY = 0.030
FRAGMENT_DELAY = 0.010


def fixture_app():
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def completion(request: dict):
        if request.get("model") != MODEL:
            return JSONResponse({"error": {"message": "Fixture model not found."}}, status_code=404)
        if not request.get("stream"):
            return JSONResponse({"error": {"message": "The fixture accepts streaming requests."}}, status_code=400)

        def event(data):
            return f"data: {json.dumps(data)}\n\n"

        async def frames():
            yield event({"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]})
            await asyncio.sleep(FIRST_CONTENT_DELAY)
            for i, text in enumerate(FRAGMENTS):
                if i:
                    await asyncio.sleep(FRAGMENT_DELAY)
                yield event({"choices": [{"delta": {"content": text}, "finish_reason": None}]})
            yield event({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            yield "data: [DONE]\n\n"

        return StreamingResponse(frames(), media_type="text/event-stream")

    return app


def router_source(notebook):
    for index, cell in enumerate(json.loads(notebook.read_text(encoding="utf-8"))["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if not isinstance(source, str):
            source = "".join(source)
        if "MODEL_ROUTER_APP_SOURCE" not in source:
            continue
        for statement in ast.parse(source).body:
            if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "MODEL_ROUTER_APP_SOURCE"
                for target in statement.targets
            ):
                return ast.literal_eval(statement.value), index
    raise ValueError("The notebook does not contain an embedded MODEL_ROUTER_APP_SOURCE.")


def load_router(notebook, upstream_url, config_path):
    config = {
        "request_timeout_seconds": 5,
        "routes": [{
            "prefix": "/chatbench/",
            "default_model": MODEL,
            "targets": [{
                "base_url": upstream_url,
                "model": MODEL,
                "upstream_model": MODEL,
                "provider": "local-fixture",
                "service": "chatbench",
            }],
        }],
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    source, index = router_source(notebook)
    key = "MODEL_ROUTER_CONFIG_PATH"
    saved = os.environ.get(key)
    os.environ[key] = str(config_path)
    scope = {"__name__": "bench_notebook_router"}
    try:
        exec(compile(source, "<embedded notebook router>", "exec"), scope)
    finally:
        if saved is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = saved
    return scope["app"], index


@contextmanager
def serve(app):
    """Bind both services to OS-selected loopback ports without exposing them."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(20)
        host, port = listener.getsockname()
        config = uvicorn.Config(app, host=host, port=port, log_level="warning", access_log=False)
        server = uvicorn.Server(config)
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 8
            while not server.started and thread.is_alive() and monotonic() < deadline:
                sleep(0.025)
            if not server.started:
                raise RuntimeError("Could not start the loopback service.")
            yield f"http://{host}:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=8)
            if thread.is_alive():
                raise RuntimeError("The loopback service did not stop cleanly.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", required=True, type=Path, help="Trusted local source notebook.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--hardware", default=f"{platform.machine()} loopback host (CPU only)")
    args = parser.parse_args()
    settings = dict(model=MODEL, hardware=args.hardware, timeout=10,
                    repetitions=args.samples, warmup=args.warmup, workload="synthetic SSE loopback")
    with TemporaryDirectory() as work, serve(fixture_app()) as upstream:
        app, cell = load_router(args.notebook, upstream, Path(work) / "router.json")
        with serve(app) as router:
            direct = run(f"{upstream}/v1/chat/completions", backend="direct fixture", **settings)
            proxied = run(f"{router}/chatbench/v1/chat/completions", backend="notebook router", **settings)

    report = {
        "workload": "Deterministic SSE fixture over real loopback HTTP. No model inference.",
        "notebook_router_cell_zero_based": cell,
        "fixture": {
            "content_fragments_per_success": len(FRAGMENTS),
            "configured_first_content_delay_ms": FIRST_CONTENT_DELAY * 1000,
            "configured_inter_fragment_delay_ms": FRAGMENT_DELAY * 1000,
        },
        "runs": {"direct": direct, "via_gateway": proxied},
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({route: result["summary"] for route, result in report["runs"].items()}, indent=2))


if __name__ == "__main__":
    main()
