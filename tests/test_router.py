"""In-memory checks for the FastAPI router embedded in the Colab notebook."""

import ast
import asyncio
import gzip
import json
import os
import types
from pathlib import Path

import httpx
import pytest


NOTEBOOK = Path(
    os.environ.get(
        "GATEWAY_NOTEBOOK_PATH",
        Path(__file__).resolve().parents[1] / "AI_Model_Gateway_Colab.ipynb",
    )
)


def load_embedded_router_source():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if cell["cell_type"] != "code" or "MODEL_ROUTER_APP_SOURCE" not in source:
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "MODEL_ROUTER_APP_SOURCE"
                for target in node.targets
            ):
                return ast.literal_eval(node.value)
    raise AssertionError("The embedded FastAPI router source was not found.")


class UpstreamStream(httpx.AsyncByteStream):
    def __init__(self, *chunks, error=None):
        self.chunks = chunks
        self.error = error
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.error is not None:
            raise self.error

    async def aclose(self):
        self.closed = True


@pytest.fixture
def router(tmp_path, monkeypatch):
    config = tmp_path / "router.json"
    config.write_text(json.dumps({
        "request_timeout_seconds": 1,
        "routes": [
            {
                "name": "vLLM",
                "prefix": "/vllm/",
                "targets": [
                    {
                        "model": "coursework-chat",
                        "upstream_model": "local-chat",
                        "aliases": ["chat-alias"],
                        "provider": "vllm",
                        "service": "chat",
                        "base_url": "http://chat-backend.invalid",
                    },
                    {
                        "model": "coursework-embed",
                        "upstream_model": "local-embed",
                        "provider": "vllm",
                        "service": "embedding",
                        "base_url": "http://embed-backend.invalid",
                    },
                ],
            },
            {
                "name": "LM Studio",
                "prefix": "/lms/",
                "default_model": "coursework-lms",
                "targets": [{
                    "model": "coursework-lms",
                    "upstream_model": "local-lms-chat",
                    "provider": "lms",
                    "base_url": "http://lms-backend.invalid",
                }],
            },
            {
                "name": "Hugging Face",
                "prefix": "/hf/",
                "targets": [{
                    "model": "coursework-hf",
                    "upstream_model": "local-hf-embedding",
                    "provider": "hf",
                    "base_url": "http://hf-backend.invalid",
                }],
            },
            {
                "name": "Ollama",
                "prefix": "/ollama/",
                "default_model": "coursework-ollama",
                "targets": [{
                    "model": "coursework-ollama",
                    "upstream_model": "example:1b",
                    "provider": "ollama",
                    "base_url": "http://ollama-backend.invalid",
                }],
            },
        ],
    }), encoding="utf-8")
    monkeypatch.setenv("MODEL_ROUTER_CONFIG_PATH", str(config))
    app_module = types.ModuleType("embedded_gateway_router")
    exec(
        compile(load_embedded_router_source(), "<MODEL_ROUTER_APP_SOURCE>", "exec"),
        app_module.__dict__,
    )
    return app_module.app


def json_reply(status, payload, **headers):
    body = UpstreamStream(json.dumps(payload).encode("utf-8"))
    return httpx.Response(
        status, stream=body, headers={"content-type": "application/json", **headers},
    )


def call_router(
    router, upstream, method, path, *, raise_app_exceptions=False, **request_options
):
    """Pass the actual FastAPI app a fake upstream; no sockets or credentials are used."""
    async def run():
        mock = httpx.MockTransport(upstream)
        async with httpx.AsyncClient(transport=mock) as backend:
            router.state.http_client = backend
            transport = httpx.ASGITransport(app=router, raise_app_exceptions=raise_app_exceptions)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://gateway.invalid",
            ) as caller:
                return await caller.request(method, path, **request_options)
    return asyncio.run(run())


def test_chat_route_rewrites_alias_and_preserves_request_id(router):
    def upstream(request):
        assert request.url.host == "chat-backend.invalid"
        assert request.url.path == "/v1/chat/completions"
        assert json.loads(request.content)["model"] == "local-chat"
        assert request.headers["x-request-id"] == "case-chat-001"
        return json_reply(200, {"choices": [{"message": {"content": "OK"}}]},
                          **{"x-request-id": "upstream-id"})

    result = call_router(router, upstream, "POST", "/vllm/v1/chat/completions",
                         json={"model": "chat-alias", "messages": []},
                         headers={"X-Request-ID": "case-chat-001"})
    assert result.status_code == 200
    assert result.json()["choices"][0]["message"]["content"] == "OK"
    assert result.headers["x-model-router-model"] == "coursework-chat"
    assert result.headers["x-model-router-provider"] == "vllm"
    assert result.headers["x-request-id"] == "case-chat-001"
    assert float(result.headers["x-model-router-upstream-ttfb-ms"]) >= 0


def test_provider_native_endpoint_uses_the_default_model(router):
    def upstream(request):
        assert request.url.host == "ollama-backend.invalid"
        assert request.url.path == "/api/chat"
        assert json.loads(request.content)["model"] == "example:1b"
        return json_reply(201, {"message": {"content": "OK"}})

    result = call_router(router, upstream, "POST", "/ollama/api/chat",
                         json={"messages": [], "stream": False})
    assert result.status_code == 201
    assert result.json() == {"message": {"content": "OK"}}
    assert result.headers["x-model-router-provider"] == "ollama"


@pytest.mark.parametrize(
    ("provider", "path", "public_model", "upstream_model", "payload", "reply"),
    [
        ("lms", "/v1/chat/completions", "coursework-lms", "local-lms-chat",
         {"messages": []}, {"choices": [{"message": {"content": "OK"}}]}),
        ("hf", "/v1/embeddings", "coursework-hf", "local-hf-embedding",
         {"input": "example"}, {"data": [{"embedding": [0.3, 0.4]}]}),
    ],
)
def test_distinct_provider_routes_preserve_payload_types(
    router, provider, path, public_model, upstream_model, payload, reply,
):
    def upstream(request):
        assert request.url.host == f"{provider}-backend.invalid"
        assert request.url.path == path
        assert json.loads(request.content) == {"model": upstream_model, **payload}
        return json_reply(200, reply)

    result = call_router(router, upstream, "POST", f"/{provider}{path}",
                         json={"model": public_model, **payload})
    assert result.status_code == 200
    assert result.json() == reply
    assert result.headers["x-model-router-provider"] == provider


def test_event_stream_relays_upstream_chunks_and_releases_response(router):
    chunks = (b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n', b"data: [DONE]\n\n")
    stream = UpstreamStream(*chunks)

    def upstream(request):
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, stream=stream,
                              headers={"content-type": "text/event-stream"})

    result = call_router(router, upstream, "POST", "/vllm/v1/chat/completions",
                         json={"model": "coursework-chat", "stream": True})
    assert result.status_code == 200
    assert result.headers["content-type"].startswith("text/event-stream")
    assert result.content == b"".join(chunks)
    assert stream.closed


@pytest.mark.parametrize(("path", "body", "status", "error_type"), [
    ("/unconfigured/v1/chat/completions", {}, 404, "route_not_found"),
    ("/vllm/v1/chat/completions", {"model": "unknown"}, 400, "model_not_found"),
    ("/vllm/v1/chat/completions", {"messages": []}, 400, "model_required"),
])
def test_invalid_requests_do_not_reach_upstream(router, path, body, status, error_type):
    def no_upstream(request):
        pytest.fail(f"Gateway unexpectedly called upstream {request.url.host}")

    result = call_router(router, no_upstream, "POST", path, json=body)
    assert result.status_code == status
    assert result.json()["error"]["type"] == error_type


def test_provider_errors_are_preserved(router):
    def upstream(request):
        return json_reply(429, {"error": {"message": "busy"}}, **{"retry-after": "2"})

    result = call_router(router, upstream, "POST", "/vllm/v1/chat/completions",
                         json={"model": "coursework-chat"})
    assert result.status_code == 429
    assert result.json()["error"]["message"] == "busy"
    assert result.headers["retry-after"] == "2"


@pytest.mark.parametrize(("exception", "status", "error_type"), [
    (httpx.ConnectError, 502, "upstream_connection_error"),
    (httpx.ConnectTimeout, 504, "upstream_timeout"),
    (httpx.ReadTimeout, 504, "upstream_timeout"),
])
def test_gateway_classifies_upstream_dispatch_failures(router, exception, status, error_type):
    def upstream(request):
        raise exception("backend diagnostic details", request=request)

    result = call_router(router, upstream, "POST", "/vllm/v1/chat/completions",
                         json={"model": "coursework-chat"},
                         headers={"X-Request-ID": "case-timeout-001"})
    assert result.status_code == status
    assert result.headers["x-request-id"] == "case-timeout-001"
    assert result.json()["error"]["type"] == error_type
    assert "backend diagnostic details" not in result.text


@pytest.mark.parametrize(("exception", "status"), [
    (httpx.ReadTimeout, 504),
    (httpx.ReadError, 502),
])
@pytest.mark.parametrize("stream_requested", [False, True])
def test_gateway_classifies_body_failures_before_it_sends_headers(
    router, exception, status, stream_requested,
):
    stream = UpstreamStream(error=exception("backend body read failed"))

    def upstream(request):
        return httpx.Response(
            200,
            stream=stream,
            headers={"content-type": "text/event-stream" if stream_requested else "application/json"},
        )

    result = call_router(router, upstream, "POST", "/vllm/v1/chat/completions",
                         json={"model": "coursework-chat", "stream": stream_requested})
    assert result.status_code == status
    assert result.json()["error"]["type"] == (
        "upstream_timeout" if status == 504 else "upstream_connection_error"
    )
    assert "backend body read failed" not in result.text
    assert stream.closed


def test_gzip_encoded_buffered_body_matches_its_forwarded_encoding(router):
    stream = UpstreamStream(gzip.compress(b'{"answer":"OK"}'))

    def upstream(request):
        return httpx.Response(200, stream=stream, headers={
            "content-type": "application/json", "content-encoding": "gzip",
        })

    result = call_router(router, upstream, "POST", "/vllm/v1/chat/completions",
                         json={"model": "coursework-chat"})
    assert result.status_code == 200
    assert result.json() == {"answer": "OK"}
    assert stream.closed


def test_aggregate_health_reports_unavailable_backend(router):
    def upstream(request):
        if request.url.host == "embed-backend.invalid":
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200)

    result = call_router(router, upstream, "GET", "/vllm/health")
    assert result.status_code == 503
    assert result.json()["status"] == "degraded"
    assert "refused" not in result.text
    assert {item["model"]: item["ok"] for item in result.json()["upstreams"]} == {
        "coursework-chat": True, "coursework-embed": False,
    }



def test_failure_after_stream_starts_remains_a_transport_error(router):
    stream = UpstreamStream(
        b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n',
        error=httpx.ReadTimeout("stream interrupted"),
    )

    def upstream(request):
        return httpx.Response(200, stream=stream,
                              headers={"content-type": "text/event-stream"})

    with pytest.raises(httpx.ReadTimeout, match="stream interrupted"):
        call_router(router, upstream, "POST", "/vllm/v1/chat/completions",
                    json={"model": "coursework-chat", "stream": True},
                    raise_app_exceptions=True)
    assert stream.closed
