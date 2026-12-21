# AI Model Gateway for Colab

Run configured inference backends in a Colab session, send requests through one local gateway, and inspect service health, traffic, latency, and hardware usage from a single dashboard. A FastAPI router selects the configured upstream by route and model alias. Nginx provides the gateway port and optional API-key checks. The notebook includes a configuration panel and keeps the Persian dashboard translation available alongside the default English interface.

[Project page](https://erfanm5152.github.io/ai-model-gateway/) · [Open in Colab](https://colab.research.google.com/drive/17TIjExwb0iXTcI9JI9nogfJ_dp9EQR4H)

![Gateway request flow and local monitor architecture](docs/images/gateway-architecture.png)

## Start with a local test

From a clean Python environment, run the same router and configuration checks used during review. The tests use controlled upstream responses and do not require a GPU, third-party credentials, or a tunnel.

    python -m pip install -r requirements-dev.txt
    python -m pytest -q

Use the checked-in notebook as the runnable project. Tests load its embedded FastAPI applications directly so changes to the notebook and the exercised code stay in sync.

## Run in Google Colab

1. Open the notebook, choose a GPU runtime for vLLM, and run **Configure the gateway**. The default preset starts one BGE Small v1.5 dense embedding model with a 128-token limit. vLLM uses an isolated Python environment. Other backend and model presets remain available in the configuration panel.
2. Validate and apply the configuration, then run the dependency and service cells in order. Backend setup cells report when their backend is disabled. Runtime downloads depend on the models and packages you enable.
3. Run the model router, monitor, and Nginx setup cells. The default gateway listens on the Colab runtime at **127.0.0.1:9000**. Addresses on the Colab runtime's loopback are used from notebook cells in that runtime.
4. Start with the gateway health check and the per-provider model list. The final notebook section prints the available paths and distinguishes application gateway access from dashboard access.

The notebook is intended for disposable Colab runtimes. It installs system dependencies and configures Nginx inside that runtime. The model router and monitor bind to loopback. Use a dedicated environment for a long-lived service.

### Try a real request

With the default embedding preset enabled and the gateway started, run the following inside the notebook runtime. The vector values depend on the loaded model. The example prints the model identifier, vector count, and vector size. The default model returns one 384-dimensional vector for one input.

    import requests

    base_url = "http://127.0.0.1:9000"
    headers = build_gateway_headers()
    response = requests.post(
        f"{base_url}/vllm/embedding/v1/embeddings",
        headers=headers,
        json={"model": "bge-small-en", "input": ["An example sentence for the gateway."]},
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    print(data["model"], len(data["data"]), len(data["data"][0]["embedding"]))

## Backend capabilities

Capabilities depend on the active model preset and upstream implementation. The routes below describe what the notebook configures, with separate model IDs for different roles.

| Backend | Gateway route family | Configured roles and request styles | Check readiness |
| --- | --- | --- | --- |
| vLLM | /vllm/ and /vllm/{role}/ | OpenAI-style chat and chat SSE when a chat model is enabled, dense and sparse embeddings, and score or rerank routes for matching models | /health on the upstream, or the gateway route's model list |
| LM Studio | /lms/ | OpenAI-style model list, chat, and embeddings for configured GGUF models | /v1/models on the upstream |
| Ollama | /ollama/ | Native chat, generate, embeddings and model discovery, plus OpenAI-compatible endpoints exposed by that upstream | /api/tags on the upstream |
| Hugging Face Transformers | /hf/ | Model list, dense embeddings and reranking through the notebook's FastAPI adapter | /health on the upstream |

The health-check paths in the last column are upstream endpoints. Use the port and startup output printed by the notebook for the active runtime.

## Router behavior

| Situation | Result |
| --- | --- |
| Unknown gateway route | HTTP 404 |
| Model missing on a shared route with multiple upstream choices, or an unknown model on that route | HTTP 400 with an explanatory error |
| Upstream fails to connect or produces an invalid or broken response before streaming starts | HTTP 502 |
| Upstream times out before response bytes are forwarded | HTTP 504 |
| Upstream stream fails after its status and first bytes were sent | The client sees an interrupted stream |
| Upstream returns its own error response | The gateway preserves the upstream status |
| Requested streaming response is available | The router forwards the stream and keeps one request ID across the request |

The regression tests use in-process provider doubles for all four route families and cover buffered replies, response encoding, SSE, unknown models, unavailable providers, and timeouts. They exercise HTTP transport and routing. Live model support depends on the provider version, model configuration, and runtime hardware.

## Authentication, secrets, and the monitor

- The shared notebook ships with empty outputs and with no serialized widget state. Keep runtime values in Colab Secrets or environment variables. Use `MODEL_GATEWAY_API_KEY` for the gateway key. For a named tunnel, grant the notebook access to `CLOUDFLARE_TUNNEL_TOKEN` and `CLOUDFLARE_CUSTOM_DOMAIN` in Colab Secrets. The Cloudflare public hostname should route to `http://127.0.0.1:9000` for the default port. The configuration panel reads secret values in the kernel.
- External ingress is disabled by default. The optional tunnel requires gateway API-key authentication. Nginx removes the gateway API-key header before forwarding a model request. Keep the application monitor on its local port when a tunnel is enabled. With ingress enabled, the notebook verifies that the gateway rejects a request without its key and accepts a request with the key before displaying the public endpoint.
- The monitoring service tracks health, request counts, error codes and latency percentiles. It can keep local SQLite history and renders metrics through a React dashboard with Server-Sent Events. This history belongs in the runtime. A completed router request's duration and a streaming client's time to first content measure different intervals.

## Live Colab acceptance test

The [reproducible acceptance notebook](notebooks/AI_Model_Gateway_Colab_acceptance.ipynb) ran on hosted Google Colab with an NVIDIA Tesla T4 on December 19, 2026. It exercised each configured role through the actual gateway and models. The six profiles ran over loopback, a temporary Cloudflare Quick Tunnel, and a token-authenticated named tunnel. This run measured functional correctness on one runtime.

| Ingress | Profiles completed | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: |
| Loopback | 6 of 6 | 146 | 0 | 0 |
| Cloudflare Quick Tunnel | 6 of 6 | 92 | 0 | 4 SSE checks |
| Cloudflare named tunnel | 6 of 6 | 96 | 0 | 0 |
| **Total** | **18 of 18** | **334** | **0** | **4** |

| Backend | Models | Observed result |
| --- | --- | --- |
| Hugging Face Transformers | all-MiniLM-L6-v2 and MS MARCO MiniLM L2, 64 input tokens | Dense embeddings and reranking passed on all three ingress paths. |
| Ollama | SmolLM2 135M Q4 and all-minilm 22M, 256-token context | Chat and embeddings passed on all three paths. A separate native preload passed, then the direct OpenAI-compatible chat request returned text within the timeout. Chat SSE passed on loopback and the named tunnel. |
| vLLM | SmolLM2 135M, BGE Small v1.5, MS MARCO MiniLM L2, and BGE-M3 for sparse pooling, 128-token limit | Chat, dense embeddings, reranking, and sparse pooling passed on all three paths. Chat SSE passed on loopback and the named tunnel. |
| LM Studio | SmolLM2 135M Q4 and BGE Small v1.5 Q8 GGUF, 256-token context | Both GGUFs loaded. Direct and routed chat returned text, and embedding returned one vector with 384 finite coordinates. Chat and embedding passed on both tunnels, and chat SSE passed on loopback and the named tunnel. |

The external checks verified that each profile rejected missing and incorrect API keys before accepting the active gateway key. The monitor recorded routed traffic and remained on loopback during both tunnel tests. The acceptance notebook includes the fixed presets and test cells. Run it on a fresh Colab GPU runtime and grant the two Cloudflare Secrets to include the named tunnel.

### Streaming through Cloudflare

The temporary `trycloudflare.com` Quick Tunnel does [not support Server-Sent Events](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/#limitations). Use `stream: false` for a buffered chat response over Quick Tunnel. The four skipped checks were SSE routes for Ollama (one), vLLM (two), and LM Studio (one). All four corresponding SSE checks passed through the named tunnel, including streamed content and the `[DONE]` marker. Loopback chat SSE and local monitor SSE also passed.

## CPU model integration check

The actual embedded Hugging Face service ran with Transformers 5.4.0 and PyTorch 2.9.0 on CPU. A seeded, one-layer BERT fixture with 24 dimensions returned normalized vectors and passed health, model listing, float and Base64 embedding, unknown-model, and invalid-input checks. The weights are random. This validates the service and tensor handling with a reproducible fixture. [Reproduce the CPU integration check](benchmarks/hf-cpu/README.md).

![Cold and warm latency for the local BERT fixture](benchmarks/hf-cpu/hf-cpu-smoke.png)

## Measured loopback benchmark

The benchmark sent a fixed invented prompt through real loopback HTTP, comparing a direct SSE fixture with the same fixture through the notebook's FastAPI router. Each path used 5 warm-up and 30 measured serial requests on an Intel Core i5-10210U on Windows. Both paths completed 30/30 requests.

| Path | First visible text, median / p95 | End-to-end, median / p95 | Median content chunks/s |
| --- | --- | --- | --- |
| Direct fixture | 35.4 / 49.2 ms | 151.4 / 168.3 ms | 60.4 |
| Through the gateway | 48.7 / 51.1 ms | 166.5 / 169.7 ms | 60.2 |

![Measured direct and gateway stream timings on localhost](benchmarks/sample/gateway-benchmark.png)

The measurement represents transport and gateway behavior against a deterministic synthetic fixture. Model inference and model token throughput are outside this run. [Reproduce the loopback sample or benchmark a live endpoint](benchmarks/README.md).

## Next steps

Use the same prompt, warmed model, client settings, model ID, backend version, and hardware to compare real providers. For streaming chat, record time to first visible content, end-to-end duration, generated-token throughput when token counts are available, and the request error rate. For embedding and reranking, compare latency and items per second separately.

Repeat the live test matrix across Colab runtimes before comparing providers under the same workload. Record the model, backend version, and runtime metadata with each measurement.

## License

The original gateway code, notebooks, tests, and benchmark tooling are licensed under the [MIT License](LICENSE). External dependencies and model weights follow their respective licenses.
