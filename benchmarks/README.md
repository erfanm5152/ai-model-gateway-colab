# Chat streaming benchmark

Use the benchmark to measure a running chat-completion endpoint, or run the bundled loopback test to check the notebook router with fixture data. A single fixed, invented prompt is used across runs. The reports record the backend and model name, runtime and hardware, workload parameters, individual measurements and error categories.

## Measure a running model

Install the dependencies needed by the runner.

```bash
python -m pip install httpx
```

Pass the complete chat-completions URL and use the public model name expected by that route. Replace the backend and hardware labels with the versions and device used for inference.

```bash
python benchmarks/benchmark_chat.py --endpoint http://127.0.0.1:9000/vllm/llm/v1/chat/completions --model YOUR_SERVED_MODEL --backend "vLLM/version" --hardware "CPU model or GPU type" --samples 30 --warmup 5 --output benchmark.json
```

Enable a chat model for the vLLM route in this example. The benchmark reads an optional credential from MODEL_GATEWAY_API_KEY and sends it in X-API-Key by default. Choose --api-key-header Authorization for a bearer token, or specify the custom gateway header. Use HTTPS for non-loopback endpoints that require credentials. Its JSON omits the credential, endpoint address and generated replies. The synthetic prompt, temperature, maximum output length and warm-up count are included in the report. Add `--request-usage` when the backend supports returning streaming token usage. If the backend does not report completion tokens, the token rate is omitted.

Keep the hardware, prompt, model build, decoding settings, warm-up, concurrency and measured request count aligned when comparing two backends. Report timing on the inference host you actually used.

## Reproduce the loopback run

The fixture emits eight fixed text fragments over SSE. Both runs use real localhost HTTP and the same fixture. The gateway run loads the FastAPI router from its embedded source in the local notebook. It uses AST to extract that source and runs it with a temporary router config. Use a trusted checkout of the notebook.

```bash
python -m pip install fastapi uvicorn httpx matplotlib
python benchmarks/run_local_demo.py --notebook AI_Model_Gateway_Colab.ipynb --output loopback.json --samples 30 --warmup 5
python benchmarks/plot_comparison.py loopback.json gateway-benchmark.png
```

![First-content timing and end-to-end latency for the direct and proxied loopback paths](sample/gateway-benchmark.png)

[Measured loopback report](sample/loopback.json). The fixture includes a configured 30 ms wait before the first text event and 10 ms between text fragments. This benchmark measures HTTP and gateway stream delivery with synthetic data. It reports no model token count.

## Read the metrics

| Metric | Meaning |
| --- | --- |
| Time to first visible text | Client request start to the first nonempty text delta. This approximates time to first visible token when the backend sends one token per delta. An SSE event can contain several tokens. |
| End-to-end latency | Client request start to stream completion. |
| Content chunks/s | Number of intervals between content events divided by the elapsed time between the first and last content event. |
| Reported tokens/s | Backend-reported completion tokens divided by end-to-end time. This includes request and prompt processing time. |
| Error rate | Failed measured requests divided by all measured requests. HTTP errors, transport errors, timeouts and malformed or incomplete streams are reported by category. |

The client uses one request at a time and reuses its HTTP connection when possible. Warm-up attempts precede reporting. Latency medians and linearly interpolated 95th percentiles use successful measurements only.
