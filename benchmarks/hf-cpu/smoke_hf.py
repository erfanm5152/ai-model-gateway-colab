"""Exercise the notebook's actual Hugging Face HTTP routes in-process on CPU."""

import argparse
import ast
import base64
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from make_tiny_fixture import DIMENSIONS, SEED


def extract_service(notebook_path: Path) -> str:
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if cell["cell_type"] != "code" or "HF_APP_SOURCE" not in source:
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "HF_APP_SOURCE"
                for target in node.targets
            ):
                return ast.literal_eval(node.value)
    raise ValueError("The notebook has no embedded HF_APP_SOURCE assignment.")


def check(response, expected_status):
    if response.status_code != expected_status:
        raise AssertionError((response.request.url.path, response.status_code, response.json()))
    return response.json()


def timed_post(client, path, body):
    started = time.perf_counter()
    response = client.post(path, json=body)
    return response, (time.perf_counter() - started) * 1000


def check_backend(source: str, workdir: Path, runs: int, threads: int) -> dict:
    torch.set_num_threads(threads)
    model_path = workdir / "tiny-bert"
    # Use a separate process so fixture creation does not warm this service's model imports.
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).with_name("make_tiny_fixture.py")), str(model_path)],
        check=True,
    )
    model_name = "hf-cpu-review"
    config = {
        "host": "127.0.0.1",
        "port": 18170,
        "max_loaded_models": 1,
        "models": [{
            "enabled": True,
            "model": str(model_path),
            "served_name": model_name,
            "role": "embedding",
            "device": "cpu",
            "dtype": "float32",
            "load_on_start": False,
            "trust_remote_code": False,
            "max_length": 64,
            "batch_size": 2,
            "normalize": True,
        }],
    }
    config_path = workdir / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    os.environ["HF_BACKEND_CONFIG"] = str(config_path)
    service = types.ModuleType("release_hf_backend")
    sys.modules[service.__name__] = service
    exec(compile(source, "<notebook-HF_APP_SOURCE>", "exec"), service.__dict__)
    request = {
        "model": model_name,
        "input": ["A gateway routes model requests.", "Paris is a city."],
    }

    with TestClient(service.app) as client:
        initial = check(client.get("/health"), 200)
        assert initial["loaded_models"] == []
        assert initial["configured_models"] == [
            {"model": model_name, "role": "embedding"},
        ]
        assert check(client.get("/v1/models"), 200)["data"][0]["id"] == model_name
        response, cold_ms = timed_post(client, "/v1/embeddings", request)
        result = check(response, 200)
        data = result["data"]
        assert [item["index"] for item in data] == [0, 1]
        vectors = [item["embedding"] for item in data]
        assert all(len(vector) == DIMENSIONS for vector in vectors)
        norms = [math.sqrt(sum(float(v) ** 2 for v in vector)) for vector in vectors]
        assert all(math.isclose(norm, 1, abs_tol=1e-5) for norm in norms)
        assert result["usage"]["prompt_tokens"] >= 2
        assert check(client.get("/health"), 200)["loaded_models"] == [model_name]
        reduced = check(client.post("/v1/embeddings", json={
            **request,
            "input": request["input"][0],
            "dimensions": 16,
            "encoding_format": "base64",
        }), 200)
        encoded_bytes = len(base64.b64decode(reduced["data"][0]["embedding"], validate=True))
        assert encoded_bytes == 16 * 4
        cases = [
            ("unknown_model", "/v1/embeddings", {**request, "model": "missing"},
             404, "model_not_found"),
            ("wrong_role", "/v1/rerank", {
                "model": model_name, "query": "gateway", "documents": ["model requests", "Paris"],
            }, 400, "model_role_mismatch"),
            ("invalid_input", "/v1/embeddings", {**request, "input": 123},
             400, "validation_error"),
        ]
        for _, path, body, status, code in cases:
            assert check(client.post(path, json=body), status)["error"]["code"] == code
        durations_ms = []
        for _ in range(runs):
            response, elapsed_ms = timed_post(client, "/v1/embeddings", request)
            check(response, 200)
            durations_ms.append(elapsed_ms)

    return {
        "model": f"Local random-weight BERT fixture (seed {SEED})",
        "hardware": platform.processor() or platform.machine(),
        "pytorch": torch.__version__,
        "transformers": initial["transformers_version"],
        "device": "CPU",
        "float_format": "float32",
        "thread_count": torch.get_num_threads(),
        "transport": "FastAPI TestClient, local in-process",
        "batch_texts": len(request["input"]),
        "embedding_dimensions": DIMENSIONS,
        "normalized_vector_norms": [round(norm, 6) for norm in norms],
        "prompt_tokens": result["usage"]["prompt_tokens"],
        "base64_bytes_at_16_dimensions": encoded_bytes,
        "cold_request_ms": round(cold_ms, 2),
        "warm_request_count": len(durations_ms),
        "warm_request_median_ms": round(statistics.median(durations_ms), 2),
        "warm_request_p95_ms": round(
            statistics.quantiles(durations_ms, n=20, method="inclusive")[-1], 2,
        ),
        "negative_checks": {name: status for name, _, _, status, _ in cases},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, required=True, help="Project notebook path")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    parser.add_argument("--runs", type=int, default=15, help="Number of warm requests (minimum 2)")
    parser.add_argument("--threads", type=int, default=2, help="Number of PyTorch CPU threads")
    args = parser.parse_args()
    if args.runs < 2 or args.threads < 1:
        parser.error("--runs must be at least 2 and --threads at least 1.")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    source = extract_service(args.notebook)
    with tempfile.TemporaryDirectory(prefix="gateway-hf-cpu-") as folder:
        result = check_backend(source, Path(folder), args.runs, args.threads)
    serialized = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
