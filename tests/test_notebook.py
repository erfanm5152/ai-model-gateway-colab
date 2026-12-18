import ast
import asyncio
import ipywidgets as widgets
import json
import re
from pathlib import Path

import httpx
import pytest


NOTEBOOK = Path(__file__).resolve().parents[1] / "AI_Model_Gateway_Colab.ipynb"


def read_cell(marker):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    matches = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and marker in "".join(cell["source"])
    ]
    assert len(matches) == 1, marker
    return matches[0]


def embedded_source(source, name):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"Missing {name}")


def test_archive_does_not_store_outputs_or_widgets():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert "widgets" not in notebook["metadata"]
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            ast.parse("".join(cell["source"]))
    for name in ("HF_APP_SOURCE", "MODEL_ROUTER_APP_SOURCE", "MONITOR_SERVER_SOURCE"):
        ast.parse(embedded_source(read_cell(f"{name} ="), name))


@pytest.fixture
def configuration(tmp_path, monkeypatch):
    source = read_cell("def show_configuration_panel():")
    parsed = ast.parse(source)
    for node in parsed.body:
        if not isinstance(node, ast.Assign):
            continue
        key = node.targets[0]
        if isinstance(key, ast.Name) and key.id == "BASE_DIR":
            node.value.args[0] = ast.copy_location(ast.Constant(str(tmp_path)), node.value.args[0])
    parsed.body.pop()  # Display the panel explicitly, with a display stub.
    scope = {}
    exec(compile(parsed, str(NOTEBOOK), "exec"), scope)
    monkeypatch.delenv("MODEL_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("CLOUDFLARE_TUNNEL_TOKEN", raising=False)
    return scope


def test_defaults_are_english_local_and_single_model(configuration):
    assert configuration["MONITOR_DEFAULT_LANGUAGE"] == "en"
    assert configuration["GATEWAY_HOST"] == "127.0.0.1"
    assert not configuration["CLOUDFLARE_ENABLED"]
    router_models = configuration["VLLM_SERVICES"]
    assert [model["role"] for model in router_models if model["enabled"]] == ["embedding"]


def test_tunnel_cell_uses_the_nginx_listener_when_cloudflare_is_disabled(configuration, capsys):
    configuration["GATEWAY_PORT"] = 28015
    source = read_cell("def start_quick_tunnel(")
    exec(compile(source, "Cloudflare tunnel cell", "exec"), configuration)
    assert configuration["CLOUDFLARE_PROCESS"] is None
    assert configuration["PUBLIC_URL"] == "http://127.0.0.1:28015"
    assert "Local URL: http://127.0.0.1:28015" in capsys.readouterr().out


def test_tunnel_requires_gateway_auth_and_configuration(configuration):
    validate = configuration["_validate_configuration_state"]
    errors, _ = validate(cloudflare_enabled=True, cloudflare_mode="quick", use_api_key=False)
    assert any("authentication" in error for error in errors)
    errors, _ = validate(
        cloudflare_enabled=True, cloudflare_mode="named", cloudflare_domain="",
        cloudflare_token="", use_api_key=True, gateway_api_key="fake-unit-test-key",
    )
    assert any("tunnel token" in error for error in errors)
    assert any("public domain" in error for error in errors)
    errors, _ = validate(
        cloudflare_enabled=True, cloudflare_mode="named", cloudflare_domain="https://gateway.example",
        cloudflare_token="fake-unit-test-token", use_api_key=True, gateway_api_key="fake-unit-test-key",
    )
    assert not errors


def test_loaded_secrets_stay_out_of_widget_state(configuration):
    api_value = "fake-unit-test-api-value"
    tunnel_value = "fake-unit-test-tunnel-value"
    names = {
        "MODEL_GATEWAY_API_KEY": api_value,
        "CLOUDFLARE_TUNNEL_TOKEN": tunnel_value,
    }
    configuration["load_colab_secret"] = names.get
    configuration["_ensure_widget_runtime"] = lambda: (widgets, lambda panel: None)
    panel = configuration["show_configuration_panel"]()
    def children(widget):
        yield widget
        for child in getattr(widget, "children", ()):
            yield from children(child)
    controls = list(children(panel))
    by_label = {getattr(w, "description", ""): w for w in controls}
    by_label["Enable API-key authentication"].value = True
    by_label["Enable Cloudflare"].value = True
    by_label["Public domain"].value = "https://gateway.example"
    for button in controls:
        if isinstance(button, widgets.Button) and button.description == "Load Colab secret":
            button.click()
    by_label["Apply configuration"].click()
    assert configuration["GATEWAY_API_KEY"] == api_value
    assert configuration["CLOUDFLARE_TUNNEL_TOKEN"] == tunnel_value
    assert not any(isinstance(control, widgets.Password) for control in controls)
    state = json.dumps(widgets.Widget.get_manager_state())
    assert api_value not in state and tunnel_value not in state


def test_authenticated_nginx_configuration_is_not_printed(configuration, tmp_path, capsys):
    config_path = tmp_path / "gateway.nginx.conf"
    source = read_cell("def nginx_auth_block():")
    parsed = ast.parse(source)
    for node in parsed.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"NGINX_CONFIG_PATH", "NGINX_ENABLED_PATH"}:
                node.value.args[0] = ast.copy_location(ast.Constant(str(config_path)), node.value.args[0])
    configuration["write_model_router_config"] = lambda: {"routes": [{"prefix": "/vllm/embedding/"}]}
    configuration["USE_API_KEY"] = True
    configuration["CLOUDFLARE_ENABLED"] = True
    configuration["GATEWAY_API_KEY"] = "unit-test-key-not-a-secret"
    exec(compile(parsed, "nginx configuration cell", "exec"), configuration)
    content = config_path.read_text(encoding="utf-8")
    assert "location ^~ /vllm/embedding/" in content
    assert "unit-test-key-not-a-secret" in content
    assert "location ^~ /monitor/" not in content
    assert 'proxy_set_header X-API-Key "";' in content
    assert "unit-test-key-not-a-secret" not in capsys.readouterr().out


def test_monitor_health_and_catalog_with_default_english(tmp_path, monkeypatch):
    cfg = tmp_path / "monitor.json"
    cfg.write_text(json.dumps({
        "frontend_dist_dir": str(tmp_path / "dist"),
        "nginx_log_path": str(tmp_path / "requests.log"),
        "services": [],
        "persist_history": False,
    }), encoding="utf-8")
    monkeypatch.setenv("MONITOR_CONFIG_PATH", str(cfg))
    code = embedded_source(read_cell("MONITOR_SERVER_SOURCE ="), "MONITOR_SERVER_SOURCE")
    scope = {"__name__": "local_monitor_test"}
    exec(compile(code, "monitor server cell", "exec"), scope)
    assert scope["DEFAULT_LANGUAGE"] == "en"

    async def request_monitor():
        transport = httpx.ASGITransport(app=scope["app"])
        async with httpx.AsyncClient(transport=transport, base_url="http://monitor.test") as client:
            assert (await client.get("/monitor/healthz")).status_code == 200
            assert (await client.get("/monitor/api/catalog")).status_code == 200

    asyncio.run(request_monitor())
