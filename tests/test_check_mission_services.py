"""Read-only acceptance check against isolated synthetic same-origin responses."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from scripts.check_mission_services import SESSIONS, main

SESSION = "12345678-abcd-1234-1234-123456789012"
TELEMETRY = "00000000-9876-5432-4321-123456789012"
CURRENT = SESSIONS + "current"
OBS = SESSIONS + SESSION + "/observations?limit=60"
SNAPS = "jobs/JOB-example/r21/snapshots"
DETAIL = SNAPS + "/" + "b" * 64


@pytest.fixture
def site(monkeypatch):
    ids = {"live_session_id": SESSION, "telemetry_session_id": TELEMETRY}
    binding = {"episode_id": TELEMETRY.replace("-", ""), "window_index": 1, "start_s": 512, "end_s": 1534}
    formal = {"detected": False, "fault_candidate_ids": []}
    item = {"binding": binding, "snapshot_sha256": "b" * 64, "formal_decision": formal}
    data = {
        "analysis-engines": {"engines": [{"engine_id": "sensitive-config", "kind": "llm", "available": True}]},
        "diagnosis-plugins": {"profile": "R21", "slots": [
            {"id": stage, "name": stage, "default": "a", "options": [{"id": "a", "name": "n", "version": "1"}]}
            for stage in ("source", "diagnosis", "knowledge", "analysis")
        ]},
        CURRENT: {**ids, "status": "running", "rate": 10, "completed_windows": 2, "accepted_samples": 768,
                  "windows": [{"window_index": 0, "end_s": 1022, "snapshot_sha256": "a" * 64, "job_id": "JOB-start"},
                              {"window_index": 1, "end_s": 1534, "snapshot_sha256": "b" * 64, "job_id": "JOB-example",
                               "formal_decision": formal.copy()}]},
        OBS: {**ids, "sample_interval_s": 2, "channels": [{"key": "demo", "label": "电流"}],
              "samples": [{"seq": 767, "time_s": 1534, "values": {"demo": 0}}]},
        SNAPS: {"snapshots": [item]},
        DETAIL: {**item, "binding": binding.copy(), "formal_decision": formal.copy()},
    }
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            path = self.path.removeprefix("/v1/platform/")
            calls.append((path, self.headers.get("Authorization")))
            value = data.get(path, 404)
            code = value if isinstance(value, int) else 200
            self.send_response(code)
            if code == 302:
                self.send_header("Location", "/should-not-be-followed")
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if code != 204:
                self.wfile.write(json.dumps(value if code == 200 else "sensitive-error").encode())

    monkeypatch.setenv("TEST_MISSION_TOKEN", "sensitive-token")
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
        thread.start()
        yield ["--origin", f"http://127.0.0.1:{server.server_port}", "--token-env", "TEST_MISSION_TOKEN"], data, calls
        server.shutdown()
        thread.join(2)


def test_checks_latest_window_over_http_without_printing_data(site, capsys):
    args, data, calls = site
    assert main(args) == 0
    assert calls == [(name, "Bearer sensitive-token") for name in data]
    assert set(json.loads(capsys.readouterr().out).values()) == {"PASS"}


@pytest.mark.parametrize("no_session", [None, 204])
def test_missing_extensions_and_inactive_models_are_not_passes(site, capsys, no_session):
    args, data, calls = site
    data["analysis-engines"]["engines"][0]["available"] = False
    del data["diagnosis-plugins"]
    data[CURRENT] = no_session
    assert main(args) == 2
    assert json.loads(capsys.readouterr().out) == {
        "model_catalog": "NO_AVAILABLE_LLM", "plugin_catalog": "NOT_INSTALLED", "live_session": "NO_SESSION",
        "telemetry": "SKIPPED", "snapshot": "SKIPPED",
    }
    assert len(calls) == 3


def test_no_window_and_missing_samples(site, capsys):
    args, data, calls = site
    data[CURRENT].update(completed_windows=0, windows=[])
    data[OBS]["samples"][0]["values"]["demo"] = None
    assert main(args) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["snapshot"] == "NO_WINDOW" and result["telemetry"] == "NO_READINGS"
    assert len(calls) == 4


@pytest.mark.parametrize("change", [
    lambda d: d[DETAIL]["binding"].update(episode_id="other"),
    lambda d: d[DETAIL]["binding"].update(end_s=99),
    lambda d: d[SNAPS]["snapshots"].append(d[DETAIL]),
    lambda d: d[DETAIL]["formal_decision"].update(detected=0),
    lambda d: d[CURRENT]["windows"][1]["formal_decision"].update(detected=True),
    lambda d: d[CURRENT]["windows"][1].update(job_id="../sensitive-path"),
    lambda d: d[DETAIL].update(snapshot_sha256="e" * 64),
    lambda d: d[SNAPS].update(job_id="other"),
])
def test_snapshot_identity_and_decision_must_match(site, capsys, change):
    args, data, calls = site
    change(data)
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["snapshot"] == "FAIL_CONTRACT"
    assert all("sensitive-path" not in path for path, _ in calls)


def test_rejects_invalid_types_and_cross_session_observations(site, capsys):
    args, data, _ = site
    data["analysis-engines"]["engines"][0]["available"] = "false"
    data["diagnosis-plugins"]["slots"][0]["default"] = "unknown"
    data[OBS]["telemetry_session_id"] = "another"
    assert main(args) == 1
    output = json.loads(capsys.readouterr().out)
    for key in ("model_catalog", "plugin_catalog", "telemetry"):
        assert output[key] == "FAIL_CONTRACT"


def test_no_redirect_and_no_secret_disclosure(site, capsys):
    args, data, calls = site
    data["diagnosis-plugins"] = 302
    data[CURRENT] = 403
    assert main(args) == 1
    output = capsys.readouterr().out
    assert "FAIL_HTTP_302" in output and "FAIL_HTTP_403" in output
    assert "sensitive" not in output and len(calls) == 3


@pytest.mark.parametrize("origin", ["http://127.0.0.1/path", "https://user:sensitive@localhost", "http://test.invalid"])
def test_no_request_with_invalid_origin_or_unsafe_token_transport(origin, monkeypatch, capsys):
    monkeypatch.setenv("TEST_MISSION_TOKEN", "sensitive-token")
    assert main(["--origin", origin, "--token-env", "TEST_MISSION_TOKEN"]) == 1
    assert json.loads(capsys.readouterr().out) == {"configuration": "FAIL_ORIGIN_OR_TOKEN"}
