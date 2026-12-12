"""No external service required. The model transport uses a loopback test double."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from fastapi.testclient import TestClient

from astrograph.api import create_app
from astrograph.integrations import bounded_http
from astrograph.integrations.execution_budget import ExecutionDeadlineExceeded


REAL_TRANSPORT = bounded_http.request_json
JOB = "JOB-" + "A" * 24
PATH = f"/v1/platform/jobs/{JOB}/report-chat"
BODY = {"engine_id": "auto", "question": "两者是否一致？", "evidence_ids": ["L1-0001", "R1-0002"],
        "previous_questions": ["手册提到什么？"]}
ANSWER = {"claims": [{"text": "日志与参考资料仍需核对。", "citation_ids": BODY["evidence_ids"]}]}
SECRET = "secret-for-local-test-only"


def auth(role):
    return {"Authorization": "Bearer " + role}


@pytest.fixture
def platform(tmp_path, monkeypatch):
    monkeypatch.setenv("ASTROGRAPH_AUTH_MODE", "bearer")
    monkeypatch.setenv("ASTROGRAPH_API_TOKENS_JSON", json.dumps({
        role: [role] for role in ("admin", "operator", "reviewer", "viewer")
    }))
    monkeypatch.setenv("ASTROGRAPH_PLATFORM_ROOT", str(tmp_path))
    monkeypatch.setenv("ASTROGRAPH_PLATFORM_LLM_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("ASTROGRAPH_PLATFORM_LLM_MODEL", "local-test-model")
    monkeypatch.setenv("ASTROGRAPH_PLATFORM_LLM_TIMEOUT_S", "120")
    monkeypatch.setenv("ASTROGRAPH_PLATFORM_LLM_MAX_TOKENS", "1200")
    monkeypatch.setenv("ASTROGRAPH_LLM_API_KEY", SECRET)
    monkeypatch.delenv("ASTROGRAPH_PLATFORM_LLM_ACTIVE_PROFILE_ID", raising=False)
    report = {
        "job_id": JOB, "artifact_kind": "RESULT_LOG_REVIEW", "status": "SUCCEEDED",
        "task": "do-not-send-task",
        "analysis": {"result_log_review": {"evidence": [
            {"evidence_id": "L1-0001", "excerpt": "原" * 420 + "do-not-send-tail", "filename": "private-log"},
            {"evidence_id": "R1-0002", "excerpt": "待核查的现象", "locator": "private-location"},
            {"evidence_id": "D1-0003", "excerpt": "do-not-send-unselected"},
            {"evidence_id": "L1-0004", "excerpt": " "},
            {"evidence_id": "R1-0005", "excerpt": "ambiguous-a"},
            {"evidence_id": "R1-0005", "excerpt": "ambiguous-b"},
        ]}},
    }
    output = tmp_path / JOB / "output"
    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (output.parent / "job.json").write_text(json.dumps({
        "job_id": JOB, "status": "SUCCEEDED", "report_json": "output/report.json",
    }), encoding="utf-8")
    calls = []

    def capture(url, **kwargs):
        calls.append((url, kwargs))
        return completion(ANSWER)

    monkeypatch.setattr(bounded_http, "request_json", capture)
    with TestClient(create_app()) as client:
        yield client, calls


def completion(document):
    return {"choices": [{"message": {"content": json.dumps(document)}, "finish_reason": "stop"}]}


def test_loopback_model_receives_only_selected_excerpts(monkeypatch, platform, tmp_path):
    client, _ = platform
    wire = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            wire.append((self.path, self.headers["Authorization"],
                         json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            data = json.dumps(completion(ANSWER)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    root = tmp_path / JOB
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv("ASTROGRAPH_PLATFORM_LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setattr(bounded_http, "request_json", REAL_TRANSPORT)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            reply = client.post(PATH, headers={**auth("operator"), "Origin": "http://testserver"}, json=BODY)
        finally:
            server.shutdown()
            thread.join(timeout=3)
    assert reply.status_code == 200, reply.text
    assert reply.headers["Cache-Control"] == "no-store"
    assert reply.json() == {"job_id": JOB, "engine_id": "auto", **ANSWER}
    assert len(wire) == 1
    path, header, request = wire[0]
    assert path == "/v1/chat/completions" and header == "Bearer " + SECRET
    assert request["model"] == "local-test-model" and "tools" not in request
    sent = json.loads(request["messages"][-1]["content"])["payload"]
    assert sent["question"] == BODY["question"]
    assert sent["previous_questions"] == BODY["previous_questions"]
    assert sent["evidence"] == [
        {"evidence_id": "L1-0001", "excerpt": "原" * 420},
        {"evidence_id": "R1-0002", "excerpt": "待核查的现象"},
    ]
    for forbidden in (JOB, "do-not-send", "private-", SECRET):
        assert forbidden not in json.dumps(request)
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_unauthorized_or_cross_origin_questions_never_reach_model(platform):
    client, calls = platform
    assert client.post(PATH, json=BODY).status_code == 401
    for headers in (auth("viewer"), auth("reviewer"),
                    {**auth("admin"), "Origin": "https://other.example"},
                    {**auth("operator"), "Sec-Fetch-Site": "same-site"}):
        assert client.post(PATH, headers=headers, json=BODY).status_code == 403
    assert not calls


def test_reject_extra_fields_stale_models_invalid_selection_and_size(platform):
    client, calls = platform
    for updates in [
        {"api_key": SECRET}, {"base_url": "https://other.example"}, {"engine_id": "rules"},
        {"question": " "}, {"question": "测" * 701}, {"previous_questions": ["问"] * 4},
        {"evidence_ids": []}, {"evidence_ids": ["L1-0001"] * 2}, {"evidence_ids": ["R1-0005"]},
        {"evidence_ids": ["L1-0004"]}, {"evidence_ids": ["missing"]}, {"evidence_ids": ["A"] * 7},
    ]:
        r = client.post(PATH, json={**BODY, **updates}, headers=auth("operator"))
        assert r.status_code == 422 and SECRET not in r.text and BODY["question"] not in r.text
    stale = client.post(PATH, json={**BODY, "engine_id": "llm:absent"}, headers=auth("admin"))
    assert stale.status_code == 503
    assert not calls


def test_only_job_bound_complete_material_reports(platform, tmp_path):
    client, calls = platform
    for key, value, code in (("job_id", "other", 409), ("status", "RUNNING", 409),
                             ("artifact_kind", "R21_NATIVE_SNAPSHOT", 422)):
        document = tmp_path / JOB / "output" / "report.json"
        original = document.read_text()
        document.write_text(json.dumps({**json.loads(original), key: value}))
        assert client.post(PATH, json=BODY, headers=auth("operator")).status_code == code
        document.write_text(original)
    (tmp_path / JOB / "job.json").write_text('{"status":"RUNNING"}')
    assert client.post(PATH, json=BODY, headers=auth("operator")).status_code == 409
    assert client.post(PATH.replace(JOB, "unknown"), json=BODY, headers=auth("operator")).status_code == 404
    assert not calls


def test_only_cited_claims_and_sanitized_errors(platform, monkeypatch):
    client, _ = platform
    for claim in [
        {"text": "缺引文", "citation_ids": []},
        {"text": "未选取", "citation_ids": ["D1-0003"]},
        {"text": "伪造 D2-9999", "citation_ids": BODY["evidence_ids"]},
        {"text": SECRET, "citation_ids": BODY["evidence_ids"]},
        {"text": "包含操作", "citation_ids": BODY["evidence_ids"], "command": "not allowed"},
    ]:
        monkeypatch.setattr(bounded_http, "request_json", lambda *a, **kw: completion({"claims": [claim]}))
        reply = client.post(PATH, json=BODY, headers=auth("operator"))
        assert reply.status_code == 502 and SECRET not in reply.text and "claims" not in reply.text
    # This is the actual absolute deadline exception emitted by bounded_http.
    for exc, code in ((RuntimeError, 502), (ExecutionDeadlineExceeded, 504)):
        def fail(*args, **kwargs):
            raise exc(SECRET)

        monkeypatch.setattr(bounded_http, "request_json", fail)
        reply = client.post(PATH, json=BODY, headers=auth("operator"))
        assert reply.status_code == code and SECRET not in reply.text


def test_saved_profile_requires_validation_and_has_its_own_credentials(platform):
    client, calls = platform
    client.get("/v1/platform/analysis-engines", headers=auth("admin"))
    store = client.app.state.platform_state_repository
    config = {"base_url": "http://127.0.0.1:2/v1", "model": "second-model"}
    fields = {"service_kind": "llm", "name": "second", "config": config}
    profile = store.save_service_profile(**fields, validation_status="FAILED")
    body = {**BODY, "engine_id": "llm:" + profile["profile_id"]}
    assert client.post(PATH, json=body, headers=auth("admin")).status_code == 503
    assert not calls
    store.save_service_profile(**fields, validation_status="PASS")
    assert client.post(PATH, json=body, headers=auth("admin")).status_code == 200
    assert len(calls) == 1
    url, request = calls[0]
    assert url == config["base_url"] + "/chat/completions"
    assert request["payload"]["model"] == "second-model"
    assert SECRET not in request["headers"]["Authorization"]
    assert request["timeout_s"] <= 60 and request["max_response_bytes"] <= 131072
