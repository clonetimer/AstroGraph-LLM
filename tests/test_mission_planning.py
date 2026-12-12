"""Third-stage planning shares the report-chat test platform, without a remote provider."""
from __future__ import annotations

import hashlib
import json

import pytest

from astrograph.integrations import bounded_http
from astrograph.integrations.execution_budget import ExecutionDeadlineExceeded
from tests.test_report_chat import JOB, SECRET, auth, completion, platform

PATH = f"/v1/platform/jobs/{JOB}/mission-plan"
BODY = {"engine_id": "auto", "goal": "核查异常前后的工况", "evidence_ids": ["R1-0002", "L1-0001"]}
CHECK = {"title": "对照工况", "kind": "manual", "keyword": "", "reason": "核对 L1-0001 的记录时间。",
         "evidence_ids": ["L1-0001"]}
SEARCH = {"title": "查阅图谱", "kind": "graph.search", "keyword": "反作用轮",
          "reason": "参考资料中缺少型号信息。", "evidence_ids": ["R1-0002"]}


def test_planning_only_uses_reviewed_excerpts_and_returns_a_draft(platform, monkeypatch, tmp_path):
    client, _ = platform
    root = tmp_path / JOB
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    calls = []
    steps = [CHECK, SEARCH, *[{**CHECK, "kind": kind} for kind in (
        "report", "assistant", "job.diagnostics", "review.status"
    )]]

    def capture(url, **kwargs):
        calls.append((url, kwargs))
        return completion({"steps": steps})

    monkeypatch.setattr(bounded_http, "request_json", capture)
    reply = client.post(PATH, headers={**auth("operator"), "Origin": "http://testserver"}, json=BODY)
    assert reply.status_code == 200, reply.text
    assert reply.headers["Cache-Control"] == "no-store"
    assert reply.json() == {"job_id": JOB, "engine_id": "auto", "steps": steps}
    assert len(calls) == 1
    url, request = calls[0]
    assert url == "http://127.0.0.1:1/v1/chat/completions"
    assert request["timeout_s"] <= 60 and request["max_response_bytes"] <= 131072
    wire = request["payload"]
    assert wire["model"] == "local-test-model" and "tools" not in wire
    sent = json.loads(wire["messages"][-1]["content"])["payload"]
    assert set(sent) == {"goal", "instructions", "evidence"}
    assert sent["goal"] == BODY["goal"]
    assert sent["evidence"] == [
        {"evidence_id": "R1-0002", "excerpt": "待核查的现象"},
        {"evidence_id": "L1-0001", "excerpt": "原" * 420},
    ]
    for forbidden in (JOB, "do-not-send", "private-", SECRET):
        assert forbidden not in json.dumps(wire)
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_preview_digest_binds_order_and_exact_unicode_excerpts(platform, monkeypatch, tmp_path):
    client, calls = platform
    document = tmp_path / JOB / "output" / "report.json"
    report = json.loads(document.read_text())
    evidence = report["analysis"]["result_log_review"]["evidence"]
    quotes = [["R1-0002", '温度 "℃"\n变化 🛰'], ["L1-0001", "原" * 420]]
    evidence[1]["excerpt"] = "  " + quotes[0][1] + "  "
    document.write_text(json.dumps(report))
    digest = hashlib.sha256(json.dumps(quotes, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    headers = {**auth("admin"), "If-Match": '"' + digest + '"'}

    def capture(url, **kwargs):
        calls.append(json.loads(kwargs["payload"]["messages"][-1]["content"])["payload"])
        return completion({"steps": [CHECK]})

    monkeypatch.setattr(bounded_http, "request_json", capture)
    assert client.post(PATH, headers=headers, json=BODY).status_code == 200
    assert calls[0]["evidence"] == [{"evidence_id": key, "excerpt": excerpt} for key, excerpt in quotes]
    reversed_body = {**BODY, "evidence_ids": BODY["evidence_ids"][::-1]}
    assert client.post(PATH, headers=headers, json=reversed_body).status_code == 412
    evidence[0]["excerpt"] = "预览以后才替换的资料"
    document.write_text(json.dumps(report))
    reply = client.post(PATH, headers=headers, json=BODY)
    assert reply.status_code == 412 and evidence[0]["excerpt"] not in reply.text
    assert len(calls) == 1


def test_planning_requires_operator_and_same_origin(platform):
    client, calls = platform
    assert client.post(PATH, json=BODY).status_code == 401
    for headers in (auth("viewer"), auth("reviewer"),
                    {**auth("admin"), "Origin": "https://example.org"},
                    {**auth("operator"), "Sec-Fetch-Site": "same-site"}):
        assert client.post(PATH, headers=headers, json=BODY).status_code == 403
    assert not calls


def test_invalid_planning_inputs_are_private_and_cannot_pick_external_services(platform):
    client, calls = platform
    for change in [
        {"api_key": SECRET}, {"base_url": "https://example.org"}, {"engine_id": "rules"},
        {"goal": " "}, {"goal": "查" * 701}, {"previous_questions": []}, {"execute": True},
        {"evidence_ids": []}, {"evidence_ids": ["L1-0001"] * 2}, {"evidence_ids": ["R1-0005"]},
        {"evidence_ids": ["L1-0004"]}, {"evidence_ids": ["missing"]}, {"evidence_ids": ["A"] * 7},
    ]:
        reply = client.post(PATH, json={**BODY, **change}, headers=auth("operator"))
        assert reply.status_code == 422 and SECRET not in reply.text and BODY["goal"] not in reply.text
        assert reply.headers["Cache-Control"] == "no-store"
    stale = client.post(PATH, json={**BODY, "engine_id": "llm:removed"}, headers=auth("admin"))
    assert stale.status_code == 503
    assert not calls


def test_wrong_task_status_or_artifact_never_reaches_planner(platform, tmp_path):
    client, calls = platform
    document = tmp_path / JOB / "output" / "report.json"
    original = json.loads(document.read_text())
    for key, value, status in (("job_id", "wrong", 409), ("status", "RUNNING", 409),
                               ("artifact_kind", "R21_NATIVE_SNAPSHOT", 422)):
        document.write_text(json.dumps({**original, key: value}))
        assert client.post(PATH, json=BODY, headers=auth("operator")).status_code == status
    assert client.post(PATH.replace(JOB, "unknown"), json=BODY, headers=auth("operator")).status_code == 404
    assert not calls


def test_reject_entire_plan_on_unknown_action_bad_keyword_or_invalid_citation(platform, monkeypatch):
    client, _ = platform
    bad_steps = [
        {"kind": "job.start"}, {"job_id": JOB}, {"endpoint": "/run"}, {"done": True},
        {"title": " "}, {"title": "测" * 101}, {"reason": ""}, {"reason": "测" * 301},
        {"keyword": "意外参数"}, {"kind": "graph.search", "keyword": " "},
        {"kind": "graph.search", "keyword": "测" * 101},
        {"evidence_ids": []}, {"evidence_ids": ["L1-0001"] * 2}, {"evidence_ids": ["D1-0003"]},
        {"title": "没有选取 D1-0003"}, {"reason": "没有逐步列出 R1-0002"},
        {"title": "核查 MLOG-00001"}, {"reason": "核查 PUBLIC-EVID-0031"},
        {"kind": "graph.search", "keyword": "D1-0003"},
        {"title": SECRET}, {"reason": "http://127.0.0.1:1/v1"},
        {"kind": "graph.search", "keyword": SECRET},
    ]
    for steps in [[], [CHECK] * 9, *[[SEARCH, {**CHECK, **change}] for change in bad_steps]]:
        monkeypatch.setattr(bounded_http, "request_json", lambda *args, **kwargs: completion({"steps": steps}))
        reply = client.post(PATH, json=BODY, headers=auth("admin"))
        assert reply.status_code == 502, steps
        assert SECRET not in reply.text and SEARCH["title"] not in reply.text and "steps" not in reply.text
        assert reply.headers["Cache-Control"] == "no-store"


@pytest.mark.parametrize("error,status", [(RuntimeError, 502), (ExecutionDeadlineExceeded, 504)])
def test_provider_errors_never_leak_or_retry(platform, monkeypatch, error, status):
    client, calls = platform

    def fail(*args, **kwargs):
        calls.append(1)
        raise error(SECRET)

    monkeypatch.setattr(bounded_http, "request_json", fail)
    reply = client.post(PATH, json=BODY, headers=auth("operator"))
    assert reply.status_code == status and SECRET not in reply.text
    assert calls == [1]


def test_project_planner_cannot_send_after_unlink_or_revision_change(platform, monkeypatch):
    client, calls = platform
    url = "/v1/platform/mission/spaces"
    account = auth("operator")
    project = client.post(url, json={"name": "核查"}, headers=account).json()
    key = {"X-Mission-Project": project["id"]}
    assert client.post(PATH, json=BODY, headers=account | key).status_code == 422
    headers = account | key | {"X-Mission-Revision": "1"}
    assert client.post(PATH, json=BODY, headers=headers).status_code == 409
    assert client.post(PATH, json=BODY, headers=headers | auth("admin")).status_code == 404
    data = {k: project[k] for k in ("name", "revision", "clips", "note")}
    saved = client.put(url + "/" + project["id"], json={**data, "job_ids": [JOB]}, headers=account)
    assert saved.is_success
    assert client.post(PATH, json=BODY, headers=headers).status_code == 409
    assert not calls
    monkeypatch.setattr(bounded_http, "request_json", lambda *a, **kw: completion({"steps": [CHECK]}))
    response = client.post(PATH, json=BODY, headers=headers | {"X-Mission-Revision": "2"})
    assert response.is_success and response.json()["steps"] == [CHECK]
