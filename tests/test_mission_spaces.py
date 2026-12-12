"""Mission projects are personal organization, separate from the shared job store."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from astrograph.api import create_app

SPACES = "/v1/platform/mission/spaces"
JOBS = "/v1/platform/jobs"
MISSING_JOB = "JOB-" + "F" * 24


@pytest.fixture(autouse=True)
def platform(tmp_path, monkeypatch):
    monkeypatch.setenv("ASTROGRAPH_PLATFORM_ROOT", str(tmp_path))
    monkeypatch.setenv("ASTROGRAPH_AUTH_MODE", "local")
    monkeypatch.delenv("ASTROGRAPH_API_TOKENS_JSON", raising=False)


def new_space(client, name="  热控异常复盘  ", **kwargs):
    response = client.post(SPACES, json={"name": name}, **kwargs)
    assert response.status_code == 201, response.text
    assert response.headers["cache-control"] == "no-store"
    space = response.json()
    assert space["name"] == name.strip() and space["revision"] == 1
    return space


def payload(space, **changes):
    return {key: space[key] for key in ("name", "note", "revision", "job_ids", "clips")} | changes


def clip(job_id):
    return {
        "id": str(uuid4()), "job_id": job_id, "source": "报告检索",
        "question": "有什么证据？", "answer": "还需复核。", "evidence_ids": ["E-1", "E-2"],
    }


def test_saved_notes_survive_restart_and_deleting_a_space_preserves_job_and_other_space(tmp_path):
    with TestClient(create_app()) as client:
        first = new_space(client)
        second = new_space(client, "交接记录")
        job = client.post(JOBS, json={"task": "分析温度异常"}).json()
        job_id = job["job_id"]
        metadata = tmp_path / job_id / "job.json"
        original = metadata.read_bytes()
        url = f"{SPACES}/{first['id']}"
        body = payload(first, name="热控 01", note="待验证\n整理时间线", job_ids=[job_id], clips=[clip(job_id)])
        saved = client.put(url, json=body)
        assert saved.status_code == 200 and saved.json()["revision"] == 2
        assert payload(saved.json()) == {**body, "revision": 2}
        linked = client.put(f"{SPACES}/{second['id']}", json=payload(second, job_ids=[job_id])).json()
        assert linked["job_ids"] == [job_id]

    with TestClient(create_app()) as client:
        spaces = client.get(SPACES)
        assert spaces.headers["cache-control"] == "no-store"
        assert {s["id"]: s for s in spaces.json()["spaces"]} == {
            first["id"]: saved.json(), second["id"]: linked,
        }
        assert client.delete(f"{url}?revision=1").status_code == 409
        assert client.delete(url).status_code == 422
        assert client.delete(f"{url}?revision=2").status_code == 204
        assert client.get(url + "/overview").status_code == 404
        assert client.get(SPACES).json()["spaces"] == [linked]
        assert client.get(f"{JOBS}/{job_id}").json() == job
        assert metadata.read_bytes() == original


def test_project_overview_filters_before_global_limit_and_handles_archived_jobs(tmp_path):
    with TestClient(create_app()) as client:
        space = new_space(client)
        url = f"{SPACES}/{space['id']}"
        job = client.post(JOBS, json={"task": "复核历史异常"}).json()
        job_id = job["job_id"]
        overview = client.get("/v1/platform/overview").json()
        assert client.get(url + "/overview").json()["recent_jobs"] == []
        linked = client.put(url, json=payload(space, job_ids=[job_id])).json()
        for i in range(201):
            newer = tmp_path / f"JOB-{i:024X}"
            newer.mkdir()
            (newer / "job.json").write_text(json.dumps({
                "job_id": newer.name, "created_at": "2099-01-01", "status": "RUNNING"
            }), encoding="utf-8")
        global_jobs = client.get("/v1/platform/overview?limit=200").json()["recent_jobs"]
        assert len(global_jobs) == 200 and all(row["job_id"] != job_id for row in global_jobs)
        scoped = client.get(url + "/overview")
        assert scoped.headers["cache-control"] == "no-store"
        assert scoped.json() == {**overview, "generated_at": scoped.json()["generated_at"]}
        assert client.get(SPACES + "/invalid/overview").status_code == 404

        (tmp_path / job_id / "job.json").unlink()
        assert client.get(url + "/overview").json()["recent_jobs"] == []
        edited = client.put(url, json=payload(linked, note="原任务已归档")).json()
        detached = client.put(url, json=payload(edited, job_ids=[])).json()
        assert detached["note"] == "原任务已归档" and not detached["job_ids"]
        assert client.put(url, json=payload(detached, job_ids=[job_id])).status_code == 422


def test_concurrent_updates_detect_revision_conflict():
    with TestClient(create_app()) as client:
        space = new_space(client)
        url = f"{SPACES}/{space['id']}"
        with ThreadPoolExecutor(max_workers=2) as executor:
            responses = list(executor.map(
                lambda note: client.put(url, json=payload(space, note=note)), ("记录一", "记录二")
            ))
        assert sorted(r.status_code for r in responses) == [200, 409]
        winner = next(r.json() for r in responses if r.status_code == 200)
        assert winner["revision"] == 2
        assert client.get(SPACES).json()["spaces"] == [winner]


def test_invalid_updates_do_not_echo_private_text_or_change_project(tmp_path):
    with TestClient(create_app()) as client:
        space = new_space(client)
        url = f"{SPACES}/{space['id']}"
        job_id = client.post(JOBS, json={"task": "排查异常"}).json()["job_id"]
        item = clip(job_id)
        valid = payload(space, job_ids=[job_id], clips=[item])
        for changes in (
            {"name": " "}, {"name": "x" * 65}, {"note": "private-note" * 800},
            {"revision": True}, {"revision": "1"}, {"owner": "private-note"},
            {"job_ids": ["../JOB-bad"], "clips": []}, {"job_ids": [MISSING_JOB], "clips": []},
            {"job_ids": [job_id, job_id]}, {"job_ids": []}, {"clips": [item, item]},
            {"clips": [{**item, "job_id": MISSING_JOB}]},
            {"clips": [{**item, "evidence_ids": ["e", "e"]}]},
            {"clips": [{**item, "id": "../broken"}]}, {"clips": [{**item, "answer": " "}]},
            {"clips": [{**item, "question": "x" * 701}]}, {"clips": [{**item, "answer": "x" * 12001}]},
            {"clips": [{**item, "diagnosis_disposition": "CONFIRMED"}]},
        ):
            response = client.put(url, json=valid | changes)
            assert response.status_code == 422 and "private-note" not in response.text
            assert response.headers["cache-control"] == "no-store"
        (tmp_path / job_id / "job.json").write_text("[]", encoding="utf-8")
        assert client.put(url, json=valid).status_code == 422
        assert client.get(SPACES).json()["spaces"] == [space]


def test_bearer_tokens_with_the_same_subject_are_isolated_and_roles_apply(tmp_path, monkeypatch):
    monkeypatch.setenv("ASTROGRAPH_AUTH_MODE", "bearer")
    monkeypatch.setenv("ASTROGRAPH_API_TOKENS_JSON", json.dumps({
        "first-operator-secret": ["operator"], "other-admin-secret": ["admin"],
        "viewer-secret": ["viewer"], "reviewer-secret": ["reviewer"],
    }))
    first = {"Authorization": "Bearer first-operator-secret"}
    other = {"Authorization": "Bearer other-admin-secret"}
    with TestClient(create_app()) as client:
        anonymous = client.get(SPACES)
        assert anonymous.status_code == 401 and anonymous.headers["cache-control"] == "no-store"
        space = new_space(client, headers=first)
        url = f"{SPACES}/{space['id']}"
        for role in ("viewer", "reviewer"):
            read = {"Authorization": f"Bearer {role}-secret"}
            assert client.get(SPACES, headers=read).json() == {"spaces": []}
            denied = client.post(SPACES, headers=read, json={"name": "x"})
            assert denied.status_code == 403 and denied.headers["cache-control"] == "no-store"
            assert client.put(url, headers=read, json=payload(space)).status_code == 403
            assert client.delete(url + "?revision=1", headers=read).status_code == 403
        assert client.get(SPACES, headers=other).json() == {"spaces": []}
        assert client.get(url + "/overview", headers=other).status_code == 404
        assert client.put(url, headers=other, json=payload(space)).status_code == 404
        assert client.delete(url + "?revision=1", headers=other).status_code == 404
        assert client.get(SPACES, headers=first).json() == {"spaces": [space]}
        assert b"first-operator-secret" not in (tmp_path / "mission_spaces.sqlite3").read_bytes()


def test_accounts_persist_across_sessions_without_sharing_by_display_name(monkeypatch):
    monkeypatch.setenv("ASTROGRAPH_AUTH_MODE", "accounts")
    secret = "SelectedTestBootstrapSecret2026_123456"
    monkeypatch.setenv("ASTROGRAPH_ACCOUNT_SETUP_SECRET", secret)
    chief = {"username": "chief01", "password": "StrongPassword123!"}
    analyst = {"username": "analyst01", "password": "OperatorPassword123!"}
    with TestClient(create_app()) as client:
        def login(creds):
            token = client.post("/v1/platform/auth/login", json=creds).json()["token"]
            return {"Authorization": "Bearer " + token}

        initial = {**chief, "setup_secret": secret, "display_name": "值班员"}
        assert client.post("/v1/platform/auth/bootstrap", json=initial).status_code == 200
        admin = login(chief)
        user = {**analyst, "role": "operator", "display_name": "值班员"}
        assert client.post("/v1/platform/accounts", json=user, headers=admin).status_code == 200
        space = new_space(client, headers=admin)
        assert client.post("/v1/platform/auth/logout", headers=admin).status_code == 200
        assert client.get(SPACES, headers=login(analyst)).json() == {"spaces": []}
        assert client.get(SPACES, headers=login(chief)).json() == {"spaces": [space]}


def test_same_origin_required_for_browser_writes_and_local_modes_have_separate_shared_spaces(monkeypatch):
    for mode in ("local", "disabled"):
        monkeypatch.setenv("ASTROGRAPH_AUTH_MODE", mode)
        with TestClient(create_app()) as client:
            assert client.get(SPACES).json() == {"spaces": []}
            space = new_space(client, headers={"Origin": "http://testserver"})
            url = f"{SPACES}/{space['id']}"
            for foreign in ({"Origin": "https://other.example"}, {"Sec-Fetch-Site": "same-site"}):
                assert client.post(SPACES, headers=foreign, json={"name": "外站"}).status_code == 403
                assert client.put(url, headers=foreign, json=payload(space)).status_code == 403
                assert client.delete(url + "?revision=1", headers=foreign).status_code == 403
        with TestClient(create_app()) as client:
            assert client.get(SPACES).json() == {"spaces": [space]}


def test_project_review_queue_filters_before_truncation(tmp_path, monkeypatch):
    from tests.test_manual_report_review_workflow import new_job

    token = "space-test-review-token-123456"
    monkeypatch.setenv("ASTROGRAPH_MATERIAL_REVIEW_TOKEN", token)
    monkeypatch.setenv("ASTROGRAPH_MATERIAL_REVIEWER", "space-reviewer")
    monkeypatch.setenv("ASTROGRAPH_MATERIAL_REVIEWERS", "space-reviewer")
    _, key = new_job(tmp_path)
    with TestClient(create_app(), base_url="http://localhost") as client:
        space = new_space(client)
        assert client.put(f"{SPACES}/{space['id']}", json=payload(space, job_ids=[key])).is_success
        queue = "/v1/platform/material-knowledge/report-reviews?limit=1"
        scoped = queue + "&space_id=" + space["id"]
        assert client.get(scoped).status_code == 403
        assert client.post("/v1/platform/material-knowledge/review-session",
                           json={"credential": token}).is_success
        assert client.post(JOBS, json={"task": "另一个尚未开始的任务"}).is_success
        assert client.get(queue).json()["items"] == []
        assert [row["job_id"] for row in client.get(scoped).json()["items"]] == [key]
        assert client.get(queue + "&space_id=missing").status_code == 404
