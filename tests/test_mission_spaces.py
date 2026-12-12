"""Mission projects are personal organization, separate from the shared job store."""
from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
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
    # Baseline PUT shape used by clients released before plans and cards.
    return {key: space[key] for key in ("name", "note", "revision", "job_ids", "clips")} | changes


def clip(job_id):
    return {
        "id": str(uuid4()), "job_id": job_id, "source": "报告检索",
        "question": "有什么证据？", "answer": "还需复核。", "evidence_ids": ["E-1", "E-2"],
    }


def project_content(job_id):
    step = {
        "id": "step-1", "kind": "job.diagnostics", "title": "核查任务状态",
        "job_id": job_id, "keyword": "", "done": False,
    }
    card = {
        "id": "card-1", "title": "温控故障线索", "body": "需要独立核验。",
        "kind": "hypothesis", "lane": "checking", "pinned": True,
        "job_id": job_id, "evidence_ids": ["E-1"] if job_id else [],
    }
    run = {
        "id": "run-1", "step_id": step["id"], "kind": step["kind"], "job_id": job_id,
        "keyword": "", "ok": True, "summary": "待确认", "at": "2026-10-10T01:02:03Z",
    }
    return {"workflow": {"goal": "核查温控异常", "steps": [step]}, "cards": [card], "runs": [run]}


def test_old_rows_and_legacy_put_keep_plan_cards_and_run_history(tmp_path):
    empty = {"workflow": None, "cards": [], "runs": []}
    with TestClient(create_app()) as client:
        space = new_space(client)
        assert all(space[key] == value for key, value in empty.items())
        url = f"{SPACES}/{space['id']}"
        job = client.post(JOBS, json={"task": "核查历史异常"}).json()["job_id"]
    # Simulate a database written by the previous release, before these fields existed.
    old = {key: value for key, value in space.items() if key not in empty}
    with closing(sqlite3.connect(tmp_path / "mission_spaces.sqlite3")) as db, db:
        db.execute("UPDATE spaces SET payload=? WHERE id=?", (json.dumps(old), space["id"]))

    with TestClient(create_app()) as client:
        assert client.get(SPACES).json()["spaces"] == [space]
        content = project_content(job)
        body = payload(space, job_ids=[job], **content)
        saved = client.put(url, json=body).json()
        assert saved["revision"] == 2
        assert client.put(url, json=body).status_code == 409
        legacy = client.put(url, json=payload(saved, note="补充说明")).json()
        assert legacy["revision"] == 3 and legacy["note"] == "补充说明"
        assert all(legacy[key] == value for key, value in content.items())
        # Each hidden field independently prevents a lossy detach.
        for omitted in empty:
            clear_others = {key: value for key, value in empty.items() if key != omitted}
            conflict = client.put(url, json=payload(legacy, job_ids=[], **clear_others))
            assert conflict.status_code == 409
        assert client.get(SPACES).json()["spaces"] == [legacy]

    with TestClient(create_app()) as client:
        assert client.get(SPACES).json()["spaces"] == [legacy]
        cleared = client.put(url, json=payload(legacy, job_ids=[], **empty)).json()
        assert cleared["revision"] == 4 and cleared["job_ids"] == []
        assert all(cleared[key] == value for key, value in empty.items())
        assert client.get(f"{JOBS}/{job}").is_success


def test_workflow_drafts_allow_blank_inputs_and_repeated_runs_after_removing_steps():
    with TestClient(create_app()) as client:
        space = new_space(client)
        url = f"{SPACES}/{space['id']}"
        content = project_content("")
        steps = content["workflow"]["steps"]
        kinds = ["manual", "graph.search", "review.status", "report", "assistant", "canvas", "upload"]
        steps.extend({**steps[0], "id": str(uuid4()), "kind": kind} for kind in kinds)
        runs = content["runs"]
        runs.append({**runs[0], "id": "run-2", "ok": False})
        runs.append({**runs[0], "id": "run-3", "kind": "graph.search", "step_id": "archived"})
        saved = client.put(url, json=payload(space, **content)).json()
        assert all(saved[key] == value for key, value in content.items())
        reset = client.put(url, json=payload(saved, workflow=None)).json()
        assert reset["workflow"] is None and reset["runs"] == runs and reset["cards"] == saved["cards"]


def test_project_limits_are_inclusive_and_summaries_do_not_change_the_job(tmp_path):
    with TestClient(create_app()) as client:
        space = new_space(client)
        url = f"{SPACES}/{space['id']}"
        job = client.post(JOBS, json={"task": "热控任务"}).json()["job_id"]
        original = (tmp_path / job / "job.json").read_bytes()
        data = project_content(job)
        step, card, run = data["workflow"]["steps"][0], data["cards"][0], data["runs"][0]
        step.update(title="核" * 100, keyword="查" * 100)
        card.update(title="卡" * 100, body="文" * 4000, evidence_ids=[str(i).zfill(256) for i in range(100)])
        run.update(kind="review.status", summary="评" * 2000, at="t" * 48, keyword="查" * 100)
        steps = [{**step, "id": str(i).zfill(80)} for i in range(24)]
        cards = [{**card, "id": f"card-{i}", "evidence_ids": []} for i in range(99)] + [card | {"id": "last"}]
        runs = [{**run, "id": f"run-{i}"} for i in range(40)]
        content = {"workflow": {"goal": "核" * 700, "steps": steps}, "cards": cards, "runs": runs}
        response = client.put(url, json=payload(space, job_ids=[job], **content))
        assert response.status_code == 200
        stored = client.get(SPACES).json()["spaces"][0]
        assert all(stored[key] == value for key, value in content.items())
        assert (tmp_path / job / "job.json").read_bytes() == original


def test_invalid_workflows_cards_and_runs_fail_atomically_without_echoing_private_content():
    with TestClient(create_app()) as client:
        space = new_space(client)
        url = f"{SPACES}/{space['id']}"
        job, other = [client.post(JOBS, json={"task": name}).json()["job_id"] for name in ("本项目", "其他")]
        content = project_content(job)
        flow = content["workflow"]
        step, card, run = flow["steps"][0], content["cards"][0], content["runs"][0]
        body = payload(space, job_ids=[job], **content)

        def reject(**changes):
            response = client.put(url, json=body | changes)
            assert response.status_code == 422, (changes, response.text)
            assert "private-value" not in response.text

        reject(workflow={**flow, "goal": " "})
        reject(workflow={**flow, "goal": "x" * 701})
        reject(workflow={**flow, "steps": []})
        reject(workflow={**flow, "steps": [step, step]})
        reject(workflow={**flow, "steps": [{**step, "id": str(i)} for i in range(25)]})
        reject(cards=None)
        reject(cards=[card, card])
        reject(cards=[{**card, "id": str(i)} for i in range(101)])
        reject(runs=None)
        reject(runs=[run, run])
        reject(runs=[{**run, "id": str(i)} for i in range(41)])
        for invalid in (
            {"title": " "}, {"title": "x" * 101}, {"kind": "root.cause"}, {"done": 1},
            {"id": "../bad"}, {"job_id": other}, {"keyword": "x" * 101}, {"kind": "graph.search"},
        ):
            reject(workflow={**flow, "steps": [step | invalid]})
        for invalid in (
            {"title": "x" * 101}, {"body": "private-value" * 400}, {"body": " "}, {"job_id": ""},
            {"job_id": other}, {"kind": "verdict"}, {"lane": "draft"}, {"pinned": "false"},
            {"id": "x" * 81}, {"evidence_ids": ["E-1", "E-1"]}, {"evidence_ids": [""]},
            {"evidence_ids": [str(i) for i in range(101)]}, {"diagnosis_disposition": "CONFIRMED"},
        ):
            reject(cards=[card | invalid])
        for invalid in (
            {"id": ""}, {"step_id": "../step"}, {"kind": "upload"}, {"kind": "graph.search"},
            {"job_id": other}, {"keyword": "x" * 101}, {"ok": "true"}, {"summary": " "},
            {"summary": "x" * 2001}, {"at": ""}, {"at": "x" * 49}, {"output": "private-value"},
        ):
            reject(runs=[run | invalid])
        assert client.get(SPACES).json()["spaces"] == [space]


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
        changes = (payload(space, note="旧客户端保存笔记"), payload(space, **project_content("")))
        with ThreadPoolExecutor(max_workers=2) as executor:
            responses = list(executor.map(lambda body: client.put(url, json=body), changes))
        assert sorted(r.status_code for r in responses) == [200, 409]
        winner = next(r.json() for r in responses if r.status_code == 200)
        assert winner["revision"] == 2
        assert bool(winner["note"]) != bool(winner["workflow"])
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
        space = client.put(url, headers=first, json=payload(space, **project_content(""))).json()
        assert space["cards"] and space["workflow"] and space["runs"]
        for role in ("viewer", "reviewer"):
            read = {"Authorization": f"Bearer {role}-secret"}
            assert client.get(SPACES, headers=read).json() == {"spaces": []}
            denied = client.post(SPACES, headers=read, json={"name": "x"})
            assert denied.status_code == 403 and denied.headers["cache-control"] == "no-store"
            assert client.put(url, headers=read, json=payload(space)).status_code == 403
            assert client.delete(url + "?revision=2", headers=read).status_code == 403
        assert client.get(SPACES, headers=other).json() == {"spaces": []}
        assert client.get(url + "/overview", headers=other).status_code == 404
        assert client.put(url, headers=other, json=payload(space)).status_code == 404
        assert client.delete(url + "?revision=2", headers=other).status_code == 404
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


def test_registered_plugins_are_project_scoped_and_referenced_steps_keep_their_parameters():
    with TestClient(create_app()) as client:
        a, b = new_space(client), new_space(client, "另一项目")
        root = f"{SPACES}/{a['id']}"
        plugin = {"id": uuid4().hex, "kind": "graph.search", "keyword": "飞轮", "name": "飞轮资料", "enabled": True}
        item = {**project_content("")["workflow"]["steps"][0], "kind": "graph.search",
                "keyword": "飞轮", "plugin_id": plugin["id"]}
        workflow = {"goal": "核对资料", "steps": [item]}
        saved = client.put(root, json=payload(a, plugins=[plugin])).json()
        assert saved["plugins"] == [plugin]
        assert client.get(root + "/revision").json() == {"revision": saved["revision"]}
        assert client.put(f"{SPACES}/{b['id']}", json=payload(b, workflow=workflow)).status_code == 409
        linked = client.put(root, json=payload(saved, workflow=workflow)).json()
        assert linked["workflow"] == workflow and linked["plugins"] == [plugin]
        for edit in ([], [dict(plugin, keyword="另一关键词")], [dict(plugin, kind="report.gaps", keyword="")]):
            assert client.put(root, json=payload(linked, plugins=edit)).status_code == 409
        disabled = client.put(root, json=payload(linked, plugins=[dict(plugin, enabled=False)])).json()
        assert not disabled["plugins"][0]["enabled"] and disabled["workflow"] == workflow
        assert client.put(root, json=payload(disabled, plugins=[], workflow=None)).is_success


def test_registry_rejects_external_targets_and_invalid_parameters_without_echo():
    with TestClient(create_app()) as client:
        space = new_space(client)
        root = f"{SPACES}/{space['id']}"
        plugin = {"id": uuid4().hex, "kind": "report.gaps", "keyword": "", "name": "检查缺口", "enabled": True}
        valid = [dict(plugin, id=uuid4().hex, name=f"核查-{i}") for i in range(24)]
        for bad in [
            [plugin, plugin], [plugin, dict(plugin, id=uuid4().hex)], valid + [plugin],
            [dict(plugin, url="private-marker")], [dict(plugin, kind="POST")], [dict(plugin, id="../")],
            [dict(plugin, enabled=1)], [dict(plugin, name=" ")], [dict(plugin, keyword="非空")],
            [dict(plugin, kind="graph.search")],
        ]:
            response = client.put(root, json=payload(space, plugins=bad))
            assert response.status_code == 422 and "private-marker" not in response.text
        assert client.put(root, json=payload(space, plugins=valid)).is_success
        assert client.get(root + "/revision").json() == {"revision": 2}


def test_model_step_basis_and_job_link_survive_legacy_put_and_block_silent_unlink():
    with TestClient(create_app()) as client:
        space = new_space(client)
        root = f"{SPACES}/{space['id']}"
        job = client.post(JOBS, json={"task": "核查历史异常"}).json()["job_id"]
        basis = {"job_id": job, "reason": "原文提到转速异常", "evidence_ids": ["L-0001"]}
        step = {**project_content("")["workflow"]["steps"][0], "kind": "manual", "basis": basis}
        def put_step(data):
            return client.put(root, json=payload(space, job_ids=[job], workflow={"goal": "目标", "steps": [data]}))
        for changed in (dict(basis, job_id=MISSING_JOB), dict(basis, reason=""),
                        dict(basis, evidence_ids=[]), dict(basis, evidence_ids=["L-0001", "L-0001"])):
            assert put_step(dict(step, basis=changed)).status_code == 422
        saved = put_step(step).json()
        legacy = client.put(root, json=payload(saved, note="保留模型依据")).json()
        assert legacy["workflow"]["steps"] == [step]
        assert client.put(root, json=payload(legacy, job_ids=[])).status_code == 409
