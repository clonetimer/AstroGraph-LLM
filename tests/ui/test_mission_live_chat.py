"""Live window controls and chat on the shipped static extension with synthetic responses."""

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect

from scripts.build_mission_frontend import build
from tests.ui.test_mission_modes import capture, desktop, server

A, B = ["JOB-" + letter * 24 for letter in "AB"]
LIVE = "12345678-1234-1234-1234-123456789012"
TELEMETRY = "abcdef12-1234-1234-1234-123456789012"
EPISODE = TELEMETRY.replace("-", "")
SHA_A, SHA_B = "a" * 64, "b" * 64


def launch_live(desktop, server, tmp_path, *, project=None):
    page = desktop
    target = tmp_path / "static"
    build(target, extensions=True, projects=project is not None)
    page.route(server + "/static/*", lambda r: r.fulfill(path=target / r.request.url.split("?")[0].split("/")[-1]))
    api = server + "/v1/platform/"
    if project is not None:
        spaces = api + "mission/spaces"
        page.route(spaces, lambda route: route.fulfill(json={"spaces": [project]}))
        page.route(spaces + "/test/overview", lambda route: route.fulfill(json={"recent_jobs": []}))
        page.add_init_script("history.replaceState({spaceId:'test'},'')")

        def update(route):
            assert route.request.method == "PUT"
            patch = route.request.post_data_json
            assert patch["revision"] == project["revision"]
            project.update({**patch, "revision": project["revision"] + 1})
            route.fulfill(json=project)

        page.route(spaces + "/test", update)
    base = api + "simulation/compact/live-sessions/"
    ids = {"live_session_id": LIVE, "telemetry_session_id": TELEMETRY}
    data = {**ids, "rate": 10, "status": "stopped", "accepted_samples": 768, "completed_windows": 2, "windows": []}
    page.route(base + "current", lambda r: r.fulfill(json=data))
    page.route(base + LIVE + "/observations**", lambda r: r.fulfill(json={
        **ids, "sample_interval_s": 2,
        "channels": [{"key": "demo", "label": "合成示例 · 电流", "unit": "A", "kind": "measurement"}],
        "samples": [{"seq": i, "time_s": i * 2, "values": {"demo": v}}
                    for i, v in enumerate([3.4, 3.6, 3.5, 3.8, 4.1, 4.3, 4.2, 4.1, 4.4], 759)],
    }))
    snapshots = {}
    for index, (job_id, sha) in enumerate([(A, SHA_A), (B, SHA_B)]):
        binding = {"episode_id": EPISODE, "window_index": index, "start_s": index * 512, "end_s": index * 512 + 1022}
        decision = {"detected": bool(index), "fault_candidate_ids": ["TEST-B"] if index else []}
        row = {"snapshot_sha256": sha, "binding": binding, "formal_decision": decision}
        snapshots[job_id] = row
        data["windows"].append({"window_index": index, "job_id": job_id, "snapshot_sha256": sha,
                                "end_s": binding["end_s"], "actual_model_calls": 0, "formal_decision": decision})
        root = api + "jobs/" + job_id
        page.route(root + "/report", lambda r, _request, job=job_id: r.fulfill(json={"job_id": job, "artifact_kind": "R21_NATIVE_SNAPSHOT"}))
        page.route(root + "/r21/snapshots", lambda r, _request, job=job_id: r.fulfill(json={"snapshots": [snapshots[job]]}))
        page.route(root + "/r21/snapshots/*", lambda r, _request, job=job_id: r.fulfill(json=snapshots[job]))
    calls = []
    page.on("request", lambda r: calls.append((r.method, r.url)) if r.url.startswith(api) else None)
    page.goto(server + "/static/index.html#live", wait_until="networkidle")
    expect(page.locator(".ml-windows button")).to_have_count(2)
    return page, data, snapshots, calls


@pytest.fixture
def live(desktop, server, tmp_path):
    context = launch_live(desktop, server, tmp_path)
    yield context
    assert all(method == "GET" for method, _ in context[3])


@pytest.fixture
def studio(desktop, server, tmp_path):
    project = {"name": "姿控分系统 · 遥测复核", "id": "test", "job_ids": [B], "cards": [],
               "runs": [], "clips": [], "note": "", "revision": 1}
    page, data, snapshots, calls = launch_live(desktop, server, tmp_path, project=project)
    yield page, project, snapshots, calls
    assert all(method == "GET" or (method == "PUT" and url.endswith("/mission/spaces/test")) for method, url in calls)


def test_checked_window_and_comparison_reach_chat(live):
    page, _, snapshots, _ = live
    snapshots[A]["binding"]["episode_id"] = TELEMETRY
    page.get_by_role("button", name="追问本窗").first.click()
    answer = page.locator(".message.assistant").last
    expect(answer).to_contain_text("TEST-B")
    expect(answer).to_contain_text(SHA_B)
    expect(page.locator("#chat-model")).to_be_hidden()
    page.locator('[data-mode="work"]').click()
    page.locator('[data-work="live"]').click()
    page.locator("[data-compare]").click()
    comparison = page.locator(".ml-comparison")
    for text in ["仅本窗列出 TEST-B", "本窗报警，参考窗未报警", "0 – 1022 s", "512 – 1534 s",
                 A, B, SHA_A, SHA_B, "不能据此推断因果关系"]:
        expect(comparison).to_contain_text(text)
    page.set_viewport_size({"width": 320, "height": 810})
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    page.locator("[data-primary]").select_option(SHA_A)
    expect(comparison).not_to_be_visible()
    expect(page.locator("[data-compare]")).to_be_disabled()
    page.locator("[data-reference]").select_option(SHA_B)
    page.locator("[data-compare]").click()
    expect(comparison).to_contain_text("仅参考窗列出 TEST-B")
    page.locator("[data-follow]").click()
    expect(answer).to_contain_text("仅参考窗列出 TEST-B")
    expect(answer).to_contain_text(SHA_A)
    expect(answer).to_contain_text(SHA_B)
    expect(page.locator("#chat-model")).to_be_hidden()


def test_reject_wrong_sequence_interval_decision_and_malformed_digest(live):
    page, data, snapshots, calls = live
    compare = page.locator("[data-compare]")
    alert = page.locator(".ml-diagnosis [role=alert]")
    original = snapshots[B]
    for changed in [
        {"binding": {**original["binding"], "episode_id": "different"}},
        {"binding": {**original["binding"], "end_s": 2000}},
        {"job_id": A},
        {"formal_decision": {"detected": False, "fault_candidate_ids": []}},
        {"formal_decision": {"detected": "false", "fault_candidate_ids": ["private"]}},
    ]:
        snapshots[B] = {**original, **changed}
        compare.click()
        expect(alert).to_contain_text("校验失败")
        expect(page.locator(".ml-comparison")).not_to_be_visible()
    assert not any(url.endswith("/report") for _, url in calls)
    # The single-window report entry must reject a different episode as well.
    snapshots[B] = {**original, "binding": {**original["binding"], "episode_id": "other"}}
    page.locator(".ml-windows button").first.click()
    expect(alert).to_contain_text("校验失败")
    expect(page.locator(".ml-diagnosis")).to_be_visible()
    data["windows"][1]["snapshot_sha256"] = SHA_B + "c"
    page.locator(".ml-top [data-refresh]").click()
    expect(page.locator(".ml-windows button").first).to_be_disabled()
    expect(page.locator(".ml-ask")).to_have_count(1)
    expect(compare).not_to_be_visible()


def test_late_window_cannot_reopen_chat_after_refresh(live):
    page, data, _, calls = live
    page.evaluate("""() => {
      const native=window.fetch;
      window.fetch=(url,options)=>String(url).endsWith('/r21/snapshots') ?
        new Promise(resolve=>{window.finish=()=>resolve(native(url))}) : native(url,options);
    }""")
    page.locator(".ml-ask").first.click()
    page.wait_for_function("typeof window.finish==='function'")
    data.update(telemetry_session_id="new", completed_windows=0, windows=[], accepted_samples=0)
    page.locator(".ml-top [data-refresh]").click()
    expect(page.locator(".ml-progress")).to_contain_text("已完成 0 窗")
    page.evaluate("finish()")
    page.wait_for_load_state("networkidle")
    expect(page.locator(".ml-diagnosis")).to_be_visible()
    assert not any(url.endswith(("/report", SHA_B)) for _, url in calls)


def test_inspect_by_pointer_and_keyboard_and_open_matched_window(live):
    page, _, _, _ = live
    chart = page.locator(".ml-chart")
    point = page.locator(".ml-point")
    chart.locator("svg").click()  # nearest actual sample to the centre
    expect(point).to_contain_text("1,526 s")
    expect(point).to_contain_text("4.1 A")
    expect(point).to_contain_text("窗口 1")
    expect(point.locator("[data-point-save]")).to_have_count(0)
    chart.press("ArrowRight")
    expect(point).to_contain_text("4.3 A")
    chart.press("Home")
    expect(point).to_contain_text("1,518 s")
    chart.press("End")
    expect(point).to_contain_text("1,534 s")
    chart.press("Escape")
    expect(point).to_be_hidden()
    page.set_viewport_size({"width": 320, "height": 815})
    page.locator("#theme-select").select_option("dark")
    chart.press("ArrowLeft")
    expect(point).to_contain_text("1,534 s")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    point.locator("[data-point-ask]").click()
    expect(page.locator(".message.assistant")).to_contain_text(SHA_B)


def test_verified_observation_shows_provenance_on_board(studio):
    page, project, snapshots, calls = studio
    chart = page.locator(".ml-chart")
    chart.press("End")
    chart.press("ArrowLeft")
    save = page.locator("[data-point-save]")
    expect(save).to_be_visible()
    capture(page, "telemetry-inspect")
    original = snapshots[B]
    snapshots[B] = {**original, "binding": {**original["binding"], "episode_id": "wrong"}}
    save.click()
    expect(page.locator(".ml-point")).to_contain_text("校验失败")
    assert project["cards"] == []
    snapshots[B] = original
    save.click()
    page.locator("[data-point-open]").click()
    expect(page.locator(".mb-highlight")).to_have_count(1)
    assert len([url for method, url in calls if method == "PUT"]) == 1
    card, = project["cards"]
    assert card["job_id"] == B and card["evidence_ids"] == [] and card["kind"] == "observation"
    for expected in ["demo", "合成示例 · 电流", "4.1 A", "1532 s", "766", LIVE, TELEMETRY, SHA_B]:
        assert expected in card["body"]


def test_changing_selected_sample_invalidates_delayed_snapshot(studio):
    page, project, _, calls = studio
    page.evaluate("""() => {
      const native=window.fetch;
      window.fetch=(url,options)=>String(url).endsWith('/r21/snapshots') ?
        new Promise(resolve=>{window.releaseIndex=()=>resolve(native(url))}) : native(url,options);
    }""")
    chart = page.locator(".ml-chart")
    chart.press("End")
    page.locator("[data-point-save]").click()
    page.wait_for_function("typeof window.releaseIndex==='function'")
    chart.press("ArrowLeft")
    page.evaluate("releaseIndex()")
    page.wait_for_load_state("networkidle")
    expect(page.locator(".ml-point")).to_contain_text("1,532 s")
    assert not any(method != "GET" or url.endswith(SHA_B) for method, url in calls)
    assert project["cards"] == []
