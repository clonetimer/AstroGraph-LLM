"""Project, report and planner integration on local HTTP. The model is a loopback test server."""
import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect

from tests.ui.test_mission_model_http import model_messages
from tests.ui.test_mission_modes import capture, desktop, server
from tests.ui.test_mission_workspace import new_project, run_demo


def start(page, server):
    page.set_default_timeout(10000)
    page.goto(server + "/platform/mission", wait_until="networkidle")
    new_project(page, "姿控分系统 · 反作用轮异常复核")
    page.locator("#command-first-create").click()
    return run_demo(page, 0)


def project(page, server):
    return page.request.get(server + "/v1/platform/mission/spaces").json()["spaces"][0]


def save_plan(page):
    with page.expect_response(lambda r: r.request.method == "PUT" and "mission/spaces/" in r.url) as response:
        page.get_by_role("button", name="保存计划", exact=True).click()
    assert response.value.ok
    expect(page.locator(".mw-actions")).not_to_have_count(0)
    expect(page.locator(".mw-notice")).to_contain_text("已保存")


def test_planning_review_then_selective_adoption_and_source_roundtrip(model_messages, desktop, server):
    page = desktop
    job = start(page, server)
    page.locator('[data-route="workflow"]').click()
    goal = "反作用轮电流升高与温度上升是否相关？需要补充哪些证据？"
    page.locator("#mw-goal").fill(goal)
    page.locator("[data-plan-model]").click()
    expect(page.locator("[data-mp-job]")).to_have_value(job)
    source = page.locator('.mp-dialog input[aria-label^="选择证据 L"]')
    ids = []
    for n in range(2):
        source.nth(n).check()
        ids.append(source.nth(n).get_attribute("aria-label").split()[-1])
    page.locator("[data-mp-preview]").click()
    expect(page.locator("[data-mp-send]")).to_be_enabled()
    assert not model_messages
    capture(page, "planning-preview")
    with page.expect_request("**/mission-plan") as request:
        page.locator("[data-mp-send]").click()
    expect(page.locator("[data-mp-step]")).to_have_count(3, timeout=15000)
    assert request.value.headers.get("if-match")
    assert len(model_messages) == 1 and model_messages[0]["goal"] == goal
    assert [r["evidence_id"] for r in model_messages[0]["evidence"]] == ids
    assert project(page, server)["workflow"] is None
    page.locator("[data-mp-all]").click()
    page.locator("[data-mp-step]").last.uncheck()
    capture(page, "planning-review")
    page.locator("[data-mp-apply]").click()
    expect(page.locator("[data-step]")).to_have_count(2)
    assert project(page, server)["workflow"] is None
    save_plan(page)
    saved = project(page, server)
    assert not saved["runs"]
    assert saved["workflow"]["steps"][0]["basis"]["evidence_ids"] == ids
    page.reload(wait_until="networkidle")
    page.locator(".mw-basis summary").first.click()
    expect(page.locator(".mw-basis").first).to_contain_text("采样时间和工况")
    page.locator(".mw-basis button").first.click()
    expect(page.locator("#chat-selected")).to_contain_text(ids[0])
    assert len(model_messages) == 1
    assert not project(page, server)["runs"]


def test_plugins_and_human_checkpoint_on_real_project(desktop, server):
    page = desktop
    job = start(page, server)
    page.locator('[data-route="registry"]').click()
    page.locator('[data-mr-adapter="report.evidence"]').click()
    page.locator("[data-mr-register]").click()
    name = "姿控报告 · 核对证据来源"
    page.locator("[data-mr-name]").fill(name)
    page.locator("[data-mr-save]").click()
    expect(page.locator("[data-mr-job]")).to_have_value(job)
    page.locator("[data-mr-run]").click()
    expect(page.locator("[data-mr-result]")).to_contain_text("运行日志")
    capture(page, "registry")
    page.locator("[data-mr-workflow]").click()
    expect(page.locator("[data-step]")).to_have_count(1)
    expect(page.locator("[data-step]")).to_contain_text(name)
    page.locator("#mw-goal").fill("检查报告证据。人工核对后查询缺口。")
    page.locator("[data-gate]").click()
    page.get_by_role("button", name="添加步骤", exact=True).click()
    page.get_by_label("步骤动作", exact=True).select_option("report.gaps")
    page.get_by_label("关联任务", exact=True).select_option(job)
    save_plan(page)
    assert project(page, server)["runs"] == []
    page.locator(".mw-batch").click()
    expect(page.locator(".mw-preview li")).to_have_count(1)
    page.get_by_role("button", name="确认执行", exact=True).click()
    expect(page.locator("[data-run]")).to_have_count(1)
    expect(page.locator(".mw-batch")).to_have_count(0)
    expect(page.locator("[data-run-one]")).to_have_count(0)
    page.locator("[data-run] summary").first.click()
    capture(page, "checkpoint")
    assert project(page, server)["runs"][0]["plugin_name"] == name
    gate = page.locator("[data-step]").nth(1).get_by_role("checkbox")
    page.once("dialog", lambda d: d.dismiss())
    gate.click()
    expect(gate).not_to_be_checked()
    page.once("dialog", lambda d: d.accept())
    gate.click()
    expect(page.locator(".mw-batch")).to_be_disabled()
    save_plan(page)
    page.locator(".mw-batch").click()
    page.get_by_role("button", name="确认执行", exact=True).click()
    expect(page.locator("[data-run]")).to_have_count(2)
    records = project(page, server)["runs"]
    assert [r["kind"] for r in records] == ["report.gaps", "report.evidence"]
    assert all(r["ok"] for r in records)
    page.locator('[data-route="registry"]').click()
    expect(page.locator("[data-mr-remove]")).to_be_disabled()
    page.locator("[data-mr-toggle]").click()
    expect(page.locator("[data-mr-run]")).to_be_disabled()
    page.locator('[data-route="workflow"]').click()
    page.locator("[data-step]").first.get_by_role("checkbox").uncheck()
    save_plan(page)
    expect(page.locator(".mw-batch")).to_be_disabled()


def test_report_collaboration_map_and_source_to_board_and_chat(desktop, server):
    page = desktop
    job = start(page, server)
    page.locator("#report-collaboration").click()
    page.locator('[data-co-group="logs"]').click()
    source = page.locator("[data-co-source]").first
    source.click()
    ref = source.get_attribute("data-co-source")
    expect(page.locator("[data-co-ask]")).to_be_visible()
    capture(page, "collaboration")
    page.set_viewport_size({"width": 390, "height": 844})
    page.locator("#theme-select").select_option("dark")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
    page.locator("[data-co-map]").scroll_into_view_if_needed()
    capture(page, "mobile-collaboration")
    page.set_viewport_size({"width": 1440, "height": 940})
    page.locator("#theme-select").select_option("light")
    with page.expect_response(lambda r: r.request.method == "PUT" and "mission/spaces/" in r.url):
        page.locator("[data-co-detail] [data-co-save]").click()
    card = project(page, server)["cards"][0]
    assert card["job_id"] == job and card["evidence_ids"] == [ref]
    page.locator("[data-co-ask]").click()
    expect(page.locator("#chat-selected")).to_contain_text(ref)
    page.locator('[data-route="board"]').click()
    expect(page.locator("[data-card-id]")).to_contain_text(ref)


def test_native_investigation_traces_are_not_material_placeholders(desktop, server):
    # Run the shipped investigation on a synthetic public telemetry case, without a model.
    from tests.test_upload_report_platform import _public_case_files

    page = desktop
    url = server + "/v1/platform/jobs"
    created = page.request.post(url, data={"task": "核查电池荷电状态变化与独立观测",
                                         "work_mode": "thinking", "analysis_engine_id": "rules"})
    assert created.ok
    job = created.json()["job_id"]
    root = url + "/" + job
    files = _public_case_files()
    files["battery-note.md"] = "电池荷电状态下降需要结合母线电压、电流和温度判断。".encode()
    for name, data in files.items():
        assert page.request.put(root + "/files/" + name, data=data, headers={"Content-Type": "application/octet-stream"}).ok
    run = page.request.post(root + "/run", timeout=90000)
    assert run.ok
    report = page.request.get(root + "/report").json()
    actual = report["agent_execution"]["executed_actions"]
    assert any(action["tool_id"] == "rag.retrieve" for action in actual)
    page.goto(server + "/platform/mission#collaboration", wait_until="networkidle")
    expect(page.locator(".co-action")).to_have_count(len(actual))
    expect(page.locator("[data-co-trace]")).to_contain_text("资料检索")
    expect(page.locator(".co-output").first).to_be_visible()
    page.locator(".co-action summary").nth(1).click()
    capture(page, "agent-trace")


def test_unlinking_a_model_only_source_requires_confirmation_and_blocks_stale_plan(model_messages, desktop, server):
    page = desktop
    job = start(page, server)
    page.reload(wait_until="networkidle")
    page.locator('[data-route="workflow"]').click()
    page.locator("#mw-goal").fill("检查电流变化")
    page.locator("[data-plan-model]").click()
    page.locator('.mp-dialog input[aria-label^="选择证据 L"]').first.check()
    page.locator("[data-mp-preview]").click()
    page.locator("[data-mp-send]").click()
    page.locator("[data-mp-step]").last.check()
    page.locator("[data-mp-apply]").click()
    save_plan(page)
    assert project(page, server)["workflow"]["steps"][0]["basis"]["job_id"] == job
    other = page.context.browser.new_page(locale="zh-CN")
    other.goto(server + "/platform/mission", wait_until="networkidle")
    other.locator("#space-toggle").click()
    other.locator("#space-body .space-row").filter(has_text="姿控分系统").click()
    other.locator('[data-route="workflow"]').click()
    other.locator("[data-plan-model]").click()
    other.locator('.mp-dialog input[aria-label^="选择证据 L"]').first.check()
    other.locator("[data-mp-preview]").click()
    page.locator('[data-route="command"]').click()
    page.locator("#space-manage").click()
    page.locator(f'#space-body input[value="{job}"]').uncheck()
    prompts = []
    page.once("dialog", lambda d: (prompts.append(d.message), d.dismiss()))
    page.get_by_role("button", name="保存项目", exact=True).click()
    assert prompts and "建议依据" in prompts[0]
    assert job in project(page, server)["job_ids"]
    page.once("dialog", lambda d: d.accept())
    page.get_by_role("button", name="保存项目", exact=True).click()
    expect(page.locator("#command-first-run")).to_be_visible()
    assert "basis" not in project(page, server)["workflow"]["steps"][0]
    other.locator("[data-mp-send]").click()
    expect(other.locator(".mp-dialog [role=alert]")).to_contain_text("刷新")
    assert len(model_messages) == 1
    other.close()
