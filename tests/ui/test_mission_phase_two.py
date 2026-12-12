"""Connected project workspace, plus an isolated stream fixture for the optional R21 host."""

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect

from scripts.build_mission_frontend import build
from tests.ui.test_mission_live_chat import live
from tests.ui.test_mission_modes import capture, desktop
from tests.ui.test_mission_real_http_20261011 import server
from tests.ui.test_mission_workspace import new_project, run_demo


def test_workflow_tool_receipts_board_and_explicit_memory(desktop, server):
    page = desktop
    page.goto(server + "/platform/mission", wait_until="networkidle")
    new_project(page, "姿控分系统 · 轮速与电流复核")
    page.locator("#command-first-create").click()
    job = run_demo(page, 0)
    page.locator("#report-ask").click()
    page.get_by_role("button", name="可能原因", exact=True).click()
    page.locator(".answer-sources button").first.click()
    page.locator("#source-to-board").click()
    expect(page.locator("#source-board-status")).to_contain_text("已加入画布")
    page.locator("#evidence-detail-close").click()
    page.locator('[data-route="command"]').click()
    question = "查询反作用轮图谱，核查任务状态与专家复核进度"
    page.locator("#space-goal").fill(question)
    page.locator("#goal-form button").click()
    page.locator("#guide-workflow").click()
    expect(page.locator("#mw-goal")).to_have_value(question)
    page.get_by_role("button", name="生成建议步骤").click()
    expect(page.locator("[data-step]")).to_have_count(6)
    page.locator("[data-step] [data-edit]").first.click()
    page.locator('[aria-label="步骤标题"]').fill("检索反作用轮相关主题")
    page.get_by_role("button", name="下移", exact=True).click()
    page.get_by_role("button", name="保存计划", exact=True).click()
    expect(page.locator(".mw-batch")).to_be_enabled()
    page.reload(wait_until="networkidle")
    expect(page.locator("[data-step]").nth(1)).to_contain_text("检索反作用轮相关主题")
    queries = []
    page.on("request", lambda req: queries.append(req.url) if any(
        req.url.endswith(suffix) for suffix in ("/diagnostics", "/public-seed", "/manual-review/status")) else None)
    page.locator(".mw-batch").click()
    expect(page.locator(".mw-preview li")).to_have_count(3)
    assert not queries
    capture(page, "workflow-confirm")
    page.get_by_role("button", name="确认执行", exact=True).click()
    expect(page.locator(".mw-preview")).to_be_hidden(timeout=20000)
    expect(page.locator("[data-run]")).to_have_count(3)
    assert [path.rsplit("/", 1)[-1] for path in queries] == ["diagnostics", "public-seed", "status"]
    data = page.request.get(server + "/v1/platform/mission/spaces").json()["spaces"][0]
    assert len(data["cards"]) == 1 and data["cards"][0]["job_id"] == job
    assert data["cards"][0]["evidence_ids"] and all(r["ok"] for r in data["runs"])
    assert sum(s["done"] for s in data["workflow"]["steps"]) == 3
    page.locator("[data-run] summary").first.click()
    capture(page, "workflow")
    with page.expect_response(lambda r: r.request.method == "PUT" and "mission/spaces/" in r.url):
        page.get_by_role("button", name="存为成果卡片").first.click()
    page.locator('[data-route="board"]').click()
    cards = page.locator("[data-card-id]")
    expect(cards).to_have_count(2)
    evidence = cards.filter(has_text="1 条引用")
    evidence.locator("[data-pin]").click()
    expect(evidence.locator("[data-pin]")).to_have_attribute("aria-pressed", "true")
    evidence.locator("[data-move]").select_option("checking")
    expect(page.locator('[data-lane="checking"] [data-card-id]')).to_have_count(1)
    page.locator("[data-new-card]").click()
    form = page.locator(".mb-dialog")
    form.locator('[name="title"]').fill("核对异常发生前后的工况")
    form.locator('[name="body"]').fill("确认时间基准、姿态模式及轮速指令，补充独立日志。")
    form.locator('[name="kind"]').select_option("check")
    form.locator('[name="lane"]').select_option("archived")
    form.locator("[data-save-card]").click()
    expect(cards).to_have_count(3)
    page.reload(wait_until="networkidle")
    expect(cards).to_have_count(3)
    expect(evidence.locator("[data-move]")).to_have_value("checking")
    capture(page, "board")
    page.set_viewport_size({"width": 390, "height": 844})
    page.locator("#theme-select").select_option("dark")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+2")
    capture(page, "mobile-board")
    page.set_viewport_size({"width": 1440, "height": 940})
    page.locator("#theme-select").select_option("light")
    page.locator('[data-route="command"]').click()
    expect(page.locator("#workflow-count")).to_have_text("3 / 6")
    expect(page.locator("#memory-count")).to_have_text("1 条置顶")
    expect(page.locator("#metric-done")).to_have_text("1")
    capture(page, "workspace")
    page.locator("#memory-resume").click()
    page.locator("#memory-locate").click()
    expect(page.locator(".mb-highlight")).to_have_count(1)
    evidence.locator("[data-ask]").click()
    expect(page.locator("#chat-job")).to_contain_text(job)
    writes = []
    page.on("request", lambda req: writes.append(req.url) if req.method != "GET" else None)
    page.locator("#chat-text").fill("这条记录能否支持报告中的候选原因？")
    page.locator("#project-memory").click()
    expect(page.locator("#memory-preview")).to_contain_text(job)
    capture(page, "memory")
    page.locator("#memory-insert").click()
    draft = page.locator("#chat-text").input_value()
    assert draft.startswith("这条记录") and "项目记录，待核验" in draft
    assert not writes
    page.locator("#workflow-return").click()
    expect(page.locator("[data-run]")).to_have_count(3)
    page.locator('[data-route="command"]').click()
    page.locator("#space-manage").click()
    page.locator('#space-body input[value="' + job + '"]').uncheck()
    prompts = []
    def accept(dialog):
        prompts.append(dialog.message)
        dialog.accept()
    page.on("dialog", accept)
    page.get_by_role("button", name="保存项目", exact=True).click()
    expect(page.locator("#command-first-run")).to_be_visible()
    assert "卡片" in prompts[0] and "调用记录" in prompts[0]
    project = page.request.get(server + "/v1/platform/mission/spaces").json()["spaces"][0]
    assert len(project["cards"]) == 1 and project["cards"][0]["kind"] == "check"
    assert [r["kind"] for r in project["runs"]] == ["graph.search"]
    assert not any(s["job_id"] for s in project["workflow"]["steps"])
    assert page.request.get(server + "/v1/platform/jobs/" + job + "/report").ok


def test_create_project_from_goal_in_static_frontend(desktop, server, tmp_path):
    page = desktop
    target = tmp_path / "projectapp"
    build(target, projects=True)
    page.route(server + "/projectapp/*", lambda r: r.fulfill(path=target / r.request.url.split("?")[0].split("/")[-1]))
    page.goto(server + "/projectapp/index.html", wait_until="networkidle")
    question = "上传遥测材料并核对预检结果"
    page.locator("#space-goal").fill(question)
    page.locator("#goal-form button").click()
    page.locator("#guide-workflow").click()
    page.locator("#space-name").fill("遥测复核")
    page.get_by_role("button", name="创建项目", exact=True).click()
    expect(page.locator("#mw-goal")).to_have_value(question)
    page.get_by_role("button", name="生成建议步骤").click()
    page.get_by_role("button", name="保存计划", exact=True).click()
    expect(page.locator("#workflow-count")).to_contain_text("0 / ")
    page.reload(wait_until="networkidle")
    expect(page.locator("#mw-goal")).to_have_value(question)
    expect(page.locator("[data-step]").first).to_contain_text("准备诊断结果")
    project = page.request.get(server + "/v1/platform/mission/spaces").json()["spaces"][0]
    assert project["runs"] == [] and project["job_ids"] == [] and project["workflow"]["goal"] == question


def test_compare_simulation_windows_in_chat_and_restore_exact_window(live):
    page, data, _, calls = live
    windows = data["windows"]
    page.set_viewport_size({"width": 1440, "height": 1150})
    page.locator("[data-compare]").click()
    expect(page.locator(".ml-comparison")).to_contain_text("TEST-B")
    capture(page, "window-pair")
    calls.clear()
    page.locator("[data-follow]").click()
    expect(page.locator("#chat-target")).to_contain_text("对照窗口 0")
    expect(page.locator(".message.assistant")).to_contain_text("检测结果不同")
    expect(page.locator(".message.assistant")).to_contain_text("TEST-B")
    expect(page.locator("#chat-engine")).to_be_hidden()
    # One fresh directory and one detail read per selected window. No double read on chat entry.
    assert len([url for _, url in calls if "/r21/snapshots" in url]) == 4
    capture(page, "window-chat")
    page.reload(wait_until="networkidle")
    expect(page.locator("#chat-target")).to_contain_text("窗口 1")
    expect(page.locator("#chat-comparison")).to_be_hidden()
    page.locator("#chat-text").fill("对比两个窗口")
    page.locator("#chat-form .send-btn").click()
    expect(page.locator(".message.assistant").last).to_contain_text("尚未选择参考窗")
    page.locator("#back-to-live").click()
    page.locator(".ml-ask").last.click()
    expect(page.locator("#chat-job")).to_contain_text(windows[0]["job_id"])
    expect(page.locator(".message.assistant")).to_contain_text("未报警")


def test_cancelling_task_switch_keeps_original_chat_and_plan_drafts(desktop, server):
    page = desktop
    page.goto(server + "/platform/mission", wait_until="networkidle")
    new_project(page, "取消切换")
    page.locator("#command-first-create").click()
    first = run_demo(page, 0)
    page.reload(wait_until="networkidle")
    page.locator('[data-route="command"]').click()
    page.locator("#command-create").click()
    second = run_demo(page, 1)
    page.locator("#report-ask").click()
    draft = "核对本任务关联的原始记录"
    page.locator("#chat-text").fill(draft)
    page.locator('[data-route="workflow"]').click()
    page.locator("#mw-goal").fill("尚未保存的目标")
    # Emulate a queued task in the picker. Opening it normally clears the current report.
    page.route("**/mission/spaces/*/overview", lambda r: r.fulfill(
        json={"recent_jobs": [{"job_id": first, "status": "QUEUED"}]}))
    page.keyboard.press("Control+k")
    page.once("dialog", lambda dialog: dialog.dismiss())
    page.locator(f'#picker-results [data-history-job="{first}"]').click()
    expect(page.locator("#mw-goal")).to_have_value("尚未保存的目标")
    assert page.evaluate("history.state.jobId") == second
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator('[data-mode="chat"]').click()
    expect(page.locator("#chat-text")).to_have_value(draft)
