"""Project workflows over the same native HTTP server used by the mission console."""

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect

from tests.ui.test_mission_modes import capture, desktop
from tests.ui.test_mission_real_http_20261011 import server


def new_project(page, name):
    page.locator("#space-new").click()
    expect(page.locator("#space-body")).to_contain_text("当前模式共用项目")
    page.locator("#space-name").fill(name)
    page.get_by_role("button", name="创建项目", exact=True).click()
    expect(page.locator("#space-label")).to_have_text(name)
    expect(page.locator("#command-first-run")).to_be_visible()


def run_demo(page, index):
    page.locator("[data-demo-inline]").nth(index).click()
    page.locator("#analysis-engine-toggle").click()
    page.locator('[data-analysis-engine="rules"]').click()
    expect(page.locator("#mission-start")).to_be_enabled(timeout=45000)
    page.locator("#mission-start").click()
    expect(page.locator("#report-ask")).to_be_visible(timeout=90000)
    return page.locator("#report-job-label").inner_text()


def test_planning_reports_and_project_isolation(desktop, server):
    page = desktop
    page.goto(server + "/platform", wait_until="networkidle")
    new_project(page, "姿控分系统 · 反作用轮异常复核")
    writes = []
    page.on("request", lambda r: writes.append(r.url) if r.method != "GET" else None)
    page.locator("[data-goal]").first.click()
    goal = page.locator("#space-goal").input_value()
    page.locator("#goal-form button").click()
    step = page.locator("#guide-modal li button").first
    expect(step).to_contain_text("带入问题")
    expect(page.locator(".mg-checks")).to_contain_text("轮速指令")
    capture(page, "guide")
    step.click()
    expect(page.locator("#mission-task")).to_have_value(goal)
    assert not writes
    page.once("dialog", lambda dialog: dialog.accept())
    first = run_demo(page, 0)
    assert any("/mission/spaces/" in url for url in writes)
    page.locator("#report-ask").click()
    page.get_by_role("button", name="可能原因", exact=True).click()
    pending = []
    url = server + "/v1/platform/mission/spaces/*"
    page.route(url, lambda route: pending.append(route) if route.request.method == "PUT" else route.continue_())
    with page.expect_request(lambda req: req.method == "PUT" and "/mission/spaces/" in req.url):
        page.get_by_role("button", name="保存到成果").click()
    page.locator('[data-route="canvas"]').click()
    expect(page.locator("#screen-assistant")).to_be_visible()
    assert len(pending) == 1
    pending[0].continue_()
    expect(page.get_by_role("button", name="已保存至成果")).to_be_visible()
    page.unroute(url)
    page.locator('[data-route="canvas"]').click()
    note = page.locator(".mission-canvas textarea")
    text = "待核对电流变化前后的转速指令与温度变化，保留独立复核意见。"
    note.fill(text)
    page.once("dialog", lambda dialog: dialog.dismiss())
    page.locator('[data-route="plan"]').click()
    expect(note).to_have_value(text)
    expect(note).to_be_visible()
    page.locator("[data-save]").click()
    expect(page.locator(".mc-footer small")).to_contain_text("已同步")
    page.reload(wait_until="networkidle")
    expect(note).to_have_value(text)
    page.locator(".mc-clips summary").click()
    page.get_by_role("button", name="继续追问").click()
    expect(page.locator("#chat-job")).to_contain_text(first)
    expect(page.locator(".saved-answer")).to_contain_text("个人摘录")
    page.locator(".saved-answer [data-source-id]").first.click()
    expect(page.locator("#evidence-detail")).to_be_visible()
    page.locator("#evidence-detail-close").click()
    page.locator('[data-route="plan"]').click()
    expect(page.locator(".mp-detail")).to_contain_text(first)
    expect(page.locator(".mp-detail")).to_contain_text("查看报告")
    expect(page.locator(".mp-detail")).to_contain_text("整理报告")
    capture(page, "progress")
    page.get_by_role("button", name="前往成果").click()
    expect(page.locator(".mc-meta")).to_contain_text(first)
    page.locator('[data-route="command"]').click()
    expect(page.locator("#metric-done")).to_have_text("1")
    capture(page, "project")
    new_project(page, "跨分系统 · 证据复核")
    page.locator('[data-mode="chat"]').click()
    expect(page.locator("#chat-empty")).to_be_visible()
    expect(page.locator("#chat-recent")).to_be_hidden()
    page.locator('[data-route="canvas"]').click()
    expect(note).to_have_value("")
    expect(page.locator(".mc-clips details")).to_have_count(0)
    page.locator('[data-route="command"]').click()
    page.locator("#space-link").click()
    page.locator('#space-body input[type="checkbox"][value="'+first+'"]').check()
    page.get_by_role("button", name="保存项目", exact=True).click()
    expect(page.locator("#metric-done")).to_have_text("1")
    page.locator('#command-create').click()
    second = run_demo(page, 1)
    assert first != second
    page.locator('[data-route="canvas"]').click()
    page.get_by_label("报告 A", exact=True).select_option(first)
    page.get_by_label("报告 B", exact=True).select_option(second)
    expect(page.locator(".mc-meta")).to_have_count(2)
    expect(page.locator(".mc-warning")).to_contain_text("设备范围不同")
    capture(page, "comparison")
    with page.expect_download() as download:
        page.locator("[data-export]").click()
    content = download.value.path().read_text(encoding="utf-8")
    assert first in content and second in content and text not in content
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator("#space-toggle").click()
    page.locator("#space-body .space-row").filter(has_text="姿控分系统").click()
    expect(page.locator("#metric-done")).to_have_text("1")
    page.locator("#task-search").click()
    expect(page.locator("#picker-results [data-history-job]")).to_have_count(1)
    expect(page.locator("#picker-results")).not_to_contain_text(second)
    page.locator("#picker-close").click()
    page.locator('[data-route="canvas"]').click()
    expect(note).to_have_value(text)
    page.locator(".mc-clips summary").click()
    capture(page, "notebook")
    page.locator('[data-route="command"]').click()
    page.locator("#space-manage").click()
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator(".space-remove").click()
    expect(page.locator("#space-label")).to_have_text("全部任务")
    expect(page.locator("#metric-done")).to_have_text("2")
    assert page.request.get(server + "/v1/platform/jobs/" + first + "/report").ok


def test_narrow_layout_and_conflict(desktop, server):
    page = desktop
    page.goto(server + "/platform", wait_until="networkidle")
    new_project(page, "异常研判")
    page.locator('[data-route="canvas"]').click()
    note = page.locator(".mission-canvas textarea")
    note.fill("本窗口尚未保存")
    url = server + "/v1/platform/mission/spaces"
    project = page.request.get(url).json()["spaces"][0]
    update = {key: project[key] for key in ("name", "revision", "clips", "job_ids")}
    assert page.request.put(url + "/" + project["id"], data={**update, "note": "另一窗口已保存"}).ok
    page.locator("[data-save]").click()
    expect(page.locator("#toast")).to_contain_text("项目已更新")
    expect(note).to_have_value("本窗口尚未保存")
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator('[data-route="command"]').click()
    page.locator("#theme-select").select_option("dark")
    page.set_viewport_size({"width": 390, "height": 844})
    expect(page.locator("#command-first-run")).to_be_visible()
    capture(page, "mobile-space")
    page.locator("#font-select").select_option("large")
    for width in (390, 312, 260):
        page.set_viewport_size({"width": width, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+2"), width


def test_late_deep_link_cannot_reopen_a_job_after_project_switch(desktop, server):
    page = desktop
    job = "JOB-" + "A" * 24
    held = []
    page.route(server + "/v1/platform/jobs/" + job, lambda route: held.append(route))
    with page.expect_request(server + "/v1/platform/jobs/" + job):
        page.goto(server + "/platform/mission?job=" + job)
    new_project(page, "新项目")
    assert len(held) == 1
    with page.expect_response(server + "/v1/platform/jobs/" + job):
        held[0].fulfill(json={"job_id": job, "status": "RUNNING", "task": "迟到的旧任务"})
    page.wait_for_load_state("networkidle")
    expect(page.locator("#screen-command")).to_be_visible()
    expect(page.locator("#command-first-run")).to_be_visible()
    assert page.evaluate("history.state.jobId") == ""
    page.locator('[data-route="workbench"]').click()
    expect(page.locator("#workbench-job")).not_to_contain_text(job)
