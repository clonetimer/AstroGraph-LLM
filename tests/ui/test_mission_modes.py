"""Exercise the deployed console and the optional same-origin frontend in Chromium."""

import os
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright

from scripts.build_mission_frontend import build
from tests.ui.test_mission_real_http_20261011 import launch, server


@pytest.fixture
def desktop():
    with sync_playwright() as playwright:
        browser = launch(playwright)
        page = browser.new_page(viewport={"width": 1440, "height": 940}, locale="zh-CN", reduced_motion="reduce")
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        yield page
        browser.close()
        assert not errors, errors


def capture(page, name):
    output = os.getenv("ASTROGRAPH_MODE_SCREENSHOTS")
    if output:
        path = Path(output)
        path.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(path / (name + ".png")), animations="disabled", style="#toast{visibility:hidden}")


def test_work_chat_sources_switch_and_tools(desktop, server):
    page = desktop
    page.goto(server + "/platform", wait_until="networkidle")
    writes = []
    page.on("request", lambda req: writes.append(req.url) if req.method not in ("GET", "HEAD") else None)
    chat = page.locator('[data-mode="chat"]')
    work = page.locator('[data-mode="work"]')
    expect(page.locator("#command-first-run")).to_be_visible()
    capture(page, "welcome")
    chat.click()
    expect(page.locator("#quick-history")).to_be_visible()
    expect(page.locator("#chat-form")).to_be_hidden()
    work.click()
    expect(page.locator('[data-work="live"]')).to_be_hidden()
    page.locator("[data-demo-inline]").first.click()
    chat.click()
    page.wait_for_timeout(850)  # Longer than the debounce timer.
    assert writes == []
    work.click()
    # Pin the screenshots and this workflow to the deterministic, offline engine.
    page.locator("#analysis-engine-toggle").click()
    page.locator('[data-analysis-engine="rules"]').click()
    expect(page.locator("#analysis-engine-label")).to_have_text("规则引擎")
    expect(page.locator("#mission-start")).to_be_enabled(timeout=45000)
    capture(page, "analysis")
    page.locator("#mission-start").click()
    expect(page.locator("#report-ask")).to_be_visible(timeout=90000)
    job = page.locator("#report-job-label").inner_text()
    assert job.startswith("JOB-")
    writes.clear()
    page.locator("#report-ask").click()
    expect(chat).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#chat-job")).to_contain_text(job)
    expect(page.locator("#chat-model")).to_be_hidden()
    text = page.locator("#chat-text")
    text.fill("请开始诊断")
    text.press("Enter")
    expect(page.locator(".message.assistant").last).to_contain_text("未启动任务")
    text.fill("为什么证据不足？")
    text.press("Shift+Enter")
    assert "\n" in text.input_value()
    text.press("Enter")
    expect(page.locator(".message.assistant").last).to_contain_text("证据缺口与确诊边界")
    text.fill("保留的草稿")
    page.get_by_role("button", name="可能原因", exact=True).click()
    expect(text).to_have_value("保留的草稿")
    source = page.locator(".answer-sources button").first
    source.click()
    expect(page.locator("#evidence-source-meta")).to_contain_text(source.get_attribute("data-source-id"))
    page.locator("#evidence-detail-close").click()
    assert not writes
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator("#chat-clear").click()
    page.get_by_role("button", name="可能原因", exact=True).click()
    capture(page, "chat")
    text.fill("仅当前报告")
    work.click()
    page.locator('[data-work="tools"]').click()
    page.locator('[data-tool="review.status"]').click()
    page.locator(".tools-runner button[type=submit]").click()
    expect(page.locator(".tools-result")).to_contain_text("待复核")
    capture(page, "tools")
    page.locator("[data-pick-job]").click()
    page.locator("#picker-query").fill(job[-10:])
    expect(page.locator("#picker-results button")).to_have_count(1)
    page.locator("#picker-query").press("ArrowDown")
    page.keyboard.press("Enter")
    expect(page.locator(".tools-job code")).to_have_text(job)
    chat.click()
    expect(text).to_have_value("仅当前报告")
    page.keyboard.press("Control+k")
    expect(page.locator("#task-picker")).to_be_visible()
    page.locator("#picker-query").fill("无此编号")
    expect(page.locator("#picker-results")).to_contain_text("没有匹配项")
    page.locator("#picker-query").fill(job)
    expect(page.locator("#picker-results button")).to_have_count(1)
    page.locator("#picker-query").press("Enter")
    expect(page.locator("#report-job-label")).to_be_visible()
    page.locator('[data-route="history"]').click()
    page.locator("#archive-status").select_option("failed")
    expect(page.locator("#history-items button")).to_have_count(0)
    page.locator("#archive-status").select_option("completed")
    expect(page.locator("#history-items button")).to_have_count(1)
    assert not writes

    # Opening a different task invalidates both the answers and the unsent question.
    created = page.request.post(server + "/v1/platform/jobs", data={"task":"另一个任务","work_mode":"normal"}).json()
    page.locator("#refresh-history").click()
    page.locator("#archive-status").select_option("all")
    page.locator(f'[data-history-job="{created["job_id"]}"]').first.click()
    expect(page.locator("#workbench-job")).to_have_text(created["job_id"])
    chat.click()
    expect(page.locator("#conversation")).to_be_empty()
    expect(text).to_have_value("")
    page.locator("#quick-history").click()
    expect(page.locator("#picker-results button")).to_have_count(1)
    page.locator("#picker-results button").click()
    expect(page.locator("#chat-job")).to_contain_text(job)
    page.get_by_role("button", name="日志与文献", exact=True).click()
    page.locator("#font-select").select_option("large")
    page.locator("#theme-select").select_option("dark")
    for width in (390, 320):
        page.set_viewport_size({"width": width, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    page.locator("#mobile-nav").click()
    page.keyboard.press("Escape")
    expect(page.locator("#mobile-nav")).to_be_focused()


def test_static_extension_binds_exact_window_and_rejects_mismatch(desktop, server, tmp_path):
    # Only synthetic window/session responses. Production HTML, modules and navigation.
    page = desktop
    target = tmp_path / "work"
    build(target, extensions=True)
    page.route(server + "/work/*", lambda r: r.fulfill(path=target / r.request.url.split("?")[0].split("/")[-1]))
    job = "JOB-" + "A"*24
    root = server + "/v1/platform/jobs/" + job
    session = "12345678-1234-1234-1234-123456789012"
    live = server + "/v1/platform/simulation/compact/live-sessions/"
    binding = {"episode_id":"synthetic","window_index":0,"start_s":0,"end_s":1022}
    window = {"snapshot_sha256":"a"*64,"binding":binding}
    other = {"snapshot_sha256":"b"*64,"binding":{**binding,"window_index":1}}
    page.route(live+"current", lambda r: r.fulfill(json={
        "live_session_id": session,"telemetry_session_id":"example","status":"stopped","rate":10,
        "accepted_samples":512,"completed_windows":1,"windows":[{"window_index":0,"end_s":1022,
        "actual_model_calls":0,"job_id":job,"snapshot_sha256":window["snapshot_sha256"]}]}))
    readings = [3.5,3.55,3.4,3.6,3.5,3.53,3.9,4.1,4.2,4.0,4.2,None,4.3,4.1,3.9,3.7,3.8,3.78,3.6,3.5,3.63]
    page.route(live+session+"/observations**", lambda r: r.fulfill(json={
        "live_session_id":session,"telemetry_session_id":"example","sample_interval_s":2,
        "channels":[{"key":"demo","label":"合成示例 · 电流","unit":"A","kind":"measurement"}],
        "samples":[{"seq":i,"time_s":2*i,"values":{"demo":value}} for i, value in enumerate(readings,512-len(readings))]}))
    page.route(root+"/report",lambda r:r.fulfill(json={"job_id":job,"artifact_kind":"R21_NATIVE_SNAPSHOT"}))
    page.route(root+"/r21/snapshots",lambda r:r.fulfill(json={"snapshots":[window,other]}))
    page.route(root+"/r21/snapshots/*",lambda r:r.fulfill(json={**window,
        "formal_decision":{"detected":False,"fault_candidate_ids":[]}}))
    page.goto(server+"/work/index.html#live",wait_until="networkidle")
    expect(page.locator(".ml-reading")).to_have_text("3.63 A")
    capture(page, "live")
    page.locator(".ml-windows button").click()
    expect(page.locator(".window-facts")).to_contain_text("未报警")
    expect(page.locator(".window-facts")).to_contain_text("a"*64)
    page.locator(".window-facts select").select_option("b"*64)
    expect(page.locator("#toast")).to_contain_text("绑定校验失败")
    expect(page.locator(".window-facts select")).to_have_value("a"*64)
    page.locator("#report-ask").click()
    page.locator("#chat-window").click()
    expect(page.locator(".message.assistant")).to_contain_text("未报警")
    expect(page.locator("#chat-model")).to_be_hidden()


def test_static_plugin_confirmation_to_window_report(desktop, server, tmp_path):
    """Load the deployed modules and verify the complete flow with synthetic receipts."""
    page = desktop
    target = tmp_path / "site"
    build(target, extensions=True)
    page.route(server + "/site/*", lambda r: r.fulfill(path=target / r.request.url.split("?")[0].split("/")[-1]))
    api = server + "/v1/platform/"
    stages = {"source":"数据来源","diagnosis":"故障诊断","knowledge":"知识检索","analysis":"综合分析"}
    slots = [{"id":key,"name":label,"default":"demo","options":[
        {"id":"demo","name":label+"示例","version":"1.0"}]} for key,label in stages.items()]
    page.route(api+"diagnosis-plugins",lambda r:r.fulfill(json={"profile":"R21","slots":slots}))
    writes = []
    page.on("request", lambda req: writes.append(req.url) if req.method == "POST" else None)
    draft = api+"mission/work-drafts"
    page.route(draft,lambda r:r.fulfill(json={"draft_id":"test","state":"draft",
        "tool":"run_r21_chain","inputs":r.request.post_data_json}))
    job = "JOB-" + "F"*24
    confirm = draft+"/test/confirm"
    page.route(confirm,lambda r:r.fulfill(json={"job_id":job,"window":2,"job_status":"SUCCEEDED",
        "analysis_status":"SUCCEEDED","selection":{key:{"id":"demo"} for key in stages}}))
    root = api+"jobs/"+job
    page.route(root+"/report",lambda r:r.fulfill(json={"job_id":job,"artifact_kind":"R21_NATIVE_SNAPSHOT"}))
    binding = {"episode_id":"synthetic","window_index":2,"start_s":1024,"end_s":2046}
    window = {"snapshot_sha256":"f"*64,"binding":binding}
    page.route(root+"/r21/snapshots",lambda r:r.fulfill(json={"job_id":job,"snapshots":[window]}))
    page.route(root+"/r21/snapshots/*",lambda r:r.fulfill(json={
        **window,"job_id":job,"formal_decision":{"detected":True,"fault_candidate_ids":["DEMO"]}}))
    page.goto(server+"/site/index.html#plugins",wait_until="networkidle")
    page.locator('[name="trajectory"]').fill("Demo02")
    page.locator('[name="window_index"]').fill("2")
    page.get_by_role("button",name="生成草案").click()
    approve = page.get_by_role("button",name="确认执行")
    expect(approve).to_be_visible()
    assert writes == [draft]
    capture(page, "plugins")
    approve.click()
    page.get_by_role("button",name="查看任务报告").click()
    expect(page.locator(".window-facts")).to_contain_text("DEMO")
    expect(page.locator(".window-facts")).to_contain_text("1024 – 2046 s")
    assert writes == [draft, confirm]


def test_late_responses_do_not_reopen_an_old_report_or_review(desktop, server):
    page = desktop
    page.goto(server + "/platform/mission", wait_until="networkidle")
    first, second = ["JOB-" + suffix * 24 for suffix in "AB"]
    # Delay requests inside this page, leaving the rest of the native client intact.
    page.evaluate("""([first,second])=>{
      const fetchReal=window.fetch.bind(window);
      const reply=data=>Response.json(data);
      window.fetch=async(path,init)=>{
        if(path.endsWith('/review-session'))return reply({authenticated:true,reviewer:'演示'});
        if(path.includes('/report-reviews?'))return reply({items:[first,second].map(job_id=>({job_id}))});
        if(path.endsWith('/report-reviews/'+first)){
          return new Promise(resolve=>window.resolveFirst=()=>resolve(reply(
            {job_id:first,candidates:[{fault_id:'stale-candidate'}]})));
        }
        if(path.endsWith('/report-reviews/'+second))return reply(
          {job_id:second,candidates:[{fault_id:'current-candidate'}]});
        if(path.endsWith('/report'))return reply({job_id:path.split('/').at(-2),analysis:{}});
        if(path.includes('/overview?'))return reply({recent_jobs:[{job_id:first,status:'SUCCEEDED'}]});
        return fetchReal(path,init);
      }
    }""", [first, second])
    page.locator('[data-route="review"]').click()
    page.locator(f'[data-review-job="{first}"]').click()
    page.wait_for_function("!!window.resolveFirst")
    page.locator(f'[data-review-job="{second}"]').click()
    expect(page.locator("[data-review-fault]")).to_have_attribute("data-review-fault", "current-candidate")
    page.evaluate("resolveFirst()")
    expect(page.locator("#review-form-box h2")).to_contain_text(second)
    expect(page.locator("[data-review-fault]")).to_have_attribute("data-review-fault", "current-candidate")
    page.evaluate("""()=>{
        const prev=window.fetch;
        window.fetch=(url,init)=>url.endsWith('/report') ?
          new Promise(resolve=>window.releaseReport=()=>resolve(prev(url,init))) : prev(url,init);
    }""")
    page.locator('[data-route="history"]').click()
    page.locator("#history-items button").click()
    page.wait_for_function("!!window.releaseReport")
    page.locator('[data-mode="work"]').click()
    page.evaluate("releaseReport()")
    expect(page.locator("#screen-upload")).to_be_visible()
    expect(page.locator("#report-job-label")).to_have_text(second)
