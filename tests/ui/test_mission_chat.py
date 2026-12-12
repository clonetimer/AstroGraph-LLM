"""Check the boundary between reading a report and sending selected text to a model."""
import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect

from tests.ui.test_mission_modes import desktop
from tests.ui.test_mission_real_http_20261011 import server


@pytest.fixture
def workspace(desktop, server):
    page = desktop
    jobs = ["JOB-" + x * 24 for x in "AB"]
    api = server + "/v1/platform/"
    page.route(api + "overview**", lambda r: r.fulfill(json={
        "recent_jobs": [{"job_id": key, "status": "SUCCEEDED", "task": key} for key in jobs]
    }))
    page.route(api + "analysis-engines", lambda r: r.fulfill(json={"engines": [
        {"engine_id": "auto", "name": "本地模拟模型", "available": True, "kind": "llm"}
    ]}))

    def report(route):
        job = route.request.url.split("/")[-2]
        rows = [
            {"evidence_id": "L1-0002", "role": "log_reports", "filename": "sample.log",
             "excerpt": "合成日志 " + job[-1] + "温度升高" + "。" * 425 + "禁止外发的尾部"},
            {"evidence_id": "R1-0003", "role": "references", "excerpt": "未选中的手册"},
        ]
        route.fulfill(json={"job_id": job, "artifact_kind": "RESULT_LOG_REVIEW",
                            "analysis": {"result_log_review": {"evidence": rows}}})

    page.route(api + "jobs/*/report", report)
    page.goto(server + "/platform/mission#assistant", wait_until="networkidle")
    page.locator("#chat-recent button").first.click()
    expect(page.locator("#chat-job")).to_contain_text(jobs[0])
    expect(page.locator("#dock-toggle")).to_be_visible()
    return page, jobs


def test_mobile_local_compare_and_report_source_carryover(workspace):
    page, _ = workspace
    posted = []
    page.on("request", lambda req: posted.append(req.url) if req.method == "POST" else None)
    page.locator("#theme-select").select_option("dark")
    page.locator("#font-select").select_option("large")
    page.set_viewport_size({"width": 390, "height": 844})
    expect(page.locator("#chat-dock")).to_be_hidden()
    page.locator("#chat-open-report").click()
    page.locator('[data-report-tab="evidence"]').click()
    page.locator('[data-report-evidence-index="0"]').click()
    page.locator("#source-to-chat").click()
    expect(page.locator("#chat-selected")).to_contain_text("L1-0002")
    page.locator("#dock-toggle").click()
    page.get_by_label("选择证据 R1-0003").check()
    for width in (390, 320):
        page.set_viewport_size({"width":width,"height":844})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        assert page.evaluate("""() => {
          const a=document.querySelector('#task-search'), b=document.querySelector('#identity-trigger');
          return Math.abs(a.getBoundingClientRect().top-b.getBoundingClientRect().top)<4;
        }""")
    expect(page.locator("#dock-done")).to_contain_text("已选 2 条")
    page.locator("#dock-done").click()
    expect(page.locator("#chat-text")).to_be_focused()
    page.locator(".compare-excerpts").click()
    expect(page.locator(".answer-sources button")).to_have_count(2)
    expect(page.locator("#conversation")).to_contain_text("温度升高")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    assert not posted


def test_stop_mismatched_receipt_and_stale_task(workspace):
    page, jobs = workspace
    # Intentionally keep the response alive after abort to exercise the epoch guard.
    page.evaluate("""()=>{
      const real=window.fetch;
      window.requests=[];
      window.fetch=(url,init)=>url.endsWith('/report-chat') ? new Promise(resolve=>{
        const job_id=url.split('/').at(-2);
        const reply=(ref,text)=>resolve(Response.json({job_id,engine_id:'auto',
          claims:[{text,citation_ids:[ref]}]}));
        requests.push({body:JSON.parse(init.body),signal:init.signal,reply});
      }):real(url,init);
    }""")
    engine = page.locator("#chat-engine")
    engine.select_option("auto")
    text = page.locator("#chat-text")
    text.fill("分析温度变化")
    text.press("Enter")
    expect(page.locator("#chat-preview")).to_be_hidden()
    page.get_by_label("选择证据 L1-0002").check()
    text.press("Enter")
    expect(page.locator("#preview-body")).to_contain_text("已截取前 420 字")
    expect(page.locator("#preview-body")).not_to_contain_text("禁止外发的尾部")
    expect(page.locator("#preview-body")).not_to_contain_text("未选中的手册")
    page.keyboard.press("Escape")
    assert page.evaluate("requests.length") == 0
    expect(page.locator("#preview-body")).to_be_empty()
    text.press("Enter")
    page.locator("#preview-send").click()
    page.get_by_role("button", name="停止等待").click()
    assert page.evaluate("requests[0].signal.aborted")
    expect(text).to_have_value("分析温度变化")
    page.evaluate("requests[0].reply('L1-0002','过期的回答')")
    expect(page.locator("#conversation")).not_to_contain_text("过期的回答")
    text.press("Enter")
    page.locator("#preview-send").click()
    page.evaluate("requests[1].reply('R1-0003','错误来源')")
    expect(page.locator("#chat-progress")).to_contain_text("未获得引用可核对的回复")
    expect(page.locator("#conversation")).not_to_contain_text("错误来源")
    page.get_by_role("button", name="重新核对").click()
    page.locator("#preview-send").click()
    page.evaluate("requests[2].reply('L1-0002','合成回执 <img src=x>')")
    expect(page.locator(".model-answer")).to_contain_text("<img src=x>")
    expect(page.locator(".model-answer img")).to_have_count(0)
    text.fill("证据充分吗")
    text.press("Enter")
    page.locator("#preview-body input").uncheck()
    expect(page.locator("#preview-body .prior-questions")).to_be_hidden()
    page.locator("#preview-send").click()
    assert page.evaluate("requests[3].body.previous_questions") == []
    page.locator("#chat-switch").click()
    page.locator('[data-history-job="'+jobs[1]+'"]').click()
    expect(page.locator("#chat-job")).to_contain_text(jobs[1])
    assert page.evaluate("requests[3].signal.aborted")
    page.evaluate("requests[3].reply('L1-0002','旧任务回执')")
    expect(page.locator(".model-answer")).to_have_count(0)
    expect(engine).to_have_value("")
    expect(text).to_have_value("")
    expect(page.locator("#chat-selected")).to_be_empty()
    expect(page.locator("#dock-items")).to_contain_text("B温度升高")
    expect(page.locator("#preview-body")).to_be_empty()
