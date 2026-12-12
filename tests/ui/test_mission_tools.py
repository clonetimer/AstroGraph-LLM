"""Read-only dispatch against local HTTP endpoints in an isolated Chromium host."""

import httpx
import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright

from tests.ui.test_mission_real_http_20261011 import launch, server


@pytest.fixture
def tools(server):
    with sync_playwright() as playwright:
        browser = launch(playwright)
        page = browser.new_page(viewport={"width": 1280, "height": 850}, locale="zh-CN")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        # Exercise the shipped ES module and stylesheet without depending on the surrounding shell.
        page.route(server + "/test-tools", lambda route: route.fulfill(
            content_type="text/html; charset=utf-8",
            body="""<link rel="stylesheet" href="/platform/mission/assets/mission_console.css">
            <body data-theme="light"><main></main>
            <script type="module">
              import {mountTools} from '/platform/mission/assets/mission_tools.js';
              window.calls = [];
              window.start = jobId => {
                window.cleanup?.();
                window.cleanup = mountTools({
                  host:document.querySelector('main'), jobId,
                  current:()=>true, chooseJob:()=>{window.picking=true},
                  api:async (path, options)=>{
                    window.calls.push([path,options.method]);
                    const response=await fetch(path,options);
                    if (!response.ok) throw Error('private server detail');
                    return response.json();
                  }
                });
              };
              start('');
            </script>""",
        ))
        page.goto(server + "/test-tools")
        expect(page.get_by_role("heading", name="工具调用")).to_be_visible()
        yield page
        browser.close()
        assert not errors, errors


def test_public_reference_and_browse_only_catalog(tools):
    page = tools
    submit = page.locator("form button[type=submit]")
    submit.click()
    expect(page.locator(".tools-output")).to_contain_text("关键词")
    assert page.evaluate("window.calls") == []
    page.get_by_role("button", name="飞轮", exact=True).click()
    submit.click()
    expect(page.locator(".tools-result")).to_contain_text("反作用飞轮动量饱和")
    expect(page.locator(".tools-result")).to_contain_text("尚未通过型号审核")
    page.locator(".tools-trace summary").click()
    expect(page.locator(".tools-trace")).to_contain_text("graph.search")
    page.locator(".tools-catalog summary").click()
    page.get_by_role("searchbox", name="筛选平台工具").fill("diagnosis.fuse")
    expect(page.locator(".tools-catalog-body article:visible")).to_have_count(1)
    expect(page.locator(".tools-catalog-body button")).to_have_count(0)
    assert page.evaluate("window.calls") == [
        ["/v1/platform/knowledge/public-seed", "GET"], ["/v1/platform/tools", "GET"]
    ]
    page.set_viewport_size({"width": 360, "height": 780})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")


def test_job_selection_and_real_read_only_queries(tools, server):
    page = tools
    page.locator('[data-tool="job.diagnostics"]').click()
    submit = page.locator("form button[type=submit]")
    expect(submit).to_be_disabled()
    page.locator("[data-pick-job]").click()
    assert page.evaluate("window.picking && !window.calls.length")
    page.evaluate("start('../private')")
    expect(submit).to_be_disabled()

    # Prepare a real rules-only analysis outside the page; the tools themselves only issue GETs.
    with httpx.Client(base_url=server, trust_env=False, timeout=50) as client:
        case = client.get("/platform/mission/assets/mission_demo_cases.json").json()["cases"][0]
        job = client.post("/v1/platform/jobs", json={
            "task": "核查运行日志", "analysis_engine_id": "rules", "work_mode": "normal"
        }).raise_for_status().json()["job_id"]
        path = "/v1/platform/jobs/" + job
        manifest = {"schema_version": "astrograph-result-log-review.v1", "equipment_scope": case["equipment_scope"]}
        for role, files in case["files"].items():
            manifest[role] = [f["name"] for f in files]
            for file in files:
                client.put(path + "/files/" + file["name"], content=file["content"].encode()).raise_for_status()
        client.put(path + "/files/analysis_input.json", json=manifest).raise_for_status()
        assert client.post(path + "/preflight").json()["can_start"]
        assert client.post(path + "/run").json()["status"] == "SUCCEEDED"

    page.evaluate("id => start(id)", job)
    submit.click()
    expect(page.locator(".tools-result")).to_contain_text("已完成")
    page.locator('[data-tool="review.status"]').click()
    expect(page.locator(".tools-result")).to_be_empty()
    submit.click()
    expect(page.locator(".tools-result")).to_contain_text("待复核")
    expect(page.locator(".tools-result")).to_contain_text("报告 SHA-256")
    assert page.evaluate("window.calls") == [
        [path + "/diagnostics", "GET"], [path + "/manual-review/status", "GET"]
    ]


def test_sanitized_results_and_stale_tool_switch(tools):
    page = tools
    job = "JOB-" + "A" * 24
    page.route("**/diagnostics", lambda route: route.fulfill(json={
        "schema_version": "astrograph-platform-job-diagnostics.v1",
        "job_id": job, "status": "RUNNING", "log_tail": "private log",
        "stage_detail": "private detail", "error": {"message": "private exception"},
        "stage": "/private/dir", "llm_runtime": {"base_url": "private endpoint"}
    }))
    page.locator('[data-tool="job.diagnostics"]').click()
    page.evaluate("id => start(id)", job)
    submit = page.locator("form button[type=submit]")
    submit.click()
    expect(page.locator(".tools-result")).to_contain_text("执行中")
    assert "private" not in page.locator("main").inner_html()
    page.evaluate("""() => {
      const get=window.fetch;
      window.fetch=async (...args)=>{
        const response=await get(...args);
        return new Promise(resolve=>{window.finish=()=>resolve(response)});
      };
    }""")
    submit.click()
    page.wait_for_function("typeof window.finish==='function'")
    page.locator('[data-tool="graph.search"]').click()
    page.evaluate("window.finish()")
    expect(page.locator(".tools-result")).to_be_empty()
    expect(page.locator(".tools-trace")).to_be_hidden()
    expect(page.locator(".tools-output")).to_contain_text("等待调用")
