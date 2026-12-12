"""Browser checks for a read-only view of job progress and the next manual action."""

import httpx
import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright

from tests.ui.test_mission_real_http_20261011 import configure_browser_network, launch, server

A, B, C, D = ("JOB-" + ch * 24 for ch in "ABCD")
OVERVIEW = "/v1/platform/overview?limit=200"


def job(key, status, task):
    return {"job_id": key, "status": status, "task": task, "created_at": "2026-01-01T10:00:00+00:00"}


@pytest.fixture
def plan(server):
    with sync_playwright() as playwright:
        browser = launch(playwright)
        page = browser.new_page(viewport={"width": 1160, "height": 840}, locale="zh-CN")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        configure_browser_network(page, server)
        page.route(server + "/test-plan", lambda route: route.fulfill(
            content_type="text/html; charset=utf-8",
            body="""<!doctype html>
            <link rel="stylesheet" href="/platform/mission/assets/mission_console.css">
            <link rel="stylesheet" href="/platform/mission/assets/mission_plan.css">
            <body data-theme="light"><main class="content"></main>
            <script type="module">
              import {mountPlan} from '/platform/mission/assets/mission_plan.js';
              window.calls=[]; window.actions=[]; window.messages=[];
              window.start=({items=[],space=null,jobId='',mock=true,roles=[]}={})=>{
                window.cleanup?.();
                window.rows=items;
                window.cleanup=mountPlan({
                  host:document.querySelector('main'),items,space,jobId,
                  current:()=>true,can:role=>roles.includes(role),
                  navigate:v=>actions.push(v),openJob:(id,v)=>actions.push([id,v]),
                  toast:message=>messages.push(message),
                  api:async(path,options)=>{
                    calls.push([path,options.method]);
                    if (window.respond) return respond(path,options);
                    if (mock) {
                      if (path.includes('/overview?')) return {recent_jobs:rows};
                      const row=rows.find(row=>path.includes(row.job_id));
                      return {schema_version:'astrograph-platform-job-diagnostics.v1',...row};
                    }
                    const response=await fetch(path,options);
                    if (!response.ok) throw {status:response.status};
                    return response.json();
                  }
                });
              };
            </script>""",
        ))
        page.goto(server + "/test-plan")
        page.wait_for_function("typeof window.start==='function'")
        yield page
        browser.close()
        assert not errors, errors


def test_real_events_only_observed_and_explicit_actions(plan, server):
    # The test client performs the analysis separately. No browser action starts a run.
    page = plan
    with httpx.Client(base_url=server, trust_env=False, timeout=50) as client:
        case = client.get("/platform/mission/assets/mission_demo_cases.json").json()["cases"][0]
        key = client.post("/v1/platform/jobs", json={
            "task": "核对星载日志", "analysis_engine_id": "rules", "work_mode": "normal"
        }).raise_for_status().json()["job_id"]
        path = "/v1/platform/jobs/" + key
        page.evaluate("items => start({items,mock:false,roles:['reviewer']})", client.get(OVERVIEW).json()["recent_jobs"])
        expect(page.locator(".mp-events")).to_contain_text("等待上传材料")
        expect(page.locator(".mp-detail")).to_contain_text(key)
        expect(page.get_by_role("button", name="新建分析")).to_have_count(0)
        manifest = {"schema_version": "astrograph-result-log-review.v1", "equipment_scope": case["equipment_scope"]}
        for role, files in case["files"].items():
            manifest[role] = [file["name"] for file in files]
            for file in files:
                client.put(path + "/files/" + file["name"], content=file["content"].encode()).raise_for_status()
        client.put(path + "/files/analysis_input.json", json=manifest).raise_for_status()
        assert client.post(path + "/preflight").json()["can_start"]
        assert client.post(path + "/run").json()["status"] == "SUCCEEDED"
    page.get_by_role("button", name="刷新").click()
    events = page.locator(".mp-events")
    expect(events).to_contain_text("检查材料")
    expect(events).to_contain_text("核对诊断、日志和参考资料")
    expect(events.locator("li").first).to_contain_text("报告已生成")
    expect(page.locator(".mp-detail dl")).to_contain_text("诊断结果、日志与参考资料")
    expect(page.locator(".mp-detail dl")).to_contain_text("待复核")
    assert page.evaluate("calls") == [[path + "/diagnostics", "GET"], [OVERVIEW, "GET"], [path + "/diagnostics", "GET"]]
    assert page.evaluate("actions") == []
    for name in ["查看报告", "追问证据", "前往成果", "复核队列"]:
        page.get_by_role("button", name=name).click()
    assert page.evaluate("actions") == [[key, "report"], [key, "assistant"], "canvas", "review"]


def test_scoped_poll_selection_filter_and_disposal(plan):
    page = plan
    page.clock.install()
    items = [job(A, "RUNNING", "姿态异常排查"), job(B, "CREATED", "等待材料"),
             job(C, "FAILED", "热控数据分析"), job(D, "RUNNING", "其他项目")]
    page.evaluate("arg=>start(arg)", {"items": items, "jobId": B, "roles": ["operator"],
                                      "space": {"name": "在轨排查", "job_ids": [A, B, C]}})
    expect(page.locator(".mp-detail code")).to_have_text(B)
    expect(page.locator(".mp-entry")).to_have_count(3)
    page.get_by_role("button", name="查询运行状态").click()
    page.get_by_role("button", name="新建分析").click()
    assert page.evaluate("actions") == [[B, "tools"], "upload"]
    page.evaluate("rows[0].status='SUCCEEDED';rows[3].status='FAILED'")
    page.clock.fast_forward(5050)
    expect(page.locator('[data-group="done"] span')).to_have_text("1")
    expect(page.locator('[data-group="failed"] span')).to_have_text("1")
    expect(page.locator(".mp-detail code")).to_have_text(B)
    assert page.evaluate("messages") == ["1 项任务已完成"]
    assert "其他项目" not in page.locator("main").inner_text()
    page.locator('[data-group="failed"]').click()
    expect(page.locator(".mp-detail code")).to_have_text(C)
    page.locator('[data-group="active"]').click()
    expect(page.locator(".mp-detail")).to_contain_text("没有符合条件")
    page.get_by_role("button", name="查看全部").click()
    expect(page.locator(".mp-detail code")).to_have_text(A)
    page.clock.fast_forward(30050)
    assert page.evaluate("messages") == ["1 项任务已完成"]
    before = page.evaluate("cleanup();calls.length")
    page.clock.fast_forward(31000)
    assert page.evaluate("calls.length") == before
    expect(page.locator("main")).to_be_empty()


def test_stale_diagnostics_private_fields_and_small_screen(plan):
    page = plan
    items = [job(A, "RUNNING", "旧记录"), job(B, "FAILED", "<img src=missing> " + "X" * 180)]
    page.evaluate(r"""items=>{
      window.respond=(path,{signal})=>{
        if (path.includes(items[0].job_id)) return new Promise(resolve=>{
          window.finish=()=>resolve({schema_version:'astrograph-platform-job-diagnostics.v1',
            ...items[0],stage:'REPORTING'});
        });
        return {schema_version:'astrograph-platform-job-diagnostics.v1',...items[1],
          stage:'FAILED',stage_detail:'private detail',error:{message:'private error'},
          log_tail:'--- events.log ---\n2026-02-03T00:01:00Z [FAILED:CORE_DIAGNOSIS] private token\n'
            +'--- worker.log ---\n2026-02-03T00:01:00Z [COMPLETED] private output'};
      };
      start({items});
    }""", items)
    page.locator('[data-job="' + B + '"]').click()
    page.evaluate("finish()")
    expect(page.locator(".mp-detail code")).to_have_text(B)
    expect(page.locator(".mp-events")).to_contain_text("执行失败 · 分析诊断依据")
    expect(page.locator("main img")).to_have_count(0)
    for term in ("private", "报告已生成", "整理报告", "查询运行状态", "新建分析"):
        assert term not in page.locator(".mp-detail").inner_text()
    for width, theme in [(390, "dark"), (300, "light")]:
        page.evaluate("theme=>{document.body.dataset.theme=theme;document.body.dataset.size='large'}", theme)
        page.set_viewport_size({"width": width, "height": 760})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")


def test_disconnect_permission_denied_and_empty_project(plan):
    page = plan
    page.evaluate("items=>start({items})", [job(A, "RUNNING", "受限数据")])
    page.evaluate("()=>{window.respond=async()=>{throw new Error('private error')}}")
    page.locator("[data-refresh]").click()
    expect(page.locator(".mp-notice")).to_contain_text("刷新失败")
    expect(page.locator(".mp-detail")).to_contain_text("受限数据")
    page.evaluate("()=>{window.respond=async()=>{throw {status:403}}}")
    page.locator("[data-refresh]").click()
    expect(page.locator("main")).to_contain_text("核对访问权限")
    expect(page.locator("main")).not_to_contain_text("受限数据")
    page.evaluate("items=>start({items,space:{name:'新项目',job_ids:[]}})", [job(A, "RUNNING", "其他项目")])
    expect(page.locator("main")).to_contain_text("暂无任务")
    expect(page.get_by_role("button", name="新建分析")).to_have_count(0)
