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
            <link rel="stylesheet" href="/platform/mission/assets/mission_tools.css">
            <body data-theme="light"><main id="tools-host"></main>
            <script type="module">
              import {mountTools, executeToolStep} from '/platform/mission/assets/mission_tools.js';
              window.calls = [];
              const api=async (path, options)=>{
                window.calls.push([path,options.method]);
                const response=await fetch(path,options);
                if (!response.ok) throw Error('private server detail');
                return response.json();
              };
              window.runStep=(step, ids=[], overrides={})=>executeToolStep({
                api,step,members:new Set(ids),current:()=>true,signal:new AbortController().signal,...overrides
              });
              window.start = jobId => {
                window.cleanup?.();
                window.cleanup = mountTools({
                  host:document.querySelector('main'), jobId,
                  current:()=>true, chooseJob:()=>{window.picking=true}, api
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
    summaries = page.evaluate("""id => Promise.all(['job.diagnostics','review.status'].map(
      kind=>runStep({kind,job_id:id,keyword:''},[id])))""", job)
    assert "已完成" in summaries[0] and "待复核" in summaries[1]
    assert all(0 < len(text) <= 2000 and "/v1/" not in text for text in summaries)
    assert page.evaluate("window.calls.slice(2)") == [
        [path + "/diagnostics", "GET"], [path + "/manual-review/status", "GET"]
    ]


def test_plan_steps_are_scoped_to_current_members_and_registered_tools(tools):
    job = "JOB-" + "B" * 24
    errors = tools.evaluate("""async id=>{
      const invalid=[
        {kind:'diagnosis.fuse',endpoint:'/private'}, {kind:'constructor'},
        {kind:'job.diagnostics',job_id:'../private'}, {kind:'review.status',job_id:'JOB-'+'A'.repeat(24)},
        {kind:'review.status',job_id:id,keyword:'飞轮'}, {kind:'graph.search',keyword:' '},
        {kind:'graph.search',keyword:'轮'.repeat(101)}, {kind:'graph.search',keyword:['轮']},
        {kind:'graph.search',keyword:'飞轮',job_id:id}
      ];
      return Promise.all(invalid.map(step=>runStep(step,[id]).then(()=>null,e=>e.message)));
    }""", job)
    assert all(error and "private" not in error for error in errors)
    assert tools.evaluate("window.calls") == []
    summary = tools.evaluate("""runStep({
      kind:'graph.search',job_id:'',keyword:' 飞轮 ',method:'DELETE',endpoint:'/private'
    })""")
    assert "反作用飞轮动量饱和" in summary and "尚未通过型号审核" in summary
    assert "NASA" not in summary and "/private" not in summary
    assert "匹配主题 · 0" in tools.evaluate("runStep({kind:'graph.search',keyword:'轮'.repeat(100)})")
    assert tools.evaluate("window.calls") == [["/v1/platform/knowledge/public-seed", "GET"]] * 2
    expect(tools.locator(".tools-history li")).to_have_count(0)


def test_plan_projections_reject_mismatched_results_and_omit_private_fields(tools):
    summaries = tools.evaluate("""async ()=>{
      const job_id='JOB-'+'A'.repeat(24);
      const data={schema_version:'astrograph-platform-job-diagnostics.v1',job_id,status:'RUNNING',
        stage:'/private/path',log_tail:'private log',error:'private detail',llm_runtime:{key:'private key'}};
      const invoke=api=>runStep({kind:'job.diagnostics',job_id},[job_id],{api}).catch(e=>e.message);
      return Promise.all([
        invoke(async()=>data),
        invoke(async()=>({...data,job_id:'JOB-'+'B'.repeat(24)})),
        invoke(async()=>({...data,schema_version:'wrong'})),
        invoke(async()=>({...data,status:null})),
        invoke(async()=>{throw Error('private error')}),
        runStep({kind:'graph.search',keyword:'飞轮'},[],{api:async()=>({
          schema_version:'astrograph-public-spacecraft-seed.v1',graph_kind:'UNREVIEWED_PUBLIC_REFERENCE_SEED',
          is_flight_qualified:false,entities:[],clusters:Array.from({length:10},(_,i)=>({
            title:i?'飞轮'+i:'飞轮/private',summary:'private excerpt',source_locator:'private source'
          }))
        })})
      ]);
    }""")
    assert "执行中" in summaries[0]
    assert all("无法读取任务状态" in error for error in summaries[1:-1])
    assert "飞轮4" in summaries[-1] and "飞轮5" not in summaries[-1]
    assert all(0 < len(text) <= 2000 and "private" not in text for text in summaries)


def test_plan_abort_navigation_and_member_removal_ignore_late_responses(tools):
    results = tools.evaluate("""async ()=>{
      const job_id='JOB-'+'A'.repeat(24);
      const run=async mode=>{
        const controller=new AbortController(),members=new Set([job_id]);
        let active=true,calls=0;
        if(mode==='before') controller.abort();
        const api=async (path,options)=>{
          calls++;
          if(options.signal!==controller.signal||options.cache!=='no-store') throw Error();
          if(mode==='after') controller.abort();
          if(mode==='switch') active=false;
          if(mode==='remove') members.clear();
          return {schema_version:'astrograph-platform-job-diagnostics.v1',job_id,status:'SUCCEEDED'};
        };
        return runStep({kind:'job.diagnostics',job_id},[],{
          api,current:()=>active,members,signal:controller.signal
        }).then(()=>null,e=>[e.name,calls]);
      };
      return Promise.all(['before','after','switch','remove'].map(run));
    }""")
    assert results == [["AbortError", 0]] + [["AbortError", 1]] * 3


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
    # A late response must not be retained or replayed under the new selection.
    expect(page.locator(".tools-history li")).to_have_count(1)


def test_history_recalls_visible_snapshot_without_issuing_requests(tools):
    page = tools
    page.evaluate("""() => {
      Object.defineProperty(navigator, "clipboard", {value:{
        writeText:async text=>{window.copied=text}
      }});
    }""")
    keyword = page.locator(".tools-search input")
    limit = page.locator(".tools-search select")
    submit = page.locator("form button[type=submit]")
    history = page.locator(".tools-history")
    keyword.fill("飞轮")
    limit.select_option("10")
    submit.click()
    expect(history.locator("li")).to_have_count(1)
    expect(history).to_contain_text("飞轮 · 最多 10 项")
    expect(history).to_contain_text("成功")
    expect(history).to_contain_text("ms")
    keyword.fill("无此部件<img>")
    limit.select_option("5")
    submit.click()
    expect(history.locator("li")).to_have_count(2)
    expect(history.locator("img")).to_have_count(0)
    expect(page.locator(".tools-result")).to_contain_text("没有匹配主题")
    page.locator('[data-tool="review.status"]').click()
    history.locator("li button").last.click()
    expect(keyword).to_have_value("飞轮")
    expect(limit).to_have_value("10")
    expect(page.locator(".tools-output")).to_contain_text("历史记录")
    expect(page.locator(".tools-result")).to_contain_text("反作用飞轮动量饱和")
    page.get_by_role("button", name="复制结果").click()
    expect(page.locator(".tools-feedback")).to_contain_text("已复制")
    copied = page.evaluate("window.copied")
    assert all(term in copied for term in ("graph.search", "反作用飞轮动量饱和", "尚未通过型号审核", "飞轮 · 最多 10 项"))
    assert page.evaluate("window.calls") == [["/v1/platform/knowledge/public-seed", "GET"]] * 2
    page.set_viewport_size({"width": 390, "height": 844})
    page.locator("[data-jump-history]").click()
    expect(history.locator("li button").first).to_be_focused()
    history.get_by_role("button", name="清空记录").click()
    expect(history.locator("li")).to_have_count(0)
    expect(page.locator(".tools-result")).to_be_empty()
    expect(page.locator("[data-copy-result]")).to_be_hidden()


def test_retry_and_history_are_bounded_and_task_scoped(tools):
    page = tools
    job = "JOB-" + "C" * 24
    page.locator('[data-tool="job.diagnostics"]').click()
    page.evaluate("id => start(id)", job)
    page.route("**/diagnostics", lambda route: route.fulfill(json={
        "schema_version":"astrograph-platform-job-diagnostics.v1", "job_id":job,
        "status":"RUNNING", "log_tail":"private log", "stage_detail":"private path"
    }))
    page.route("**/diagnostics", lambda route: route.fulfill(status=403, body="private failure"), times=1)
    submit = page.locator("form button[type=submit]")
    records = page.locator(".tools-history li")
    submit.click()
    expect(submit).to_have_text("重试")
    expect(records).to_contain_text("失败")
    expect(records).to_contain_text(job)
    expect(page.locator("[data-copy-result]")).to_be_hidden()
    for index in range(8):
        submit.click()
        expect(submit).to_have_text("再次调用")
        expect(records).to_have_count(min(8, index + 2))
    assert "失败" not in page.locator(".tools-history").inner_text()
    assert page.evaluate("window.calls") == [[f"/v1/platform/jobs/{job}/diagnostics", "GET"]] * 9
    page.evaluate("""() => {
      document.body.dataset.theme='dark';
      document.body.dataset.size='large';
      Object.defineProperty(navigator,'clipboard',{value:undefined});
    }""")
    page.get_by_role("button", name="复制结果").click()
    expect(page.locator(".tools-feedback")).to_contain_text("手动")
    assert "private" not in page.locator("main").inner_html()
    for width in (900, 390, 320):
        page.set_viewport_size({"width": width,"height": 780})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
    page.evaluate("id => start(id)", "JOB-" + "D" * 24)
    expect(records).to_have_count(0)
    expect(page.locator(".tools-result")).to_be_empty()
    assert job not in page.locator("main").inner_text()
    assert page.evaluate("!localStorage.length && !sessionStorage.length")
