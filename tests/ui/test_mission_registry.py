"""Project plugin configuration, scoped read-only previews and report projections."""
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect

from tests.ui.test_mission_modes import desktop

RESOURCES = Path(__file__).resolve().parents[2] / "src" / "astrograph" / "resources"
A, B, C = ("JOB-" + letter * 24 for letter in "ABC")


@pytest.fixture
def registry(desktop):
    page = desktop
    page.set_default_timeout(5000)
    root = "http://localhost:45067/"
    for asset in ("mission_registry.js", "mission_registry.css", "mission_tools.js", "mission_console.css"):
        page.route(root + asset, lambda r, req: r.fulfill(path=RESOURCES / req.url.split("/")[-1]))
    page.route(root, lambda r: r.fulfill(content_type="text/html; charset=utf-8", body="""
      <link rel="stylesheet" href="mission_console.css"><link rel="stylesheet" href="mission_registry.css">
      <body data-theme="light"><main class="content"></main>
      <script type="module">
        import {mountRegistry} from './mission_registry.js';
        import {executeToolStep} from './mission_tools.js';
        window.run = executeToolStep;
        window.mount = mountRegistry;
      </script>"""))
    page.goto(root)
    page.wait_for_function("typeof window.mount==='function'")
    page.evaluate("""([a,b,c])=>{
      window.calls=[];window.writes=[];window.moves=[];window.messages=[];
      window.project={id:'space',name:'姿控系统复核',revision:1,job_ids:[a,b],plugins:[]};
      window.result={
        schema_version:'astrograph-upload-report.v1',job_id:a,status:'SUCCEEDED',artifact_kind:'RESULT_LOG_REVIEW',
        analysis:{result_log_review:{schema_version:'astrograph-result-log-root-cause-review.v1',
          candidates:[{fault_id:'private',log_evidence_ids:['L1'],reference_citation_ids:[]}],
          evidence_gaps:['private reason'],evidence:[
            {role:'diagnosis_results',evidence_id:'D1',excerpt:'private text'},
            {role:'log_reports',evidence_id:'L1',filename:'/private/log.txt'}
          ]}}};
      window.persist=async patch=>{
        writes.push(patch);
        project={...project,...structuredClone(patch),revision:project.revision+1};
        return structuredClone(project);
      };
      window.start=(options={})=>{
        window.dispose?.();
        window.dispose=mount({host:document.querySelector('main'),current:()=>true,
          space:structuredClone(project),canEdit:true,jobId:b,update:persist,
          items:[a,b,c].map((job_id,i)=>({job_id,artifact_kind:'RESULT_LOG_REVIEW',
            task:['反作用轮电流核查','待执行任务','其他项目'][i], status:i===1?'RUNNING':'SUCCEEDED'})),
          api:async(path,opts)=>{calls.push([path,opts.method]);return result;},
          createProject:()=>moves.push('create'),navigate:(...args)=>moves.push(args),
          toast:t=>messages.push(t),...options});
      };
      start();
    }""", [A, B, C])
    return page


def register(page, kind="report.evidence", name="轮速报告证据"):
    page.locator(f'[data-mr-adapter="{kind}"]').click()
    page.locator("[data-mr-register]").click()
    expect(page.locator("[data-mr-kind]")).to_have_value(kind)
    page.locator("[data-mr-name]").fill(name)
    if kind == "graph.search":
        page.locator("[data-mr-keyword]").fill("反作用轮")
    page.locator("[data-mr-save]").click()


def test_register_preview_enable_edit_and_delete(registry):
    page = registry
    expect(page.locator("[data-mr-adapter]")).to_have_count(5)
    register(page)
    expect(page.locator("[data-mr-instance]")).to_contain_text("轮速报告证据")
    assert page.evaluate("calls.length") == 0
    assert page.locator("[data-mr-job] option").all_text_contents()[0].startswith("反作用轮")
    expect(page.locator("[data-mr-job] option")).to_have_count(1)
    expect(page.locator("[data-mr-job]")).to_have_value(A)
    page.locator("[data-mr-run]").click()
    result = page.locator("[data-mr-result]")
    expect(result).to_contain_text("运行日志")
    assert "private" not in result.inner_text()
    assert page.evaluate("calls") == [[f"/v1/platform/jobs/{A}/report", "GET"]]
    plugin = page.evaluate("project.plugins[0]")
    assert len(plugin["id"]) == 32 and plugin["enabled"]
    page.locator("[data-mr-workflow]").click()
    assert page.evaluate("moves") == [["workflow", {"pluginId": plugin["id"], "jobId": A}]]
    page.locator("[data-mr-toggle]").click()
    expect(page.locator("[data-mr-run]")).to_be_disabled()
    expect(page.locator("[data-mr-workflow]")).to_be_disabled()
    page.locator("[data-mr-edit]").click()
    page.locator("[data-mr-name]").fill("新名字 <img>")
    page.locator("[data-mr-kind]").select_option("graph.search")
    page.locator("[data-mr-keyword]").fill("轮速")
    page.locator("[data-mr-save]").click()
    assert page.evaluate("project.plugins[0].keyword") == "轮速"
    expect(page.locator("[data-mr-instance] img")).to_have_count(0)
    page.once("dialog", lambda dlg: dlg.accept())
    page.locator("[data-mr-remove]").click()
    assert page.evaluate("project.plugins") == []
    assert page.evaluate("calls.length") == 1


def test_linked_plugin_preserves_binding_and_name_conflict_remains_editable(registry):
    page = registry
    register(page, "graph.search", "已关联查询")
    page.evaluate("project.workflow={steps:[{plugin_id:project.plugins[0].id}]};start()")
    expect(page.locator("[data-mr-remove]")).to_be_disabled()
    page.locator("[data-mr-toggle]").click()
    assert not page.evaluate("project.plugins[0].enabled")
    page.locator("[data-mr-edit]").click()
    expect(page.locator("[data-mr-kind]")).to_be_disabled()
    expect(page.locator("[data-mr-keyword]")).to_be_disabled()
    page.locator("[data-mr-name]").fill("保留关联")
    page.locator("[data-mr-save]").click()
    assert page.evaluate("project.plugins[0].name") == "保留关联"
    register(page, "job.diagnostics", "保留关联")
    expect(page.locator("dialog")).to_contain_text("名称")
    assert page.evaluate("writes.length") == 3
    page.evaluate("start({update:async()=>{throw {status:409,message:'private'}}})")
    register(page, "job.diagnostics", "我的草稿")
    expect(page.locator("dialog")).to_contain_text("刷新")
    expect(page.locator("[data-mr-name]")).to_have_value("我的草稿")
    assert "private" not in page.locator("main").inner_text()


def test_view_only_capacity_and_mobile(registry):
    page = registry
    page.evaluate("start({space:null})")
    expect(page.locator("[data-mr-adapter]")).to_have_count(5)
    expect(page.locator("[data-mr-register]")).not_to_be_visible()
    page.locator("[data-mr-create]").click()
    assert page.evaluate("moves") == ["create"]
    page.evaluate("""() => {
      project.plugins = Array.from({length:24},(_,i)=>({
        name:'飞轮'.repeat(20)+i,id:String(i).padStart(32,'0'),kind:'graph.search',
        keyword:'飞轮'.repeat(50),enabled:true}));
      start({canEdit:false});
    }""")
    expect(page.locator("[data-mr-instance]")).to_have_count(24)
    expect(page.locator("[data-mr-register], [data-mr-toggle], [data-mr-run]")).not_to_be_visible()
    page.evaluate("document.body.dataset.theme='dark';document.body.dataset.size='large';start()")
    expect(page.locator("[data-mr-register]")).to_be_disabled()
    page.locator("[data-mr-edit]").click()
    for width in (860, 390, 320):
        page.set_viewport_size({"width": width, "height": 820})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
        assert page.evaluate("document.querySelector('dialog').scrollWidth <= document.querySelector('dialog').clientWidth+1")
    assert page.evaluate("[calls,writes]") == [[], []]


def test_report_projections_and_malformed_responses(registry):
    outputs = registry.evaluate("""async id=>{
      const evaluate=(kind,change=()=>{})=>{
        const data=structuredClone(result);
        change(data,data.analysis.result_log_review);
        return run({api:async()=>data,step:{kind,job_id:id},members:new Set([id]),current:()=>true})
          .catch(()=>null);
      };
      const invalid=[
        d=>d.job_id='JOB-'+'F'.repeat(24),
        d=>d.schema_version='other', d=>d.status='RUNNING',d=>d.artifact_kind='R21_NATIVE_SNAPSHOT',
        d=>d.analysis.artifact_kind="PUBLIC_CASE",
        (_,r)=>r.schema_version='other',(_,r)=>r.evidence[0].role='constructor',
        (_,r)=>r.evidence.push(r.evidence[0]),(_,r)=>delete r.evidence,
      ];
      return Promise.all([evaluate('report.evidence'),evaluate('report.gaps'),
        ...invalid.flatMap(change=>['report.evidence','report.gaps'].map(kind=>evaluate(kind,change))),
        evaluate('report.gaps',(_,r)=>r.evidence_gaps=[{}]),
        evaluate('report.gaps',(_,r)=>r.candidates=[null])
      ]);
    }""", A)
    assert all("private" not in output for output in outputs[:2])
    assert "运行日志 · 1" in outputs[0]
    assert "故障候选 · 1" in outputs[1] and "证据缺口 · 1" in outputs[1]
    assert not any(outputs[2:])


def test_switching_instance_discards_pending_preview(registry):
    page = registry
    register(page)
    register(page, "job.diagnostics", "状态查询")
    page.evaluate("""start({api:async(_path,opts)=>new Promise(resolve=>{
      window.signal=opts.signal;window.finish=()=>resolve(result);
    })})""")
    page.locator("[data-mr-instance]").filter(has_text="轮速报告证据").click()
    page.locator("[data-mr-run]").click()
    page.wait_for_function("!!window.signal")
    page.locator("[data-mr-instance]").filter(has_text="状态查询").click()
    page.evaluate("finish()")
    assert page.evaluate("window.signal.aborted")
    expect(page.locator("[data-mr-result]")).not_to_contain_text("运行日志")
    assert page.evaluate("writes.length") == 2


def test_revision_check_stops_changed_plugin_before_query(registry):
    page = registry
    register(page)
    page.evaluate("start({checkPlugin:async id=>{window.seen=id;throw Error('private')}})")
    page.locator("[data-mr-run]").click()
    expect(page.locator("[data-mr-result]")).to_contain_text("刷新")
    assert page.evaluate("window.seen===project.plugins[0].id")
    assert page.evaluate("calls") == []


def test_save_in_flight_locks_actions_and_navigation(registry):
    page = registry
    page.evaluate("""start({update: patch=>new Promise(resolve=>{
      window.resume=()=>resolve(persist(patch));
    })})""")
    register(page)
    page.wait_for_function("!!window.resume")
    assert page.evaluate("dispose.canLeave()") is False
    page.keyboard.press("Escape")
    expect(page.locator("dialog")).to_be_visible()
    page.evaluate("resume()")
    expect(page.locator("dialog")).to_be_hidden()
    assert page.evaluate("dispose.canLeave()") is True
    assert page.evaluate("writes.length") == 1
