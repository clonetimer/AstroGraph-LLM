"""Report-only review of evidence links, recorded actions and project handoffs."""

import os
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright

ASSETS = Path(__file__).resolve().parents[2] / "src" / "astrograph" / "resources"
A, B = ("JOB-" + ch * 24 for ch in "AB")


@pytest.fixture
def workspace():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("ASTROGRAPH_CHROMIUM_EXECUTABLE"),
            args=["--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 1130, "height": 850}, locale="zh-CN")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("http://workspace.test/", lambda route: route.fulfill(
            content_type="text/html", body='<body data-theme="light"><main id="host"></main></body>'))
        for name in ("mission_collaboration.js", "mission_plan.js", "mission_evidence.js"):
            page.route("http://workspace.test/" + name,
                       lambda r: r.fulfill(path=ASSETS / r.request.url.split("/")[-1], content_type="text/javascript"))
        page.goto("http://workspace.test/")
        for name in ("mission_console.css", "mission_plan.css", "mission_collaboration.css"):
            page.add_style_tag(content=(ASSETS / name).read_text(encoding="utf-8"))
        page.evaluate("""async () => {
          const {mountCollaboration} = await import('/mission_collaboration.js');
          const items = Array.from('ABCDE', (letter,i)=>({
            job_id:'JOB-'+letter.repeat(24), status:i===2?'RUNNING':'SUCCEEDED',
            artifact_kind:i===1?'PUBLIC_CASE':i===3?'R21_NATIVE_SNAPSHOT':'RESULT_LOG_REVIEW',
            fault_name:['反作用轮摩擦增大','热控异常'][i]
          }));
          window.ids=items.map(x=>x.job_id);
          window.logs=[]; window.saved=[]; window.jumps=[]; window.notes=[];
          window.review={
            candidates:[
              {fault_id:'A',fault_name:'反作用轮摩擦增大',diagnosis_source_ids:['D1-0001'],
               cause_hypotheses:[{text:'轮轴摩擦力矩增大，需独立核查。',basis_ids:['D1-0001']}],
               log_evidence_ids:['L1-0002','L1-0003'],reference_citation_ids:['R1-0001']},
              {fault_id:'B',fault_name:'供电波动',diagnosis_source_ids:['D2-0001']}
            ],
            evidence:[
              {evidence_id:'D1-0001',role:'diagnosis_results',excerpt:'候选 A',filename:'diagnosis.json'},
              {evidence_id:'L1-0002',role:'log_reports',excerpt:'12:42 电流上升 <img src=x>',filename:'轮组.log',
               locator:'line:2',sha256:'f'.repeat(64)},
              {evidence_id:'L1-0003',role:'log_reports',excerpt:'12:46 转速变化'},
              {evidence_id:'R1-0001',role:'references',excerpt:'维护记录'},
              {evidence_id:'D2-0001',role:'diagnosis_results',excerpt:'候选 B'}
            ]
          };
          window.report=id=>({...items.find(x=>x.job_id===id),
            agent_execution:id===ids[1]?{
              executed_actions:[
                {tool_id:'diagnosis.fuse',status:'COMPLETED_BY_EXISTING_GOVERNED_DIAGNOSTIC_KERNEL'},
                {tool_id:'rag.retrieve',status:'COMPLETED',hit_count:4,backend_receipt:'private credential'},
                {tool_id:'exploration.propose',status:'COMPLETED',proposal_count:1}
              ],
              investigation:{findings:[{kind:'CONTEXT',text:'记录显示温升',citation_ids:['ART-123']}],
                             required_observations:['补充热敏电阻读数']},
              exploration:{hypotheses:[{status:'UNVERIFIED',hypothesis:'读数存在偏差',citation_ids:['ART-123'],
                                        falsification_test:'比对温度参考通道'}]}
            }:{executed_actions:[],status:'NOT_EXECUTED_MATERIAL_REVIEW_ONLY'},
            analysis:id===ids[1]?{}:{result_log_review:review,material_reasoning:{
              candidates:[{fault_id:'A',log_evidence_matrix:{contradicting_ids:['MLOG-00005'],events:[
                {evidence_id:'MLOG-00005',excerpt:'12:47 轮速已恢复',filename:'轮组.log'}]},
                multi_hop:{knowledge_gap_codes:['MISSING_INDEPENDENT_SYMPTOM_OBSERVATION']}}]
            }}
          });
          window.request=async (url,options)=>{
            logs.push([url,options.method]);
            const id=url.split('/').at(-2);
            return url.endsWith('/report')?report(id):{
              schema_version:'astrograph-platform-job-diagnostics.v1',status:'SUCCEEDED',job_id:id,
              log_tail:'--- events.log ---\\n2026-12-12T09:15:00Z [CORE_DIAGNOSIS] raw private evidence'
            };
          };
          window.start=(options={})=>{
            window.dispose?.();
            window.dispose=mountCollaboration({host:document.querySelector('#host'),items,
              space:{name:'姿控分系统',job_ids:ids.slice(0,4)},canEdit:true,
              current:()=>true,api:request,openJob:(...args)=>jumps.push(args),navigate:(...args)=>jumps.push(args),
              toast:message=>notes.push(message),saveCard:async card=>{saved.push(card);return {id:'card1'}},...options});
          };
          start();
        }""")
        yield page
        browser.close()
        assert not errors, errors


def test_scoped_sources_and_manual_handoff(workspace):
    page = workspace
    assert page.locator("[data-co-job] option").evaluate_all("opts=>opts.map(o=>o.value)") == [A, B]
    assert page.evaluate("logs") == [[f"/v1/platform/jobs/{A}/report", "GET"]]
    expect(page.locator("[data-co-trace]")).to_contain_text("未执行智能体调查")
    page.locator('[data-co-group="logs"]').click()
    detail = page.locator("[data-co-detail]")
    expect(detail).to_contain_text("12:42 电流上升")
    expect(detail).to_contain_text("line:2")
    expect(detail.locator("img")).to_have_count(0)
    page.locator('[data-co-source="L1-0003"]').click()
    page.locator("[data-co-ask]").click()
    page.locator("[data-co-save]").click()
    assert page.evaluate("saved[0].job_id") == A
    assert page.evaluate("saved[0].evidence_ids") == ["L1-0003"]
    page.locator("[data-co-save]").click()
    assert page.evaluate("jumps") == [[A, "assistant", {"evidence_id": "L1-0003"}], ["board", "card1"]]
    page.locator('[data-co-group="counter"]').click()
    expect(detail).to_contain_text("轮速已恢复")
    expect(detail.locator("[data-co-ask]")).to_have_count(0)
    page.locator('[data-co-group="gaps"]').click()
    expect(detail).to_contain_text("缺少独立日志佐证")
    page.locator('[data-co-group="hypothesis"]').click()
    expect(detail).to_contain_text("轮轴摩擦力矩增大")
    page.locator("[data-co-candidate]").select_option("1")
    expect(detail).to_contain_text("候选 B")
    page.locator('[data-co-group="counter"]').click()
    expect(detail).not_to_contain_text("轮速已恢复")
    page.locator("[data-co-trace] summary").first.click()
    expect(page.locator(".mp-events")).to_contain_text("分析诊断依据")
    expect(page.locator("#host")).not_to_contain_text("raw private evidence")


def test_real_action_fields_only_and_mobile(workspace):
    page = workspace
    page.set_viewport_size({"width": 320, "height": 780})
    page.evaluate("document.body.dataset.theme='dark'; document.body.dataset.size='large'")
    page.locator('[data-co-group="logs"]').click()
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    page.locator("[data-co-job]").select_option(B)
    expect(page.locator("[data-co-map]")).to_have_count(0)
    expect(page.locator(".co-action")).to_have_count(3)
    page.locator(".co-action summary").nth(1).click()
    expect(page.locator(".co-action").nth(1)).to_contain_text("检索命中 4 项")
    expect(page.locator(".co-trace")).to_contain_text("比对温度参考通道")
    expect(page.locator(".co-trace")).to_contain_text("补充热敏电阻读数")
    expect(page.locator(".co-trace")).not_to_contain_text("private")
    page.locator("[data-co-save]").first.click()
    assert page.evaluate("saved[0].job_id") == B
    assert page.evaluate("saved[0].evidence_ids") == []
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")


def test_missing_and_ambiguous_sources_and_readonly_access(workspace):
    page = workspace
    page.evaluate("review.evidence.push({...review.evidence[0]});start({canEdit:false})")
    detail = page.locator("[data-co-detail]")
    expect(detail).to_contain_text("编号缺失、重复")
    expect(detail.locator("[data-co-ask]")).to_have_count(0)
    page.locator('[data-co-group="logs"]').click()
    expect(page.locator("[data-co-save]")).to_have_count(0)
    page.evaluate("review.candidates=[];start({space:null})")
    expect(page.locator("[data-co-candidate]")).to_be_hidden()
    expect(page.locator(".co-note")).to_contain_text("未提出故障候选")
    page.locator('[data-co-group="logs"]').click()
    expect(detail).to_contain_text("电流上升")
    expect(page.locator("[data-co-save]")).to_have_count(0)
    page.evaluate("start({items:[]})")
    expect(page.locator("#host")).to_contain_text("关联已完成的报告")


def test_old_report_and_invalid_receipts_do_not_leak(workspace):
    page = workspace
    page.evaluate("""start({api:(path,o)=>path.endsWith(ids[0]+'/report')?
      new Promise(resolve=>{window.finish=()=>resolve(report(ids[0]));window.signal=o.signal}):request(path,o)})""")
    page.locator("[data-co-job]").select_option(B)
    assert page.evaluate("signal.aborted")
    page.evaluate("finish()")
    expect(page.locator(".co-action")).to_have_count(3)
    expect(page.locator("[data-co-map]")).to_have_count(0)
    page.evaluate("start({api:async ()=>report(ids[1])})")
    expect(page.locator("#host")).to_contain_text("无法读取或核对当前报告")
    expect(page.locator("[data-co-report]")).to_be_disabled()
    page.evaluate("start({api:async (path,o)=>path.endsWith('/diagnostics')?{job_id:ids[1]}:request(path,o)})")
    page.locator("[data-co-trace] summary").first.click()
    expect(page.locator(".co-trace")).to_contain_text("阶段记录暂不可用")


def test_unavailable_selection_and_retry_do_not_silently_switch_job(workspace):
    page = workspace
    page.evaluate("logs.length=0;start({jobId:ids[4]})")
    expect(page.locator("[data-co-job]")).to_have_value("")
    expect(page.locator("[data-co-report]")).to_be_disabled()
    assert page.evaluate("logs") == []
    page.locator("[data-co-job]").select_option(A)
    expect(page.locator("[data-co-detail]")).to_contain_text("候选 A")
    page.evaluate("""() => {
      let once=true;
      start({api:async (path,o)=>{
        if(once){once=false;throw Error('private backend path')}
        return request(path,o);
      },openJob:()=>new Promise((resolve,reject)=>{window.fail=reject})});
    }""")
    expect(page.locator("#host")).not_to_contain_text("private backend path")
    page.get_by_role("button", name="重新读取").click()
    page.locator("[data-co-ask]").click()
    expect(page.locator("[data-co-job]")).to_be_disabled()
    page.evaluate("fail()")
    expect(page.locator("[data-co-job]")).to_be_enabled()
    assert page.evaluate("notes.at(-1)") == "报告暂不可用，请刷新重试。"


def test_approved_path_keeps_direction_source_and_scope(workspace, tmp_path):
    from tests.test_material_multihop_reasoning import FAULT, SCOPE, log, reviewed, run
    from tests.ui.test_mission_modes import capture

    page = workspace
    memory, _ = reviewed(tmp_path)
    hop = run(memory, log("飞轮电流升高 告警"))
    page.evaluate("""({hop,fault,scope})=>{
      const old=report;
      document.body.style.padding='18px';
      review.equipment_scope=scope;
      review.evidence[0].excerpt='上游诊断提出反作用轮摩擦增大候选，需核对轮组电流和转速记录。';
      review.candidates[0].fault_id=fault;
      window.report=id=>{
        const result=old(id);
        result.analysis.material_reasoning.candidates=[{fault_id:fault,multi_hop:hop}];
        return result;
      };
      start({space:{name:'合成演示 · 反作用轮故障关联核查',job_ids:[ids[0]]}});
    }""", {"hop": hop, "fault": FAULT, "scope": SCOPE})
    paths = page.locator("[data-co-paths]")
    paths.locator("summary").click()
    expect(paths).to_contain_text("不能证明本次故障的传播因果")
    paths.locator(".co-hop").nth(1).click()
    expect(paths.locator("blockquote")).to_contain_text("引起")
    expect(paths).to_contain_text("reviewed-manual.md")
    expect(paths).to_contain_text("line:1-4")
    page.set_viewport_size({"width": 1190, "height": 1060})
    capture(page, "knowledge-path")
    reverse = next(i for i, path in enumerate(hop["approved_paths"]) if path["contains_reverse_association"])
    paths.locator("select").select_option(str(reverse))
    paths.locator(".co-hop").filter(has_text="逆向关联").first.click()
    expect(paths).to_contain_text("路径受限")
    expect(paths.locator(".co-quote")).to_contain_text("逆向关联")
    page.set_viewport_size({"width": 320, "height": 780})
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    page.locator("[data-co-candidate]").select_option("1")
    expect(paths).to_contain_text("暂无可核对")
    expect(paths.locator(".co-hop")).to_have_count(0)
    page.evaluate("review.equipment_scope='OTHER'; start()")
    expect(paths).to_contain_text("暂无可核对")
    expect(paths.locator("blockquote")).to_have_count(0)
