"""Browser contract for reviewing selected excerpts and approving a model plan draft."""
import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect

from tests.ui.test_mission_modes import desktop

ASSETS = Path(__file__).resolve().parents[2] / "src" / "astrograph" / "resources"
A, B = ("JOB-" + x * 24 for x in "AB")


@pytest.fixture
def planning(desktop):
    page = desktop
    page.set_default_timeout(5000)
    origin = "https://planning.test/"
    page.route(origin + "mission_*", lambda r: r.fulfill(path=ASSETS / r.request.url.split("/")[-1]))
    page.route(origin, lambda r: r.fulfill(content_type="text/html", body="""
        <!doctype html><html lang="zh-CN"><head>
        <link rel="stylesheet" href="mission_console.css">
        <link rel="stylesheet" href="mission_evidence.css">
        <link rel="stylesheet" href="mission_workflow.css">
        <link rel="stylesheet" href="mission_planning.css"></head>
        <body data-theme="light"><div class="mission-workflow"></div>
        <script type="module">import {openPlanning} from './mission_planning.js';
        window.openPlanning=openPlanning;</script></body></html>
    """))
    page.goto(origin)
    page.wait_for_function("typeof window.openPlanning==='function'")
    page.evaluate("""([a,b])=>{
      const jobs=[a,b,'JOB-'+'C'.repeat(24),'JOB-'+'D'.repeat(24)].map((job_id,n)=>({
        job_id, status:n===2?'RUNNING':'SUCCEEDED', task:'反作用轮任务 '+n,
        artifact_kind:n===3?'R21_NATIVE_SNAPSHOT':'RESULT_LOG_REVIEW'
      }));
      window.engines=[
        {kind:'llm',available:true,name:'模型 A',engine_id:'auto'},
        {kind:'llm',available:true,name:'模型 B',engine_id:'llm:b'},
        {kind:'llm',available:false,name:'模型 C',engine_id:'llm:c'},
        {kind:'rules',available:true,name:'本地规则',engine_id:'rules'}
      ];
      window.report=job_id=>({...jobs.find(j=>j.job_id===job_id),analysis:{result_log_review:{evidence:[
        {evidence_id:'L1-0001',role:'log_reports',excerpt:'  '+job_id.at(-1)+'📡'.repeat(419)+'截断尾部'},
        {evidence_id:'D1-0001',role:'diagnosis_results',excerpt:'<img src=bad>电流升高'},
        {evidence_id:'R1-0001',role:'references',excerpt:'未选择的材料'}
      ]}}});
      window.result={
        job_id:b,engine_id:'llm:b',steps:[
          {title:'核查日志',kind:'report',keyword:'',reason:'<script>待核对',evidence_ids:['L1-0001']},
          {title:'检索公开图谱',kind:'graph.search',keyword:'轮速',reason:'交叉核验',evidence_ids:['D1-0001']}
        ]
      };
      window.posts=[];window.reads=[];window.applied=[];window.active=true;window.allowed=true;
      window.start=(options={})=>{
        window.closePlanner?.();
        window.closePlanner=openPlanning({
          host:document.querySelector('.mission-workflow'),goal:'  复核轮速变化  ',jobs,jobId:b,
          current:()=>active,toast:()=>{},accept:(steps,mode)=>{applied.push({steps,mode});return allowed},
          api:async (url,init={})=>{
            if(init.method==='POST'){
              window.ifMatch=init.headers["If-Match"];
              posts.push([url,JSON.parse(init.body)]);
              return window.onPost?onPost(init.signal):result;
            }
            reads.push(url);
            if(url.endsWith('analysis-engines'))return {engines};
            const job=url.split('/').at(-2);
            return window.onRead?onRead(job):report(job);
          },...options
        });
      };
    }""", [A, B])
    return page


def preview(page):
    page.locator("[data-mp-engine]").select_option("llm:b")
    page.get_by_label("选择证据 L1-0001").check()
    page.get_by_label("选择证据 D1-0001").check()
    page.locator("[data-mp-preview]").click()


def test_preview_exact_excerpts_then_apply_only_selected_suggestions(planning):
    page = planning
    page.evaluate("start()")
    expect(page.locator("[data-mp-job] option")).to_have_count(2)
    expect(page.locator("[data-mp-job]")).to_have_value(B)
    expect(page.locator("[data-mp-engine] option")).to_have_count(2)
    expect(page.locator("[data-mp-preview]")).to_be_disabled()
    preview(page)
    body = page.locator(".mp-dialog").inner_text()
    assert "复核轮速变化" in body and "模型 B" in body and B in body and "B" + "📡" * 419 in body
    assert "截断尾部" not in body and "未选择的材料" not in body and "<img src=bad>" in body
    assert page.evaluate("posts.length") == 0
    page.locator("[data-mp-send]").click()
    expect(page.locator("[data-mp-result]")).to_contain_text("<script>待核对")
    expect(page.locator(".mp-dialog img, .mp-dialog script")).to_have_count(0)
    assert page.evaluate("posts") == [[f"/v1/platform/jobs/{B}/mission-plan", {
        "goal": "复核轮速变化", "engine_id": "llm:b", "evidence_ids": ["L1-0001", "D1-0001"]}]]
    expect(page.locator("[data-mp-apply]")).to_be_disabled()
    page.locator("[data-mp-all]").click()
    page.locator("[data-mp-step]").first.uncheck()
    page.locator("[data-mp-mode]").select_option("replace")
    page.evaluate("allowed=false")
    page.locator("[data-mp-apply]").click()
    expect(page.locator(".mp-dialog")).to_be_visible()
    page.evaluate("allowed=true")
    page.locator("[data-mp-apply]").click()
    expect(page.locator(".mp-dialog")).to_have_count(0)
    assert page.evaluate("applied.at(-1)") == {"mode": "replace", "steps": [{
        "title": "检索公开图谱", "kind": "graph.search", "keyword": "轮速",
        "reason": "交叉核验", "evidence_ids": ["D1-0001"], "job_id": "", "source_job_id": B,
    }]}
    assert page.evaluate("posts.length") == 1


def test_changed_report_discards_selection_and_late_reads(planning):
    page = planning
    page.evaluate("start()")
    page.get_by_label("选择证据 L1-0001").check()
    page.evaluate("()=>{window.onRead=job=>new Promise(resolve=>window.release=()=>resolve(report(job)))}")
    page.locator("[data-mp-job]").select_option(A)
    expect(page.locator("[data-mp-preview]")).to_be_disabled()
    page.evaluate("window.onRead=null")
    page.locator("[data-mp-job]").select_option(B)
    expect(page.get_by_label("选择证据 L1-0001")).not_to_be_checked()
    page.evaluate("release()")
    expect(page.locator(".ev-quote").first).to_contain_text("B📡")
    expect(page.locator("[data-mp-preview]")).to_be_disabled()
    page.evaluate("job=>{window.onRead=()=>report(job)}", B)
    page.locator("[data-mp-job]").select_option(A)
    expect(page.locator(".ev-card")).to_have_count(0)
    assert page.evaluate("posts.length") == 0


def test_cancel_and_dispose_ignore_late_model_results(planning):
    page = planning
    page.evaluate("""()=>{
      window.onPost=signal=>new Promise(resolve=>{
        window.signal=signal;window.release=()=>resolve(result)
      });
      start();
    }""")
    preview(page)
    page.locator("[data-mp-send]").click()
    page.wait_for_function("window.signal !== undefined")
    page.locator("[data-mp-stop]").click()
    assert page.evaluate("signal.aborted")
    page.evaluate("release()")
    expect(page.locator("[data-mp-result]")).to_be_hidden()
    page.locator("[data-mp-send]").click()
    page.wait_for_function("posts.length===2")
    page.evaluate("closePlanner();release()")
    expect(page.locator(".mp-dialog")).to_have_count(0)
    assert page.evaluate("signal.aborted && posts.length===2 && applied.length===0")


def test_reject_unselected_sources_or_unsupported_actions(planning):
    page = planning
    page.evaluate("start()")
    preview(page)
    for override in [{"evidence_ids": ["R1-0001"]}, {"kind": "upload"}, {"keyword": "hidden"}]:
        page.evaluate("override=>{window.onPost=()=>({...result,steps:[{...result.steps[0],...override}]})}", override)
        page.locator("[data-mp-send]").click()
        expect(page.locator(".mp-dialog [role=alert]")).to_be_visible()
        expect(page.locator("[data-mp-result]")).to_be_hidden()
    assert page.evaluate("applied.length") == 0


def test_unavailable_model_and_small_dark_screen(planning):
    page = planning
    page.set_viewport_size({"width": 320, "height": 740})
    page.evaluate("document.body.dataset.theme='dark';document.body.dataset.size='large';start({jobs:[]})")
    expect(page.locator(".mp-dialog")).to_contain_text("材料报告")
    page.keyboard.press("Escape")
    assert page.evaluate("reads.length") == 0
    page.evaluate("window.catalog=engines;engines=[];start()")
    expect(page.locator("[data-mp-engine]")).to_be_disabled()
    expect(page.locator("[data-mp-preview]")).to_be_disabled()
    page.locator("[data-mp-close]").click()
    page.evaluate("engines=catalog;start()")
    for action in (lambda: preview(page), lambda: page.locator("[data-mp-send]").click(), lambda: None):
        assert page.evaluate("""() => [...document.querySelectorAll('.mp-dialog,.mp-body')].every(
          el=>el.scrollWidth<=el.clientWidth+1 && el.getBoundingClientRect().right<=innerWidth)""")
        action()
    page.locator("[data-mp-step]").first.check()
    page.locator("[data-mp-apply]").click()
    assert page.evaluate("applied[0].steps[0].job_id") == B


def test_preview_digest_and_report_change_require_fresh_selection(planning):
    page = planning
    page.evaluate("""() => {
      window.onPost=()=>{throw Object.assign(new Error("private backend error"),{status:412})};
      start();
    }""")
    preview(page)
    page.locator("[data-mp-send]").click()
    expect(page.locator(".mp-dialog [role=alert]")).to_contain_text("原文已变更")
    expect(page.locator(".mp-dialog")).not_to_contain_text("private backend error")
    expect(page.get_by_label("选择证据 D1-0001")).not_to_be_checked()
    expect(page.locator("[data-mp-preview]")).to_be_disabled()
    pairs = [["L1-0001", "B" + "📡" * 419], ["D1-0001", "<img src=bad>电流升高"]]
    digest = hashlib.sha256(json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    assert page.evaluate("window.ifMatch") == f'"{digest}"'
    assert page.evaluate("posts.length===1 && applied.length===0")
