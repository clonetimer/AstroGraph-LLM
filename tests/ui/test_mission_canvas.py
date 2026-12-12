"""Browser checks for the project canvas, using only synthetic materials."""

import os
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright

RESOURCES = Path(__file__).resolve().parents[2] / "src" / "astrograph" / "resources"
A, B = ("JOB-" + ch * 24 for ch in "AB")


@pytest.fixture
def canvas():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("ASTROGRAPH_CHROMIUM_EXECUTABLE"),
            args=["--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 1280, "height": 960}, locale="zh-CN")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_content('<body data-theme="light"><main id="target"></main></body>')
        for name in ("mission_console.css", "mission_canvas.css"):
            page.add_style_tag(content=(RESOURCES / name).read_text(encoding="utf-8"))
        script = (RESOURCES / "mission_canvas.js").read_text(encoding="utf-8")
        page.add_script_tag(type="module", content=script + "\nwindow.mount = mountCanvas;")
        page.wait_for_function("!!window.mount")
        page.evaluate(r"""() => {
          const items = Array.from('ABCDE', letter => ({
            job_id:'JOB-'+letter.repeat(24), fault_name:letter+' 组日志',
            status:letter==='C'?'FAILED':'SUCCEEDED',
            artifact_kind:letter==='D'?'DOCUMENT':'RESULT_LOG_REVIEW'
          }));
          const ids = items.map(row => row.job_id);
          window.makeReport = id => ({
            ...items.find(row=>row.job_id===id),
            completed_at:'2026-12-12T15:12:53Z',
            analysis_engine:id===ids[0]?{kind:'llm',name:'模型甲'}:{kind:'rules'},
            analysis:{
              result_log_review:{
                equipment_scope:'星载计算机',
                candidates:[{fault_id:'F-1',fault_name:id===ids[0]?'时钟漂移':'时间戳不同步',
                             log_evidence_ids:['L1-0002']}],
                evidence_gaps:id===ids[0]?['缺少对时记录','缺少基准数据']:[],
                evidence:[{
                  evidence_id:'L1-0002',filename:'operations.log',role:'log_reports',
                  locator:'line:2',excerpt:'时间戳异常\n<img src=x onerror=alert(1)>',sha256:'f'.repeat(64)
                }]
              },
              material_reasoning:{
                answer_policy:{all_candidates_abstained:id===ids[0]},
                candidates:id===ids[0]?[{fault_id:'F-1',multi_hop:{
                  knowledge_gap_codes:['MISSING_INDEPENDENT_SYMPTOM_OBSERVATION']
                }}]:[]
              },
              knowledge_enrichment:{model_explanation:{status:'AVAILABLE_REQUIRES_EXPERT_REVIEW'}}
            }
          });
          const space = {
            id:'space1',name:'数据复核',note:'复核时间基准',job_ids:ids.slice(0,4),
            clips:[{id:'clip1',job_id:ids[0],source:'证据问答',question:'有日志吗？',
                    answer:'请核对日志第二行。',evidence_ids:['L1-0002']}]
          };
          window.reads=[]; window.saves=[]; window.jumps=[]; window.messages=[];
          window.start = (options={}) => {
            window.dispose?.();
            window.dispose = mount({
              host:document.querySelector('#target'),space,items,
              api:async url=>{ reads.push(url); return makeReport(url.split('/').at(-2)); },
              current:()=>true,openJob:(...args)=>jumps.push(args),canEdit:true,
              toast:m=>messages.push(m),update:async patch=>saves.push(patch),...options
            });
          };
          start();
        }""")
        yield page
        browser.close()
        assert not errors, errors


def test_canvas_compares_only_selected_project_materials_and_exports_sources(canvas):
    page = canvas
    a, b = page.get_by_label("报告 A"), page.get_by_label("报告 B")
    assert page.evaluate("reads") == []
    assert a.locator("option").evaluate_all("rows => rows.map(row => row.value)") == ["", A, B]
    a.select_option(A)
    assert b.locator(f'option[value="{A}"]').evaluate("option => option.disabled")
    b.select_option(B)
    assert page.evaluate("reads") == [f"/v1/platform/jobs/{i}/report" for i in (A, B)]
    expect(page.get_by_text("证据不足，无法确诊")).to_be_visible()
    expect(page.get_by_text("假设待复核")).to_be_visible()
    expect(page.get_by_text("缺少对时记录")).to_be_visible()
    expect(page.get_by_text("F-1 · 缺少独立日志佐证")).to_be_visible()
    page.get_by_role("button", name="查看证据 L1-0002").first.click()
    expect(page.get_by_text("operations.log · line:2").first).to_be_visible()
    expect(page.get_by_text("operations.log · line:2").last).to_be_hidden()
    expect(page.locator("img")).to_have_count(0)
    expect(page.locator(".mc-sources p").first).to_contain_text("<img")
    with page.expect_download() as download:
        page.get_by_role("button", name="导出摘要").click()
    assert download.value.suggested_filename.endswith(".md")
    result = download.value.path().read_text(encoding="utf-8")
    for text in [A, B, "模型甲", "规则引擎", "时钟漂移", "时间戳不同步", "operations.log", "line:2",
                 "关联编号 L1-0002", "复核时间基准", "请核对日志第二行。", "\n    <img src=x", "f" * 64]:
        assert text in result
    page.get_by_role("button", name="查看原报告").last.click()
    assert page.evaluate("jumps[0].slice(0,2)") == [B, "report"]
    page.set_viewport_size({"width": 360, "height": 900})
    page.evaluate("document.body.dataset.theme='dark'")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert b.bounding_box()["y"] > a.bounding_box()["y"] + 120


def test_clip_followup_copy_removal_and_read_only_access(canvas):
    page = canvas
    page.evaluate("""Object.defineProperty(navigator,'clipboard',
                  {configurable:true,value:{writeText:async text=>window.copied=text}})""")
    page.get_by_text("有日志吗？").click()
    page.get_by_text("复制摘录").click()
    assert all(text in page.evaluate("copied") for text in [A, "请核对日志第二行。", "L1-0002"])
    page.get_by_text("继续追问").click()
    assert page.evaluate("jumps[0].slice(0,2)") == [A, "assistant"]
    assert page.evaluate("jumps[0][2].id") == "clip1"
    page.once("dialog", lambda dialog: dialog.accept())
    page.get_by_text("移除").click()
    expect(page.get_by_text("有日志吗？")).to_have_count(0)
    assert page.evaluate("saves") == [{"clips": []}]
    page.evaluate("start({canEdit:false})")
    expect(page.get_by_role("textbox")).not_to_be_editable()
    expect(page.get_by_text("保存笔记", exact=True)).to_be_hidden()
    expect(page.get_by_text("移除")).to_have_count(0)
    page.evaluate("start({space:null})")
    expect(page.locator(".mc-personal")).to_be_hidden()
    expect(page.get_by_text("导出摘要")).to_be_disabled()
    expect(page.get_by_label("报告 A").locator("option")).to_have_count(4)


def test_note_conflict_and_typing_during_save_retain_draft(canvas):
    page = canvas
    page.evaluate("""start({update:async patch=>{
      saves.push(patch);
      if(saves.length===1) throw {status:409};
      await new Promise(resolve=>window.release=resolve);
    }})""")
    note, save = page.get_by_role("textbox"), page.get_by_text("保存笔记", exact=True)
    note.fill("笔记初稿")
    page.once("dialog", lambda dialog: dialog.dismiss())
    assert page.evaluate("dispose.canLeave()") is False
    save.click()
    expect(note).to_have_value("笔记初稿")
    expect(save).to_be_enabled()
    assert "项目已更新" in page.evaluate("messages.at(-1)")
    save.click()
    assert page.evaluate("dispose.canLeave()") is False
    note.fill("补充了一项")
    page.evaluate("release()")
    expect(save).to_be_enabled()
    expect(page.get_by_text("导出摘要")).to_be_disabled()
    save.click()
    page.evaluate("release()")
    expect(page.get_by_text("导出摘要")).to_be_enabled()
    assert page.evaluate("saves.at(-1)") == {"note": "补充了一项"}
    assert page.evaluate("dispose.canLeave()") is True


def test_canvas_ignores_stale_responses_and_rejects_mismatched_reports(canvas):
    page = canvas
    page.evaluate("""() => {
      window.queue=[];
      start({api:(url,{signal})=>new Promise(resolve=>queue.push({signal,resolve}))});
    }""")
    a = page.get_by_label("报告 A")
    a.select_option(A)
    a.select_option(B)
    assert page.evaluate("queue[0].signal.aborted")
    page.evaluate("id=>queue[1].resolve(makeReport(id))", B)
    page.evaluate("id=>queue[0].resolve(makeReport(id))", A)
    expect(page.get_by_text("时间戳不同步 · F-1")).to_be_visible()
    expect(page.get_by_text("时钟漂移 · F-1")).to_have_count(0)
    a.select_option(A)
    page.evaluate("id=>queue[2].resolve(makeReport(id))", B)
    expect(page.get_by_text("导出摘要")).to_be_disabled()
    page.get_by_text("重新读取").click()
    page.evaluate("start({items:[]})")
    assert page.evaluate("queue[3].signal.aborted")
    page.evaluate("id=>queue[3].resolve(makeReport(id))", A)
    expect(page.locator(".mc-board")).to_contain_text("暂无已完成的材料报告")
    expect(page.get_by_text("时钟漂移 · F-1")).to_have_count(0)
