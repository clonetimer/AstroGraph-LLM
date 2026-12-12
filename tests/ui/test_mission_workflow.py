"""Browser checks for explicit tool approval and resumable project workflows."""
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright

from tests.ui.test_mission_real_http_20261011 import launch

RESOURCES = Path(__file__).resolve().parents[2] / "src" / "astrograph" / "resources"
A, B, C = ("JOB-" + letter * 24 for letter in "ABC")


@pytest.fixture
def workflow():
    with sync_playwright() as driver:
        browser = launch(driver)
        page = browser.new_page(viewport={"width": 1180, "height": 900}, locale="zh-CN")
        page.set_default_timeout(5000)
        errors, requests = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: requests.append(request.url))
        page.set_content('<body data-theme="light"><main class="content"></main></body>')
        for filename in ("mission_console.css", "mission_workflow.css"):
            page.add_style_tag(content=(RESOURCES / filename).read_text(encoding="utf-8"))
        script = (RESOURCES / "mission_workflow.js").read_text(encoding="utf-8")
        page.add_script_tag(type="module", content=script + "\nwindow.mount = mountWorkflow;")
        page.wait_for_function("typeof window.mount === 'function'")
        page.evaluate("""([a,b,c]) => {
          const items = [a,b,c].map((job_id,i)=>({
            job_id, task:['热控异常','时钟漂移','其他项目'][i],
            status:i===1?'RUNNING':'SUCCEEDED', artifact_kind:'RESULT_LOG_REVIEW'
          }));
          const step=(id,kind,job_id='',keyword='',done=false)=>({
            id,title:'核对 '+id,kind,job_id,keyword,done
          });
          window.project={
            id:'sample',revision:1,name:'姿控复核',job_ids:[a,b],runs:[],
            workflow:{goal:'轮速波动',steps:[
              step('diagnose','job.diagnostics',b),step('human','manual'),
              step('done','review.status',a,'',true),step('lookup','graph.search','','电机'),
              step('read','report',a),step('review','review.status',a)
            ]}
          };
          window.calls=[];window.saves=[];window.moves=[];window.cards=[];window.messages=[];
          window.persist=async patch=>{
            saves.push(structuredClone(patch));
            project={...project,...structuredClone(patch),revision:project.revision+1};
            return structuredClone(project);
          };
          window.start=(options={})=>{
            window.dispose?.();
            window.dispose=mount({
              host:document.querySelector('main'),items,space:structuredClone(project),jobId:b,
              current:()=>true,canEdit:true,update:persist,toast:text=>messages.push(text),
              createProject:()=>moves.push('create'),navigate:view=>moves.push(view),
              openJob:(id,view)=>moves.push([id,view]),saveCard:async card=>cards.push(card),
              executeTool:async (row,signal)=>{
                calls.push(row.id);
                if (window.runTool) return runTool(row,signal);
                return '结果 '+row.id;
              },
              ...options
            });
          };
        }""", [A, B, C])
        yield page
        browser.close()
        assert not errors and not requests, (errors, requests)


def button(scope, name):
    return scope.get_by_role("button", name=name, exact=True)


def test_project_permissions_and_explicit_goal_replacement(workflow):
    page = workflow
    page.evaluate("start({space:null})")
    button(page, "新建项目").click()
    assert page.evaluate("moves") == ["create"]
    page.evaluate("start({canEdit:false,seed:'不应替换'})")
    expect(page.locator("li[data-step]")).to_have_count(6)
    expect(page.locator("li[data-step] input[type=checkbox]:enabled, [data-edit], [data-run-one]")).to_have_count(0)
    expect(button(page, "预览批量执行")).to_be_hidden()
    expect(button(page, "保存计划")).to_be_hidden()
    page.evaluate("start({seed:'核对报告中的证据'})")
    goal = page.get_by_label("研判目标", exact=True)
    expect(goal).to_have_value("轮速波动")
    page.once("dialog", lambda dialog: dialog.dismiss())
    button(page, "使用新目标").click()
    expect(goal).to_have_value("轮速波动")
    page.once("dialog", lambda dialog: dialog.accept())
    button(page, "使用新目标").click()
    expect(goal).to_have_value("核对报告中的证据")
    page.once("dialog", lambda dialog: dialog.dismiss())
    assert page.evaluate("dispose.canLeave()") is False
    page.once("dialog", lambda dialog: dialog.accept())
    button(page, "撤销修改").click()
    expect(goal).to_have_value("轮速波动")
    assert page.evaluate("dispose.canLeave()") is True
    assert page.evaluate("[calls,saves]") == [[], []]


def test_edit_scoped_steps_save_and_resume(workflow):
    page = workflow
    page.evaluate("project.workflow=null;start()")
    goal = "核对日志 <img src=x> " + "W" * 200
    page.get_by_label("研判目标", exact=True).fill(goal)
    button(page, "生成建议步骤").click()
    steps = page.locator("li[data-step]")
    assert steps.count() > 0
    count = steps.count()
    button(page, "添加步骤").click()
    editor = steps.last
    action = editor.get_by_label("步骤动作")
    action.select_option("job.diagnostics")
    jobs = editor.get_by_label("关联任务")
    expect(jobs.locator(f'option[value="{C}"]')).to_have_count(0)
    jobs.select_option(B)
    action.select_option("graph.search")
    editor.get_by_label("检索关键词").fill("转速")
    editor.get_by_label("步骤标题").fill("核查转速")
    button(editor, "上移").click()
    assert page.evaluate("[calls,saves,moves]") == [[], [], []]
    button(page, "保存计划").click()
    page.wait_for_function("saves.length===1")
    plan = page.evaluate("project.workflow")
    assert plan["goal"] == goal
    rows = plan["steps"]
    assert len(rows) == len({step["id"] for step in rows}) == count + 1
    moved = rows[-2]
    assert (moved["title"], moved["kind"], moved["keyword"], moved["job_id"]) == (
        "核查转速", "graph.search", "转速", "")
    page.evaluate("start()")
    expect(page.get_by_label("研判目标", exact=True)).to_have_value(goal)
    page.set_viewport_size({"width": 335, "height": 740})
    page.evaluate("document.body.dataset.theme='dark';document.body.dataset.size='large'")
    steps.nth(count - 1).locator("[data-edit]").click()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    expect(page.locator("img")).to_have_count(0)
    page.once("dialog", lambda dialog: dialog.accept())
    button(steps.nth(count - 1), "删除步骤").click()
    expect(steps).to_have_count(count)
    button(page, "保存计划").click()
    assert moved["id"] not in page.evaluate("project.workflow.steps.map(s=>s.id)")


def test_confirmed_batch_waits_for_each_receipt_and_saves_card(workflow):
    page = workflow
    page.evaluate("""() => {
      project.runs=Array.from({length:40},(_,i)=>({
        id:'old'+i,step_id:'old-step',kind:'graph.search',job_id:'',keyword:'温度',
        ok:true,summary:'历史查询 '+i,at:'2026-11-12T10:00:00Z'
      }));
      start({update:async patch=>{
        if (!saves.length) await new Promise(resolve=>window.release=resolve);
        return persist(patch);
      }});
    }""")
    button(page, "预览批量执行").click()
    preview = page.locator(".mw-preview")
    expect(preview).to_contain_text("电机")
    assert page.evaluate("[calls,saves,moves]") == [[], [], []]
    button(preview, "确认执行").click()
    page.wait_for_function("typeof window.release==='function'")
    assert page.evaluate("calls") == ["diagnose"]
    assert page.evaluate("dispose.canLeave()") is False
    page.evaluate("release()")
    page.wait_for_function("saves.length===3")
    assert page.evaluate("calls") == ["diagnose", "lookup", "review"]
    assert page.evaluate("moves") == []
    history = page.evaluate("saves")
    for patch, step_id in zip(history, ["diagnose", "lookup", "review"]):
        assert len(patch["runs"]) == 40
        assert patch["runs"][0]["step_id"] == step_id
        assert patch["runs"][0]["ok"] is True
        assert next(s for s in patch["workflow"]["steps"] if s["id"] == step_id)["done"]
    assert [s["done"] for s in history[-1]["workflow"]["steps"]] == [True, False, True, True, False, True]
    assert history[-1]["runs"][-1]["id"] == "old36"
    latest = page.locator("details[data-run]").first
    if latest.get_attribute("open") is None:
        latest.locator("summary").click()
    expect(latest).to_contain_text("结果 review")
    button(latest, "存为成果卡片").click()
    card = page.evaluate("cards[0]")
    assert (card["job_id"], card["kind"], card["evidence_ids"]) == (A, "note", [])
    assert "结果 review" in card["body"]
    page.evaluate("start()")
    manual = page.locator("li[data-step]").nth(1).get_by_role("checkbox")
    manual.check()
    button(page, "保存计划").click()
    assert page.evaluate("project.workflow.steps[1].done") is True
    assert page.evaluate("calls.length") == 3


def test_failed_tool_stops_batch_and_retries_only_pending_steps(workflow):
    page = workflow
    page.evaluate("""() => {
      window.runTool=row=>{
        if(row.id==='lookup') throw new Error('PRIVATE LOG');
        return '结果 '+row.id;
      };
      start();
    }""")
    button(page, "预览批量执行").click()
    button(page, "确认执行").click()
    page.wait_for_function("saves.length===2")
    assert page.evaluate("calls") == ["diagnose", "lookup"]
    assert page.evaluate("project.runs.map(row=>row.ok)") == [False, True]
    assert page.evaluate("project.workflow.steps[3].done") is False
    assert "PRIVATE LOG" not in page.evaluate("document.body.textContent + JSON.stringify([project,messages])")
    page.evaluate("window.runTool=null")
    button(page, "预览批量执行").click()
    button(page, "确认执行").click()
    page.wait_for_function("saves.length===4")
    assert page.evaluate("calls") == ["diagnose", "lookup", "lookup", "review"]
    assert page.evaluate("new Set(project.runs.map(r=>r.id)).size") == 4


def test_single_step_cancellation_and_disposal_ignore_late_results(workflow):
    page = workflow
    page.evaluate("""() => {
      window.pending=[];
      window.runTool=(row,signal)=>new Promise(resolve=>pending.push({resolve,signal}));
      start();
    }""")
    single = page.locator("li[data-step]").nth(3).locator("[data-run-one]")
    single.click()
    assert page.evaluate("calls") == []
    button(page, "确认执行").click()
    button(page, "取消执行").click()
    assert page.evaluate("pending[0].signal.aborted")
    page.evaluate("pending[0].resolve('已取消的结果')")
    single.click()
    button(page, "确认执行").click()
    assert page.evaluate("calls") == ["lookup", "lookup"]
    page.evaluate("start({space:null})")
    assert page.evaluate("pending[1].signal.aborted")
    page.evaluate("pending[1].resolve('过期项目的结果')")
    expect(button(page, "新建项目")).to_be_visible()
    assert page.evaluate("[saves,cards,moves]") == [[], [], []]
    expect(page.locator("main")).not_to_contain_text("过期项目的结果")


def test_save_conflict_keeps_draft_and_requires_explicit_retry(workflow):
    page = workflow
    page.evaluate("""() => {
      window.unloadBlocked=()=>!window.dispatchEvent(new Event('beforeunload',{cancelable:true}));
      window.attempts=0;
      start({update:async patch=>{
        if (++attempts===1) throw {status:409};
        return persist(patch);
      }});
    }""")
    goal = page.get_by_label("研判目标", exact=True)
    goal.fill("检查姿态数据")
    save = button(page, "保存计划")
    save.click()
    expect(goal).to_have_value("检查姿态数据")
    expect(save).to_be_enabled()
    assert page.evaluate("[attempts,saves,unloadBlocked()]") == [1, [], True]
    save.click()
    assert page.evaluate("project.workflow.goal") == "检查姿态数据"
    assert not page.evaluate("unloadBlocked()")
    goal.fill("另一项调查")
    page.evaluate("dispose()")
    assert not page.evaluate("unloadBlocked()")


def test_conflicted_receipt_stops_queue_and_saves_without_replaying_tool(workflow):
    page = workflow
    page.evaluate("""() => {
      window.attempts=0;
      start({update:async patch=>{
        if (++attempts===1) throw {status:409};
        return persist(patch);
      }});
    }""")
    button(page, "预览批量执行").click()
    button(page, "确认执行").click()
    save = button(page, "保存计划")
    expect(save).to_be_enabled()
    assert page.evaluate("[calls,saves]") == [["diagnose"], []]
    expect(button(page, "预览批量执行")).to_be_disabled()
    page.once("dialog", lambda dialog: dialog.dismiss())
    assert page.evaluate("dispose.canLeave()") is False
    save.click()
    assert page.evaluate("project.runs.map(r=>r.summary)") == ["结果 diagnose"]
    assert page.evaluate("project.workflow.steps[0].done") is True
    page.locator('[data-step="read"] [data-launch]').click()
    assert page.evaluate("moves") == [[A, "report"]]
    assert page.evaluate("project.workflow.steps[4].done") is False
    page.locator('[data-step="lookup"] [data-run-one]').click()
    button(page, "确认执行").click()
    page.wait_for_function("saves.length===2")
    assert page.evaluate("calls") == ["diagnose", "lookup"]
    assert page.evaluate("project.runs.map(r=>r.job_id)") == ["", B]


def test_unbound_tool_can_be_planned_but_never_run_until_bound(workflow):
    page = workflow
    page.evaluate("""() => {
      project.workflow.steps=[{...project.workflow.steps[0],job_id:''}];
      start();
    }""")
    page.get_by_label("研判目标", exact=True).fill("先制定计划，待材料就绪再关联任务")
    button(page, "保存计划").click()
    page.wait_for_function("saves.length===1")
    expect(button(page, "预览批量执行")).to_be_disabled()
    expect(page.locator("[data-run-one]")).to_be_disabled()
    page.locator("[data-edit]").click()
    page.get_by_label("关联任务").select_option(A)
    expect(page.locator("[data-run-one]")).to_be_disabled()
    button(page, "保存计划").click()
    expect(page.locator("[data-run-one]")).to_be_enabled()
    assert page.evaluate("[calls,saves[1].workflow.steps[0].job_id]") == [[], A]


def test_cancel_during_save_keeps_first_receipt_and_stops_queue(workflow):
    page = workflow
    page.evaluate("""() => {
      start({update:async patch=>{
        await new Promise(resolve=>window.resumeSave=resolve);
        return persist(patch);
      }});
    }""")
    button(page, "预览批量执行").click()
    button(page, "确认执行").click()
    page.wait_for_function("typeof resumeSave==='function'")
    button(page, "取消执行").click()
    assert page.evaluate("dispose.canLeave()") is False
    page.evaluate("resumeSave()")
    expect(page.locator(".mw-preview")).to_be_hidden()
    assert page.evaluate("[calls,project.runs[0].step_id,dispose.canLeave()]") == [["diagnose"], "diagnose", True]


def test_checkpoint_requires_completed_predecessors_and_resets_after_edit(workflow):
    page = workflow
    page.evaluate("""() => {
      const steps=project.workflow.steps;
      project.workflow.steps=[steps[3],{...steps[1], kind:'gate'},steps[5]];
      start();
    }""")
    boxes = page.locator("[data-step]").get_by_role("checkbox")
    gate = boxes.nth(1)
    expect(gate).to_be_disabled()
    boxes.first.check()
    page.once("dialog", lambda dialog: dialog.accept())
    gate.check()
    button(page, "保存计划").click()
    expect(gate).to_be_checked()
    page.locator("[data-step] [data-edit]").first.click()
    page.get_by_label("检索关键词").fill("蓄电池")
    expect(gate).not_to_be_checked()
    expect(gate).to_be_disabled()
    button(page, "保存计划").click()
    button(page, "预览批量执行").click()
    expect(page.locator(".mw-preview li")).to_have_count(1)
    expect(page.locator(".mw-preview")).to_contain_text("蓄电池")
    assert not page.evaluate("calls")
