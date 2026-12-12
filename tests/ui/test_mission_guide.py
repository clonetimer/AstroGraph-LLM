"""The local mission guide recommends steps; only an explicit click can leave it."""
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright

from tests.ui.test_mission_real_http_20261011 import launch

RESOURCES = Path(__file__).resolve().parents[2] / "src" / "astrograph" / "resources"
A, B, C, D = ["JOB-" + letter * 24 for letter in "ABCD"]


@pytest.fixture
def guide():
    with sync_playwright() as driver:
        browser = launch(driver)
        page = browser.new_page(viewport={"width": 1060, "height": 810}, locale="zh-CN")
        errors, requests = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda req: requests.append(req.url))
        page.set_content("""
          <body data-theme="light">
            <dialog class="modal" style="width:min(680px,calc(100vw - 30px));max-height:90dvh">
              <h2>研判计划</h2><div id="host"></div>
            </dialog>
          </body>""")
        for filename in ("mission_console.css", "mission_guide.css"):
            page.add_style_tag(content=(RESOURCES / filename).read_text(encoding="utf-8"))
        script = (RESOURCES / "mission_guide.js").read_text(encoding="utf-8")
        page.add_script_tag(type="module", content=script + "\nwindow.mount = mountGuide;")
        page.wait_for_function("typeof window.mount === 'function'")
        page.evaluate("""([a,b,c,d]) => {
          document.querySelector('dialog').showModal();
          const report={artifact_kind:'RESULT_LOG_REVIEW',status:'SUCCEEDED'};
          const items=[
            {...report,job_id:a,task:'电源波动'},
            {...report,job_id:b,task:'飞轮转速',manual_review_status:'REVIEWED_WITH_GAPS',requires_human_review:true},
            {job_id:c,task:'星敏感器',status:'RUNNING'},
            {job_id:d,task:'原始记录',status:'SUCCEEDED',artifact_kind:'R21_NATIVE_SNAPSHOT'},
            {...report,job_id:'invalid'}, {...report,job_id:a}
          ];
          window.calls=[];
          window.start=(goal, ids=null, roles=['operator']) => {
            window.dispose=mount({
              host:document.querySelector('#host'), goal, items,
              space:ids ? {name:'<img src=x>项目',job_ids:ids} : null,
              can:role=>roles.includes(role),
              prepareAnalysis:text=>calls.push(['prepare',text]),
              navigate:route=>calls.push(['nav',route]),
              openJob:(id,route)=>calls.push(['job',id,route]),
              toast:message=>calls.push(['toast',message])
            });
          };
        }""", [A, B, C, D])
        yield page
        browser.close()
        assert not errors and not requests, (errors, requests)


def test_local_plan_is_inert_until_chosen_and_safe_on_small_screens(guide):
    page = guide
    page.set_viewport_size({"width": 320, "height": 690})
    page.evaluate("document.body.dataset.theme='dark';document.body.dataset.size='large'")
    goal = '分析异常 <img src=x onerror="alert(1)">' + "Z" * 320
    page.evaluate("([q,ids])=>start(q,ids)", [goal, [A, B]])
    expect(page.get_by_text("本地规则建议")).to_be_visible()
    expect(page.locator("img")).to_have_count(0)
    expect(page.get_by_role("radio", name="新建研判")).to_be_checked()
    expect(page.get_by_role("combobox")).to_have_count(0)
    page.evaluate("window.old = document.querySelector('li button')")
    page.get_by_role("radio", name="核对证据").check()
    assert page.evaluate("document.querySelector('dialog').scrollWidth <= document.querySelector('dialog').clientWidth")
    page.get_by_role("radio", name="新建研判").check()
    page.evaluate("old.click()")
    assert page.evaluate("calls") == []
    page.get_by_role("button", name="带入问题").click()
    page.evaluate("window.old=document.querySelector('li button');dispose();old.click()")
    assert page.evaluate("calls") == [["prepare", goal]]


def test_report_selection_and_reviewer_are_scoped_to_project(guide):
    page = guide
    page.evaluate("ids=>start('对照飞轮转速的原文证据',ids,['reviewer'])", [A, B, C, "invalid"])
    expect(page.get_by_role("radio")).to_have_count(2)
    expect(page.get_by_role("radio", name="核对证据")).to_be_checked()
    expect(page.get_by_role("option")).to_have_count(2)
    expect(page.get_by_role("combobox")).to_have_value(B)
    expect(page.get_by_role("status")).to_contain_text("证据仍有缺口")
    page.get_by_role("button", name="查阅待复核事项").click()
    page.get_by_role("button", name="对照证据并追问").click()
    page.get_by_role("combobox").select_option(A)
    expect(page.get_by_role("button", name="查阅待复核事项")).to_have_count(0)
    page.get_by_role("button", name="打开报告").click()
    assert page.evaluate("calls") == [["nav", "review"], ["job", B, "assistant"], ["job", A, "report"]]
    page.evaluate("([a,b])=>start('核对报告 '+a,[b],['viewer'])", [A, B])
    expect(page.get_by_role("status")).to_contain_text("未找到指定任务")
    expect(page.get_by_role("combobox")).to_have_value("")
    expect(page.get_by_role("button", name="打开报告")).to_have_count(0)
    page.get_by_role("combobox").select_option(B)
    expect(page.get_by_role("button", name="查阅待复核事项")).to_have_count(0)
    expect(page.get_by_role("status")).to_contain_text("证据仍有缺口")


def test_tools_and_comparison_require_real_eligible_jobs(guide):
    page = guide
    page.evaluate("ids=>start('比较两份报告',ids)", [A, C, D])
    expect(page.get_by_role("status")).to_contain_text("还缺 1 份")
    expect(page.get_by_role("button", name="选择两份报告")).to_have_count(0)
    page.get_by_role("button", name="查看任务进程").click()
    page.get_by_role("radio", name="工具查询").check()
    expect(page.get_by_role("combobox")).to_have_value(C)
    page.get_by_role("button", name="查询任务信息").click()
    page.evaluate("start('对比报告差异')")
    page.get_by_role("button", name="选择两份报告").click()
    page.evaluate("start('图谱检索',[])")
    page.get_by_role("button", name="打开查询工具").click()
    assert page.evaluate("calls") == [["nav", "plan"], ["job", C, "tools"], ["nav", "canvas"], ["nav", "tools"]]
