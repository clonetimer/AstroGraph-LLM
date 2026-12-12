"""Browser contract for optional plugin services. All service responses are synthetic."""

import os
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright


RESOURCES = Path(__file__).resolve().parents[2] / "src" / "astrograph" / "resources"
CATALOG = "/v1/platform/diagnosis-plugins"
DRAFTS = "/v1/platform/mission/work-drafts"


@pytest.fixture
def panel():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("ASTROGRAPH_CHROMIUM_EXECUTABLE"),
            args=["--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 390, "height": 844}, locale="zh-CN")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_content('<main></main>')
        page.add_style_tag(content=(RESOURCES / "mission_console.css").read_text(encoding="utf-8"))
        script = (RESOURCES / "mission_plugins.js").read_text(encoding="utf-8")
        page.add_script_tag(type="module", content=script + "\nwindow.mount = mountPlugins")
        page.wait_for_function("typeof window.mount === 'function'")
        page.evaluate("""() => {
          const slots = ['source','diagnosis','knowledge','analysis'].map(id=>({
              id, name:id, default:'base',
              options:[{id:'base', name:'<img src=x>', version:'2'}, {id:'other', name:'备选', version:'3'}]
          }));
          window.registry = {profile:'R21', slots};
          window.calls = [];
          window.alive = true;
          window.start = (handler) => {
            window.stopPanel = mount({
              host:document.querySelector('main'), current:()=>alive, openJob:id=>window.opened=id,
              api:async (path, init) => {
                const body = init.body && JSON.parse(init.body);
                calls.push([path, init.method || 'GET', body]);
                if (handler) return handler(path, body);
                if (!body) return registry;
                if (!body.confirmed) {
                  window.chosen = body;
                  return {state:'draft', tool:'run_r21_chain', draft_id:'d-1', inputs:body};
                }
                return {job_id:'job-1', window:7, analysis_status:'TEST_RESULT',
                  selection:Object.fromEntries(Object.entries(chosen.selection).map(([k,id])=>[k,{id}]))};
              }
            });
          };
        }""")
        yield page
        browser.close()
        assert not errors, errors


def test_registered_choices_explicit_confirmation_and_report(panel):
    page = panel
    page.evaluate("start()")
    expect(page.get_by_role("combobox")).to_have_count(4)
    expect(page.locator("img")).to_have_count(0)
    entry = page.locator('[name="trajectory"]')
    entry.fill("invalid token")
    create = page.get_by_role("button", name="生成草案")
    create.click()
    assert page.evaluate("calls") == [[CATALOG, "GET", None]]
    entry.fill("Case7")
    page.locator('[name="window_index"]').fill("7")
    page.locator('[name="analysis"]').select_option("other")
    create.click()
    expect(entry).to_be_disabled()
    assert page.evaluate("calls") == [
        [CATALOG, "GET", None],
        [DRAFTS, "POST", {"token": "Case7", "window_index": 7, "selection": {
            "source": "base", "diagnosis": "base", "knowledge": "base", "analysis": "other",
        }}],
    ]
    confirm = page.get_by_role("button", name="确认执行")
    confirm.evaluate("button => {button.click();button.click()}")
    expect(page.get_by_role("status")).to_contain_text("TEST_RESULT")
    assert page.evaluate("calls.slice(2)") == [
        [DRAFTS + "/d-1/confirm", "POST", {"mode": "work", "confirmed": True}],
    ]
    page.get_by_role("button", name="查看任务报告").click()
    assert page.evaluate("opened") == "job-1"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_cancel_expire_and_reject_changed_draft(panel):
    page = panel
    page.evaluate("start()")
    entry = page.locator('[name="trajectory"]')
    entry.fill("Case7")
    create = page.get_by_role("button", name="生成草案")
    create.click()
    page.get_by_role("button", name="取消草案").click()
    expect(entry).to_be_enabled()
    create.click()
    page.evaluate("() => {const now=Date.now(); Date.now=()=>now+31*60*1000}")
    page.get_by_role("button", name="确认执行").click()
    expect(page.get_by_role("status")).to_contain_text("已过期")
    assert page.evaluate("calls.map(c=>c[0])") == [CATALOG, DRAFTS, DRAFTS]
    page.evaluate("""() => {
      stopPanel();
      start((path, body)=>body ? {state:'draft', tool:'run_r21_chain', draft_id:'d-2',
                                 inputs:{...body,token:'Changed'}} : registry);
    }""")
    entry.fill("Case7")
    create.click()
    expect(page.get_by_role("status")).to_contain_text("不一致")
    expect(page.get_by_role("button", name="确认执行")).to_have_count(0)


def test_unavailable_late_results_and_failed_job(panel):
    page = panel
    page.evaluate("start(() => {throw Error('Not Found')})")
    expect(page.get_by_role("status")).to_contain_text("未接入")
    expect(page.locator("form")).to_be_hidden()
    page.evaluate("""() => {
      stopPanel();
      start(() => new Promise(resolve => {window.release = resolve}));
      alive=false; release(registry);
    }""")
    expect(page.get_by_role("combobox")).to_have_count(0)
    page.evaluate("""() => {
      stopPanel(); alive=true;
      start((path, body) => {
        if (!body) return registry;
        if (body.confirmed) return {job_id:'job-2',job_status:'FAILED'};
        return {state:'draft', tool:'run_r21_chain', draft_id:'d-3', inputs:body};
      });
    }""")
    page.locator('[name="trajectory"]').fill("Case7")
    page.get_by_role("button", name="生成草案").click()
    page.get_by_role("button", name="确认执行").click()
    expect(page.get_by_role("status")).to_contain_text("执行失败")
    expect(page.get_by_role("button", name="查看任务报告")).to_have_count(0)
    page.evaluate("stopPanel()")
    expect(page.locator("main")).to_be_empty()


def test_cancel_while_preparing_drops_late_response(panel):
    page = panel
    page.evaluate("""() => {
      start((path, body) => {
        if (!body) return registry;
        return new Promise(resolve => {
          window.complete = () => resolve({
            state:'draft', tool:'run_r21_chain', draft_id:'d-4', inputs:body
          });
        });
      });
    }""")
    page.locator('[name="trajectory"]').fill("Case7")
    page.get_by_role("button", name="生成草案").click()
    page.get_by_role("button", name="取消", exact=True).click()
    page.evaluate("complete()")
    expect(page.get_by_role("button", name="确认执行")).to_have_count(0)
    expect(page.get_by_role("button", name="生成草案")).to_be_enabled()
    assert page.evaluate("calls.map(c=>c[0])") == [CATALOG, DRAFTS]
