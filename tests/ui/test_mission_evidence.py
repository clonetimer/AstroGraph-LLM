"""Exercise the evidence dock in isolation. Selecting sources must not send them anywhere."""
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright

from tests.ui.test_mission_real_http_20261011 import launch

RESOURCES = Path(__file__).resolve().parents[2] / "src" / "astrograph" / "resources"


@pytest.fixture
def dock():
    with sync_playwright() as driver:
        browser = launch(driver)
        page = browser.new_page(viewport={"width": 370, "height": 810}, locale="zh-CN")
        errors, requests = [], []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("request", lambda req: requests.append(req.url))
        page.set_content('<body data-theme="light"><aside class="evidence-dock"></aside></body>')
        for name in ("mission_console.css", "mission_evidence.css"):
            page.add_style_tag(content=(RESOURCES / name).read_text(encoding="utf-8"))
        script = (RESOURCES / "mission_evidence.js").read_text(encoding="utf-8")
        page.add_script_tag(type="module", content=script + "\nwindow.mount = mountEvidence;")
        page.wait_for_function("typeof window.mount === 'function'")
        page.evaluate("""() => {
          const items = Array.from({length:7}, (_,n)=>({
            evidence_id:'D1-000'+(n+1), role:'diagnosis_results',
            filename:'report.txt', locator:'行 '+(n+1), excerpt:'轮速记录 '+(n+1),
          }));
          items.push({evidence_id:'L1-0001', role:'log_reports', filename:'<img src=x>.LOG',
                      locator:'行 16', excerpt:'轮速记录 <svg onload=alert(1)>'+'T'.repeat(450)});
          window.calls=[];
          window.start = (rows=items, selected=[]) => window.panel=mount({
            host:document.querySelector('aside'),items:rows,selected,
            onSelect:ids=>calls.push(ids),onAsk:id=>calls.push(id)
          });
          start();
        }""")
        yield page
        browser.close()
        assert not errors and not requests, (errors, requests)


def test_role_query_selection_and_reading(dock):
    page = dock
    expect(page.locator("article").first.locator("[aria-expanded]")).to_be_hidden()
    page.get_by_role("searchbox").fill("轮速 log")
    page.get_by_role("combobox").select_option("diagnosis_results")
    expect(page.locator(".ev-empty")).to_be_visible()
    page.get_by_role("combobox").select_option("log_reports")
    expect(page.locator("article:visible")).to_have_count(1)
    card = page.locator("article:visible")
    expect(card.locator("img,svg")).to_have_count(0)
    expect(card.locator(".ev-quote")).to_contain_text("<svg")
    card.get_by_role("button", name="展开原文").click()
    expect(card.get_by_role("button", name="收起原文")).to_have_attribute("aria-expanded", "true")
    page.evaluate("document.body.dataset.theme='dark';document.body.dataset.size='large'")
    page.set_viewport_size({"width": 285, "height": 700})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    card.get_by_role("checkbox").press("Space")
    page.get_by_role("searchbox").fill("不匹配")
    page.get_by_role("button", name="重置筛选").click()
    page.get_by_role("button", name="只看已选").click()
    expect(page.locator("article:visible")).to_have_count(1)
    card.get_by_role("button", name="追问此条 L1-0001").click()
    page.get_by_role("button", name="清空选择").click()
    expect(page.locator("article:visible")).to_have_count(8)
    assert page.evaluate("calls") == [["L1-0001"], "L1-0001", []]


def test_limit_duplicates_and_unusable_excerpts(dock):
    page = dock
    ids = [f"D1-{n:04}" for n in range(1, 8)]
    assert page.evaluate("ids=>panel.setSelected(['absent',...ids,...ids])", ids) == ids[:6]
    expect(page.locator(".ev-limit")).to_be_visible()
    choices = page.get_by_role("checkbox")
    expect(choices.nth(6)).to_be_disabled()
    choices.first.uncheck()
    choices.nth(6).check()
    assert page.evaluate("calls") == [ids[1:6], ids[1:]]
    page.evaluate("""() => start([
      {evidence_id:'dup', excerpt:'a'}, {evidence_id:'dup', excerpt:'b'},
      {evidence_id:'missing', excerpt:' '}, {evidence_id:'bad/key',excerpt:'a'},
      {evidence_id:'ok', excerpt:'b'}
    ],['dup','missing','bad/key','ok','ok'])""")
    expect(page.locator("article")).to_have_count(4)
    expect(page.locator('input[type=checkbox]:disabled')).to_have_count(3)
    expect(page.get_by_role("checkbox", name="选择证据 ok")).to_be_checked()
    expect(page.locator("[data-ask]:visible")).to_have_count(1)
    assert len(page.evaluate("calls")) == 2


def test_remount_and_destroy_reject_stale_events(dock):
    page = dock
    page.evaluate("""() => {
      const stale = panel, buttons = [...document.querySelectorAll('button,input[type=checkbox]')];
      start([]);
      buttons.forEach(btn => btn.click());
      stale.setSelected(['D1-0001']);
      stale.destroy();
    }""")
    expect(page.locator("article")).to_have_count(0)
    expect(page.locator(".ev-empty")).to_contain_text("未提供可定位的证据")
    assert page.evaluate("calls") == []
    page.evaluate("panel.destroy()")
    expect(page.locator("aside")).to_be_empty()
