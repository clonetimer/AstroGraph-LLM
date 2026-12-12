"""Browser checks with synthetic evidence, independent of a model or account."""

import os
import re
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright

RESOURCES = Path(__file__).resolve().parents[2] / "src" / "astrograph" / "resources"


@pytest.fixture
def report_page():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("ASTROGRAPH_CHROMIUM_EXECUTABLE"),
            args=["--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 1320, "height": 920}, locale="zh-CN")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        markup = (RESOURCES / "mission_console.html").read_text(encoding="utf-8")
        page.set_content(re.sub(r'<link rel="stylesheet"[^>]*>|<script type="module"[^>]*></script>', "", markup))
        page.add_style_tag(content=(RESOURCES / "mission_console.css").read_text(encoding="utf-8"))
        script = (RESOURCES / "mission_console.js").read_text(encoding="utf-8")
        page.add_script_tag(content=script.rstrip().removesuffix("main();"))
        page.evaluate("""() => {
          bindReportTabs();
          S.identity = {roles:['admin']};
          useView('report');
        }""")
        yield page
        browser.close()
        assert not errors, errors


def select_report(page, job_id, evidence):
    page.evaluate(
        """report => {
            S.jobId=report.job_id;
            S.report=report;
            S.reportTab='conclusion';
            renderReport();
        }""",
        {"job_id": job_id, "analysis": {"result_log_review": {"evidence": evidence}}},
    )


def test_report_keyboard_filter_and_original_source(report_page):
    page = report_page
    expect(page.locator("#report-history")).to_be_visible()
    expect(page.locator("#report-actions")).to_be_hidden()
    select_report(page, "JOB-AAAAAAAAAAAAAAAAAAAAAAAA", [
        {"role": "diagnosis_results", "evidence_id": "D-01", "filename": "诊断结果.csv", "excerpt": "转速偏差"},
        {"role": "log_reports", "evidence_id": "L-02", "filename": "日志.csv", "excerpt": "转速正常"},
        {"role": "log_reports", "evidence_id": "L-03", "filename": "日志.csv",
         "locator": "第 3 行", "excerpt": "WARN 转速偏差 <img src=x onerror=alert(1)>", "sha256": "f" * 64},
        {"role": "references", "evidence_id": "R-04", "filename": "手册.md", "excerpt": "WARN 转速偏差"},
    ])
    tab = page.get_by_role("tab", name="日志与文献")
    page.get_by_role("tab", name="研判结论").press("ArrowRight")
    expect(tab).to_be_focused()
    expect(tab).to_have_attribute("aria-selected", "true")
    expect(page.get_by_role("tabpanel", name="日志与文献")).to_be_visible()
    search = page.get_by_role("searchbox", name="搜索证据")
    source = page.get_by_role("combobox", name="证据来源")
    rows = page.locator("#report-evidence-rows article:visible")
    source.select_option("log_reports")
    expect(rows).to_have_count(2)
    search.fill("warn 转速")
    expect(page.locator("#report-evidence-count")).to_have_text("1 / 4 条")
    expect(rows).to_have_count(1)
    expect(rows.locator("img")).to_have_count(0)
    rows.get_by_role("button").click()
    expect(page.locator("#evidence-source-meta")).to_contain_text("L-03")
    expect(page.locator("#evidence-source-meta")).to_contain_text("第 3 行")
    expect(page.locator("#evidence-source-quote")).to_contain_text("<img")
    expect(page.locator("#evidence-source-quote img")).to_have_count(0)
    page.keyboard.press("Escape")
    tab.press("Home")
    expect(page.get_by_role("tab", name="研判结论")).to_be_focused()
    page.get_by_role("tab", name="研判结论").press("ArrowRight")
    expect(search).to_have_value("warn 转速")
    expect(source).to_have_value("log_reports")
    search.fill("R-04")
    expect(page.locator("#report-evidence-empty")).to_contain_text("未找到")
    page.get_by_role("button", name="清空筛选").click()
    expect(search).to_be_focused()
    expect(rows).to_have_count(4)
    search.fill("手册.md")
    expect(rows).to_contain_text("R-04")
    page.set_viewport_size({"width": 390, "height": 844})
    page.evaluate("applySize('large')")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    page.get_by_role("button", name="追问证据").click()
    expect(page.locator("#screen-assistant")).to_be_visible()


def test_report_isolation_and_late_audit_status(report_page):
    page = report_page
    sample = [{"role": "references", "evidence_id": "R-01", "filename": "手册.md"}]
    select_report(page, "JOB-A", sample)
    page.locator("#report-tab-evidence").click()
    page.locator("#report-evidence-search").fill("仅适用于第一份报告")
    # Finish an earlier job's audit call only after the next report is visible.
    page.evaluate("window.fetch=() => new Promise(resolve=>{window.finishAudit=resolve}); void 0")
    page.locator("#report-tab-evidence").press("End")
    expect(page.locator("#report-tab-audit")).to_be_focused()
    select_report(page, "JOB-B", sample)
    page.locator("#report-tab-evidence").click()
    expect(page.locator("#report-evidence-search")).to_have_value("")
    page.evaluate("finishAudit(Response.json({status:'PENDING'}))")
    expect(page.locator("#report-evidence-count")).to_have_text("1 / 1 条")
    page.locator("[data-report-evidence-index]").click()
    expect(page.locator("#evidence-source-meta")).to_contain_text("手册.md")
    select_report(page, "JOB-C", [])
    expect(page.locator("#evidence-detail")).to_be_hidden()
    expect(page.locator("#evidence-source-meta")).to_be_empty()
    page.locator("#report-tab-evidence").click()
    expect(page.locator("#report-evidence-empty")).to_contain_text("没有可定位")
    expect(page.locator("#report-evidence-search")).to_be_hidden()
