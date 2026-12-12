"""Native Chromium checks for question templates, material roles and delayed preflight."""

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright

from tests.ui.test_mission_real_http_20261011 import launch, server


@pytest.fixture
def intake(server):
    with sync_playwright() as playwright:
        browser = launch(playwright)
        page = browser.new_page(viewport={"width": 1366, "height": 768}, locale="zh-CN")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(server + "/platform/mission#upload", wait_until="networkidle")
        expect(page.locator("#screen-upload")).to_be_visible()
        yield page
        browser.close()
        assert not errors, errors


def test_editable_templates_and_material_controls(intake):
    page = intake
    question = page.locator("#mission-task")
    page.get_by_role("button", name="时序对照").click()
    assert "时间" in question.input_value()
    question.fill("轮速异常，需核查母线电压。")
    template = page.get_by_role("button", name="核查矛盾")
    template.click()
    edited = question.input_value()
    assert edited.startswith("轮速异常，需核查母线电压。\n") and "矛盾" in edited
    template.click()
    expect(question).to_have_value(edited)

    target = page.locator('[data-upload-role="log_reports"]')
    with page.expect_file_chooser() as chooser:
        target.press("Enter")
    chooser.value.set_files({"name": "A.log", "mimeType": "text/plain", "buffer": b"first"})
    transfer = page.evaluate_handle("""() => {
        const dt = new DataTransfer();
        dt.items.add(new File(['second'], 'B<img>.log'));
        return dt;
    }""")
    target.dispatch_event("drop", {"dataTransfer": transfer})
    expect(page.locator(".attachment-chip")).to_have_count(2)
    expect(page.locator(".attachment-chip img")).to_have_count(0)
    expect(page.locator("#analysis-process-summary")).to_have_text("还需添加诊断结果、参考资料")
    page.get_by_role("button", name="移除运行日志 A.log").click()
    expect(page.locator("#logs-summary")).to_have_text("B<img>.log")
    expect(page.locator("#mission-start")).to_be_disabled()

    page.locator("#font-select").select_option("large")
    for width in (390, 320):
        page.set_viewport_size({"width": width, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")


def test_edited_question_invalidates_inflight_preflight(intake):
    page = intake
    # Delay the first real HTTP response to emulate a transport without cancellation.
    page.evaluate("""() => {
        const send = window.fetch;
        window.fetch = async (url, options) => {
            const response = await send(url, options);
            if (!url.endsWith('/preflight') || window.releaseCheck) return response;
            const data = await response.blob();
            return new Promise(resolve => {
                window.releaseCheck = () => resolve(new Response(data, {headers: response.headers}));
            });
        };
    }""")
    page.locator("[data-demo-inline]").first.click()
    page.wait_for_function("typeof window.releaseCheck === 'function'")
    page.locator("#mission-task").fill("请核对日志和诊断结果之间的矛盾。")
    expect(page.locator("#mission-start")).to_be_disabled()
    page.get_by_role("button", name="移除运行日志").first.click()
    page.evaluate("window.releaseCheck()")
    expect(page.locator("#preflight-results")).to_be_empty()
    expect(page.locator("#analysis-process-summary")).to_have_text("还需添加运行日志")
    expect(page.locator("#mission-start")).to_be_disabled()

    with page.expect_request(lambda r: r.method == "POST" and r.url.endswith("/jobs")) as create:
        page.locator("#mission-logs").set_input_files(
            {"name": "new.log", "mimeType": "text/plain", "buffer": b"2026-09-20 WARN motor_current"}
        )
    assert create.value.post_data_json["task"] == "请核对日志和诊断结果之间的矛盾。"
    expect(page.locator("#mission-start")).to_be_enabled(timeout=30000)
    page.get_by_role("button", name="移除运行日志 new.log").click()
    expect(page.locator("#mission-start")).to_be_disabled()
    expect(page.locator("#preflight-results")).to_be_empty()
