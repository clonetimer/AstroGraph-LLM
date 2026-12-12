"""Chromium → local platform → loopback completion server, with real HTTP at both hops."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright

from tests.ui.test_mission_modes import capture
from tests.ui.test_mission_real_http_20261011 import launch, server


@pytest.fixture(autouse=True)
def model_messages(monkeypatch):
    # Install process settings before constructing the platform. No browser routes are mocked.
    received = []

    class LocalModel(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            data = json.loads(request["messages"][-1]["content"])["payload"]
            received.append(data)
            if "goal" in data:
                ids = [row["evidence_id"] for row in data["evidence"]]
                content = {"steps": [
                    {"kind": "report", "title": "对照电流与绕组温度的时序", "keyword": "",
                     "reason": "先核对两项观测的采样时间和工况，再解释变化。", "evidence_ids": ids},
                    {"kind": "graph.search", "title": "查找反作用轮参考资料", "keyword": "反作用轮",
                     "reason": "查找可能影响电流的因素，作为待核查线索。", "evidence_ids": ids[:1]},
                    {"kind": "manual", "title": "补充同工况记录", "keyword": "",
                     "reason": "现有片段不足以确认根因。", "evidence_ids": ids[-1:]},
                ]}
            else:
                explanation = ("两条日志的时间先后不能确证根因，还需要同工况的对照证据。"
                               if data["previous_questions"] else "先记录到电流升高，随后出现绕组温度上升。")
                content = {"claims": [{"text": "合成回执。"+explanation,
                                       "citation_ids": [row["evidence_id"] for row in data["evidence"]]}]}
            message = {"role": "assistant", "content": json.dumps(content)}
            body = json.dumps({"choices": [{"message": message, "finish_reason": "stop"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), LocalModel) as receiver:
        monkeypatch.setenv("ASTROGRAPH_PLATFORM_LLM_BASE_URL", f"http://127.0.0.1:{receiver.server_port}/v1")
        monkeypatch.setenv("ASTROGRAPH_PLATFORM_LLM_MODEL", "模拟模型（仅测试）")
        monkeypatch.setenv("ASTROGRAPH_PLATFORM_LLM_MAX_TOKENS", "1200")
        monkeypatch.setenv("ASTROGRAPH_LLM_API_KEY", "local-test-only")
        monkeypatch.delenv("ASTROGRAPH_PLATFORM_LLM_ACTIVE_PROFILE_ID", raising=False)
        worker = Thread(target=receiver.serve_forever, daemon=True)
        worker.start()
        try:
            yield received
        finally:
            receiver.shutdown()
            worker.join(timeout=3)


def test_confirmed_followups_use_selected_log_excerpts_only(model_messages, server):
    with sync_playwright() as driver:
        browser = launch(driver)
        page = browser.new_page(viewport={"width": 1440, "height": 940}, locale="zh-CN", reduced_motion="reduce")
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(server + "/platform/mission#upload", wait_until="networkidle")
        page.locator("#analysis-engine-toggle").click()
        page.locator('[data-analysis-engine="rules"]').click()
        page.locator("[data-demo-inline]").first.click()
        page.locator("#mission-start").click(timeout=45000)
        page.locator("#report-ask").click(timeout=90000)
        engine = page.locator("#chat-engine")
        expect(engine).to_be_visible()
        expect(engine).to_have_value("")
        engine.select_option("auto")
        checks = page.locator('#dock-items input[aria-label^="选择证据 L"]')
        expected_ids = []
        for n in range(2):
            checks.nth(n).check()
            expected_ids.append(checks.nth(n).get_attribute("aria-label").split()[-1])

        prompts = ["选取的两条日志有何联系？", "这些日志能确认原因吗？"]
        for n, prompt in enumerate(prompts):
            page.locator("#chat-text").fill(prompt)
            page.locator("#chat-form button.send-btn").click()
            expect(page.locator("#chat-preview")).to_be_visible()
            assert len(model_messages) == n
            if n:
                capture(page, "model-preview")
            page.locator("#preview-send").click()
            expect(page.locator(".model-answer")).to_have_count(n + 1, timeout=15000)
            expect(page.locator(".model-answer").last).to_contain_text("合成回执")
            assert len(model_messages) == n + 1
            sent = model_messages[-1]
            assert sent["question"] == prompt and sent["previous_questions"] == prompts[:n]
            assert [row["evidence_id"] for row in sent["evidence"]] == expected_ids
            assert all(set(row) == {"evidence_id", "excerpt"} for row in sent["evidence"])

        capture(page, "model-answer")
        page.locator(".model-answer").last.locator(".answer-sources button").first.click()
        expect(page.locator("#evidence-source-meta")).to_contain_text(expected_ids[0])
        browser.close()
        assert not errors, errors
