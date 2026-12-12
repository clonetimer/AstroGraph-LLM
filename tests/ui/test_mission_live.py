"""Browser contract tests with synthetic read-only sessions and no simulator."""

import os
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright

RESOURCES = Path(__file__).resolve().parents[2] / "src" / "astrograph" / "resources"
SESSION = "12345678-1234-1234-1234-123456789012"
BASE = "/v1/platform/simulation/compact/live-sessions/"


@pytest.fixture
def monitor():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("ASTROGRAPH_CHROMIUM_EXECUTABLE"),
            args=["--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 390, "height": 844}, locale="zh-CN")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_content('<div id="monitor"></div>')
        page.add_style_tag(content=(RESOURCES / "mission_console.css").read_text(encoding="utf-8"))
        page.add_style_tag(content=(RESOURCES / "mission_tools.css").read_text(encoding="utf-8"))
        script = (RESOURCES / "mission_live.js").read_text(encoding="utf-8")
        page.add_script_tag(type="module", content=script + "\nwindow.monitor = mountLive")
        page.wait_for_function("typeof window.monitor === 'function'")
        page.evaluate("""id => {
          const ids = {live_session_id:id, telemetry_session_id:'synthetic'};
          window.sessionData = {...ids, status:'running', rate:8, accepted_samples:516, completed_windows:1,
            windows:[{window_index:0, end_s:1022, job_id:'synthetic-report', snapshot_sha256:'a'.repeat(64), actual_model_calls:0}]};
          window.feed = {...ids, sample_interval_s:2,
            channels:[{key:'a',label:'测试电压',unit:'V'}, {key:'b',label:'测试电流',unit:'A'}],
            samples:[1,2,null,0,4].map((a,i)=>({seq:511+i,time_s:1022+i*2,
              values:{a,b:7}, unavailable:i===4 ? {b:'unqualified'} : {}}))};
          window.calls = [];
          window.start = (fetchData = path => path.includes('observations') ? feed : sessionData) => {
            window.closeView = monitor({
              host:document.querySelector('#monitor'), current:()=>true, openJob:id=>window.opened=id,
              api:async (path, options) => {
                calls.push([path,options.method || 'GET']);
                return fetchData(path,options);
              }
            });
          };
        }""", SESSION)
        yield page
        browser.close()
        assert not errors, errors


def test_session_readings_gaps_and_window_link(monitor):
    page = monitor
    page.evaluate("start()")
    expect(page.get_by_role("status")).to_contain_text("1,030 秒")
    expect(page.get_by_role("img")).to_have_count(1)
    assert page.locator(".ml-chart path").get_attribute("d").count("M") == 2
    expect(page.locator(".ml-reading")).to_have_text("4 V")
    page.locator("summary").click()
    expect(page.locator("tbody")).to_contain_text("0 V")
    expect(page.locator("tbody")).to_contain_text("缺测")
    page.get_by_role("combobox").select_option("b")
    expect(page.locator(".ml-reading")).to_have_text("未通过有效性检查")
    page.get_by_role("button", name="窗口 0").click()
    assert page.evaluate("window.opened") == "synthetic-report"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.wait_for_function("calls.length >= 4")
    assert page.evaluate("calls.slice(0,4)") == [
        [BASE + "current", "GET"], [BASE + SESSION + "/observations?limit=60", "GET"],
        [BASE + SESSION, "GET"], [BASE + SESSION + "/observations?limit=60", "GET"],
    ]
    expect(page.get_by_role("combobox")).to_have_value("b")
    page.evaluate("feed.telemetry_session_id='unrelated'")
    page.get_by_role("button", name="刷新会话").click()
    expect(page.get_by_role("img")).to_have_count(0)
    expect(page.locator(".ml-chart")).to_contain_text("暂不可用")
    page.evaluate("closeView()")


def test_empty_unavailable_and_destroy_during_read(monitor):
    page = monitor
    page.evaluate("start(()=>null)")
    expect(page.get_by_role("status")).to_contain_text("没有运行中的会话")
    page.evaluate("closeView();start(()=>{throw new Error('offline')})")
    expect(page.get_by_role("status")).to_contain_text("服务不可用")
    page.evaluate("closeView();start(()=>{throw {status:403}})")
    expect(page.get_by_role("status")).to_contain_text("操作权限")
    page.evaluate("""() => {
      closeView();
      start((path,{signal})=>path.endsWith('current') ? sessionData : new Promise(resolve=>{
        window.pending = signal;
        window.releaseRead = resolve;
      }));
    }""")
    page.wait_for_function("!!window.pending")
    page.evaluate("closeView();releaseRead(feed)")
    assert page.evaluate("pending.aborted")
    expect(page.locator("#monitor")).to_be_empty()


def test_waiting_then_terminated_session(monitor):
    page = monitor
    page.evaluate("""() => {
      Object.assign(sessionData, {accepted_samples:0, completed_windows:0, windows:[], status:'starting'});
      feed.samples = [];
      start();
    }""")
    expect(page.locator(".ml-chart")).to_contain_text("等待首个遥测")
    expect(page.locator(".ml-note")).to_contain_text("512 点")
    expect(page.get_by_role("img")).to_have_count(0)
    page.evaluate("""() => {
      Object.assign(sessionData, {status:'failed', error:'测试 <img src=x> 终止'});
    }""")
    expect(page.get_by_role("status")).to_contain_text("运行失败")
    expect(page.locator(".ml-note")).to_contain_text("<img src=x>")
    expect(page.locator("img")).to_have_count(0)
    expect(page.get_by_role("progressbar")).to_have_count(0)
    page.evaluate("closeView()")


def test_changed_window_binding_with_unchanged_count(monitor):
    page = monitor
    page.evaluate("start()")
    expect(page.locator(".ml-windows button")).to_have_count(1)
    page.evaluate("sessionData.windows[0].job_id='new-report'")
    page.get_by_role("button", name="刷新会话").click()
    page.locator(".ml-windows button").click()
    assert page.evaluate("window.opened") == "new-report"
    page.evaluate("delete sessionData.windows[0].snapshot_sha256")
    page.get_by_role("button", name="刷新会话").click()
    expect(page.locator(".ml-windows button")).to_be_disabled()
    expect(page.locator(".ml-windows button")).to_contain_text("无法核对报告")


def test_out_of_project_window_cannot_read_or_ask(monitor):
    page = monitor
    page.evaluate("""() => {
      sessionData.status='stopped';
      window.closeView=monitor({
        host:document.querySelector('#monitor'), current:()=>true, inProject:()=>false,
        openJob:()=>calls.push('unexpected report'), askWindow:()=>calls.push('unexpected chat'),
        api:async path=>{calls.push(path);return path.includes('observations') ? feed : sessionData}
      });
    }""")
    page.locator(".ml-ask").click()
    expect(page.get_by_role("alert")).to_contain_text("全部任务")
    page.locator(".ml-windows button").click()
    assert page.evaluate("calls") == [BASE + "current", BASE + SESSION + "/observations?limit=60"]


def test_pair_defaults_when_second_window_arrives_and_retains_user_selection(monitor):
    page = monitor
    page.clock.install()
    page.evaluate("""() => {
      window.appendWindow=(index,sha)=>{
        sessionData.accepted_samples=512+index*256;
        sessionData.completed_windows=index+1;
        sessionData.windows.push({window_index:index, end_s:1022+512*index,
          job_id:'synthetic-'+index,snapshot_sha256:sha.repeat(64),actual_model_calls:0});
      };
      start();
    }""")
    expect(page.locator("[data-compare]")).to_be_hidden()
    page.evaluate("appendWindow(1,'b')")
    page.clock.fast_forward(2100)
    first, second = page.locator("[data-primary]"), page.locator("[data-reference]")
    expect(first).to_have_value("b" * 64)
    expect(second).to_have_value("a" * 64)
    first.select_option("a" * 64)
    expect(page.locator("[data-compare]")).to_be_disabled()
    second.select_option("b" * 64)
    page.evaluate("appendWindow(2,'c')")
    page.clock.fast_forward(2100)
    expect(page.locator(".ml-windows button")).to_have_count(3)
    expect(first).to_have_value("a" * 64)
    expect(second).to_have_value("b" * 64)
    expect(page.locator("[data-compare]")).to_be_enabled()


def test_wait_for_new_telemetry_before_revealing_session_windows(monitor):
    page = monitor
    page.evaluate("""() => {
      sessionData.status='stopped';
      start(path => {
        if(!path.includes('observations'))return sessionData;
        if(sessionData.telemetry_session_id==='synthetic')return feed;
        return new Promise(resolve=>{window.resumeRead=()=>resolve(feed)});
      });
    }""")
    expect(page.locator(".ml-reading")).to_have_text("4 V")
    page.evaluate("""() => {
      feed.telemetry_session_id=sessionData.telemetry_session_id='second';
      feed.samples.at(-1).values.a=8;
      sessionData.windows[0].job_id='second-report';
    }""")
    page.get_by_role("button", name="刷新会话").click()
    page.wait_for_function("!!window.resumeRead")
    expect(page.locator(".ml-body")).to_be_hidden(timeout=1000)
    expect(page.locator(".ml-windows button")).to_have_count(0)
    page.evaluate("resumeRead()")
    expect(page.locator(".ml-reading")).to_have_text("8 V")
    page.locator(".ml-windows button").click()
    assert page.evaluate("window.opened") == "second-report"


def test_only_real_samples_can_link_to_completed_windows(monitor):
    page = monitor
    page.evaluate("""() => {
      sessionData.status='stopped';
      sessionData.accepted_samples=768;
      sessionData.completed_windows=2;
      sessionData.windows.push({window_index:1, end_s:1534, job_id:'second',
        snapshot_sha256:'b'.repeat(64), actual_model_calls:0});
      start();
    }""")
    chart, point = page.locator(".ml-chart"), page.locator(".ml-point")
    chart.press("Home")
    expect(point.locator("[data-point-report]")).to_have_count(2)
    point.locator("[data-point-report]").last.click()
    assert page.evaluate("window.opened") == "synthetic-report"
    chart.press("ArrowRight")
    expect(point.locator("[data-point-report]")).to_have_count(1)
    chart.press("ArrowRight")
    expect(point).to_contain_text("缺测")
    expect(point.locator("[data-point-report]")).to_have_count(0)
    chart.press("ArrowRight")
    expect(point).to_contain_text("0 V")
    point.locator("[data-point-report]").click()
    assert page.evaluate("window.opened") == "second"
    page.get_by_label("遥测参数").select_option("b")
    expect(point).to_be_hidden()
    chart.press("End")
    expect(point).to_contain_text("未通过有效性检查")
    expect(point.locator("[data-point-report]")).to_have_count(0)


def test_point_cannot_bind_outside_project_or_to_ambiguous_time(monitor):
    page = monitor
    page.evaluate("""() => {
      sessionData.status='stopped';
      window.closeView=monitor({host:document.querySelector('#monitor'), current:()=>true,
        inProject:id=>id!=='synthetic-report',
        saveCard:()=>calls.push('save'), openJob:()=>calls.push('open'),
        api:async path=>{calls.push(path);return path.includes('observations') ? feed : sessionData}
      });
    }""")
    chart = page.locator(".ml-chart")
    point = page.locator(".ml-point")
    chart.press("Home")
    expect(point).to_contain_text("当前项目")
    expect(point.locator("[data-point-save]")).to_have_count(0)
    chart.press("End")
    expect(point).to_contain_text("没有已完成")
    page.evaluate("feed.samples[0].time_s=999;sessionData.windows[0].job_id='other'")
    page.get_by_role("button", name="刷新会话").click()
    expect(point).to_be_hidden()
    expect(chart).to_contain_text("暂不可用")
    assert not any("/jobs/" in path or path in ["open", "save"] for path in page.evaluate("calls"))


def test_selection_tracks_sequence_across_polling_and_expires_without_retargeting(monitor):
    page = monitor
    page.clock.install()
    page.evaluate("start()")
    chart, point = page.locator(".ml-chart"), page.locator(".ml-point")
    chart.press("Home")
    chart.press("ArrowRight")
    expect(point).to_contain_text("1,024 s")
    page.evaluate("feed.samples.shift()")
    page.clock.fast_forward(2100)
    expect(page.locator(".ml-legend")).to_contain_text("最近 4 点")
    expect(point).to_contain_text("1,024 s")
    expect(chart.locator("circle")).to_have_attribute("cx", "5")
    page.evaluate("feed.samples.shift()")
    page.clock.fast_forward(2100)
    expect(page.locator(".ml-legend")).to_contain_text("最近 3 点")
    expect(point).to_be_hidden()
    expect(chart.locator("circle")).to_have_count(0)
