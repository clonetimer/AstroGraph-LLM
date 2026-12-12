"""Project board in Chromium with isolated personal records and no live services."""

import os
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import expect, sync_playwright

RESOURCES = Path(__file__).resolve().parents[2] / "src" / "astrograph" / "resources"
JOB = "JOB-" + "A" * 24


@pytest.fixture
def board():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("ASTROGRAPH_CHROMIUM_EXECUTABLE"),
            args=["--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 1100, "height": 950}, locale="zh-CN")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_default_timeout(4000)
        page.set_content('<body data-theme="light"><main></main></body>')
        for name in ("mission_console.css", "mission_spaces.css", "mission_board.css"):
            page.add_style_tag(content=(RESOURCES / name).read_text(encoding="utf-8"))
        script = (RESOURCES / "mission_board.js").read_text(encoding="utf-8")
        page.add_script_tag(type="module", content=script + "\nwindow.mount=mountBoard;")
        page.wait_for_function("!!window.mount")
        page.evaluate(r"""() => {
          const items=['A','B','C'].map(letter=>({
            job_id:'JOB-'+letter.repeat(24),task:letter+' 组日志',status:'SUCCEEDED'
          }));
          const a=items[0].job_id,b=items[1].job_id;
          window.space={
            id:'space1',name:'时钟信号复核',job_ids:[a,b],
            cards:[
              {id:'one',kind:'observation',title:'两次时间戳异常',body:'复核两份日志的采样周期是否一致。',
                job_id:a,evidence_ids:['L1-02'],lane:'inbox',pinned:false},
              {id:'two',kind:'check',title:'补齐基准数据',body:'检查是否有独立日志可供交叉核对。',
                job_id:b,evidence_ids:[],lane:'checking',pinned:true},
              {id:'three',kind:'note',title:'问题清单',body:'向值班员确认记录时区。',
                job_id:'',evidence_ids:[],lane:'archived',pinned:false}
            ],
            clips:[{id:'clip1',question:'两次告警的间隔？',answer:'请先核查原日志。\n<img src=x onerror=alert(1)>',
              source:'证据问答',job_id:a,evidence_ids:['L1-02','L1-04']}]
          };
          window.saves=[]; window.jumps=[]; window.messages=[];
          window.start=(opts={})=>{
            window.dispose?.();
            window.dispose=mount({
              host:document.querySelector('main'),space,items,current:()=>true,canEdit:true,
              update:async patch=>{saves.push(patch);return {...space,...patch};},
              openJob:(...args)=>jumps.push(args),navigate:view=>jumps.push(view),
              toast:m=>messages.push(m),createProject:()=>jumps.push('create'),...opts
            });
          };
          start({seed:'one'});
        }""")
        yield page
        browser.close()
        assert not errors, errors


def test_board_filters_pins_drags_and_opens_source(board):
    page = board
    card = page.locator('[data-card-id="one"]')
    expect(page.locator(".mb-highlight")).to_have_attribute("data-card-id", "one")
    expect(page.locator("[data-filter-job] option")).to_have_count(4)
    page.locator("[data-search]").fill("l1-02")
    expect(page.locator("[data-card-id]")).to_have_count(1)
    card.locator("[data-report]").click()
    card.locator("[data-ask]").click()
    assert page.evaluate("jumps") == [[JOB, "report"], [JOB, "assistant"]]
    card.locator("[data-pin]").click()
    expect(card.locator("[data-pin]")).to_have_attribute("aria-pressed", "true")
    page.locator("[data-clear]").click()
    page.locator("[data-pinned-only]").click()
    expect(page.locator("[data-card-id]")).to_have_count(2)
    page.locator("[data-filter-job]").select_option(JOB)
    expect(page.locator("[data-card-id]")).to_have_count(1)
    page.locator("[data-clear]").click()
    card.drag_to(page.locator('[data-lane="checking"]'))
    expect(page.locator('[data-lane="checking"] [data-card-id]')).to_have_count(2)
    card.locator("[data-move]").press("ArrowDown")
    expect(page.locator('[data-lane="archived"] [data-card-id]')).to_have_count(2)
    expect(card.locator("[data-move]")).to_be_focused()
    saved = page.evaluate("saves.at(-1)")
    assert list(saved) == ["cards"]
    assert saved["cards"][0]["lane"] == "archived"
    assert saved["cards"][0]["pinned"] is True


def test_board_card_editor_guards_identity_evidence_and_drafts(board):
    page = board
    page.locator("[data-new-card]").click()
    page.locator('[name="title"]').fill("时钟漂移？")
    page.locator('[name="body"]').fill("等待独立材料核对。")
    page.locator('[name="kind"]').select_option("hypothesis")
    page.locator('[name="lane"]').select_option("checking")
    page.locator('[name="pinned"]').check()
    refs = page.locator('[name="evidence_ids"]')
    expect(refs).to_be_disabled()
    page.locator('[name="job_id"]').select_option(JOB)
    refs.fill("A\nA")
    page.locator("[data-save-card]").click()
    expect(page.get_by_role("alert")).to_contain_text("不重复")
    assert page.evaluate("saves.length") == 0
    page.once("dialog", lambda dialog: dialog.dismiss())
    page.keyboard.press("Escape")
    expect(page.get_by_role("dialog")).to_be_visible()
    assert not page.evaluate("dispatchEvent(new Event('beforeunload',{cancelable:true}))")
    refs.fill("A\nB")
    page.locator("[data-save-card]").click()
    expect(page.get_by_role("dialog")).to_have_count(0)
    created = page.evaluate("saves[0].cards[0]")
    assert created["evidence_ids"] == ["A", "B"]
    assert created["job_id"] == JOB and created["kind"] == "hypothesis" and created["pinned"]
    card = page.locator('[data-card-id="' + created["id"] + '"]')
    card.locator("[data-edit]").click()
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator('[name="job_id"]').select_option("")
    expect(refs).to_have_value("")
    page.locator("[data-save-card]").click()
    assert page.evaluate("saves.at(-1).cards[0].job_id") == ""
    card.locator("[data-edit]").click()
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator("[data-delete]").click()
    expect(card).to_have_count(0)
    assert page.evaluate("dispose.canLeave()")


def test_board_clip_import_filtered_export_and_narrow_layout(board):
    page = board
    page.set_viewport_size({"width": 360, "height": 840})
    page.evaluate("document.body.dataset.theme='dark'")
    page.locator("[data-import]").click()
    page.locator('[data-clip-id="clip1"]').click()
    expect(page.locator('[name="job_id"]')).to_have_value(JOB)
    expect(page.locator('[name="evidence_ids"]')).to_have_value("L1-02\nL1-04")
    assert page.evaluate("saves.length") == 0
    page.locator("[data-save-card]").click()
    page.locator("[data-search]").fill("告警")
    expect(page.locator("img")).to_have_count(0)
    expect(page.locator(".mb-body")).to_contain_text("<img")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with page.expect_download() as download:
        page.locator("[data-export]").click()
    result = download.value.path().read_text(encoding="utf-8")
    for text in ("时钟信号复核", "两次告警的间隔", JOB, "L1-04", "\n    <img src=x"):
        assert text in result
    assert "问题清单" not in result
    assert page.evaluate("space.cards.length") == 3


def test_board_conflict_busy_guard_and_late_response(board):
    page = board
    page.evaluate("""start({update:async patch=>{
      saves.push(patch);
      if (saves.length===1) throw {status:409};
      await new Promise(resolve=>window.release=resolve);
      return {...space,...patch};
    }})""")
    page.locator("[data-edit]").first.click()
    page.locator('[name="body"]').fill("需要手工核查")
    page.locator("[data-save-card]").click()
    expect(page.get_by_role("alert")).to_contain_text("刷新")
    expect(page.locator('[name="body"]')).to_have_value("需要手工核查")
    page.once("dialog", lambda dialog: dialog.dismiss())
    assert not page.evaluate("dispose.canLeave()")
    page.locator("[data-save-card]").click()
    expect(page.locator("[data-save-card]")).to_be_disabled()
    assert not page.evaluate("dispose.canLeave()")
    page.evaluate("start({space:null});release()")
    page.locator(".mb-welcome .primary").click()
    assert page.evaluate("jumps") == ["create"]
    expect(page.locator("[data-card-id]")).to_have_count(0)
    assert page.evaluate("dispatchEvent(new Event('beforeunload',{cancelable:true}))")


def test_board_read_only_and_capacity(board):
    page = board
    page.evaluate("start({canEdit:false})")
    expect(page.locator("[data-new-card]")).to_be_hidden()
    expect(page.locator("[data-import]")).to_be_hidden()
    expect(page.locator("[data-pin],[data-edit],[data-move],[draggable=true]")).to_have_count(0)
    page.evaluate("""start({space:{...space,cards:Array.from({length:100},(_,i)=>({
      ...space.cards[0],id:String(i)
    }))}})""")
    expect(page.locator("[data-new-card]")).to_be_disabled()
    expect(page.locator("[data-import]")).to_be_disabled()
    assert page.evaluate("saves.length") == 0


def test_board_long_clips_are_not_silently_truncated(board):
    page = board
    page.evaluate("""start({space:{...space,clips:[{...space.clips[0],answer:'原'.repeat(4001)}]}})""")
    page.locator("[data-import]").click()
    page.locator("[data-clip-id]").click()
    expect(page.locator('[name="body"]')).to_have_value("原" * 4001)
    page.locator("[data-save-card]").click()
    expect(page.get_by_role("alert")).to_contain_text("4000")
    assert page.evaluate("saves.length") == 0
    page.locator('[name="body"]').fill("缩短的摘录")
    page.locator("[data-save-card]").click()
    expect(page.locator("[data-card-id]")).to_have_count(4)
    assert page.evaluate("saves[0].cards[0].evidence_ids") == ["L1-02", "L1-04"]
