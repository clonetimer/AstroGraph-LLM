// Per-report session. No prompts, selections or model replies are stored in the browser.
import {mountEvidence, selectableEvidenceIds} from './mission_evidence.js';

const el = id => document.getElementById(id);
function node(tag, text) {
  const element = document.createElement(tag);
  element.textContent = text;
  return element;
}
function action(label, click) {
  const button = node('button', label);
  button.type = 'button';
  button.className = 'text-btn';
  button.onclick = click;
  return button;
}
const errors = {
  401:'登录已失效，请重新登录。', 403:'当前身份无权请求模型。',
  404:'该站点未提供模型追问，或报告已移除。', 409:'报告与当前任务不匹配，请重新打开报告。',
  422:'问题或证据不符合要求，请检查原文和问题长度。', 502:'未获得引用可核对的回复，请调整选材或问题。',
  503:'模型暂不可用，请刷新列表或切换到本地检索。', 504:'等待模型超时，问题已保留。'
};

export function mountReportChat({job, items, api, current, operator, sync, answer, toast}) {
  const media = matchMedia('(min-width: 1130px)');
  const dock = el('chat-dock'), toggle = el('dock-toggle'), close = el('dock-close');
  const engine = el('chat-engine'), input = el('chat-text'), progress = el('chat-progress');
  const chips = el('chat-selected'), preview = el('chat-preview');
  const available = selectableEvidenceIds(items);
  const byId = new Map(items.filter(x=>available.has(x?.evidence_id)).map(x=>[x.evidence_id,x]));
  let selection = [], prior = [], pending, catalog, paused=false, disposed=false;
  const active = () => !disposed && !paused && current();
  const service = () => engine.selectedOptions[0]?.textContent;

  function notice(message='', retry) {
    progress.replaceChildren();
    progress.hidden=!message;
    if (message) progress.append(node('span',message));
    if (retry) progress.append(action('刷新模型',retry));
  }
  function display(open, focus=false) {
    dock.hidden=!open;
    toggle.setAttribute('aria-expanded',String(open));
    if (focus) (open?close:toggle).focus();
  }
  function resize() { display(media.matches); }
  media.addEventListener('change',resize);
  toggle.hidden=false;
  el('dock-total').textContent=items.length+' 条';
  toggle.onclick=()=>display(dock.hidden, true);
  close.onclick=()=>display(false, true);
  el('dock-done').onclick=()=>{
    display(false);
    input.focus();
  };
  dock.onkeydown=e=>{
    if (e.key==='Escape' && !e.defaultPrevented) {
      e.preventDefault();
      display(false,true);
    }
  };
  const browser=mountEvidence({
    host:el('dock-items'), items, selected:[],
    onSelect(ids) { selection=ids; renderSelection(); },
    onAsk(id) {
      if (!active() || pending || !available.has(id)) return;
      if (!selection.includes(id) && selection.length>=6) return toast('最多选 6 条，请先移除一条。');
      choose([id]);
      if (!input.value.trim()) input.value=engine.value?'请说明 '+id+' 能支持什么判断，还缺少哪些证据？':id;
      sync();
      input.focus();
    }
  });
  resize();

  function choose(ids) {
    if (!active() || pending) return;
    const next=[...new Set([...selection,...ids.filter(id=>available.has(id))])];
    if (next.length>6) return toast('最多选 6 条，已保留原来的选择。');
    selection=browser.setSelected(next);
    renderSelection();
    if (!media.matches) display(false);
  }
  function renderSelection() {
    chips.replaceChildren();
    chips.hidden=!selection.length;
    el('dock-done').textContent=selection.length?'已选 '+selection.length+' 条 · 返回问答':'返回问答';
    for (const id of selection) {
      const remove=action(id+' ×',()=>{
        selection=browser.setSelected(selection.filter(x=>x!==id));
        renderSelection();
      });
      remove.title=byId.get(id).excerpt;
      remove.setAttribute('aria-label','移除证据 '+id);
      remove.disabled=!!pending;
      chips.append(remove);
    }
    if (selection.length && !engine.value) {
      const compare=action('对照摘录',()=>{
        if (!active()) return;
        answer('对照所选证据', {title:'所选原文 · '+selection.length+' 条', tab:'evidence',
          rows:selection.map(id=>({text:byId.get(id).excerpt,ids:[id]}))});
        sync();
      });
      compare.classList.add('compare-excerpts');
      chips.append(compare);
    }
    const model=!!engine.value;
    el('chat-note').textContent=model?(selection.length?'发送前核对 '+selection.length+' 条摘录':'请先在证据栏选取原文'):
      '仅查当前报告 · Shift + Enter 换行';
    input.placeholder=model?'针对所选证据向模型提问…':'输入问题、原文关键词或证据编号…';
    el('chat-form').querySelector('.send-btn').title=model?'预览后发送给模型':'在报告中检索';
    const intro=el('assistant-welcome')?.querySelector('p');
    if (intro) intro.textContent=model?'从证据栏选择摘录。发送前可以核对问题、原文和模型。':'选择下方的常用问题，或在证据栏勾选多条原文进行对照。';
  }

  async function engines() {
    if (!operator || !available.size || !active()) return;
    catalog?.abort();
    const controller=new AbortController();
    catalog=controller;
    const old=engine.value;
    engine.disabled=true;
    try {
      const data=await api('/v1/platform/analysis-engines',{signal:controller.signal,cache:'no-store'});
      if (!active() || catalog!==controller) return;
      const entries=data.engines.filter(x=>x.kind==='llm' && x.available && x.engine_id);
      engine.replaceChildren(new Option('本地检索',''));
      for (const entry of entries) {
        const label=entry.name||entry.model||entry.engine_id;
        const option=new Option('模型 · '+label,entry.engine_id);
        option.title=label;
        engine.add(option);
      }
      if (!entries.length) {
        const empty=new Option('暂无已配置模型','');
        empty.disabled=true;
        engine.add(empty);
      }
      engine.hidden=false;
      if (old && entries.some(x=>x.engine_id===old)) engine.value=old;
      else if (old) {prior=[]; notice('所选模型已不可用，已切回本地检索。');}
      else notice();
    } catch {
      if (!active() || controller.signal.aborted) return;
      prior=[];
      engine.replaceChildren(new Option('本地检索',''));
      notice('无法读取模型列表，仍可本地检索。',engines);
    } finally {
      if (catalog===controller && active()) {engine.disabled=false; renderSelection();}
    }
  }
  engine.onchange=()=>{prior=[];notice();renderSelection();};

  function clearPreview() {
    if (preview.open) preview.close();
    el('preview-body').replaceChildren();
    el('preview-engine').textContent='';
    el('preview-send').onclick=null;
  }
  el('preview-back').onclick=clearPreview;
  preview.oncancel=clearPreview;
  function prepare(question) {
    if (!active() || !engine.value || engine.disabled || pending || preview.open) return;
    if (!question) {input.focus();return;}
    if (!selection.length) {
      display(true,true);
      toast('请选择要发送的证据，最多 6 条。');
      return;
    }
    const body={engine_id:engine.value, question, evidence_ids:[...selection], previous_questions:[...prior]};
    const contents=el('preview-body');
    contents.replaceChildren(node('h3','当前问题'),node('p',question));
    el('preview-engine').textContent=service()+' · '+job;
    if (prior.length) {
      const include=node('label',''), check=document.createElement('input');
      check.type='checkbox';
      check.checked=true;
      const questions=document.createElement('div');
      questions.className='prior-questions';
      check.onchange=()=>{
        body.previous_questions=check.checked?[...prior]:[];
        questions.hidden=!check.checked;
      };
      include.append(check,document.createTextNode('附带最近 '+prior.length+' 次提问'));
      contents.append(include,questions);
      for (const old of prior) questions.append(node('p',old));
    }
    contents.append(node('h3','原文摘录 · 每条最多 420 字'));
    for (const id of selection) {
      const words=Array.from(byId.get(id).excerpt.trim());
      contents.append(node('strong',id+(words.length>420?' · 已截取前 420 字':'')),node('p',words.slice(0,420).join('')));
    }
    el('preview-send').onclick=()=>{
      clearPreview();
      if (active() && !pending && engine.value===body.engine_id) requestAnswer(body);
    };
    preview.showModal();
    contents.scrollTop=0;
  }

  function lock(busy) {
    input.readOnly=busy;
    engine.disabled=busy;
    el('conversation').setAttribute('aria-busy',String(busy));
    el('dock-items').inert=busy;
    for (const button of document.querySelectorAll('[data-chat-suggest], #chat-selected button')) button.disabled=busy;
    sync();
  }
  function stop() {
    const request=pending;
    if (!request) return;
    pending=null;
    request.abort();
    lock(false);
    notice('已停止等待，模型服务可能仍在处理。问题已保留。');
  }
  async function requestAnswer(body) {
    const request=new AbortController();
    pending=request;
    lock(true);
    notice('正在等待模型核对 '+body.evidence_ids.length+' 条证据…');
    progress.append(action('停止等待',stop));
    const timeout=setTimeout(()=>request.abort(),70000);
    try {
      const result=await api('/v1/platform/jobs/'+encodeURIComponent(job)+'/report-chat',{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:request.signal
      });
      if (!active() || pending!==request) return;
      if (request.signal.aborted || result?.job_id!==job || result.engine_id!==body.engine_id ||
          !Array.isArray(result.claims) || !result.claims.length || result.claims.length>6 ||
          result.claims.some(c=>typeof c?.text!=='string' || !c.text.trim() || !Array.isArray(c.citation_ids) ||
              !c.citation_ids.length || c.citation_ids.some(id=>!body.evidence_ids.includes(id)))) throw {status:502};
      notice();
      answer(body.question,{title:'模型说明 · 待人工核验', model:service(),tab:'evidence',
        rows:result.claims.map(c=>({text:c.text,ids:c.citation_ids}))});
      prior=[...body.previous_questions,body.question].slice(-3);
      input.value='';
    } catch (error) {
      if (!active() || pending!==request) return;
      const message=errors[request.signal.aborted?504:error.status] || '服务连接失败，问题已保留。';
      notice(message,error.status===503?engines:null);
      progress.append(action('重新核对',()=>prepare(input.value.trim())));
    } finally {
      clearTimeout(timeout);
      if (pending===request) {pending=null;lock(false);}
    }
  }

  renderSelection();
  engines();
  function pause() {
    paused=true;
    stop();
    catalog?.abort();
    clearPreview();
  }
  return {
    available, choose, pause,
    busy:()=>!!pending,
    submit(question,suggestion) {
      if (!engine.value) return false;
      if (!pending && !engine.disabled) {
        if (suggestion) {
          if (input.value.trim() && !confirm('用这条常用问题替换当前草稿？')) return true;
          input.value=question; sync();
        }
        prepare(question);
      }
      return true;
    },
    resume() {
      if (!paused) return;
      paused=false;
      renderSelection();
      engines();
    },
    destroy() {
      pause();
      disposed=true;
      media.removeEventListener('change',resize);
      browser.destroy();
      el('dock-items').replaceChildren();
      dock.hidden=toggle.hidden=chips.hidden=engine.hidden=true;
      chips.replaceChildren();
      engine.replaceChildren(new Option('本地检索',''));
      preview.oncancel=engine.onchange=toggle.onclick=close.onclick=dock.onkeydown=null;
      el('preview-back').onclick=el('dock-done').onclick=null;
      engine.disabled=false;
      notice();
      el('chat-note').textContent='仅查当前报告 · Shift + Enter 换行';
    }
  };
}
