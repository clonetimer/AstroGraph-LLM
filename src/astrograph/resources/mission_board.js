// The board only edits personal records. A lane or a pin never changes a report.
const lanes={inbox:'待整理',checking:'核查中',archived:'已归档'};
const kinds={observation:'观察记录',hypothesis:'原因假设',check:'核查事项',note:'个人笔记'};
const MAX_CARDS=100;
const join=(...parts)=>parts.filter(Boolean).join(' · ');
const lengthOf=text=>Array.from(text).length;
const pinIcon='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M15 3l6 6-3 1-4 5v4L5 10h4l5-4zM4 20l6-6"/></svg>';

function el(name,text,style) {
  const node=document.createElement(name);
  if (text!=null) node.textContent=text;
  if (style) node.className=style;
  return node;
}
function button(label,action,style='text-btn') {
  const node=el('button',label,style);
  node.type='button';
  node.onclick=action;
  return node;
}
function options(select,entries,value) {
  for (const [key,label] of entries) select.add(new Option(label,key));
  select.value=value;
}
function uniqueId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)),n=>n.toString(16).padStart(2,'0')).join('');
}
function downloadBoard(space,cards) {
  // Keep untrusted notes, excerpts and project names literal, including embedded Markdown.
  const literal=value=>value.replace(/\r\n?/g,'\n').split('\n').map(line=>'    '+line).join('\n');
  const lines=['# 研判画布',literal(join(space.name,space.id)),
    join(new Date().toISOString(),'本次导出 '+cards.length+' 张卡片'),
    '以下为个人记录。置顶和归档仅用于组织工作，不代表已经核实或获得处置授权。'];
  for (const [lane,label] of Object.entries(lanes)) {
    const rows=cards.filter(card=>card.lane===lane);
    if (!rows.length) continue;
    lines.push('## '+label);
    for (const card of rows) {
      lines.push('### '+join(kinds[card.kind],card.pinned?'项目记忆':''),
        literal([card.title,card.body,'卡片编号 '+card.id,
          card.job_id?'来源任务 '+card.job_id:'未关联任务',
          ...card.evidence_ids.map(id=>'证据编号 '+id)].join('\n')));
    }
  }
  const url=URL.createObjectURL(new Blob([lines.join('\n\n')+'\n'],{type:'text/markdown;charset=utf-8'}));
  const anchor=el('a');
  anchor.href=url;
  anchor.download='AstroGraph-研判画布-'+new Date().toISOString().slice(0,10)+'.md';
  anchor.click();
  setTimeout(()=>URL.revokeObjectURL(url),2000);
}

export function mountBoard({host,space,items,current,canEdit,update,openJob,navigate,toast,createProject,seed}) {
  const root=el('div',null,'mission-board');
  host.replaceChildren(root);
  let alive=true,writing=false,dragging=null;
  const active=()=>alive && root.parentNode===host && current();
  const $=selector=>root.querySelector(selector);
  const dialog=el('dialog',null,'mb-dialog');
  dialog.setAttribute('aria-labelledby','mb-dialog-title');
  let dirty=()=>false;
  function warn(event) {
    if (!writing && !dirty()) return;
    event.preventDefault();
    event.returnValue='';
  }
  function canLeave() {
    if (writing) {toast('正在保存卡片，请稍候。');return false;}
    return !dirty() || confirm('卡片尚未保存。放弃编辑并离开？');
  }
  function close() {
    dirty=()=>false;
    dialog.close();
    dialog.replaceChildren();
  }
  function dispose() {
    alive=false;
    window.removeEventListener('beforeunload',warn);
    close();
    root.remove();
  }
  dispose.canLeave=canLeave;
  if (!space) {
    const empty=el('section',null,'mb-welcome');
    empty.append(el('h1','研判画布'),el('p','选择项目后，可以按任务整理观察记录、原因假设和核查事项，置顶常用卡片作为项目记忆。'));
    if (canEdit && createProject) empty.append(button('新建项目',()=>createProject(),'btn primary'));
    empty.append(button('浏览已有成果',()=>navigate('canvas'),'btn'));
    root.append(empty);
    return dispose;
  }

  root.innerHTML=`
    <header class="mb-head">
      <div><h1>研判画布</h1><p data-summary></p></div>
      <div class="mb-actions">
        <button class="btn" data-export>导出卡片</button>
        <button class="btn" data-import>导入摘录</button>
        <button class="btn primary" data-new-card>新建卡片</button>
      </div>
    </header>
    <div class="mb-tools">
      <label class="mb-search">
        <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10" cy="10" r="7"/><path d="M15 15l6 6"/></svg>
        <input type="search" aria-label="查找卡片" placeholder="查找标题、正文或证据编号" data-search>
      </label>
      <select aria-label="按任务筛选" data-filter-job></select>
      <button data-pinned-only aria-pressed="false">项目记忆 <span></span></button>
      <button class="text-btn" data-clear hidden>清除筛选</button>
    </div>
    <div class="mb-context">
      <span data-status role="status"></span>
      <nav aria-label="关联页面">
        <button class="text-btn" data-view="plan">任务进程</button>
        <button class="text-btn" data-view="canvas">对照报告</button>
        <button class="text-btn" data-view="workflow">研判编排</button>
      </nav>
    </div>
    <div class="mb-grid"></div>
    <p class="mb-foot">卡片为个人记录。置顶和归档仅用于整理项目，不能作为已核实的诊断结论。导出范围为当前筛选的卡片。</p>`;
  root.append(dialog);
  const grid=$('.mb-grid'), search=$('[data-search]'), filter=$('[data-filter-job]');
  const memory=$('[data-pinned-only]'), reset=$('[data-clear]'), add=$('[data-new-card]');
  const importButton=$('[data-import]'), download=$('[data-export]'), status=$('[data-status]');
  const members=new Set(space.job_ids);
  const jobs=new Map(items.filter(row=>members.has(row.job_id)).map(row=>[row.job_id,row]));
  const clips=(space.clips||[]).filter(clip=>members.has(clip.job_id));
  let cards=space.cards||[],visible=[],highlight=seed;
  const jobLabel=id=>{
    const item=jobs.get(id);
    return join(item?(item.fault_name||item.task||'项目任务'):'任务不可用',id.slice(-8));
  };
  const jobOptions=Array.from(members,id=>[id,jobLabel(id)]);
  options(filter,[['','全部任务'],['none','未关联任务'],...jobOptions],'');
  memory.insertAdjacentHTML('afterbegin',pinIcon);
  add.hidden=importButton.hidden=!canEdit;
  add.onclick=()=>edit();
  importButton.onclick=chooseClip;
  download.onclick=()=>{if (active() && visible.length) downloadBoard(space,visible);};
  for (const link of root.querySelectorAll('[data-view]')) link.onclick=()=>navigate(link.dataset.view);
  const pinnedOnly=()=>memory.getAttribute('aria-pressed')==='true';
  function clearFilters() {
    search.value='';
    filter.value='';
    memory.setAttribute('aria-pressed','false');
  }
  reset.onclick=()=>{clearFilters();render();search.focus();};
  filter.onchange=search.oninput=()=>render();
  memory.onclick=()=>{memory.setAttribute('aria-pressed',String(!pinnedOnly()));render();};
  window.addEventListener('beforeunload',warn);
  dialog.oncancel=event=>{event.preventDefault();if (canLeave()) close();};

  function matches(card) {
    if (pinnedOnly() && !card.pinned) return false;
    if (filter.value && (card.job_id||'none')!==filter.value) return false;
    const term=search.value.trim().toLowerCase();
    return !term || [card.title,card.body,card.job_id,kinds[card.kind],...card.evidence_ids]
      .some(value=>value.toLowerCase().includes(term));
  }
  function reveal(id,selector) {
    const target=Array.from(grid.querySelectorAll('[data-card-id]')).find(row=>row.dataset.cardId===id);
    if (!target) return;
    const control=selector && target.querySelector(selector);
    (control||target).focus({preventScroll:true});
    target.scrollIntoView({block:'nearest'});
  }
  function render() {
    visible=cards.filter(matches).sort((a,b)=>Number(b.pinned)-Number(a.pinned));
    const count=cards.length;
    const filtered=!!(filter.value||search.value||pinnedOnly());
    reset.hidden=!filtered;
    download.disabled=!visible.length;
    download.title='导出当前 '+visible.length+' 张卡片为 Markdown';
    add.disabled=importButton.disabled=count>=MAX_CARDS;
    memory.querySelector('span').textContent=cards.filter(card=>card.pinned).length;
    $('[data-summary]').textContent=join(space.name,count+' / '+MAX_CARDS+' 张卡片',canEdit?'':'只读');
    status.textContent=filtered?'显示 '+visible.length+' 张，全部 '+count+' 张':
      count>=MAX_CARDS?'已达到卡片上限，删除卡片后可继续添加。':
      canEdit?'拖动卡片或使用分栏菜单调整进度，置顶可加入项目记忆。':'点击项目记忆，仅查看置顶卡片。';
    grid.replaceChildren();
    for (const [lane,label] of Object.entries(lanes)) {
      const rows=visible.filter(card=>card.lane===lane);
      const column=el('section',null,'mb-column');
      column.dataset.lane=lane;
      column.setAttribute('aria-label',label);
      const header=el('header');
      header.append(el('h2',label),el('span',rows.length));
      if (canEdit && count<MAX_CARDS) {
        const plus=button('＋',()=>edit({lane}));
        plus.setAttribute('aria-label','在'+label+'新建卡片');
        header.append(plus);
      }
      column.append(header);
      if (!rows.length) {
        const hints={inbox:'新建卡片，或从已保存的问答摘录开始。',checking:'把需要进一步核查的卡片移到这里。',archived:'将暂时不再跟进的卡片移到这里。'};
        column.append(el('p',filtered?'没有匹配的卡片':canEdit?hints[lane]:'暂无卡片','mb-empty'));
      }
      for (const card of rows) column.append(cardView(card));
      column.ondragover=event=>{
        if (!dragging || dragging.lane===lane || writing) return;
        event.preventDefault();
        event.dataTransfer.dropEffect='move';
        column.classList.add('mb-drop');
      };
      column.ondragleave=event=>{
        if (!column.contains(event.relatedTarget)) column.classList.remove('mb-drop');
      };
      column.ondrop=event=>{
        if (!dragging) return;
        event.preventDefault();
        const card=dragging;
        endDrag();
        if (card.lane!==lane) changeCard(card,{lane},'已移至'+label,'[data-move]');
      };
      grid.append(column);
    }
  }
  function endDrag() {
    dragging=null;
    for (const column of grid.children) column.classList.remove('mb-drop');
  }

  async function persist(next,message,id,selector) {
    if (!canEdit || !active() || writing) return;
    writing=true;
    grid.inert=true;
    $('.mb-actions').inert=true;
    const form=dialog.querySelector('fieldset');
    if (form) form.disabled=true;
    const notice=form?dialog.querySelector('[role=alert]'):status;
    notice.textContent='正在保存卡片…';
    try {
      const saved=await update({cards:next});
      if (!active()) return;
      if (saved?.id!==space.id || !Array.isArray(saved.cards)) throw Error('Project changed');
      cards=saved.cards;
      if (form) {
        close();
        if (id && !cards.some(card=>card.id===id && matches(card))) clearFilters();
      }
      highlight=id;
      render();
      grid.inert=false;
      if (id) reveal(id,selector);
      toast(message);
    } catch (error) {
      if (!active()) return;
      notice.textContent=error?.status===409?'项目已在其他窗口更新，请保留草稿后刷新。':'保存失败。请检查网络或项目权限后重试。';
    } finally {
      writing=false;
      if (active()) {
        grid.inert=false;
        $('.mb-actions').inert=false;
        if (form) form.disabled=false;
      }
    }
  }
  function changeCard(card,patch,message,selector) {
    return persist(cards.map(row=>row.id===card.id?{...row,...patch}:row),message,card.id,selector);
  }

  function cardView(card) {
    const node=el('article',null,'mb-card');
    node.dataset.cardId=card.id;
    node.dataset.kind=card.kind;
    node.tabIndex=-1;
    node.classList.toggle('mb-highlight',card.id===highlight);
    const head=el('div',null,'mb-top');
    head.append(el('span',kinds[card.kind],'mb-kind'));
    if (card.pinned) head.append(el('span','项目记忆','mb-memory'));
    if (canEdit) {
      node.draggable=true;
      node.ondragstart=event=>{
        if (writing || !active()) {event.preventDefault();return;}
        dragging=card;
        event.dataTransfer.effectAllowed='move';
        // Use the in-memory card object only. Never transfer user text or accept external payloads.
        event.dataTransfer.setData('application/x-astrograph-board','move');
      };
      node.ondragend=endDrag;
      const label=card.pinned?'取消项目记忆':'设为项目记忆';
      const pin=button('',()=>changeCard(card,{pinned:!card.pinned},
        card.pinned?'已取消置顶':'已加入项目记忆','[data-pin]'));
      pin.innerHTML=pinIcon;
      pin.dataset.pin='';
      pin.title=label;
      pin.setAttribute('aria-label',label);
      pin.setAttribute('aria-pressed',String(card.pinned));
      head.append(pin);
    }
    const body=el('p',card.body,'mb-body');
    node.append(head,el('h3',card.title),body);
    if (lengthOf(card.body)>96 || card.body.split('\n').length>3) {
      body.classList.add('mb-fold');
      const more=button('展开全文',()=>{
        const folded=body.classList.toggle('mb-fold');
        more.setAttribute('aria-expanded',String(!folded));
        more.textContent=folded?'展开全文':'收起全文';
      });
      more.setAttribute('aria-expanded','false');
      node.append(more);
    }
    if (card.job_id && members.has(card.job_id)) {
      const job=jobs.get(card.job_id);
      const details=el('details');
      const summary=el('summary',join(card.evidence_ids.length+' 条引用',jobLabel(card.job_id)));
      summary.title=join(job?.task,card.job_id);
      details.append(summary,
        el('p',card.job_id),el('p',card.evidence_ids.join('、')||'未附证据编号'));
      node.append(details);
      if (job?.status==='SUCCEEDED') {
        const links=el('div',null,'mb-links');
        const report=button('核对原报告',()=>jump(card.job_id,'report'));
        const ask=button('继续问答',()=>jump(card.job_id,'assistant'));
        report.dataset.report='';
        ask.dataset.ask='';
        links.append(report,ask);
        node.append(links);
      } else if (job) node.append(el('small','该任务暂无可读报告。'));
    }
    if (canEdit) {
      const foot=el('footer');
      const move=el('select');
      move.dataset.move='';
      move.setAttribute('aria-label','移动卡片 '+card.title);
      options(move,Object.entries(lanes),card.lane);
      move.onchange=()=>{
        const lane=move.value;
        move.value=card.lane;
        if (lane!==card.lane) changeCard(card,{lane},'已移至'+lanes[lane],'[data-move]');
      };
      const pencil=button('编辑',()=>edit(card));
      pencil.dataset.edit='';
      foot.append(move,pencil);
      node.append(foot);
    }
    return node;
  }
  async function jump(id,route) {
    if (!active() || writing || !members.has(id)) return;
    try {await openJob(id,route);}
    catch {if (active()) toast('任务暂时无法打开，请检查报告和访问权限。');}
  }
  function chooseClip() {
    if (!active() || !canEdit || writing || cards.length>=MAX_CARDS) return;
    dialog.innerHTML=`<header><h2 id="mb-dialog-title">从问答摘录导入</h2></header>
      <p>选择摘录后可以编辑，并保留关联任务和证据编号。保存卡片不会改写原摘录。</p>`;
    dialog.querySelector('header').append(button('关闭',close));
    if (!clips.length) dialog.append(el('p','还没有摘录。请先在证据问答中保存有用的回复。'));
    for (const clip of clips) {
      const row=button(null,()=>edit({
        title:clip.question,body:clip.answer,job_id:clip.job_id,
        evidence_ids:clip.evidence_ids,kind:'note'
      }),'mb-clip');
      row.dataset.clipId=clip.id;
      row.append(el('strong',clip.question),el('small',join(clip.source,jobLabel(clip.job_id))),
        el('span',clip.answer,'mb-fold'));
      dialog.append(row);
    }
    dialog.showModal();
  }

  function edit(card={}) {
    if (!active() || !canEdit || writing || (!card.id && cards.length>=MAX_CARDS)) return;
    const creating=!card.id;
    dialog.innerHTML=`<form>
      <fieldset>
        <header><h2 id="mb-dialog-title"></h2><button type="button" data-cancel class="text-btn">取消</button></header>
        <label>卡片标题<input name="title" required placeholder="用一句话概括要点"></label>
        <div class="mb-pair">
          <label>卡片类型<select name="kind"></select></label>
          <label>所在分栏<select name="lane"></select></label>
        </div>
        <label>卡片正文<textarea name="body" rows="5" required placeholder="记录现象、疑问、待核查的依据或下一步工作"></textarea></label>
        <small data-length></small>
        <label>关联任务<select name="job_id"></select></label>
        <label>证据编号<textarea name="evidence_ids" rows="2" placeholder="关联任务后，每行填写一个证据编号"></textarea></label>
        <label class="mb-check"><input type="checkbox" name="pinned">置顶为项目记忆</label>
        <p role="alert"></p>
        <footer><button data-delete class="text-btn" type="button">删除卡片</button>
          <button class="btn primary" type="submit" data-save-card>保存卡片</button>
        </footer>
      </fieldset>
    </form>`;
    const form=dialog.querySelector('form');
    const {title,kind,lane,body,job_id:job,evidence_ids:refs,pinned}=form.elements;
    const error=form.querySelector('[role=alert]');
    const remove=form.querySelector('[data-delete]');
    $('#mb-dialog-title').textContent=creating?'新建卡片':'编辑卡片';
    title.value=card.title||'';
    body.value=card.body||'';
    options(kind,Object.entries(kinds),card.kind||'observation');
    options(lane,Object.entries(lanes),card.lane||'inbox');
    const defaultJob=members.has(filter.value)?filter.value:'';
    options(job,[['','不关联任务'],...jobOptions],card.job_id??defaultJob);
    pinned.checked=card.pinned??pinnedOnly();
    let lastJob=job.value;
    refs.disabled=!lastJob;
    refs.value=(card.evidence_ids||[]).join('\n');
    job.onchange=()=>{
      if (refs.value.trim() && !confirm('切换关联任务将清空当前证据编号，继续？')) {
        job.value=lastJob;
        return;
      }
      lastJob=job.value;
      refs.value='';
      refs.disabled=!lastJob;
    };
    const snapshot=()=>JSON.stringify([title.value,kind.value,lane.value,body.value,job.value,refs.value,pinned.checked]);
    const initial=snapshot();
    dirty=()=>snapshot()!==initial;
    function count() {
      const titles=lengthOf(title.value),words=lengthOf(body.value);
      const display=form.querySelector('[data-length]');
      display.textContent='标题 '+titles+' / 100 · 正文 '+words+' / 4000';
      const over=titles>100||words>4000;
      display.classList.toggle('mb-over',over);
      error.textContent=over?'内容超过卡片限制，请精简后再保存。原摘录会保留。':'';
    }
    count();
    form.oninput=count;
    form.querySelector('[data-cancel]').onclick=()=>{if (canLeave()) close();};
    remove.hidden=creating;
    remove.onclick=()=>{
      if (!creating && confirm('删除这张卡片？保存的问答摘录和原始报告会保留。')) {
        persist(cards.filter(row=>row.id!==card.id),'已删除卡片');
      }
    };
    form.onsubmit=event=>{
      event.preventDefault();
      if (!active() || writing) return;
      const ids=refs.value.split('\n').map(value=>value.trim()).filter(Boolean);
      const fail=(field,text)=>{field.focus();error.textContent=text;};
      if (!title.value.trim() || lengthOf(title.value)>100) return fail(title,'请输入 1 至 100 字的标题。');
      if (!body.value.trim() || lengthOf(body.value)>4000) return fail(body,'请输入 1 至 4000 字的正文。');
      if (job.value && !members.has(job.value)) return fail(job,'请选择当前项目的任务。');
      if (ids.length && !job.value) return fail(job,'填写证据编号需要关联任务。');
      if (ids.length>100 || ids.some(id=>lengthOf(id)>256) || new Set(ids).size!==ids.length)
        return fail(refs,'请填写不重复的证据编号，最多 100 个，每个不超过 256 字。');
      const next={
        id:card.id||uniqueId(),title:title.value.trim(),body:body.value.trim(),kind:kind.value,
        lane:lane.value,job_id:job.value,evidence_ids:ids,pinned:pinned.checked
      };
      const updated=creating?[next,...cards]:cards.map(row=>row.id===card.id?next:row);
      persist(updated,'已保存卡片',next.id);
    };
    if (!dialog.open) dialog.showModal();
    dialog.scrollTop=0;
    title.focus();
  }
  render();
  if (seed) reveal(seed);
  return dispose;
}
