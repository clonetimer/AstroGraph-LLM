// Project notes and user-selected extracts stay separate from the immutable reports.
const JOB = /^JOB-[A-F0-9]{24}$/;
const KIND = 'RESULT_LOG_REVIEW';
const list = value => Array.isArray(value) ? value : [];
const valueOf = value => typeof value === 'string' ? value.trim() : '';
const line = (...parts) => parts.filter(Boolean).join(' · ');
const gapNames = new Map([
  ['MISSING_EQUIPMENT_SCOPE','设备型号或适用范围未指定'],
  ['MISSING_APPROVED_FAULT_RELATIONS','缺少已审核的故障关联'],
  ['INVALID_APPROVED_RELATION_PROVENANCE','已审核关联的来源不完整'],
  ['CONFLICTED_NEGATED_CONDITIONAL_OR_REVERSE_PATH','图谱路径有争议或不支持正向推断'],
  ['LOG_CONTRADICTION_REQUIRES_REVIEW','日志中有反证，需复核'],
  ['MISSING_INDEPENDENT_SYMPTOM_OBSERVATION','缺少独立日志佐证'],
  ['PUBLIC_SEED_REQUIRES_MODEL_SPECIFIC_REVIEW','公开图谱尚需型号级审核'],
  ['REFERENCE_CORPUS_NOT_FULLY_INDEXED','参考材料索引不完整'],
  ['APPROVED_GRAPH_READ_FAILED','已审核图谱读取失败'],
  ['HISTORICAL_UPSTREAM_MISCLASSIFICATION','存在历史误判记录，需复核']
]);

function tag(name, text, style) {
  const el = document.createElement(name);
  if (text != null) el.textContent = text;
  if (style) el.className = style;
  return el;
}
function button(label, run, style='text-btn') {
  const el = tag('button',label,style);
  el.type='button';
  el.onclick=run;
  return el;
}
function section(title, body) {
  const box=tag('section',null,'mc-section');
  box.append(tag('h3',title),body);
  return box;
}
function details(title) {
  const el=tag('details');
  el.append(tag('summary',title));
  return el;
}

function localTime(value){
  if(!value||!Number.isFinite(Date.parse(value)))return '';
  return new Date(value).toLocaleString('zh-CN',{hour12:false})+'（本机时间）';
}
function comparison(reports){
  if(reports.length!==2)return '';
  const [a,b]=reports;
  if(!a.equipment||!b.equipment)return '设备范围不完整，请先核实两份报告是否可比。';
  return a.equipment===b.equipment
    ?'设备范围标识一致，请核对工况和采样时段。证据编号只在各自报告中有效。'
    :'设备范围不同，请分别核查。两份报告中相同的证据编号可能指向不同原文。';
}
function reportData(item, report) {
  const review=report?.analysis?.result_log_review;
  if (report?.job_id!==item.job_id || report.status!=='SUCCEEDED' ||
      report.artifact_kind!==KIND || !review || typeof review!=='object' || Array.isArray(review)) return null;
  const engine=report.analysis_engine;
  const reasoning=report.analysis.material_reasoning;
  const policy=reasoning?.answer_policy?.all_candidates_abstained;
  const decision=policy===true?'证据不足，无法确诊':policy===false?'假设待复核':'未记录研判状态';
  const available=report.analysis.knowledge_enrichment?.model_explanation?.status==='AVAILABLE_REQUIRES_EXPERT_REVIEW';
  const model=engine?.kind==='llm'
    ? line(engine.name||engine.model||'大模型',available?'模型说明待复核':'模型说明不可用，已回退至规则引擎')
    : engine?.kind==='rules'?'规则引擎':'引擎未记录';
  const roles=new Map([['diagnosis_results','诊断结果'],['log_reports','运行日志'],['references','参考资料']]);
  const gaps=new Set(list(review.evidence_gaps).map(valueOf).filter(Boolean));
  for (const candidate of list(reasoning?.candidates)) {
    for (const code of list(candidate.multi_hop?.knowledge_gap_codes)) {
      gaps.add(line(candidate.fault_name||candidate.fault_id,gapNames.get(code)||code));
    }
  }
  const equipment=review.equipment_scope==='UNKNOWN'?'':valueOf(review.equipment_scope);
  return {
    id:item.job_id, decision, model, equipment, timestamp:report.completed_at||item.completed_at,
    scope:line(equipment||'设备范围未指定',localTime(report.completed_at||item.completed_at)),
    candidates:list(review.candidates).map(c=>({
      name:line(c.fault_name,c.fault_id),
      references:[...list(c.diagnosis_source_ids),...list(c.log_evidence_ids),...list(c.reference_citation_ids)]
    })).filter(c=>c.name),
    evidence:list(review.evidence).map(row=>({
      id:row.evidence_id,
      title:line(roles.get(row.role)||'材料',row.evidence_id||'编号未记录'),
      location:line(row.filename,row.locator)||'原文位置未记录',
      quote:valueOf(row.excerpt)||'报告未保留摘录',
      digest:row.sha256?'SHA-256 '+row.sha256:''
    })),
    gaps:[...gaps]
  };
}
function clipText(clip) {
  return [
    line(clip.source,clip.job_id),clip.question,clip.answer,
    clip.evidence_ids.length?'引用编号 '+clip.evidence_ids.join('、'):'未附引用编号'
  ].join('\n');
}
function markdown(space,reports,clips,note) {
  // Only trusted labels become Markdown. Report data and user input stay literal.
  const lines=['# 卫星故障研判摘要','导出时间 '+new Date().toISOString(),
    '本文件用于整理和核对材料。候选、个人摘录和笔记不构成正式诊断结论或处置授权。'];
  function block(...values) {
    const text=values.filter(Boolean).join('\n').replace(/\r\n?/g,'\n');
    if (text) lines.push(text.split('\n').map(x=>'    '+x).join('\n'));
  }
  lines.push('## 项目范围');
  block(space?line(space.name,space.id):'全部任务中的所选报告');
  if (comparison(reports)) lines.push(comparison(reports));
  for (const r of reports) {
    lines.push('## 材料分析报告');
    block(r.id,r.equipment||'设备范围未指定',r.timestamp,r.model,r.decision);
    lines.push('### 故障候选');
    if (!r.candidates.length) block('未列出候选');
    for (const c of r.candidates) block(c.name,c.references.length?'关联编号 '+c.references.join('、'):'');
    lines.push('### 待补证据');
    block(...(r.gaps.length?r.gaps:['报告未列明缺口']));
    lines.push('### 证据与出处');
    if (!r.evidence.length) block('未列出证据');
    for (const e of r.evidence) block(e.title,e.location,e.quote,e.digest);
  }
  if (clips.length) lines.push('## 个人问答摘录');
  for (const c of clips) block(clipText(c));
  if (note.trim()) {lines.push('## 个人项目笔记');block(note);}
  return lines.join('\n\n')+'\n';
}

export function mountCanvas({host, space, items, initialReport, api, current, openJob, update, toast, canEdit}) {
  const root=tag('div',null,'mission-canvas');
  const editable=!!space && canEdit;
  const members=new Set(space?.job_ids||[]);
  const completed=new Map();
  for (const row of items) {
    if ((!space||members.has(row.job_id)) && JOB.test(row.job_id) && row.status==='SUCCEEDED' &&
        row.artifact_kind===KIND) completed.set(row.job_id,row);
  }
  let alive=true, writing=false;
  let clips=list(space?.clips).filter(c=>members.has(c.job_id));
  let saved=(space?.note||'').replace(/\r\n?/g,'\n');
  const active=()=>alive && root.parentNode===host && current();
  root.innerHTML=`
    <div class="screen-head">
      <div><h1>成果工作区</h1><p class="mc-context"></p></div>
      <button class="btn primary" type="button" data-export>导出摘要</button>
    </div>
    <section aria-label="报告对照">
      <div class="mc-intro"><h2>报告对照</h2><span></span></div>
      <p class="mc-warning" role="status" hidden></p><div class="mc-board"></div>
    </section>
    <div class="mc-personal">
      <section class="mc-panel" aria-label="问答摘录">
        <div class="mc-intro"><h2>问答摘录</h2><span data-total></span></div>
        <div class="mc-clips"></div>
      </section>
      <section class="mc-panel" aria-label="项目笔记">
        <div class="mc-intro"><h2>项目笔记</h2><span>个人记录</span></div>
        <textarea aria-label="项目笔记" maxlength="8000" placeholder="记录待核查的问题、证据分歧或下一步计划…" rows="6"></textarea>
        <div class="mc-footer"><small role="status"></small>
          <button type="button" data-save class="btn primary">保存笔记</button>
        </div>
      </section>
    </div>
    <p class="mc-footnote"></p>`;
  host.replaceChildren(root);
  const $=selector=>root.querySelector(selector);
  const note=$('textarea'), save=$('[data-save]'), download=$('[data-export]');
  const board=$('.mc-board'), slots=[];
  $('.mc-context').textContent=space?.name || '全部任务';
  $('.mc-personal').hidden=!space;
  $('.mc-footnote').textContent=space?
    '摘要仅含所选报告、当前项目的全部问答摘录和已保存笔记。个人记录不会改写原始报告。':
    '选择项目可以查看收藏的问答并记录笔记。导出的 Markdown 摘要仅含所选报告。';
  $('section .mc-intro span').textContent=completed.size+' 份可用材料报告';
  note.value=saved;
  note.readOnly=!editable;
  save.hidden=!editable;
  const dirty=()=>editable && note.value!==saved;
  function sync() {
    const changing=dirty();
    const warning=$('.mc-warning');
    warning.textContent=comparison(slots.map(slot=>slot.data).filter(Boolean));
    warning.hidden=!warning.textContent;
    const reports=slots.some(slot=>slot.data);
    const incomplete=slots.some(slot=>slot.select.value && !slot.data);
    save.disabled=writing || !changing;
    $('.mc-footer [role=status]').textContent=line(writing?'保存中':changing?'有未保存的修改':editable?'已同步':'只读',
      note.value.length+' / 8000');
    for (const remove of root.querySelectorAll('[data-remove]')) remove.disabled=writing;
    download.disabled=writing||changing||incomplete||(!reports&&!clips.length&&!saved.trim());
    download.title=changing?'请先保存笔记':incomplete?'请等待读取完成或清除不可用的报告':'导出 Markdown 摘要';
    for (const slot of slots) {
      for (const opt of slot.select.options) {
        opt.disabled=!!opt.value && slots.some(other=>other!==slot && other.select.value===opt.value);
      }
    }
  }
  note.oninput=sync;
  async function persist(patch) {
    if (!editable || writing || !active()) return;
    writing=true;
    sync();
    try {
      await update(patch);
      if (!active()) return;
      if (patch.clips) {clips=patch.clips;renderClips();}
      else saved=patch.note;
      toast(patch.clips?'已移除个人摘录':'已保存项目笔记');
    } catch (error) {
      if (active()) toast(error?.status===409?'项目已更新，请复制未保存内容再刷新。':'未能保存，当前内容已保留。');
    } finally {
      writing=false;
      if (active()) sync();
    }
  }
  save.onclick=()=>persist({note:note.value});
  function link(label,id,route,clip) {
    return button(label,async event=>{
      if (!active()) return;
      const target=event.currentTarget;
      target.disabled=true;
      try {await openJob(id,route,clip);}
      catch {if (active()) toast('任务暂时无法打开，请检查访问权限。');}
      finally {target.disabled=false;}
    });
  }
  function renderClips() {
    const container=$('.mc-clips');
    container.replaceChildren();
    $('[data-total]').textContent=clips.length+' 条';
    if (!clips.length) container.append(tag('p','在证据问答中保存有用的回复，即可在这里继续追问。','mc-tip'));
    for (const clip of clips) {
      const detail=details(clip.question);
      const actions=tag('div',null,'mc-actions');
      const copy=button('复制摘录',async()=>{
        if (!active()) return;
        try {
          await navigator.clipboard.writeText(clipText(clip));
          if (active()) toast('已复制摘录及来源');
        } catch {if (active()) toast('无法访问剪贴板，请手动复制。');}
      });
      actions.append(link('继续追问',clip.job_id,'assistant',clip),copy);
      if (editable) {
        const remove=button('移除',()=>{
          if (confirm('移除这条个人摘录？原始报告会保留。')) persist({clips:clips.filter(c=>c.id!==clip.id)});
        });
        remove.dataset.remove='';
        actions.append(remove);
      }
      detail.append(tag('small',line(clip.source,clip.job_id)),tag('p',clip.answer),
        tag('small',clip.evidence_ids.length?'引用编号 '+clip.evidence_ids.join('、'):'未附引用编号'),actions);
      container.append(detail);
    }
  }
  renderClips();

  function renderReport(slot,data) {
    const meta=tag('div',null,'mc-meta');
    meta.append(tag('strong',data.decision),tag('span',data.model),tag('small',data.id));
    if (data.scope) meta.append(tag('small',data.scope));
    const gaps=tag('ul');
    for (const text of data.gaps) gaps.append(tag('li',text));
    const sources=tag('div',null,'mc-sources'), targets=new Map();
    for (const row of data.evidence) {
      const entry=details(row.title);
      targets.set(row.id,targets.has(row.id)?null:entry);
      entry.append(tag('small',row.location),tag('p',row.quote));
      if (row.digest) entry.append(tag('small',row.digest));
      sources.append(entry);
    }
    const candidates=tag('ul');
    for (const c of data.candidates) {
      const item=tag('li');
      item.append(tag('span',c.name));
      if (c.references.length) {
        const links=tag('div',null,'mc-references');
        for (const id of c.references) {
          const target=targets.get(id);
          if (!target) {links.append(tag('small',id+'（无法定位原文）'));continue;}
          const jump=button(id,()=>{
            target.open=true;
            target.querySelector('summary').focus();
            target.scrollIntoView({block:'nearest'});
          });
          jump.setAttribute('aria-label','查看证据 '+id);
          links.append(jump);
        }
        item.append(links);
      }
      candidates.append(item);
    }
    const actions=tag('div',null,'mc-actions');
    actions.append(link('查看原报告',data.id,'report'),link('追问证据',data.id,'assistant'));
    slot.body.replaceChildren(meta,
      section('故障候选',data.candidates.length?candidates:tag('p','未列出候选','mc-tip')),
      section('待补证据',data.gaps.length?gaps:tag('p','报告未列明缺口，仍需核验。','mc-tip')),
      section('证据与出处 · '+data.evidence.length,data.evidence.length?sources:tag('p','未列出证据','mc-tip')),
      actions);
  }

  async function load(slot) {
    if (!active()) return;
    slot.controller?.abort();
    const id=slot.select.value, item=completed.get(id);
    slot.data=null;
    sync();
    if (!item) {
      slot.body.replaceChildren(tag('p',slot.empty,'mc-empty'));
      return;
    }
    const ticket=new AbortController();
    slot.controller=ticket;
    const valid=()=>active() && !ticket.signal.aborted && slot.select.value===id;
    slot.body.replaceChildren(tag('p','正在读取所选报告…','mc-empty'));
    try {
      const report=await api('/v1/platform/jobs/'+encodeURIComponent(id)+'/report',
        {signal:ticket.signal,cache:'no-store'});
      if (!valid()) return;
      const data=reportData(item,report);
      if (!data) throw new Error('Invalid report');
      renderReport(slot,data);
      slot.data=data;
    } catch {
      if (!valid()) return;
      const failure=tag('div','无法核对所选报告。请重试或选择其他任务。','mc-empty');
      failure.append(button('重新读取',()=>load(slot)));
      slot.body.replaceChildren(failure);
    } finally {if (valid()) sync();}
  }

  if (!completed.size) {
    board.append(tag('p','暂无已完成的材料报告。请先完成材料分析，或将已有报告加入项目。','mc-panel mc-tip'));
  }
  const names=['报告 A','报告 B'];
  for (let index=0;index<Math.min(2,completed.size);index++) {
    const panel=tag('article',null,'mc-panel');
    const label=tag('label',names[index]);
    const select=tag('select');
    select.setAttribute('aria-label',names[index]);
    select.add(new Option('选择报告…',''));
    for (const [id,item] of completed) {
      const title=item.fault_name||item.task||'未命名报告';
      const when=localTime(item.completed_at);
      const option=new Option(line(title,when,id.slice(-8)),id);
      option.title=line(item.task,id);
      select.add(option);
    }
    if(!index&&completed.has(initialReport))select.value=initialReport;
    const body=tag('div',null,'mc-report');
    body.setAttribute('aria-live','polite');
    const slot={select,body,empty:index===0?'选择材料分析报告，查看故障候选和证据。':'选择另一份报告，逐项核对差异。'};
    slots.push(slot);
    label.append(select);
    panel.append(label,body);
    board.append(panel);
    select.onchange=()=>load(slot);
    load(slot);
  }
  sync();

  download.onclick=()=>{
    if (!active() || download.disabled) return;
    const reports=slots.map(slot=>slot.data).filter(Boolean);
    const content=markdown(space,reports,clips,saved);
    const url=URL.createObjectURL(new Blob([content],{type:'text/markdown;charset=utf-8'}));
    const anchor=tag('a');
    anchor.href=url;
    anchor.download='AstroGraph-研判摘要-'+new Date().toISOString().slice(0,10)+'.md';
    root.append(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(()=>URL.revokeObjectURL(url),2000);
  };
  const warn=event=>{
    if (!dirty()&&!writing) return;
    event.preventDefault();
    event.returnValue='';
  };
  window.addEventListener('beforeunload',warn);
  const dispose=()=>{
    alive=false;
    window.removeEventListener('beforeunload',warn);
    for (const slot of slots) slot.controller?.abort();
    root.remove();
  };
  dispose.canLeave=()=>{
    if (writing) {toast('正在保存项目内容，请稍候。');return false;}
    return !dirty() || confirm('项目笔记尚未保存。放弃本次修改并离开？');
  };
  return dispose;
}
