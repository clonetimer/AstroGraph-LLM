import {mountEvidence, selectableEvidenceIds} from './mission_evidence.js';

const kinds = {
  manual:'手动核对',report:'查看决策报告',assistant:'证据问答',
  'job.diagnostics':'任务运行状态','review.status':'专家复核进度','graph.search':'公开图谱检索'
};
const errors = {
  401:'请重新登录后再规划。',403:'当前身份无权使用模型规划。',
  404:'项目、报告或规划服务不可用，请刷新后核对。',409:'任务或项目已变化，请刷新后重新核对。',
  412:'原文已变更。请重新选择证据并核对。',422:'请检查研判目标和证据，重新选择后再试。',
  502:'模型建议或引用未通过核对。请调整选材后重试。',503:'模型暂不可用，请返回选材并切换模型。',
  504:'等待模型建议超时，可再次确认发送。'
};
const text = (val,max) => typeof val==='string' && val.trim() && [...val].length<=max;
function node(tag,value,style=''){
  const el=document.createElement(tag);
  el.className=style;
  el.textContent=value;
  return el;
}

// The model suggests actions. The project and the chosen report determine all task bindings.
function readSuggestions(response,job,body){
  const steps=response?.steps;
  if(response?.job_id!==job || response.engine_id!==body.engine_id ||
      !Array.isArray(steps) || !steps.length || steps.length>8)throw new Error();
  return steps.map(({kind,title,reason,keyword,evidence_ids:ids})=>{
    if(typeof kind!=='string' || !Object.hasOwn(kinds,kind) || !text(title,100) ||
        !text(reason,300) || (kind==='graph.search'?!text(keyword,100):keyword!=='') ||
        !Array.isArray(ids) || !ids.length || new Set(ids).size!==ids.length ||
        ids.some(id=>!body.evidence_ids.includes(id)))throw new Error();
    return {kind,title,reason,keyword,evidence_ids:ids.slice(),source_job_id:job,
      job_id:kind==='manual'||kind==='graph.search'?'':job};
  });
}

async function headersFor(quotes){
  const headers={'Content-Type':'application/json'};
  // On secure origins the service can reject a report that changed after preview.
  if(crypto.subtle){
    const bytes=new TextEncoder().encode(JSON.stringify([...quotes]));
    const hash=await crypto.subtle.digest('SHA-256',bytes);
    headers['If-Match']='"'+Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('')+'"';
  }
  return headers;
}

export function openPlanning({host,api,goal,jobs,jobId,current,accept,toast}){
  if(!text(goal.trim(),700) || !current()){
    if(current())toast('请先填写 1 至 700 字的研判目标。');
    return ()=>{};
  }
  const reports=jobs.filter(row=>row.status==='SUCCEEDED' && row.artifact_kind==='RESULT_LOG_REVIEW'
    && /^JOB-[A-F0-9]{24}$/.test(row.job_id));
  const dialog=document.createElement('dialog');
  dialog.className='modal mp-dialog';
  dialog.setAttribute('aria-label','模型规划');
  dialog.innerHTML=[
    '<header><div class="mp-line"><h2>模型规划</h2>',
    '<button type="button" class="icon-btn" data-mp-close aria-label="关闭模型规划">×</button></div>',
    '<ol><li>选择证据</li><li>核对发送</li><li>审阅步骤</li></ol></header>',
    '<div class="mp-body">',
    '<div class="mp-goal"><small>研判目标</small><p dir="auto"></p></div>',
    '<section data-mp-choose>',
    '<div class="mp-sources"><label>材料报告<select data-mp-job></select></label>',
    '<label>规划模型<select data-mp-engine disabled></select></label></div>',
    '<p data-mp-model-status role="status"></p><p data-mp-report-status role="status"></p>',
    '<div data-mp-evidence></div></section>',
    '<section data-mp-review hidden><p class="mp-intro"></p>',
    '<p>只发送研判目标及下列编号和摘录，每条最多 420 字。请确认这些内容可以交给所选模型。</p>',
    '<div data-mp-quotes></div></section>',
    '<section data-mp-result hidden><p class="mp-intro"></p>',
    '<div class="mp-line"><strong>选择要采纳的步骤</strong>',
    '<button type="button" class="text-btn" data-mp-all>全选</button></div>',
    '<div data-mp-list></div></section></div>',
    '<footer><p role="alert" hidden></p>',
    '<div class="mp-actions" data-mp-actions="choose"><small>建议只写入草稿，保存和执行前均需确认。</small>',
    '<button type="button" class="btn small" data-mp-refresh>刷新列表</button>',
    '<button type="button" class="btn primary" data-mp-preview disabled>预览发送</button></div>',
    '<div class="mp-actions" data-mp-actions="review" hidden><small role="status"></small>',
    '<button type="button" class="btn small" data-mp-back>返回选材</button>',
    '<button type="button" class="btn" data-mp-stop hidden>停止等待</button>',
    '<button type="button" class="btn primary" data-mp-send>确认发送</button></div>',
    '<div class="mp-actions" data-mp-actions="result" hidden><small role="status"></small>',
    '<select data-mp-mode aria-label="采纳方式"><option value="append">追加到计划</option>',
    '<option value="replace">替换全部步骤</option></select>',
    '<button type="button" class="btn primary" data-mp-apply disabled>应用到草稿</button></div></footer>'
  ].join('');
  host.append(dialog);
  const $=sel=>dialog.querySelector(sel);
  const job=$('[data-mp-job]'),engine=$('[data-mp-engine]'),preview=$('[data-mp-preview]');
  const send=$('[data-mp-send]'),stop=$('[data-mp-stop]'),back=$('[data-mp-back]');
  const apply=$('[data-mp-apply]'),mode=$('[data-mp-mode]'),all=$('[data-mp-all]');
  const alert=$('[role=alert]'),progress=$('[data-mp-actions=review] small');
  let phase,disposed=false,catalog,reading,pending,browser,request,selection=[],source=new Map();
  const active=()=>!disposed && current() && dialog.open && dialog.parentNode===host;
  function close(){
    if(disposed)return;
    disposed=true;
    catalog?.abort();
    reading?.abort();
    pending?.abort();
    browser?.destroy();
    if(dialog.open)dialog.close();
    dialog.remove();
  }
  dialog.oncancel=event=>{event.preventDefault();close()};
  dialog.onclose=$('[data-mp-close]').onclick=close;
  function notice(message=''){
    alert.hidden=!message;
    alert.textContent=message;
  }
  function show(next){
    phase=next;
    for(const [index,name] of ['choose','review','result'].entries()){
      for(const part of dialog.querySelectorAll('[data-mp-'+name+'],[data-mp-actions='+name+']'))part.hidden=name!==phase;
      const label=$('li:nth-child('+(index+1)+')');
      if(name===phase)label.setAttribute('aria-current','step');
      else label.removeAttribute('aria-current');
    }
    notice();
    $('.mp-body').scrollTop=0;
  }
  function updatePreview(){
    preview.disabled=!selection.length || !engine.value || engine.disabled || !job.value;
  }
  async function readModels(){
    catalog?.abort();
    const controller=catalog=new AbortController();
    const status=$('[data-mp-model-status]'),previous=engine.value;
    status.textContent='正在读取可用模型…';
    engine.disabled=true;
    engine.replaceChildren();
    updatePreview();
    try{
      const data=await api('/v1/platform/analysis-engines',{cache:'no-store',signal:controller.signal});
      if(!active() || controller.signal.aborted)return;
      const options=data.engines.filter(e=>e.kind==='llm' && e.available===true &&
        /^(?:auto|llm:[A-Za-z0-9_-]{1,160})$/.test(e.engine_id));
      for(const e of options)engine.add(new Option(e.name||e.model||e.engine_id,e.engine_id));
      if(options.some(e=>e.engine_id===previous))engine.value=previous;
      engine.disabled=!options.length;
      status.textContent=options.length?'':'暂无可用模型。请在“模型与引擎”中配置，或使用本地规则生成步骤。';
      updatePreview();
    }catch{
      if(active() && !controller.signal.aborted)status.textContent='模型列表读取失败，请刷新列表后重试。';
    }
  }
  async function readReport(){
    reading?.abort();
    const controller=reading=new AbortController(),id=job.value;
    const status=$('[data-mp-report-status]');
    browser?.destroy();
    source.clear();
    selection=[];
    updatePreview();
    status.textContent='正在读取报告原文…';
    try{
      const report=await api('/v1/platform/jobs/'+id+'/report',{cache:'no-store',signal:controller.signal});
      if(!active() || controller.signal.aborted)return;
      const items=report.analysis?.result_log_review?.evidence;
      if(report.job_id!==id || report.status!=='SUCCEEDED' || report.artifact_kind!=='RESULT_LOG_REVIEW' ||
         !Array.isArray(items))throw new Error();
      const valid=selectableEvidenceIds(items);
      for(const item of items)if(valid.has(item?.evidence_id))source.set(item.evidence_id,item.excerpt.trim());
      if(!source.size){status.textContent='该报告暂无可唯一定位的原文，请切换材料报告。';return}
      status.textContent='选择 1 至 6 条证据，发送前可核对实际摘录。';
      browser=mountEvidence({host:$('[data-mp-evidence]'),items,onAsk:()=>{},
        onSelect(ids){selection=ids;updatePreview()}});
    }catch{
      if(active() && !controller.signal.aborted)status.textContent='报告不可用，请刷新或重新选择材料报告。';
    }
  }
  function refresh(){
    if(!active() || phase!=='choose')return;
    readModels();
    readReport();
  }
  engine.onchange=updatePreview;
  job.onchange=readReport;
  $('[data-mp-refresh]').onclick=refresh;
  preview.onclick=()=>{
    if(!active() || phase!=='choose' || preview.disabled)return;
    const body={goal:goal.trim(),engine_id:engine.value,evidence_ids:selection.slice()};
    const quotes=new Map();
    const panel=$('[data-mp-quotes]');
    panel.replaceChildren();
    for(const id of selection){
      const words=[...source.get(id)],excerpt=words.slice(0,420).join('');
      quotes.set(id,excerpt);
      const quote=node('article','');
      quote.append(node('strong',id+(words.length>420?' · 已截取前 420 字':'')),node('p',excerpt));
      panel.append(quote);
    }
    request={job:job.value,body,quotes};
    for(const line of dialog.querySelectorAll('.mp-intro')){
      line.textContent=engine.selectedOptions[0].textContent+' · '+job.value;
    }
    progress.textContent='本次发送 '+selection.length+' 条摘录';
    show('review');
    back.focus();
  };
  back.onclick=()=>{
    if(!active() || pending)return;
    request=null;
    show('choose');
    preview.focus();
  };
  function waiting(busy,message){
    progress.textContent=message;
    back.hidden=send.hidden=busy;
    stop.hidden=!busy;
  }
  stop.onclick=()=>{
    pending?.abort();
    pending=null;
    waiting(false,'已停止等待，服务端可能仍在处理已发送的请求。');
    back.focus();
  };
  send.onclick=async()=>{
    if(!active() || pending || phase!=='review' || !request)return;
    const {body,job:id,quotes}=request;
    const controller=pending=new AbortController();
    const valid=()=>active() && pending===controller;
    waiting(true,'正在生成步骤建议…');
    notice();
    stop.focus();
    try{
      const headers=await headersFor(quotes);
      if(!valid())return;
      const result=await api('/v1/platform/jobs/'+id+'/mission-plan',{
        method:'POST',body:JSON.stringify(body),headers,signal:controller.signal,cache:'no-store'
      });
      if(!valid())return;
      renderSteps(readSuggestions(result,id,body),quotes);
    }catch(error){
      if(!valid())return;
      if(error?.status===412){
        request=null;
        show('choose');
        readReport();
      }
      notice(errors[error?.status]||'无法核对模型建议或服务请求失败，请检查后重试。');
    }finally{
      if(valid()){pending=null;waiting(false,'')}
    }
  };
  function renderSteps(steps,quotes){
    const list=$('[data-mp-list]');
    list.replaceChildren();
    const checks=steps.map((step,index)=>{
      const row=node('article',''),label=node('label',''),check=document.createElement('input');
      check.type='checkbox';
      check.dataset.mpStep='';
      label.append(check,node('strong',String(index+1).padStart(2,'0')+'　'+step.title),
        node('span',kinds[step.kind]+(step.keyword?' · '+step.keyword:'')));
      const details=node('details','');
      details.append(node('summary','引用原文 · '+step.evidence_ids.join('、')));
      for(const id of step.evidence_ids)details.append(node('p',id+'　'+quotes.get(id)));
      row.append(label,node('p',step.reason),details);
      list.append(row);
      return check;
    });
    function sync(){
      const n=checks.filter(box=>box.checked).length;
      all.textContent=n===steps.length?'取消全选':'全选';
      apply.disabled=!n;
      $('[data-mp-actions=result] small').textContent='已选 '+n+' / '+steps.length+' · '+
        (mode.value==='replace'?'现有步骤和完成标记将被替换。':'只更新草稿，不会执行任务。');
      notice();
    }
    all.onclick=()=>{
      const choose=checks.some(box=>!box.checked);
      for(const box of checks)box.checked=choose;
      sync();
    };
    for(const box of checks)box.onchange=sync;
    mode.onchange=sync;
    apply.onclick=()=>{
      if(!active() || phase!=='result' || apply.disabled)return;
      const chosen=steps.filter((_,index)=>checks[index].checked);
      if(chosen.length && accept(chosen,mode.value)===true)close();
      else notice('未更新草稿，请检查步骤数量或修改采纳方式。');
    };
    show('result');
    sync();
    all.focus();
  }

  $('.mp-goal p').textContent=goal.trim();
  dialog.showModal();
  show('choose');
  if(!reports.length){
    $('[data-mp-choose]').textContent='本项目尚无已完成的材料报告。请先关联报告或完成材料分析。';
    $('footer').hidden=true;
  }else{
    for(const row of reports){
      const label=String(row.fault_name||row.task||row.candidate||'材料报告').slice(0,48);
      job.add(new Option(label+' · '+row.job_id.slice(-8),row.job_id));
    }
    if(reports.some(row=>row.job_id===jobId))job.value=jobId;
    refresh();
  }
  return close;
}
