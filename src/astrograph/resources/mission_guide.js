// Local navigation advice. A plan never creates a job or calls a model/tool.
const directions = [
  ['new', '新建研判'], ['evidence', '核对证据'], ['compare', '报告对照'], ['tools', '工具查询']
];
const idPattern = /^JOB-[0-9A-F]{24}$/;
const states = {
  SUCCEEDED:'已完成', RUNNING:'执行中', QUEUED:'排队中', FAILED:'失败',
  CREATED:'已创建', UPLOADING:'准备材料中', READY:'待启动', BLOCKED:'需补充材料'
};

function direction(goal, jobs) {
  if (/对照|对比|比较/.test(goal) && /证据|日志|原文/.test(goal) && !/报告|两份|多份|两次/.test(goal)) return 'evidence';
  if (/对照|对比|比较|差异|compare|diff/i.test(goal)) return 'compare';
  if (/工具|图谱|查询状态|任务状态|运行状态|进度|在哪一步|排队|执行失败|进程|卡住|tool|status/i.test(goal)) return 'tools';
  if (/新建|上传|导入|重新分析|重新诊断|发起研判/.test(goal)) return 'new';
  if (/报告|核实|核对|证据|原文|依据|引文|出处|复核|追问|不足|缺口|确诊|report|evidence/i.test(goal)) return 'evidence';
  if (goal) return 'new';
  if (jobs.some(x=>['RUNNING','QUEUED'].includes(x.status))) return 'tools';
  return jobs.some(x=>x.status==='SUCCEEDED') ? 'evidence' : 'new';
}

function materialChecklist(goal){
  const checks=[
    [/反作用轮|飞轮|轮速/, '轮速指令与实际转速、驱动电流、绕组温度和姿态模式'],
    [/电池|母线|压降|供电/, '负载变化、电池电流、母线电压、温度与充放电状态'],
    [/温度|热控|加热/, '相邻测点温度、加热状态、设备功耗和光照条件'],
    [/姿态|陀螺|星敏/, '目标指向、实际姿态、角速度、传感器状态和模式切换'],
    [/通信|丢包|下传/, '可见弧段、链路状态、数据帧序号与地面接收记录']
  ];
  return checks.find(([pattern])=>pattern.test(goal))?.[1]||'指令、遥测变化、模式切换和设备状态';
}

function element(tag, text) {
  const node=document.createElement(tag);
  node.textContent=text;
  return node;
}

export function mountGuide({host, goal='', items=[], space, can, navigate, openJob, prepareAnalysis, toast}) {
  const question=String(goal || '').trim();
  const scoped=space ? new Set(space.job_ids) : null;
  const unique=new Map();
  for (const item of items) {
    const id=item?.job_id;
    if (typeof id==='string' && idPattern.test(id) && (!scoped || scoped.has(id)) && !unique.has(id)) {
      unique.set(id,item);
    }
  }
  const jobs=[...unique.values()], reports=jobs.filter(item=>item.status==='SUCCEEDED');
  const comparable=reports.filter(item=>item.artifact_kind==='RESULT_LOG_REVIEW');
  const operator=can('operator');
  const names=jobs.filter(item=>[item.task,item.fault_name,item.candidate].some(name=>
    typeof name==='string' && name.trim().length>=3 && question.includes(name.trim())));
  const requested=question.match(/JOB-[0-9a-f]{24}/i)?.[0].toUpperCase() ||
    (names.length===1 ? names[0].job_id : null);
  const target=unique.get(requested);
  const suggested=direction(question,jobs);
  let mode=operator ? suggested : suggested==='compare' ? 'compare' : 'evidence';
  if (operator && requested && mode==='new' && !/新建|重新|上传|导入|发起研判/.test(question)) {
    mode=target?.status==='SUCCEEDED' ? 'evidence' : 'tools';
  }
  const root=element('div','');
  root.className='mission-guide';
  root.innerHTML=`
    <div class="mg-context"><span>本地规则建议</span><small></small></div>
    <p class="mg-goal"></p>
    <fieldset><legend class="sr-only">调整研判方向</legend></fieldset>
    <label class="mg-select" hidden><span></span><select></select></label>
    <p class="mg-summary" role="status"></p>
    <div class="mg-checks" hidden>
      <strong>建议核对的材料</strong>
      <ul><li>标明设备、异常起止时间和时标，保留异常前后的对照片段。</li>
      <li></li>
      <li>对照型号资料和已有诊断结果，标记缺测、冲突及仍需补证的判断。</li></ul>
    </div>
    <ol aria-label="可选步骤"></ol>
    <small class="mg-note">选择步骤后打开对应页面。启动分析、调用工具或发送给模型均需另行确认。</small>`;
  host.replaceChildren(root);
  const find=selector=>root.querySelector(selector);
  const current=()=>root.parentElement===host;
  const select=find('select'), field=find('fieldset'), list=find('ol');
  const context=space?.name || '全部任务';
  find('.mg-context small').textContent=context+' · '+jobs.length+' 项任务 · '+reports.length+' 份报告';
  const prompt=find('.mg-goal');
  prompt.textContent=question;
  prompt.hidden=!question;
  let busy=false, changed=false;

  function step(title, detail, run) {
    const li=element('li',''), button=element('button',''), body=element('span','');
    button.type='button';
    body.append(element('strong',title),element('small',detail));
    const arrow=element('span','→');
    arrow.setAttribute('aria-hidden','true');
    button.append(body,arrow);
    button.onclick=async()=>{
      if (!current() || !list.contains(button) || busy) return;
      busy=true;
      button.disabled=true;
      try { await run(); }
      catch { if (current()) toast('未能打开该步骤，请刷新工作空间后重试。'); }
      finally { busy=false; button.disabled=false; }
    };
    li.append(button);
    list.append(li);
  }

  function actions() {
    if (!current()) return;
    list.replaceChildren();
    const job=unique.get(select.value);
    const summary=find('.mg-summary');
    const pending=jobs.filter(x=>['RUNNING','QUEUED'].includes(x.status)).length;
    const newAnalysis=()=>step(question && mode==='new'?'带入问题，准备材料':'准备分析材料',
      '分别添加诊断结果、运行日志与参考资料，核对预检结果。',
      ()=>mode==='new' && question ? prepareAnalysis(question) : navigate('upload'));
    const progress=()=>step('查看任务进程',pending?'当前有 '+pending+' 项排队或执行中，可查看已记录的阶段。':'查看执行阶段和失败信息。',()=>navigate('plan'));
    const archive=()=>step('查找已有任务','在任务档案中按名称、编号或状态查找。',()=>navigate('history'));
    const read=()=>step('打开报告','核对候选原因、当前判断与证据缺口。',()=>openJob(job.job_id,'report'));
    const ask=()=>step('对照证据并追问','先定位日志与资料原文，再核对它们是否支持当前判断。',()=>openJob(job.job_id,'assistant'));
    const graph=()=>step('打开查询工具','选择公开图谱，按部件名称或故障现象检索。结果仅供参考。',()=>navigate('tools'));

    find('.mg-checks').hidden=mode!=='new';
    if (mode==='new') {
      find('.mg-checks li:nth-child(2)').textContent='按同一时间轴整理'+materialChecklist(question)+'。';
      summary.textContent='建议先整理输入材料。分析完成后，在成果工作区核查报告。';
      newAnalysis();
      if (jobs.length) progress();
      if (comparable.length) step('查阅已有成果','先核对已有结论，避免重复分析。',()=>navigate('canvas'));
    } else if (mode==='compare') {
      const enough=comparable.length>=2;
      summary.textContent=enough?'已有 '+comparable.length+' 份材料报告。请先确认两次任务的设备、工况与时间范围可比。':
        '对照需要两份已完成的材料报告，目前还缺 '+(2-comparable.length)+' 份。';
      if (enough) step('选择两份报告','在成果工作区并排核查候选原因、证据与缺口。',()=>navigate('canvas'));
      if (!enough && pending) progress();
      if (!enough && operator) newAnalysis();
      else archive();
    } else if (mode==='tools') {
      summary.textContent=job ? '可读取所选任务的状态，打开工具页后再选择要查询的内容。':'可直接检索公开图谱。查询任务状态前，请先选择任务。';
      if (job && /图谱/.test(question)) graph();
      if (job) {
        step('查询任务信息',job.status==='SUCCEEDED'?'核查运行结果或材料报告的复核进度。':'查看执行阶段与模型调用状态。',()=>openJob(job.job_id,'tools'));
        if (job.status==='SUCCEEDED') read();
        else progress();
      } else {
        graph();
        if (jobs.length) archive();
      }
    } else if (job) {
      const gap=job.manual_review_status==='REVIEWED_WITH_GAPS' || /ABSTAIN|INSUFFICIENT/.test(job.diagnosis_disposition || '');
      summary.textContent=gap?'当前证据仍有缺口，请优先核查原始记录与缺失的独立证据。':'建议先核对原文，区分原始记录与报告中的原因假设。';
      ask();
      read();
      if (can('reviewer') && job.requires_human_review && job.artifact_kind==='RESULT_LOG_REVIEW') {
        step('查阅待复核事项','在复核队列中按编号核对任务，记录独立意见。',()=>navigate('review'));
      }
    } else {
      summary.textContent=reports.length?'请选择已完成的报告。':'当前范围内没有已完成的报告。';
      if (pending) progress();
      if (operator) newAnalysis();
      else archive();
    }
    if (!changed && requested && !target) summary.textContent='当前范围内未找到指定任务，请核对编号或切换项目。';
    else if (!changed && requested && mode==='evidence' && !job) {
      summary.textContent='指定任务暂无已完成报告，可查看任务进程或选择其他报告。';
    } else if (!changed && !operator && ['new','tools'].includes(suggested)) {
      summary.textContent='新建分析和工具查询需要分析权限。'+summary.textContent;
    }
  }

  function refresh() {
    if (!current()) return;
    const options=mode==='tools'?jobs:mode==='evidence'?reports:[];
    const previous=select.value;
    select.replaceChildren();
    find('.mg-select').hidden=!options.length;
    find('.mg-select span').textContent=mode==='tools'?'查询任务':'核对报告';
    const requestedMissing=options.length && requested && !options.some(item=>item.job_id===requested);
    if (requestedMissing) select.add(new Option('请选择当前范围内的任务',''));
    for (const item of options) {
      const title=String(item.fault_name || item.task || item.candidate || item.job_id);
      const short=title.length>38?title.slice(0,38)+'…':title;
      const status=Object.hasOwn(states,item.status)?states[item.status]:'待核查';
      const option=new Option(status+' · '+short+' · '+item.job_id.slice(-8),item.job_id);
      option.title=title+' · '+item.job_id;
      select.add(option);
    }
    if (options.some(x=>x.job_id===previous)) select.value=previous;
    else if (requested && !requestedMissing) select.value=requested;
    else if (!requested && mode==='tools') {
      const tracked=jobs.find(x=>['RUNNING','QUEUED','FAILED'].includes(x.status));
      if (tracked) select.value=tracked.job_id;
    }
    actions();
  }

  for (const [key,title] of directions) {
    if (!operator && ['new','tools'].includes(key)) continue;
    const label=element('label',''), radio=document.createElement('input');
    radio.type='radio';
    radio.name='mission-guide-direction';
    radio.value=key;
    radio.checked=mode===key;
    radio.onchange=()=>{if (radio.checked && current()) {changed=true;mode=key;refresh();}};
    label.append(radio,element('span',title));
    field.append(label);
  }
  select.onchange=()=>{changed=true;actions();};
  refresh();
  return ()=>root.remove();
}
