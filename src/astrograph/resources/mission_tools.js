// Local, read-only adapters. Entries returned by the server catalog are display data only.
const JOB_ID = /^JOB-[0-9A-F]{24}$/;
const states = {
  CREATED:'已创建', AWAITING_INPUT:'等待材料', UPLOADING:'上传中', PREFLIGHT:'预检中',
  READY:'就绪', QUEUED:'排队中', RUNNING:'执行中', SUCCEEDED:'已完成', FAILED:'失败',
  EXPANDING_INPUTS:'准备材料', CLASSIFYING_ARTIFACT:'识别材料', CORE_DIAGNOSIS:'核心诊断',
  CORE_DIAGNOSIS_PERSIST:'保存诊断', MATERIAL_KNOWLEDGE_FUSION:'核对材料与知识',
  POST_DIAGNOSIS_KNOWLEDGE:'知识检索', AGENT_INVESTIGATION:'补充调查',
  VISUALIZATION:'生成图表', REPORTING:'整理报告', COMPLETED:'已完成',
  PENDING:'待处理', NOT_CONFIGURED:'未配置', NOT_STARTED:'未开始', SKIPPED:'已跳过',
  THREAD:'后台线程', PROCESS:'独立进程', INLINE:'当前进程',
  normal:'标准', thinking:'增强', creative:'扩展排查',
};
const safeState = value => typeof value==='string' && Object.hasOwn(states,value) ? states[value] : '暂无信息';
const count = n => Number.isSafeInteger(n) && n >= 0;

function diagnostics(data) {
  // Keep paths, error text, raw logs and provider configuration out of the UI and trace.
  if (typeof data.status!=='string' || !data.status.trim()) throw new Error();
  return {rows:[
    ['执行状态',safeState(data.status)], ['当前阶段',safeState(data.stage)],
    ['任务模式',safeState(data.work_mode)], ['执行方式',safeState(data.execution_backend)],
    ['模型调用',safeState(data.llm_call_status)],
  ], note:'执行状态表示任务运行情况，故障判断请查看决策报告。'};
}

function review(data) {
  const labels={PENDING:'待复核', IN_PROGRESS:'复核中', REVIEWED:'已复核', REVIEWED_WITH_GAPS:'已复核，仍需补证'};
  if (typeof data.status!=='string' || !Object.hasOwn(labels,data.status) || !count(data.reviewed_count) || !count(data.total_count)
      || data.reviewed_count>data.total_count || !count(data.revision)) throw new Error();
  const rows=[
    ['复核状态',labels[data.status]], ['已复核候选',data.reviewed_count+' / '+data.total_count],
    ['待复核候选',data.total_count-data.reviewed_count], ['复核版本',data.revision],
  ];
  if (typeof data.report_sha256==='string' && /^[a-f0-9]{64}$/i.test(data.report_sha256)) rows.push(['报告 SHA-256',data.report_sha256]);
  return {rows, note:'这里只查询复核进度。复核记录不代表根因确诊或处置授权。'};
}

function searchGraph(data,{keyword,limit}) {
  if (data.graph_kind!=='UNREVIEWED_PUBLIC_REFERENCE_SEED'||data.is_flight_qualified!==false
      || !Array.isArray(data.clusters)||!Array.isArray(data.entities)) throw new Error();
  const entities=new Map(data.entities.map(e=>[e.id,e.name]));
  const term=keyword.toLowerCase();
  const matches=data.clusters.filter(c=>
    [c.title,c.code,c.summary,...Object.values(c.source_ids||{}).map(id=>entities.get(id))]
      .some(value=>typeof value==='string' && value.toLowerCase().includes(term)));
  const hits=matches.slice(0,limit).map(c=>({
    title:c.title, summary:c.summary, source:[c.code,c.source_locator].filter(Boolean).join(' · '),
  }));
  return {rows:[['匹配主题',matches.length],['本次显示',hits.length]], hits,
    note:'公开参考图谱尚未通过型号审核，仅供查找线索。'};
}

// Only count material-report fields. User-controlled excerpts, titles and filenames
// never enter plugin outputs or workflow history.
function materialReview(data) {
  const review=data?.analysis?.result_log_review;
  if(data.status!=='SUCCEEDED'||data.artifact_kind!=='RESULT_LOG_REVIEW'||
     (data.analysis?.artifact_kind!==undefined&&data.analysis.artifact_kind!==data.artifact_kind)||
     review?.schema_version!=='astrograph-result-log-root-cause-review.v1'||!Array.isArray(review.evidence))throw Error();
  const counts={diagnosis_results:0,log_reports:0,references:0};
  const seen=new Set();
  for(const row of review.evidence) {
    if(typeof row?.role!=='string'||!Object.hasOwn(counts,row.role)||typeof row.evidence_id!=='string'||
       !/^[A-Za-z0-9_-]{1,80}$/.test(row.evidence_id)||seen.has(row.evidence_id))throw Error();
    seen.add(row.evidence_id);
    counts[row.role]++;
  }
  return {review,counts};
}

function reportEvidence(data) {
  const {review,counts}=materialReview(data);
  return {rows:[
    ['证据总数',review.evidence.length],['诊断结果',counts.diagnosis_results],
    ['运行日志',counts.log_reports],['参考资料',counts.references],
  ],note:'仅统计本报告收录的证据条目，条数不代表证据强度。'};
}

function reportGaps(data) {
  const {review}=materialReview(data);
  const {candidates,evidence_gaps:gaps}=review;
  if(!Array.isArray(candidates)||!Array.isArray(gaps)||gaps.some(g=>typeof g!=='string'||!g.trim()))throw Error();
  let noLogs=0,noReferences=0;
  for(const candidate of candidates) {
    const logs=candidate?.log_evidence_ids, references=candidate?.reference_citation_ids;
    if(typeof candidate?.fault_id!=='string'||!candidate.fault_id.trim()||
       !Array.isArray(logs)||!Array.isArray(references)||
       [...logs,...references].some(id=>typeof id!=='string'||!id.trim()))throw Error();
    if(!logs.length)noLogs++;
    if(!references.length)noReferences++;
  }
  return {rows:[
    ['故障候选',candidates.length],['证据缺口',gaps.length],
    ['未关联日志的候选',noLogs],['未关联参考资料的候选',noReferences],
  ],note:'请回查报告中的缺口说明。已关联的条目仍需逐项核实。'};
}

// A plugin specifies its parameter type, fixed read endpoint, response schema and safe projection.
// Only this local registry grants the dispatcher a callable route.
const plugins = Object.freeze([
  {
    id:'job.diagnostics', name:'任务运行状态', description:'查看执行阶段与模型调用状态',
    input:'job', endpoint:id=>'/v1/platform/jobs/'+id+'/diagnostics',
    schema:'astrograph-platform-job-diagnostics.v1', project:diagnostics,
    failure:'无法读取任务状态，请检查任务访问权限后重试。',
  },
  {
    id:'review.status', name:'专家复核进度', description:'核对候选复核数量和报告版本',
    input:'job', endpoint:id=>'/v1/platform/jobs/'+id+'/manual-review/status',
    schema:'astrograph-manual-report-review.v1', project:review,
    failure:'无法查询复核进度，请选择有权限查看且已生成报告的材料分析任务。',
  },
  {
    id:'graph.search', name:'公开图谱检索', description:'按部件、现象或故障代号查找资料',
    input:'search', endpoint:()=>'/v1/platform/knowledge/public-seed',
    schema:'astrograph-public-spacecraft-seed.v1', project:searchGraph,
    failure:'未能读取经过来源校验的公开图谱，请稍后重试。',
  },
]);

// Keep the original work-mode shortcuts stable. The project registry additionally
// offers the two report adapters, which use the same fixed read-only route.
const reportAdapter={
  input:'job', endpoint:id=>'/v1/platform/jobs/'+id+'/report', schema:'astrograph-upload-report.v1',
  failure:'无法核对报告，请选择已完成且有权限查阅的材料分析任务。',
};
const projectTools=[
  ...plugins,
  {...reportAdapter,id:'report.evidence',name:'报告证据统计',description:'按诊断结果、运行日志和参考资料统计证据',project:reportEvidence},
  {...reportAdapter,id:'report.gaps',name:'候选与证据缺口',description:'统计候选数、缺口及未关联日志或资料的候选',project:reportGaps},
];
export const toolCatalog=projectTools.map(({id,name,description,input})=>({id,name,description,input}));

const reader = (api,signal) => path=>api(path,{method:'GET',cache:'no-store',signal});

async function readPlugin(plugin,parameter,read,current) {
  if (!current()) throw new Error();
  const data=await read(plugin.endpoint(parameter.jobId));
  if (!current() || data?.schema_version!==plugin.schema ||
      (plugin.input==='job' && data.job_id!==parameter.jobId)) throw new Error();
  return plugin.project(data,parameter);
}

// Workflow summaries can be saved to a project. Exclude the live tool's trace,
// free-form graph excerpts and source locators. Only retain short topic names.
function stepSummary(output) {
  const lines=output.rows.map(row=>row.join(' · '));
  for (const {title} of output.hits||[]) {
    const safe=typeof title==='string' && /^[\p{Script=Han}A-Z0-9（）()、 ·-]{1,80}$/u.test(title)
      && /\p{Script=Han}/u.test(title);
    lines.push(safe?title:'主题名称已隐藏');
  }
  lines.push(output.note);
  const text=lines.join('\n');
  if (!text || text.length>2000) throw new Error();
  return text;
}

export async function executeToolStep({api,step,signal,current,members}) {
  const plugin=projectTools.find(p=>p.id===step?.kind);
  if (!plugin) throw new Error('该步骤不是已注册的只读工具。');
  const {job_id:jobId='',keyword=''}=step;
  const job=plugin.input==='job';
  if (job) {
    if (typeof jobId!=='string'||!JOB_ID.test(jobId)||keyword!==''||!(members instanceof Set)||!members.has(jobId))
      throw new Error('请从当前项目选择有效的任务。');
  } else if (jobId!=='' || typeof keyword!=='string'||!keyword.trim()||[...keyword].length>100) {
    throw new Error('请只填写 1 至 100 个字符的检索关键词。');
  }
  const parameter=job?{jobId}:{keyword:keyword.trim(),limit:5};
  const valid=()=>!signal?.aborted && typeof current==='function' && current() && (!job||members.has(jobId));
  try {
    const output=await readPlugin(plugin,parameter,reader(api,signal),valid);
    if (valid()) return stepSummary(output);
  } catch {
    if (valid()) throw new Error(plugin.failure);
  }
  throw new DOMException('工具查询已取消。','AbortError');
}

function element(tag,text) {
  const node=document.createElement(tag);
  node.textContent=text;
  return node;
}
function fields(rows) {
  const list=document.createElement('dl');
  for (const [name,value] of rows) list.append(element('dt',name),element('dd',value));
  return list;
}

function showResult(host,result) {
  const body=fields(result.rows);
  host.replaceChildren(body,element('p',result.note));
  if (!result.hits) return;
  if (!result.hits.length) {
    const empty=element('p','没有匹配主题。可以去掉型号或单位，改用部件名称检索。');
    empty.className='tools-empty';
    host.prepend(empty);
  }
  for (const hit of result.hits) {
    const item=document.createElement('article');
    item.append(element('strong',hit.title),element('p',hit.summary),element('small',hit.source));
    host.append(item);
  }
}

const HISTORY_LIMIT=8;

function traceRows({plugin,parameter,started,elapsed}) {
  return [
    ['工具标识',plugin.id],['请求','GET '+plugin.endpoint(parameter.jobId)],
    ['参数',parameter.jobId || parameter.keyword+' · 最多 '+parameter.limit+' 项'],
    ['调用时间',started.toLocaleString('zh-CN',{hour12:false})],['耗时',elapsed+' ms'],
  ];
}

// Copy only the projected fields shown to the user, never the raw API response.
function copyText(record) {
  const {plugin,output}=record;
  const rows=[plugin.name,...traceRows(record).map(row=>row.join(' · ')),
    ...output.rows.map(row=>row.join(' · ')),output.note];
  for (const hit of output.hits||[]) rows.push('',hit.title,hit.summary,hit.source);
  return rows.join('\n');
}

// The list holds only the latest projected results for this mount. No browser storage.
function bindHistory(container,jump,restore) {
  const list=container.querySelector('ol');
  const clear=container.querySelector('button');
  const count=container.querySelector('span');
  function sync(){
    count.textContent=String(list.childElementCount);
    clear.hidden=!list.childElementCount;
    jump.hidden=clear.hidden;
  }
  jump.onclick=()=>{
    list.querySelector('button')?.focus({preventScroll:true});
    container.scrollIntoView({block:'center'});
  };
  clear.onclick=()=>{
    list.replaceChildren();
    sync();
    restore(null);
  };
  sync();
  return record=>{
    const {plugin,parameter,output,started,elapsed}=record;
    const entry=element('li','');
    const button=element('button','');
    button.type='button';
    button.dataset.state=output?'success':'error';
    const title=element('strong',plugin.name);
    const badge=element('span',output?'成功':'失败');
    const detail=element('small',parameter.jobId || parameter.keyword+' · 最多 '+parameter.limit+' 项');
    const time=element('small',started.toLocaleTimeString('zh-CN',{hour12:false})+' · '+elapsed+' ms');
    const action=element('span','查看并回填');
    button.append(title,badge,detail,time,action);
    button.onclick=()=>restore(record);
    entry.append(button);
    list.prepend(entry);
    if (list.childElementCount>HISTORY_LIMIT) list.lastElementChild.remove();
    list.scrollTop=0;
    sync();
  };
}

function bindCatalog(container,read,active) {
  const body=container.querySelector('.tools-catalog-body');
  const search=container.querySelector('input');
  const label=container.querySelector('[role=status]');
  const retry=container.querySelector('button');
  let loaded=false, busy=false;
  async function load() {
    if (!container.open||loaded||busy||!active()) return;
    busy=true;
    retry.hidden=true;
    label.textContent='正在读取平台目录…';
    try {
      const data=await read('/v1/platform/tools');
      if (!active()) return;
      if (data.schema_version!=='astrograph-platform-tool-catalog.v1'||!Array.isArray(data.tools)) throw new Error();
      const items=data.tools.map(tool=>{
        const item=document.createElement('article');
        item.append(element('strong',tool.display_name),element('code',tool.tool_id),element('p',tool.purpose));
        return item;
      });
      body.replaceChildren(...items);
      search.hidden=false;
      search.oninput=()=>{
        const query=search.value.trim().toLowerCase();
        let visible=0;
        for (const item of items) {
          item.hidden=!item.textContent.toLowerCase().includes(query);
          if (!item.hidden) visible++;
        }
        label.textContent='显示 '+visible+' / '+items.length+' 项';
      };
      search.oninput();
      loaded=true;
    } catch {
      if (!active()) return;
      label.textContent='平台目录暂不可用，仍可使用上方工具。';
      retry.hidden=false;
    } finally { busy=false; }
  }
  container.ontoggle=load;
  retry.onclick=load;
}

export function mountTools({host,api,current,jobId,chooseJob}) {
  host.innerHTML=`
    <div class="screen-head">
      <h1>工具调用</h1><span class="chip">只读查询</span>
      <button class="btn small" type="button" data-jump-history hidden>调用记录 ↓</button>
    </div>
    <div class="tools-layout">
      <section class="panel tools-choices" aria-label="可调用工具"><h2>可调用工具</h2></section>
      <section class="panel tools-runner">
        <h2></h2>
        <form>
          <div class="tools-job">
            <strong>当前任务</strong><code></code>
            <button class="btn small" type="button" data-pick-job>选择任务</button>
          </div>
          <div class="tools-search" hidden>
            <label>检索关键词<input type="search" maxlength="64" placeholder="输入部件名称或异常现象"></label>
            <label>显示上限<select><option>5</option><option>10</option><option>30</option></select></label>
            <div class="tools-examples"><span>试试</span></div>
          </div>
          <button type="submit" class="btn primary">调用工具</button>
        </form>
        <div class="tools-output">
          <div class="tools-result-head">
            <h3>调用结果</h3><div role="status"></div>
            <button type="button" class="btn small" data-copy-result hidden>复制结果</button>
          </div>
          <div class="tools-feedback" aria-live="polite"></div>
          <div class="tools-result"></div>
          <details class="tools-trace" hidden><summary>调用明细</summary></details>
        </div>
      </section>
      <section class="panel tools-history" aria-label="本次调用记录">
        <header><h2>调用记录 <span></span></h2>
          <button type="button" hidden>清空记录</button></header>
        <p>仅保留最近 ${HISTORY_LIMIT} 次。离开本页或切换任务后清空。</p>
        <ol></ol>
      </section>
    </div>
    <details class="panel tools-catalog">
      <summary>平台工具目录 · 仅浏览</summary>
      <p>这里列出平台登记的工具及用途。仅上方的只读工具可在此页调用。</p>
      <input type="search" aria-label="筛选平台工具" placeholder="按名称、编号或用途筛选" hidden>
      <span role="status"></span><button type="button" class="btn small" hidden>重试</button>
      <div class="tools-catalog-body"></div>
    </details>`;
  const find=selector=>host.querySelector(selector);
  const root=find('.tools-layout');
  const controller=new AbortController();
  const active=()=>!controller.signal.aborted && current() && root.parentElement===host;
  const read=reader(api,controller.signal);
  const choices=find('.tools-choices'), form=find('form');
  const job=find('.tools-job'), search=find('.tools-search'), keyword=find('.tools-search input');
  const limit=find('select'), run=find('button[type=submit]');
  const status=find('.tools-result-head [role=status]'), result=find('.tools-result'), trace=find('.tools-trace');
  const copy=find('[data-copy-result]'), feedback=find('.tools-feedback');
  const hasJob=typeof jobId==='string' && JOB_ID.test(jobId);
  let selected, revision=0, historical=false;

  function resetResult() {
    revision++;
    historical=false;
    copy.hidden=true;
    copy.onclick=null;
    feedback.textContent='';
    status.removeAttribute('data-state');
    result.replaceChildren();
    trace.querySelector('dl')?.remove();
    trace.hidden=true;
    trace.open=false;
    const needsJob=selected.input==='job' && !hasJob;
    run.disabled=needsJob;
    run.textContent='调用工具';
    status.textContent=needsJob?'请先选择任务。':'等待调用';
    if (!needsJob) feedback.textContent=selected.input==='job'
      ? '核对任务编号后点击“调用工具”，查看当前状态。'
      : '输入关键词或选择示例，然后点击“调用工具”。';
  }
  function display(record,fromHistory=false) {
    historical=fromHistory;
    const {plugin,output}=record;
    const label=fromHistory?'历史记录 · '+record.started.toLocaleTimeString('zh-CN',{hour12:false})+' · ':'';
    run.disabled=false;
    run.textContent=output?(fromHistory?'重新查询':'再次调用'):'重试';
    status.dataset.state=output?'success':'error';
    status.textContent=label+(output?'调用完成':'调用失败');
    feedback.textContent=output?'':plugin.failure;
    trace.hidden=false;
    trace.append(fields(traceRows(record)));
    if (output) {
      showResult(result,output);
      copy.hidden=false;
      const stamp=revision;
      copy.onclick=async()=>{
        if (!active()||stamp!==revision) return;
        try {
          await navigator.clipboard.writeText(copyText(record));
          if (active()&&stamp===revision) feedback.textContent='已复制调用结果及来源。';
        } catch {
          if (active()&&stamp===revision) feedback.textContent='无法写入剪贴板，请手动选择并复制结果。';
        }
      };
    }
  }
  const remember=bindHistory(find('.tools-history'),find('[data-jump-history]'),record=>{
    if (!active()) return;
    if (!record) {
      if (historical) resetResult();
      return;
    }
    select(record.plugin);
    if (record.plugin.input==='search') {
      keyword.value=record.parameter.keyword;
      limit.value=String(record.parameter.limit);
    }
    display(record,true);
    run.focus({preventScroll:true});
    form.scrollIntoView({block:'center'});
  });
  function select(plugin) {
    selected=plugin;
    host.dataset.selectedTool=plugin.id;
    for (const button of choices.querySelectorAll('button')) {
      button.setAttribute('aria-pressed',String(button.dataset.tool===plugin.id));
    }
    find('.tools-runner h2').textContent=plugin.name;
    job.hidden=plugin.input!=='job';
    search.hidden=plugin.input!=='search';
    resetResult();
  }
  for (const plugin of plugins) {
    const button=document.createElement('button');
    button.type='button';
    button.dataset.tool=plugin.id;
    button.append(element('strong',plugin.name),element('small',plugin.description));
    button.onclick=()=>{ if (selected!==plugin) select(plugin); };
    choices.append(button);
  }
  job.querySelector('code').textContent=hasJob?jobId:'未选择';
  const picker=find('[data-pick-job]');
  picker.textContent=hasJob?'切换任务':'选择任务';
  picker.onclick=()=>{ if (active()) chooseJob(); };
  keyword.oninput=resetResult;
  limit.onchange=resetResult;
  for (const example of ['飞轮','母线欠压','星敏感器']) {
    const button=element('button',example);
    button.type='button';
    button.onclick=()=>{keyword.value=example; resetResult(); keyword.focus();};
    find('.tools-examples').append(button);
  }
  select(plugins.find(p=>p.id===host.dataset.selectedTool)||plugins.find(p=>p.input===(hasJob?'job':'search')));
  form.onsubmit=async event=>{
    event.preventDefault();
    if (!active()||run.disabled) return;
    const plugin=selected;
    const parameter=plugin.input==='job'?{jobId}:{keyword:keyword.value.trim(),limit:Number(limit.value)};
    if (plugin.input==='job' && !hasJob) return;
    if (plugin.input==='search' && (!parameter.keyword||parameter.keyword.length>64
        || ![5,10,30].includes(parameter.limit))) {
      status.textContent='请输入 1 至 64 个字符的关键词，并选择显示上限。';
      feedback.textContent='';
      keyword.focus();
      return;
    }
    resetResult();
    const request=revision;
    const valid=()=>active() && request===revision;
    run.disabled=true;
    run.textContent='调用中…';
    status.textContent='正在读取…';
    feedback.textContent='';
    const started=new Date(), startTime=performance.now();
    let output;
    try {
      output=await readPlugin(plugin,parameter,read,valid);
    } catch {
      // Use the plugin's public failure hint instead of displaying server details.
      output=null;
    }
    if (!valid()) return;
    const record={plugin,parameter,started,elapsed:Math.round(performance.now()-startTime),output};
    display(record);
    remember(record);
  };
  bindCatalog(find('.tools-catalog'),read,active);
  return ()=>controller.abort();
}
