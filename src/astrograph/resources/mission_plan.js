// This panel observes an existing execution. Only a user action may leave it for another workflow.
const keys = /^JOB-[0-9A-F]{24}$/;
const groups = {all:'全部', active:'执行中', pending:'待处理', done:'已完成', failed:'失败'};
const state = {
  RUNNING:['active','执行中'], QUEUED:['active','排队中'], SUCCEEDED:['done','已完成'],
  FAILED:['failed','失败'], CREATED:['pending','已创建'], UPLOADING:['pending','材料准备中'],
  READY:['pending','待启动'], BLOCKED:['pending','需补充材料'],
};
const stages = {
  CREATED:'创建任务', AWAITING_INPUT:'等待上传材料', UPLOADING:'准备材料',
  PREFLIGHT:'检查材料', QUEUED:'进入执行队列', WORKER_LAUNCHED:'启动工作进程',
  RUNNING:'开始处理材料', EXPANDING_INPUTS:'展开并校验材料', CLASSIFYING_ARTIFACT:'识别材料类型',
  CORE_DIAGNOSIS:'分析诊断依据', CORE_DIAGNOSIS_PERSIST:'保存诊断结果',
  MATERIAL_KNOWLEDGE_FUSION:'核对诊断、日志和参考资料', POST_DIAGNOSIS_KNOWLEDGE:'检索知识与补充说明',
  AGENT_INVESTIGATION:'补充调查', VISUALIZATION:'生成图表', REPORTING:'整理报告',
  COMPLETED:'报告已生成', FAILED:'执行失败'
};
const sources = {
  RESULT_LOG_REVIEW:'诊断结果、日志与参考资料', PUBLIC_CASE:'公开案例遥测',
  PIPELINE_RUNTIME:'诊断流水线', OAG_DIAGNOSTIC:'结构化诊断工件', R21_NATIVE_SNAPSHOT:'仿真窗口快照',
};
const models = {PENDING:'待返回',NOT_CONFIGURED:'未配置',NOT_STARTED:'未开始',SKIPPED:'已跳过',SUCCEEDED:'已完成',FAILED:'失败'};
const reviews = {PENDING:'待复核',IN_PROGRESS:'复核中',REVIEWED:'已记录意见',REVIEWED_WITH_GAPS:'复核后待补证'};
const backends = {THREAD:'后台线程',PROCESS:'独立进程',INLINE:'当前进程'};
const lookup = (map,key,fallback='未记录') => typeof key==='string' && Object.hasOwn(map,key) ? map[key] : fallback;
const status = row => lookup(state,row.status,['pending','状态待核对']);
const label = row => row.fault_name || row.task || row.candidate || row.job_id;
const running = row => status(row)[0]==='active';
const finished = row => row.status==='SUCCEEDED' || row.status==='FAILED';
const dateFmt = new Intl.DateTimeFormat('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false});
function time(raw) {
  return typeof raw==='string' && Number.isFinite(Date.parse(raw)) ? dateFmt.format(new Date(raw)) : '时间未记录';
}
function node(tag,text='',css='') {
  const el=document.createElement(tag);
  el.className=css;
  el.textContent=text;
  return el;
}
function badge(row) {
  const [tone,title]=status(row);
  const tag=node('span',title,'mp-status');
  tag.dataset.tone=tone;
  return tag;
}

// Read only timestamped, known event codes. Never surface raw log text, worker output or paths.
export function timeline(row,diag) {
  const events=[];
  if (row.created_at) events.push([row.created_at,stages.CREATED,'CREATED']);
  const log=typeof diag?.log_tail==='string' ? diag.log_tail : '';
  const recorded=log.startsWith('--- events.log ---\n') ? log.split('\n--- ')[0] : '';
  for (const line of recorded.split('\n')) {
    const match=line.match(/^(\d{4}-\d\d-\d\dT\S+) \[([A-Z_]+)(?::([A-Z_]+))?\](?: status=([A-Z]+))?/);
    if (!match || !Object.hasOwn(stages,match[2]) || !Number.isFinite(Date.parse(match[1]))) continue;
    const [,stamp,stage,failedAt,result]=match;
    let message=stages[stage];
    if (stage==='FAILED' && Object.hasOwn(stages,failedAt)) message+=' · '+stages[failedAt];
    if (stage==='PREFLIGHT') message+=lookup({PASS:' · 通过',WARNING:' · 有提示',BLOCKED:' · 未通过'},result,'');
    events.push([stamp,message,stage]);
  }
  const last=row.status==='SUCCEEDED'?'COMPLETED':row.status==='FAILED'?'FAILED':diag?.stage;
  if (lookup(stages,last,'') && last!==events.at(-1)?.[2] &&
      !(last==='UPLOADING' && events.at(-1)?.[2]==='PREFLIGHT')) {
    events.push([row.completed_at,stages[last],last]);
  }
  const list=node('ol','','mp-events');
  for (const [stamp,message,kind] of events.reverse()) {
    const li=node('li');
    if (kind==='FAILED') li.className='mp-failure';
    li.append(node('strong',message),node('span',!stamp && !finished(row)?'当前阶段':time(stamp)));
    list.append(li);
  }
  if (!events.length) list.append(node('li','暂无已记录的阶段'));
  return list;
}

export function mountPlan({host,items=[],space,jobId,api,current,navigate,openJob,can,toast}) {
  const root=node('section','','mission-plan');
  root.innerHTML=`
    <header class="mp-heading">
      <div><h1>任务进程</h1><p></p></div>
      <div><span data-sync></span><button type="button" class="btn" data-refresh>刷新</button></div>
    </header>
    <div class="mp-notice" role="status"></div>
    <div class="mp-tabs" role="group" aria-label="筛选任务状态"></div>
    <div class="mp-grid">
      <div class="mp-list" role="group" aria-label="任务列表"></div>
      <section class="mp-detail" aria-label="当前任务进程"></section>
    </div>`;
  host.replaceChildren(root);
  const find=selector=>root.querySelector(selector);
  const list=find('.mp-list'), detail=find('.mp-detail'), tabs=find('.mp-tabs');
  const refresh=find('[data-refresh]'), sync=find('[data-sync]'), notice=find('.mp-notice');
  const bound=space ? new Set(space.job_ids) : null;
  const scope=rows=>rows.filter(row=>typeof row?.job_id==='string' && keys.test(row.job_id) &&
    (!bound || bound.has(row.job_id))).map(row=>({...row}));
  const active=()=>!closed && root.parentNode===host && current();
  const inView=()=>active() && !document.hidden;
  let closed=false, paused=false, jobs=scope(items), filter='all', selected=jobId, timer, query, request;
  find('.mp-heading p').textContent=(space?.name || '全部任务')+' · 最多显示最近 200 项 · 本机时间';

  function button(text,onClick,css='btn') {
    const b=node('button',text,css);
    b.type='button';
    b.onclick=async()=>{
      if (!active() || b.disabled) return;
      try {
        const result=onClick();
        if (result?.then) { b.disabled=true; await result; }
      }
      catch { if (active()) toast('暂时无法打开，请刷新任务进程后重试。'); }
      finally { b.disabled=false; }
    };
    return b;
  }
  function actions(row) {
    const bar=node('div','','mp-actions');
    const go=(text,target,primary=false)=>button(text,()=>openJob(row.job_id,target),primary?'btn primary':'btn');
    if (row.status==='SUCCEEDED') {
      bar.append(go('查看报告','report',true),go('追问证据','assistant'),button('前往成果',()=>navigate('canvas',row.job_id)));
      if(row.artifact_kind!=='R21_NATIVE_SNAPSHOT')bar.append(button('查看协同研判',()=>navigate('collaboration',row.job_id)));
      if (can('reviewer') && row.requires_human_review) bar.append(button('复核队列',()=>navigate('review',row.job_id)));
    } else {
      bar.append(go('查看事件','workbench',true));
      if (can('operator')) {
        bar.append(go('查询运行状态','tools'));
        if (!running(row)) bar.append(button('新建分析',()=>navigate('upload')));
      }
    }
    return bar;
  }
  function renderDetail(row,diag=null,hint='') {
    // Keep actions and keyboard focus intact when a poll only changes the timeline.
    const facts=node('dl');
    const data=[
      ['数据来源',lookup(sources,diag?.artifact_kind || row.artifact_kind,'未分类')],
      ['执行方式',lookup(backends,diag?.execution_backend)],
      ['模型调用',lookup(models,diag?.llm_call_status)],
      ['人工复核',lookup(reviews,row.manual_review_status,row.requires_human_review?'待核查':'未记录')]
    ];
    for (const [name,value] of data) {
      const group=node('div');
      group.append(node('dt',name),node('dd',value));
      facts.append(group);
    }
    const guidance={
      active:'任务仍在后台处理，离开此页不会终止执行。',
      pending:can('operator')?'请检查预检结果与输入文件，再启动分析。':'请等待分析人员核对材料并启动分析。',
      done:'报告已生成。请结合原始证据与复核意见判断故障原因。',
      failed:can('operator')?'本次执行未成功。请先核对失败阶段和运行状态，再决定是否新建分析。':'本次执行未成功。请联系分析人员核对失败阶段。'
    };
    if (detail.dataset.job!==row.job_id || detail.dataset.status!==row.status ||
        detail.dataset.review!==String(row.requires_human_review)) {
      const top=node('header');
      top.append(badge(row),node('code',row.job_id));
      detail.dataset.job=row.job_id;
      detail.dataset.status=row.status;
      detail.dataset.review=String(row.requires_human_review);
      detail.replaceChildren(top,node('h2',label(row)),node('p',guidance[status(row)[0]],'mp-guide'),actions(row),
        facts,node('h3','阶段记录'),node('small',hint,'mp-hint'),timeline(row,diag));
    } else {
      detail.querySelector('h2').textContent=label(row);
      detail.querySelector('dl').replaceWith(facts);
      detail.querySelector('.mp-hint').textContent=hint;
      detail.querySelector('.mp-events').replaceWith(timeline(row,diag));
    }
  }
  function renderList() {
    const rows=jobs.filter(row=>filter==='all'||status(row)[0]===filter);
    for (const tab of tabs.children) {
      const group=tab.dataset.group;
      tab.setAttribute('aria-pressed',String(group===filter));
      tab.lastChild.textContent=group==='all'?jobs.length:jobs.filter(row=>status(row)[0]===group).length;
    }
    list.hidden=!rows.length;
    const choice=rows.find(r=>r.job_id===selected) || rows.find(running) || rows[0];
    selected=choice?.job_id;
    // Preserve keyboard focus and scrolling through automatic refreshes.
    const previous=list.querySelector(':focus')?.dataset.job;
    const offset=list.scrollTop;
    list.replaceChildren();
    for (const row of rows) {
      const key=row.job_id;
      const b=button('',()=>{
        if (!list.contains(b)) return;
        selected=key;
        for (const item of list.children) item.setAttribute('aria-pressed',String(item===b));
        inspect(row);
        if (list.offsetWidth===detail.offsetWidth) detail.scrollIntoView({block:'start'});
      },'mp-entry');
      b.dataset.job=key;
      b.setAttribute('aria-pressed',String(key===selected));
      b.append(node('strong',label(row)),badge(row),node('small',time(row.created_at)+' · '+key.slice(-8)));
      list.append(b);
      if (previous===key) b.focus({preventScroll:true});
    }
    list.scrollTop=offset;
    if (choice && !previous && !offset) {
      const marked=list.querySelector('[aria-pressed=true]');
      const delta=marked.getBoundingClientRect().top-list.getBoundingClientRect().top;
      if (delta+marked.offsetHeight>list.clientHeight) list.scrollTop=delta;
    }
    if (!choice) {
      request?.abort();
      request=null;
      delete detail.dataset.job;
      if (paused) {
        detail.replaceChildren(node('p','请重新登录或核对访问权限。'));
        return;
      }
      const empty=node('div','','mp-empty');
      empty.append(node('h2',jobs.length?'没有符合条件的任务':'暂无任务'));
      if (jobs.length) empty.append(button('查看全部',()=>choose('all')));
      else if (can('operator')) empty.append(button('新建分析',()=>navigate('upload'),'btn primary'));
      detail.replaceChildren(empty);
      return;
    }
    return choice;
  }
  function choose(group) {
    if (filter!==group) list.scrollTop=0;
    filter=group;
    const row=renderList();
    if (row) inspect(row);
  }
  for (const [group,name] of Object.entries(groups)) {
    const tab=button(name,()=>choose(group),'');
    tab.dataset.group=group;
    tab.append(node('span'));
    tabs.append(tab);
  }

  function denied() {
    clearTimeout(timer);
    request?.abort();query?.abort();
    request=query=null;
    refresh.disabled=false;
    paused=true;
    jobs=[];selected=null;
    renderList();
    sync.textContent='已暂停更新';
    notice.textContent='';
  }
  async function inspect(row) {
    if (!inView()) return;
    request?.abort();
    const ticket=new AbortController();
    request=ticket;
    const valid=()=>inView() && ticket===request && selected===row.job_id;
    const timeout=setTimeout(()=>ticket.abort(),12000);
    if (detail.dataset.job!==row.job_id || detail.dataset.status!==row.status) {
      renderDetail(row,null,'正在读取阶段记录…');
    }
    try {
      const data=await api('/v1/platform/jobs/'+row.job_id+'/diagnostics',{method:'GET',signal:ticket.signal,cache:'no-store'});
      if (!valid()) return;
      if (ticket.signal.aborted || data?.job_id!==row.job_id || data.schema_version!=='astrograph-platform-job-diagnostics.v1') throw Error();
      if (data.status!==row.status) {
        // A job can finish in between the overview and the diagnostics request.
        if (!finished(row) && finished(data)) {
          notify([data]);
          row.status=data.status;
          filter='all';
          renderList();
        } else {
          renderDetail(row,null,'任务状态已变化，请刷新后核对。');
          return;
        }
      }
      renderDetail(row,data);
    } catch (error) {
      if (!valid()) return;
      if ([401,403].includes(error?.status)) denied();
      else renderDetail(row,null,'暂时无法读取阶段记录，仅显示任务列表中的信息。');
    } finally { clearTimeout(timeout); }
  }
  function notify(finished) {
    if (!inView() || !finished.length) return;
    const count=finished.filter(row=>row.status==='SUCCEEDED').length;
    const parts=[];
    if (count) parts.push(count+' 项任务已完成');
    if (finished.length>count) parts.push((finished.length-count)+' 项执行失败');
    toast(parts.join('，'));
  }
  function schedule() {
    clearTimeout(timer);
    if (inView() && !paused) timer=setTimeout(reload,jobs.some(running)?5000:30000);
  }
  async function reload() {
    if (!inView()) return;
    clearTimeout(timer);
    query?.abort();
    const ticket=new AbortController();
    query=ticket;
    const valid=()=>inView() && ticket===query;
    const timeout=setTimeout(()=>ticket.abort(),15000);
    sync.textContent='更新中…';
    refresh.disabled=true;
    try {
      const data=await api('/v1/platform/overview?limit=200',{method:'GET',signal:ticket.signal,cache:'no-store'});
      if (!valid()) return;
      if (ticket.signal.aborted || !Array.isArray(data?.recent_jobs)) throw Error();
      paused=false;
      const previous=new Set(jobs.filter(row=>!finished(row)).map(row=>row.job_id));
      jobs=scope(data.recent_jobs);
      notify(jobs.filter(row=>previous.has(row.job_id) && finished(row)));
      notice.textContent='';
      sync.textContent='最近更新 '+time(new Date().toISOString());
      const next=renderList();
      if (next) inspect(next);
    } catch (error) {
      if (!valid()) return;
      if ([401,403].includes(error?.status)) denied();
      else {
        notice.textContent='刷新失败，当前仍为上次读取的任务。请检查连接后重试。';
        sync.textContent='等待重试';
      }
    } finally {
      clearTimeout(timeout);
      if (active() && query===ticket) {
        refresh.disabled=false;
        schedule();
      }
    }
  }
  function visibility() {
    if (document.hidden) {
      clearTimeout(timer);
      query?.abort();request?.abort();
      query=request=null;
      refresh.disabled=false;
    }
    else if (active() && !paused) reload();
  }
  refresh.onclick=reload;
  document.addEventListener('visibilitychange',visibility);
  sync.textContent=jobs.some(running)?'每 5 秒刷新':'每 30 秒刷新';
  choose('all');
  schedule();
  return ()=>{
    closed=true;
    clearTimeout(timer);
    request?.abort();
    query?.abort();
    document.removeEventListener('visibilitychange',visibility);
    root.remove();
  };
}
