/* AstroGraph Mission Console · live API only, no simulated diagnosis or LLM text.
 * Authentication: in-memory bearer credential; HttpOnly expert cookie + CSRF.
 * Local report lookup by default. Model follow-ups require an explicit evidence preview.
 */
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const html = value => String(value ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const qs = value => encodeURIComponent(String(value));
const statusZH = {SUCCEEDED:'已完成',FAILED:'失败',RUNNING:'执行中',QUEUED:'排队中',REVIEW_REQUIRED:'需复核',ABSTAIN:'无法确诊',PENDING:'待复核',IN_PROGRESS:'复核中',REVIEWED:'已记录复核意见',REVIEWED_WITH_GAPS:'已复核·待补证'};
const domainZH={ADCS:'姿态控制',EPS:'电源',THERMAL:'热控',PROP:'推进',COMM:'通信数传',CDH:'星载计算',PAYLOAD:'有效载荷'};
const kindZH={COMPONENT:'部件',FAULT_MODE:'故障',FAILURE_MECHANISM:'机理',SYMPTOM:'现象',VERIFICATION:'核查',ACTION:'措施',CONDITION:'条件'};
const roleRights={viewer:['viewer'],operator:['viewer','operator'],reviewer:['viewer','reviewer'],admin:['viewer','operator','reviewer','admin']};
const S={overview:null,demos:null,selectedEvent:null,token:'',identity:null,expert:null,engine:null,jobId:'',report:null,reportTab:'conclusion',graph:null,graphCode:'',files:{diagnosis_results:[],log_reports:[],references:[]},preflight:null,preflightId:'',busy:false,authMode:'local',knowledgeTab:'graph',graphEdgeId:'',accountInit:false,autoTimer:null,uploadRevision:0,openRequest:0,commandRequest:0,analysisEngines:[],analysisEngineId:'rules',analysisEngineLoaded:false};
let toastTimeout;
function toast(message){const e=$('#toast');e.textContent=String(message);e.classList.add('show');clearTimeout(toastTimeout);toastTimeout=setTimeout(()=>e.classList.remove('show'),3000)}
async function api(path,init={}){
  const headers=new Headers(init.headers||{});
  if(S.token)headers.set('Authorization','Bearer '+S.token);
  if(init.expertWrite && S.expert?.csrf)headers.set('x-material-csrf',S.expert.csrf);
  const options={...init,headers,credentials:'same-origin'};delete options.expertWrite;
  const response=await fetch(path,options);
  if(response.status===204)return null;
  let data;const mime=response.headers.get('content-type')||'';
  try{data=mime.includes('json')?await response.json():await response.text()}catch{data=null}
  if(!response.ok){const detail=data?.detail?.message||data?.detail||data?.error?.message||response.statusText;throw Object.assign(new Error(typeof detail==='string'?detail:JSON.stringify(detail)),{status:response.status})}
  return data;
}
function can(level){return (S.identity?.roles||[]).some(r=>(roleRights[r]||[]).includes(level))}
// Scope is kept in this tab's history. Never put report content, notes or credentials in the URL.
let spaces=null, runningId='', disposeGuide;
const project=()=>spaces?.active;
const inProject=id=>!project()||project().job_ids.includes(id);
function rememberView(view=location.hash.slice(1)||'command'){
  const url=new URL(location.href);
  url.searchParams.delete('job');
  url.hash=view;
  const snapshot=S.snapshot?{index:S.snapshot.index,sha:S.snapshot.sha}:null;
  history.replaceState({spaceId:project()?.id||'',jobId:S.jobId,snapshot},'',url);
}
function scopeApi(path,init){
  if(project()&&path.startsWith('/v1/platform/overview?')){
    return api('/v1/platform/mission/spaces/'+project().id+'/overview',init);
  }
  return api(path,init);
}
function canChangeProject(){
  if(disposePanel?.canLeave?.()===false)return false;
  if(S.busy)return confirm('切换项目会停止在此页面跟踪进度，已启动的任务仍将继续。确定切换？');
  const task=$('#mission-task');
  const changes=fileList().length||$('#mission-scope').value||task.value!==task.defaultValue||$('#chat-text').value.trim();
  return !changes||confirm('离开后会清空当前问题、已选材料和问答草稿。继续？');
}
async function initSpaces(identity){
  if((document.body.dataset.static&&document.body.dataset.projects!=='enabled')||!can('viewer')||!location.protocol.startsWith('http'))return;
  const current=()=>S.identity===identity;
  try{
    const {connectSpaces}=await import('./mission_spaces.js');
    if(!current())return;
    const manager=await connectSpaces({
      api,current,canEdit:can('operator'),canLeave:canChangeProject,toast,
      shared:['local','disabled'].includes(identity.mode),
      selected:new URLSearchParams(location.search).has('job')?'':history.state?.spaceId,
      change(view,seed){clearPrivateWorkspace(true);useView(view||'command',seed)}
    });
    if(current())spaces=manager;
  }catch{
    if(current())toast('项目暂不可用，可刷新重试。当前显示全部任务。');
  }
}
async function openSpaceJob(id,destination,clip){
  if(!inProject(id)||clip&&!clip.evidence_id&&clip.job_id!==id)return;
  const item=S.overview?.recent_jobs?.find(x=>x.job_id===id);
  if(destination==='workbench')return enterEvent(item);
  if(destination==='tools'){
    if(!useView('tools',null,id))return;
    if(item?.status==='SUCCEEDED')await openJob(id,'restore');
    return;
  }
  const report=await openJob(id,destination);
  if(!report||!clip||!chatVisible()||S.jobId!==id)return;
  if(clip.evidence_id){
    if(S.snapshot||findings().filter(row=>row.evidence_id===clip.evidence_id).length!==1){
      return toast('原报告已变化，请重新核对选中的证据。');
    }
    queuedSource=clip.evidence_id;
    return startReportChat();
  }
  showAnswer(clip.question,{saved:true,title:'个人摘录 · '+clip.source+' · 待核验',
    tab:'evidence',rows:[{text:clip.answer,ids:clip.evidence_ids}]});
  syncComposer();
  $('#chat-text').focus();
}
const spacePanels={
  collaboration:()=>import('./mission_collaboration.js').then(m=>m.mountCollaboration),
  registry:()=>import('./mission_registry.js').then(m=>m.mountRegistry),
  workflow:()=>import('./mission_workflow.js').then(m=>m.mountWorkflow),
  board:()=>import('./mission_board.js').then(m=>m.mountBoard),
  canvas:()=>import('./mission_canvas.js').then(m=>m.mountCanvas),
  plan:()=>import('./mission_plan.js').then(m=>m.mountPlan)
};
function prepareAnalysis(question){
  if(S.busy)return toast('当前有分析进行中，请稍后再准备材料');
  const task=$('#mission-task');
  if((fileList().length||$('#mission-scope').value||task.value!==task.defaultValue)&&
    !confirm('用研判目标替换分析问题并保留已选材料？材料齐全时会重新预检。'))return;
  useView('upload');
  if(!$('#screen-upload').classList.contains('active'))return;
  task.value=question;
  task.dispatchEvent(new Event('input'));
  task.focus();
}
function workflowShortcut(view){
  const shortcut=$('#workflow-return'),wf=project()?.workflow;
  shortcut.hidden=!wf||!['assistant','workbench','report','plan','tools','upload','canvas','board','collaboration','registry'].includes(view);
  if(shortcut.hidden){
    shortcut.replaceChildren();
    return;
  }
  const done=wf.steps.filter(s=>s.done).length;
  const next=wf.steps.find(s=>!s.done);
  shortcut.innerHTML='<b></b><span></span><strong>返回编排 →</strong>';
  shortcut.querySelector('b').textContent='研判计划  '+done+' / '+wf.steps.length;
  shortcut.querySelector('span').textContent=next?'下一步 · '+next.title:'全部步骤已完成';
}
async function openSpacePanel(view,context){
  const version=panelVersion,host=$('#'+view+'-host'),identity=S.identity,manager=spaces;
  const spaceId=project()?.id;
  const current=()=>version===panelVersion&&identity===S.identity&&can('viewer')&&
    manager===spaces&&spaceId===project()?.id;
  if(!current())return;
  host.textContent='正在读取任务…';
  const editable=!!manager&&can('operator');
  const canUpdate=()=>current()&&spaceId&&editable;
  const checkEdit=()=>{
    if(!canUpdate())throw Error('当前项目已切换或不可编辑');
  };
  // Another tab may have detached the task, suspended the plugin or changed the plan.
  async function checkPlugin(id,signal){
    checkEdit();
    const expected=project().revision;
    const data=await api('/v1/platform/mission/spaces/'+spaceId+'/revision',{cache:'no-store',signal});
    checkEdit();
    if(data.revision!==expected||project().revision!==expected||
       (id&&!project().plugins?.some(p=>p.id===id&&p.enabled))){
      throw Object.assign(Error('插件或项目已经变化，请刷新后重新核对。'),{status:409});
    }
  }
  try{
    const [mount,overview]=await Promise.all([
      spacePanels[view](),
      scopeApi('/v1/platform/overview?limit=200')
    ]);
    if(!current())return;
    S.overview=overview;
    const members=new Set(project()?.job_ids);
    disposePanel=mount({
      host,items:overview.recent_jobs||[],space:project(),
      jobId:view==='collaboration'?(context||S.jobId):runningId||S.jobId,
      checkPlugin,modelPlanning:editable&&!document.body.dataset.static,
      initialReport:view==='canvas'?context:undefined,seed:context,
      api:async(path,init)=>{
        if(!current())throw Error('任务已切换');
        if(view==='workflow'&&path.endsWith('/mission-plan')){
          checkEdit();
          init={...init,headers:{...init.headers,'X-Mission-Project':spaceId,'X-Mission-Revision':String(project().revision)}};
        }
        const data=await scopeApi(path,init);
        if(current()&&path.startsWith('/v1/platform/overview?'))S.overview=data;
        return data;
      },
      current,can,canEdit:editable,toast,
      openJob:(...args)=>current()&&openSpaceJob(...args),
      navigate(target,id,goal){
        if(!current())return;
        if(target==='workflow'&&id?.pluginId){
          if(spaceId&&editable&&project().plugins?.some(p=>p.id===id.pluginId&&p.enabled))useView(target,id);
          return;
        }
        if(id&&target!=='board'&&!inProject(id))return;
        if(target==='upload'&&goal)return prepareAnalysis(goal);
        useView(target,id,target==='review'?id:null);
      },
      createProject:editable?()=>{if(current())manager.createProject(view,context)}:undefined,
      async update(patch){checkEdit();return manager.update(patch)},
      async saveCard(card){checkEdit();return manager.saveCard(card)},
      async executeTool(step,signal){
        checkEdit();
        await checkPlugin(step.plugin_id,signal);
        const {executeToolStep}=await import('./mission_tools.js');
        checkEdit();
        return executeToolStep({api,step,signal,current:canUpdate,members});
      }
    });
  }catch{
    if(!current())return;
    host.textContent='读取失败，请检查项目或服务状态。';
    host.append(messageButton('重试',()=>useView(view,context)));
  }
}
function closeGuide(){
  disposeGuide?.();
  disposeGuide=null;
  $('#guide-host').replaceChildren();
  $('#guide-workflow').hidden=true;
  $('#guide-workflow').onclick=null;
  $('#guide-modal').close();
}
async function makeGuide(event){
  event.preventDefault();
  const goal=$('#space-goal').value.trim();
  if(!goal)return $('#space-goal').focus();
  const version=panelVersion;
  const modal=$('#guide-modal'),host=$('#guide-host');
  modal.showModal();
  host.textContent='正在核对可用任务…';
  const current=()=>version===panelVersion&&modal.open&&can('viewer');
  const edit=$('#guide-workflow');
  edit.hidden=!spaces||!can('operator');
  edit.textContent=project()?'编辑研判计划 →':'新建项目并编排 →';
  edit.onclick=()=>{
    if(!current()||!spaces)return;
    closeGuide();
    if(project())useView('workflow',goal);
    else spaces.createProject('workflow',goal);
  };
  try{
    const [{mountGuide},data]=await Promise.all([import('./mission_guide.js'),scopeApi('/v1/platform/overview?limit=200')]);
    if(!current())return;
    S.overview=data;
    disposeGuide=mountGuide({host,goal,items:data.recent_jobs||[],space:project(),can,toast,
      navigate(view){closeGuide();useView(view)},
      async openJob(id,view){
        closeGuide();
        try{await openSpaceJob(id,view)}catch{toast('无法打开该任务，请刷新后重试。')}
      },
      prepareAnalysis(question){closeGuide();prepareAnalysis(question)}
    });
  }catch{if(current())host.textContent='未能读取任务，请关闭后重试。'}
}

function useView(view,initialReport,taskId){
  const target=document.getElementById('screen-'+view);
  if(!target?.classList.contains('screen'))return;
  if(['workflow','board'].includes(view)&&(!spaces||!project()&&!can('operator'))){
    useView('command');return;
  }
  if(Object.hasOwn(workPanels,view)&&!workEnabled(view)){useView('command');return}
  const min=workEnabled(view)?'operator':{'review':'reviewer','graph-build':'reviewer','knowledge-review':'reviewer','settings':'admin','users':'admin'}[view];
  if(min&&!can(min)){toast('当前身份无权访问该页面');return}
  if(spaces?.writing){
    rememberView($('.screen.active').id.slice(7));
    toast('项目内容正在保存，请稍后再切换。');
    return;
  }
  if(disposePanel?.canLeave?.()===false){
    rememberView($('.screen.active').id.slice(7));
    return;
  }
  // Resolve pending edits before changing the active job or clearing a chat draft.
  if(taskId)focusTask(taskId);
  if(view!=='upload'&&!S.busy){
    ++engineRequest;
    if(preflightController||S.autoTimer){
      S.uploadRevision++;
      clearPreflight();
      setAnalysisProcess('','预检已暂停','返回材料分析后重新预检');
      S.resumePreflight=true;
    }
  }
  if(view!=='assistant'){
    ++chatVersion;
    chatSession?.pause();
  }
  syncMode(view);
  $$('.screen').forEach(el=>el.classList.toggle('active',el.id==='screen-'+view));
  $$('.nav-link').forEach(el=>el.classList.toggle('active',el.dataset.route===view));
  const labels={registry:'插件中心',collaboration:'协同研判',workflow:'研判编排',board:'研判画布',tools:'工具调用',plugins:'插件算法',live:'实时仿真诊断',command:'项目概览',plan:'任务进程',canvas:'成果工作区',workbench:'事件研判',assistant:'证据问答',upload:'新建分析',report:'决策报告',history:'任务档案',graph:'知识图谱',review:'待复核事项','graph-build':'文献建图','knowledge-review':'知识审核',settings:'模型与引擎',users:'人员与访问'};
  $('#page-label').textContent=labels[view]||'智能工作台';
  rememberView(view);
  workflowShortcut(view);
  if(Object.hasOwn(spacePanels,view))openSpacePanel(view,initialReport);
  setMobileNavigation(false);
  window.scrollTo(0,0);
  if(view==='assistant')renderChat();
  if(view==='command')loadCommand();if(view==='workbench')renderWorkbench();if(view==='upload'){loadDemoCards();loadAnalysisEngines()}if(view==='history')loadHistory();if(view==='graph')loadGraph();if(view==='report')renderReport();
  if(view==='review')loadExpert();if(view==='knowledge-review')loadKnowledgeReview();if(view==='settings')loadSettings();if(view==='users')loadUsers();
  document.title=`${labels[view]} · AstroGraph`;
  return true;
}
function applyTheme(value){
  const preference=['dark','light','system'].includes(value)?value:'dark';
  const effective=preference==='system'?(window.matchMedia?.('(prefers-color-scheme: light)').matches?'light':'dark'):preference;
  document.body.dataset.theme=effective;$('#theme-select').value=preference;
  try{localStorage.setItem('astrograph-mission-theme-v1',preference)}catch{}
}
function applySize(value){const size=['compact','standard','large'].includes(value)?value:'standard';document.body.dataset.size=size;$('#font-select').value=size;try{localStorage.setItem('astrograph-mission-size-v1',size)}catch{}}
function roleLabel(){if(!S.identity)return '需要登录';const mode=S.identity.mode;if(mode==='local'||mode==='disabled')return '本机管理员';if(can('admin'))return '平台管理员';if(can('reviewer')&&!can('admin'))return '领域审核专家';if(can('operator'))return '分析人员';return '只读用户'}
function renderIdentity(){
  const yes=!!S.identity;$('#side-status').textContent=yes?'已连接工作台':'需要登录';$('#connection-light').classList.toggle('connected',yes);
  $('#identity-label').textContent=roleLabel();$('#identity-avatar').textContent=can('admin')?'管':can('operator')?'析':can('viewer')?'访':'?';
  $('#identity-info').textContent=yes?`当前身份：${roleLabel()} · ${S.identity.subject||'当前会话'}`:'请登录平台';
  $('#token-login-area').hidden=!!yes||S.authMode==='accounts';$('#identity-logout').hidden=!S.token;
  $$('[data-min-role]').forEach(el=>el.hidden=!can(el.dataset.minRole)||(el.dataset.accountOnly==='true'&&S.authMode!=='accounts'));
  $('#task-search').disabled=!can('viewer');
  const allowed=['command','registry','collaboration','canvas','plan','workflow','board','workbench','assistant','report','history','graph',...(can('operator')?['upload','tools','plugins','live']:[]),...(can('reviewer')?['review','graph-build','knowledge-review']:[]),...(can('admin')?['settings',...(S.authMode==='accounts'?['users']:[])]:[])];
  const active=$$('.screen').find(x=>x.classList.contains('active'))?.id?.replace('screen-','');
  if(active&&!allowed.includes(active))useView('command');
  if(!yes&&S.token)toast('访问令牌无效或权限不足');
}
function clearPrivateWorkspace(keepSpaces=false){
  closeGuide();
  $('#memory-dialog').close();
  $('#workflow-return').hidden=true;
  $('#workflow-return').replaceChildren();
  $('#space-goal').value='';
  if(!keepSpaces){
    spaces?.dispose();
    spaces=null;
    history.replaceState(null,'',location.href);
  }
  runningId='';
  $('#running-task').hidden=true;
  // Switching accounts must not display the previous account's report or conversation.
  S.openRequest++; // Invalidates any older asynchronous report response across accounts.
  const citation=$('#evidence-detail');if(citation?.open)citation.close();
  S.commandRequest++; // Prevents stale event queues crossing account sessions.
  S.jobId=''; S.report=null;S.snapshot=null; S.overview=null;S.selectedEvent=null; S.expert=null; S.engine=null; S.preflight=null; S.preflightId='';S.analysisEngines=[];S.analysisEngineId='rules';S.analysisEngineLoaded=false;
  clearTaskLists();releasePanel();
  delete $('#tools-host').dataset.selectedTool;
  $('#workbench-job').textContent='未选择事件';
  $('#workbench-context').replaceChildren();
  $('#command-filter').value='attention';
  S.files={diagnosis_results:[],log_reports:[],references:[]};S.uploadRevision++;clearTimeout(S.autoTimer);
  try{localStorage.removeItem('astrograph-mission-job-id')}catch{}
  resetConversation();
  for(const id of ['mission-diagnosis','mission-logs','mission-references','expert-credential','llm-key']){
    const node=$('#'+id);if(node)node.value='';
  }
  const scope=$('#mission-scope');if(scope)scope.value='';
  const start=$('#mission-start');if(start)start.disabled=true;
  const review=$('#review-queue');if(review)review.hidden=true;
  // Never display a previous account's queue, assignments or review details.
  for(const id of ['command-items','history-items','users-list','review-queue-items','review-form-box','knowledge-review-items','workbench-timeline','workbench-evidence','workbench-actions']){
    const node=$('#'+id);if(node)node.replaceChildren();
  }
  for(const id of ['metric-attention','metric-running','metric-done','metric-failed']){const node=$('#'+id);if(node)node.textContent='—'}
  const action=$('#command-action-content');if(action)action.textContent='请先选择事件';
  const next=$('#command-next-content');if(next)next.textContent='请先选择事件';
  resetAnalysisInputs();renderReport();
}
async function refreshIdentity(){
  const previous=S.identity?.subject;
  try{
    const identity=await api('/v1/platform/mission/identity');
    if(previous && (previous!==identity.subject || S.identity?.mode!==identity.mode))clearPrivateWorkspace();
    S.identity=identity;renderIdentity();
    await initSpaces(identity);
    $('#identity-modal').open&&$('#identity-modal').close();
  }catch{
    clearPrivateWorkspace();S.identity=null;renderIdentity();
    if(S.authMode==='accounts'){if(!$('#account-modal').open)$('#account-modal').showModal()}else if(!$('#identity-modal').open)$('#identity-modal').showModal();
  }
}
async function loginToken(){const token=$('#identity-token').value.trim();if(!token)return toast('请输入访问令牌');if(token!==S.token)clearPrivateWorkspace();S.token=token;$('#identity-token').value='';await refreshIdentity();if(S.identity)useView('command')}
async function clearToken(){
  if(S.authMode==='accounts'&&S.token){try{await api('/v1/platform/auth/logout',{method:'POST'})}catch{}}
  clearPrivateWorkspace();S.token='';S.identity=null;try{sessionStorage.removeItem('astrograph-account-session')}catch{}
  renderIdentity();await refreshIdentity();
}
async function accountLogin(event){
  event.preventDefault();const msg=$('#account-message');msg.textContent='正在验证…';
  try{
    const username=$('#account-name').value.trim(),password=$('#account-pass').value;
    if(S.accountInit){
      await api('/v1/platform/auth/bootstrap',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({username,password,display_name:$('#account-display').value.trim(),setup_secret:$('#account-setup-key').value})});
      S.accountInit=false;
      $('#account-modal-title').textContent='登录 AstroGraph';
      $('#account-submit').textContent='登录';
      $('#account-display-box').hidden=true;
      $('#account-setup-box').hidden=true;
    }
    const data=await api('/v1/platform/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({username,password})});
    clearPrivateWorkspace();S.token=data.token;try{sessionStorage.setItem('astrograph-account-session',S.token)}catch{}
    $('#account-pass').value='';$('#account-setup-key').value='';await refreshIdentity();
    if(S.identity){if($('#account-modal').open)$('#account-modal').close();useView('command');toast('登录成功')}else throw Error('未能读取登录身份');
  }catch(e){msg.textContent='登录失败：'+e.message}
}
async function openServiceStatus(){
  $('#service-modal').showModal();$('#service-details').textContent='正在读取…';
  try{const data=await api('/v1/platform/mission/services');renderServiceData(data)}
  catch(e){$('#service-details').textContent='连接失败：'+e.message}
}
function renderServiceData(data){
  const m=data.llm||{},labels={NOT_PROBED:'尚未检测',NOT_CONFIGURED:'未配置',AVAILABLE:'连接正常',DEGRADED:'连接受限',FAILED:'探测失败'};
  $('#service-details').innerHTML=`<div class="service-row"><span>LLM 状态</span><strong>${html(labels[m.status]||m.status||'未知')}</strong></div>
    <div class="service-row"><span>模型名称</span><strong>${html(m.model||'未设置')}</strong></div>
    <div class="service-row"><span>服务类型</span><strong>${html(m.provider||'—')}</strong></div>
    <div class="service-row"><span>最近探测</span><strong>${html(m.time||'从未检测')}</strong></div>
    ${m.reason?`<div class="service-row"><span>异常说明</span><strong>${html(m.reason)}</strong></div>`:''}`;
  $('#side-status').textContent=m.status==='AVAILABLE'?'服务正常':'服务 · '+(labels[m.status]||'待检测');$('#service-status-open').classList.toggle('attention',m.status!=='AVAILABLE');
}
async function probeServices(){const btn=$('#service-probe');if(!can('admin'))return;btn.disabled=true;
  try{const data=await api('/v1/platform/mission/services/probe',{method:'POST'});renderServiceData(data);toast('探测已完成')}
  catch(e){$('#service-details').textContent='探测失败：'+e.message}finally{btn.disabled=false}}
async function loadUsers(){
  if(!can('admin'))return;
  const host=$('#users-list');host.textContent='正在加载用户…';
  try{const data=await api('/v1/platform/accounts');const roles={viewer:'只读用户',operator:'分析人员',reviewer:'领域审核专家',admin:'平台管理员'};
    host.innerHTML=(data.users||[]).map(u=>`<div class="user-row" data-user-row="${Number(u.id)}"><div><strong>${html(u.display_name||u.username)}</strong><p>${html(u.username)} · ${html(u.active?'正常':'已停用')}</p></div><select aria-label="${html(u.username)}的角色" data-user-role="${Number(u.id)}">${Object.entries(roles).map(([role,label])=>`<option value="${role}" ${role===u.role?'selected':''}>${label}</option>`).join('')}</select><button type="button" class="btn" data-user-save="${Number(u.id)}">保存角色</button><button type="button" class="btn" data-user-toggle="${Number(u.id)}" data-active="${u.active?'1':'0'}">${u.active?'停用':'启用'}</button><button type="button" class="btn" data-user-password="${Number(u.id)}">重置密码</button></div>`).join('')||'<div class="empty">无用户</div>';
    $$('[data-user-save]').forEach(b=>b.onclick=()=>modifyUser(Number(b.dataset.userSave),{role:$(`[data-user-role="${b.dataset.userSave}"]`).value}));
    $$('[data-user-toggle]').forEach(b=>b.onclick=()=>{const active=b.dataset.active!=='1';if(confirm(`确定${active?'启用':'停用'}该账号？`))modifyUser(Number(b.dataset.userToggle),{active})});
    $$('[data-user-password]').forEach(b=>b.onclick=()=>{const password=prompt('输入至少12位的新密码（账号现有会话将失效）');if(password)modifyUser(Number(b.dataset.userPassword),{password})});
  }catch(e){host.textContent='读取失败：'+e.message}
}
async function modifyUser(id,payload){try{await api(`/v1/platform/accounts/${id}`,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});toast('用户信息已更新');await loadUsers()}catch(e){toast('操作失败：'+e.message)}}
async function createUser(event){event.preventDefault();try{
  const payload={username:$('#new-user-name').value.trim(),display_name:$('#new-user-display').value.trim(),role:$('#new-user-role').value,password:$('#new-user-password').value};
  await api('/v1/platform/accounts',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  $('#users-message').textContent='账号创建成功';$('#new-user-password').value='';await loadUsers();
}catch(e){$('#users-message').textContent='创建失败：'+e.message}}
async function loadKnowledgeReview(){
  if(!can('reviewer'))return;
  const box=$('#knowledge-review-items');box.textContent='正在加载审核候选…';
  try{const data=await api('/v1/platform/material-knowledge/pending?limit=50');const k=S.knowledgeTab;
    const items=k==='graph'?data.graph_proposals:k==='documents'?data.documents:data.cases;
    box.innerHTML=(items||[]).map((item,i)=>{const id=String(item.proposal_id||item.document_id||item.case_id||item.id||'');
      return `<form class="knowledge-card" data-review-id="${html(id)}"><h3>${html(item.title||item.name||item.fault_id||item.subject_name||id)}</h3><div class="knowledge-detail">${html(item.evidence_quote||item.source_summary_zh||item.source_locator||item.filename||'请对照原始材料核验')}</div><div class="field"><label>独立核验依据</label><input name="source" placeholder="原文页码、工单或正式规程编号" minlength="3" required></div><div class="knowledge-actions"><button type="submit" class="btn primary" name="decision" value="CONFIRM">审核通过</button><button type="submit" class="btn" name="decision" value="REJECT">驳回候选</button></div></form>`;
    }).join('')||'<div class="empty">暂无待审核条目。</div>';
    $$('[data-review-id]').forEach(f=>f.addEventListener('submit',async e=>{
      e.preventDefault();const id=f.dataset.reviewId,btn=e.submitter,decision=btn?.value||'REJECT';
      const source=f.querySelector('[name="source"]').value.trim();if(source.length<3)return toast('请填写原始依据');
      const base=k==='graph'?`graph/${qs(id)}`:k==='documents'?`documents/${qs(id)}`:`cases/${qs(id)}`;
      const body={decision,truth_source_ref:source,expected_snapshot:data.snapshot};
      if(k==='cases')body.verified_fault_id=String((items||[]).find(x=>x.case_id===id)?.fault_id||'')||null;
      const tail=k==='cases'?'/decision':'/decision';
      try{await api(`/v1/platform/material-knowledge/${base}${tail}`,{method:'POST',expertWrite:true,headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});toast('审核记录已保存');await loadKnowledgeReview()}
      catch(err){toast('审核失败：'+err.message)}
    }));
  }catch(e){box.textContent='审核队列不可用：'+e.message}
}

function renderAnalysisEngines(){
  const host=$('#analysis-engine-options'),label=$('#analysis-engine-label');if(!host||!label)return;
  const selected=S.analysisEngines.find(x=>x.engine_id===S.analysisEngineId)||S.analysisEngines.find(x=>x.available)||{engine_id:'rules',name:'规则引擎',kind:'rules'};
  S.analysisEngineId=selected.engine_id;label.textContent=selected.name||selected.model||'规则引擎';
  host.innerHTML=S.analysisEngines.map(item=>`<button type="button" class="analysis-engine-option" role="option" data-analysis-engine="${html(item.engine_id)}" aria-selected="${item.engine_id===S.analysisEngineId?'true':'false'}" ${item.available?'':'disabled'}><span class="engine-kind-mark">${item.kind==='llm'?'AI':'R'}</span><span><strong>${html(item.name||item.model||'分析引擎')}</strong><small>${html(item.description||'')}</small></span><span class="engine-selected-mark">${item.engine_id===S.analysisEngineId?'已选':''}</span></button>`).join('')||'<div class="engine-menu-state">当前没有可用处理引擎</div>';
  $$('[data-analysis-engine]').forEach(button=>button.onclick=()=>selectAnalysisEngine(button.dataset.analysisEngine));
}
let engineRequest = 0;
let preflightController = null;
const materialLabels = {diagnosis_results:'诊断结果',log_reports:'运行日志',references:'参考资料'};
const materialRoles = Object.keys(materialLabels);

function closeEngineMenu(){
  $('#analysis-engine-menu').hidden=true;
  $('#analysis-engine-toggle').setAttribute('aria-expanded','false');
}
function selectAnalysisEngine(engineId){
  const engine=S.analysisEngines.find(x=>x.engine_id===engineId&&x.available);
  if(!engine||S.busy)return;
  if(S.analysisEngineId!==engineId){
    S.analysisEngineId=engineId;
    S.uploadRevision++;
    refreshAnalysisDraft();
  }
  renderAnalysisEngines();
  closeEngineMenu();
  $('#analysis-engine-toggle').focus();
}
async function loadAnalysisEngines(){
  if(S.busy)return;
  const request=++engineRequest;
  const host=$('#analysis-engine-options');
  host.innerHTML='<div class="engine-menu-state">正在读取可用引擎…</div>';
  const previous=S.analysisEngineId;
  const initial=!S.analysisEngineLoaded;
  try{
    const data=await api('/v1/platform/analysis-engines');
    if(request!==engineRequest||S.busy)return;
    S.analysisEngines=(data.engines||[]).filter(x=>x.available);
    if(!S.analysisEngineLoaded||!S.analysisEngines.some(x=>x.engine_id===previous)){
      S.analysisEngineId=data.default_engine_id||'rules';
    }
  }catch{
    if(request!==engineRequest||S.busy)return;
    S.analysisEngines=[{engine_id:'rules',kind:'rules',name:'规则引擎',description:'模型列表暂不可用，仅使用确定性证据规则',available:true}];
    S.analysisEngineId='rules';
    toast('未能读取模型列表，当前仅可使用规则引擎');
  }
  S.analysisEngineLoaded=true;
  renderAnalysisEngines();
  if(previous!==S.analysisEngineId||initial||S.resumePreflight){
    S.resumePreflight=false;
    S.uploadRevision++;
    refreshAnalysisDraft();
  }
}
function getRoleFiles(role){return S.files[role]||[]}
function clearPreflight(){
  clearTimeout(S.autoTimer);S.autoTimer=null;
  preflightController?.abort();
  preflightController=null;
  S.preflight=null;
  S.preflightId='';$('#mission-start').disabled=true;
  $('#mission-preflight').disabled=false;
  $('#preflight-results').replaceChildren();
}
function resetAnalysisInputs(){
  engineRequest++;S.resumePreflight=false;
  clearPreflight();
  closeEngineMenu();
  renderAnalysisEngines();
  $('#mission-task').value=$('#mission-task').defaultValue;
  $('#mission-progress').hidden=true;
  $('#analysis-thinking-body').hidden=true;
  $('#analysis-thinking-toggle').setAttribute('aria-expanded','false');
  setAnalysisLocked(false);
  renderFileSummary();
}
function refreshAnalysisDraft(){
  const expired=!!(S.preflightId||preflightController);
  clearPreflight();
  renderFileSummary();
  if(!materialRoles.every(role=>getRoleFiles(role).length)||!can('operator'))return;
  if(!S.analysisEngineLoaded){
    setAnalysisProcess('working','读取处理引擎','获取可用引擎后自动预检');
    return;
  }
  setUploadMessage('将使用当前问题、材料和处理引擎重新检查。');
  setAnalysisProcess('working',expired?'上次预检已失效':'材料已齐','即将自动预检');
  S.autoTimer=setTimeout(preflight,650);
}
function setAnalysisProcess(mode,title,summary){
  const box=$('#analysis-process');if(!box)return;
  box.classList.remove('is-ready','is-working','is-error');if(mode)box.classList.add('is-'+mode);
  if(title)$('#analysis-process-title').textContent=title;if(summary)$('#analysis-process-summary').textContent=summary;
  if(mode==='working'||mode==='error'){$('#analysis-thinking-body').hidden=false;$('#analysis-thinking-toggle').setAttribute('aria-expanded','true')}
}
function renderAttachmentTray(){
  const chips=[];
  for(const role of materialRoles){
    const files=getRoleFiles(role);
    const target=$(`[data-upload-role="${role}"]`);
    target.classList.toggle('has-files',files.length>0);
    target.querySelector('b').textContent=files.length?`${files.length} 份`:'＋';
    files.forEach((file,index)=>{
      chips.push(`<span class="attachment-chip"><b>${materialLabels[role]}</b>
        <span title="${html(file.name)}">${html(file.name)}</span>
        <button type="button" data-remove-role="${role}" data-index="${index}"
          aria-label="移除${materialLabels[role]} ${html(file.name)}">×</button></span>`);
    });
  }
  $('#attachment-tray').innerHTML=chips.join('');
}
function setFiles(role,files){
  if(S.busy)return;
  S.uploadRevision++;S.files[role]=files;
  refreshAnalysisDraft();
}
function bindAnalysisInputs(){
  const task=$('#mission-task');
  const templates={
    cause:task.defaultValue,
    timeline:'请按时间对齐遥测变化、告警和操作日志，说明各异常的先后关系，并标明时间无法对齐的部分。',
    conflict:'请逐项核对诊断结果与日志、参考资料，列出支持和矛盾的证据，标注原文出处，并说明哪些判断尚无法确认。',
    gaps:'请区分现有证据能够支持的结论和待验证的假设，按优先级列出还需补充的遥测参数、时间范围和参考资料。'
  };
  for(const button of $$('[data-task-template]')){
    const prompt=templates[button.dataset.taskTemplate];
    button.title=prompt;
    button.onclick=()=>{
      const current=task.value;
      // Only replace an untouched template. Never truncate or overwrite an edited question.
      const text=Object.values(templates).includes(current)||!current.trim()?prompt:
        current.split('\n').includes(prompt)?current:current+'\n'+prompt;
      if(text.length>task.maxLength)return toast('加入模板将超过问题长度限制，请先缩短问题。');
      if(text!==current){
        task.value=text;
        task.dispatchEvent(new Event('input'));
      }
      task.focus();
    };
  }
  for(const target of $$('[data-upload-role]')){
    const role=target.dataset.uploadRole;
    const picker=document.getElementById(target.getAttribute('aria-controls'));
    const append=files=>{
      if(files?.length)setFiles(role,[...getRoleFiles(role),...files]);
    };
    picker.onchange=()=>{append(picker.files);picker.value=''};
    target.onclick=()=>picker.click();
    target.ondragover=event=>{
      event.preventDefault();
      target.classList.add('is-dragging');
    };
    target.ondragleave=event=>{
      if(!target.contains(event.relatedTarget))target.classList.remove('is-dragging');
    };
    target.ondrop=event=>{
      event.preventDefault();
      target.classList.remove('is-dragging');
      append(event.dataTransfer.files);
    };
  }
  $('#attachment-tray').onclick=event=>{
    const button=event.target.closest('[data-remove-role]');
    if(!button)return;
    const role=button.dataset.removeRole;
    setFiles(role,getRoleFiles(role).filter((_,i)=>i!==Number(button.dataset.index)));
    $(`[data-upload-role="${role}"]`).focus();
  };
  for(const id of ['mission-task','mission-scope'])$('#'+id).addEventListener('input',()=>{
    if(S.busy)return;
    S.uploadRevision++;
    refreshAnalysisDraft();
  });
  renderFileSummary();
}
function renderFileSummary(){
  const targetIds={diagnosis_results:'diagnosis-summary',log_reports:'logs-summary',references:'references-summary'};
  for(const [role,target] of Object.entries(targetIds)){
    $('#'+target).textContent=getRoleFiles(role).map(file=>file.name).join('、')||'尚未选择';
  }
  $('#upload-file-count').textContent=fileList().length;
  renderAttachmentTray();
  const missing=materialRoles.filter(role=>!getRoleFiles(role).length).map(role=>materialLabels[role]);
  const step=missing.length?1:S.preflight?.can_start?3:2;
  for(const item of $$('[data-upload-step]')){
    item.classList.toggle('active',Number(item.dataset.uploadStep)===step);
    item.classList.toggle('done',Number(item.dataset.uploadStep)<step);
  }
  if(missing.length){
    const note='还需添加'+missing.join('、');
    setUploadMessage(note);
    setAnalysisProcess('','等待材料',note);
  }
}
async function fetchDemos(){
  if(S.demos)return S.demos;
  const obj=await api(document.body.dataset.static?'./mission_demo_cases.json':'/platform/mission/assets/mission_demo_cases.json');
  S.demos=obj.cases||[];return S.demos;
}
async function loadDemoCards(){
  const el=$('#demo-cards');if(!el)return;
  const friendly={TC01:'反作用轮电流和温度同时升高，想确认是否存在摩擦异常',TC02:'加载时电池电压下降，想排查电池内阻是否增大',TC04:'推进系统出现陌生故障提示，想判断现有材料是否足够',TC06:'姿态与通信同时异常，想确认两者是否有关联'};
  try{const demos=await fetchDemos();el.innerHTML=demos.slice(0,2).map(c=>`<button type="button" class="demo-card" data-demo-inline="${html(c.id)}"><span>${html(friendly[c.id]||c.title)}</span><em>使用这个示例 →</em></button>`).join('');
    $$('[data-demo-inline]').forEach(b=>b.onclick=()=>{const c=demos.find(d=>d.id===b.dataset.demoInline);selectDemo(c)});
  }catch(e){el.innerHTML=`<button type="button" class="btn" id="demo-cards-retry">案例加载失败，点击重试</button>`;$('#demo-cards-retry').onclick=loadDemoCards;}
}
async function loadDemos(){try{const demos=await fetchDemos();$('#demo-list').innerHTML=demos.map(c=>`<button type="button" class="history-item" data-demo-case="${html(c.id)}"><strong>${html(c.id)} · ${html(c.title)}</strong><span>选择案例</span></button>`).join('');$$('[data-demo-case]').forEach(b=>b.onclick=()=>selectDemo(demos.find(c=>c.id===b.dataset.demoCase)))}catch(e){$('#demo-list').textContent='无法加载演示材料：'+e.message}}
function selectDemo(c){
  if(!c||!can('operator')||S.busy)return;
  const task=$('#mission-task');
  if((fileList().length||$('#mission-scope').value||task.value!==task.defaultValue)&&
     !window.confirm('载入示例将替换当前问题、设备名称和材料。要继续吗？'))return;
  if(!$('#screen-upload').classList.contains('active'))useView('upload');
  const prompts={TC01:'反作用轮最近出现电流升高、绕组温度上升，但控制指令没有明显变化。请结合这些材料判断最值得排查的原因，告诉我现有证据够不够，以及下一步应该先检查什么。',TC02:'电池在负载升高时出现明显压降，卸载后又恢复。请判断是否可能与电池内阻增大有关，并说明还需要排除哪些情况。',TC04:'推进系统出现了一个资料库里没有的故障提示。请判断现有日志和资料能支持到什么程度，不要在证据不足时给出确定结论。',TC06:'姿态与通信分系统在接近的时间段都出现异常。请分别分析两个现象，并判断现有材料能否证明它们之间存在因果关系。'};
  for(const role of materialRoles){
    S.files[role]=(c.files?.[role]||[]).map(f=>new File([f.content],f.name,{type:'text/plain'}));
  }
  task.value=prompts[c.id]||task.defaultValue;
  $('#mission-scope').value=c.equipment_scope||'';
  if($('#demo-modal').open)$('#demo-modal').close();
  S.uploadRevision++;
  refreshAnalysisDraft();
  toast('已载入合成案例');
}
function fileList(){
  return materialRoles.flatMap(role=>getRoleFiles(role).map(file=>({role,file})));
}
function validUploads(){
  if(!can('operator'))throw new Error('当前身份没有新建任务权限');
  const files=fileList();
  const missing=materialRoles.filter(role=>!getRoleFiles(role).length).map(role=>materialLabels[role]);
  if(missing.length)throw new Error('还需添加'+missing.join('、'));
  if(files.length>30)throw new Error('一次最多上传 30 份材料');
  const suffix={diagnosis_results:/\.(json|csv|txt|md|pdf|docx)$/i,log_reports:/\.(log|json|csv|txt|md|pdf|docx)$/i,references:/\.(txt|md|pdf|docx)$/i};
  for(const {role,file} of files){if(!suffix[role].test(file.name))throw new Error(materialLabels[role]+'不支持该格式，请移除或重新选择文件：'+file.name);if(file.size>32*1024*1024)throw new Error('文件大于 32 MiB：'+file.name)}
  if(files.reduce((s,item)=>s+item.file.size,0)>90*1024*1024)throw new Error('单次任务材料总量不得超过 90 MiB');
  return files;
}
function safeName(name){return name.normalize('NFKC').replace(/[\\/\x00-\x1F]/g,'_').slice(0,160)}
function mappedFiles(files){
  const entries=[],used=new Set(['analysis_input.json']);
  for(const {role,file} of files){let name=safeName(file.name);if(!name||name==='.'||name==='..')throw new Error('无效的上传文件名');const dot=name.lastIndexOf('.');const base=dot>0?name.slice(0,dot):name,ext=dot>0?name.slice(dot):'';let num=0;while(used.has(name.toLowerCase()))name=`${base.slice(0,125)}_${++num}${ext}`;used.add(name.toLowerCase());entries.push({role,file,name})}
  return entries;
}
function setUploadMessage(msg){$('#upload-state').textContent=msg}
async function preflight(){
  if(S.busy||preflightController||!$('#screen-upload').classList.contains('active'))return;
  if(!S.analysisEngineLoaded)return toast('正在读取处理引擎，请稍候');
  clearPreflight();
  const revision=S.uploadRevision;
  const controller=new AbortController();
  preflightController=controller;
  const request=async (path,options)=>{
    const response=await api(path,{...options,signal:controller.signal});
    // Some embedded transports don't implement fetch cancellation.
    controller.signal.throwIfAborted();
    return response;
  };
  $('#mission-preflight').disabled=true;
  try{
    const files=mappedFiles(validUploads());
    const scope=$('#mission-scope').value.trim();
    const task=$('#mission-task').value.trim()||'分析故障原因与处置建议';
    setAnalysisProcess('working','上传材料','正在创建本次预检任务');
    const job=await request('/v1/platform/jobs',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({task,work_mode:'normal',analysis_engine_id:S.analysisEngineId||'rules'})
    });
    const path='/v1/platform/jobs/'+qs(job.job_id);
    const manifest={schema_version:'astrograph-result-log-review.v1',diagnosis_results:[],log_reports:[],references:[]};
    if(scope)manifest.equipment_scope=scope;
    for(const [index,item] of files.entries()){
      setUploadMessage(`正在上传 ${index+1}/${files.length} · ${item.name}`);
      await request(path+'/files/'+qs(item.name),{method:'PUT',body:item.file});
      manifest[item.role].push(item.name);
    }
    setAnalysisProcess('working','预检材料','核对文件格式与内容');
    await request(path+'/files/analysis_input.json',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(manifest)});
    const check=await request(path+'/preflight',{method:'POST'});
    if(S.uploadRevision!==revision)return;
    S.preflight=check;
    S.preflightId=job.job_id;
    $('#preflight-results').textContent=check.can_start?'输入预检通过':'输入预检未通过';
    const problem=check.blockers||check.issues||check.errors||check.reason;
    setUploadMessage(check.can_start?`共 ${files.length} 份材料，使用${$('#analysis-engine-label').textContent}。`:
      (Array.isArray(problem)?problem.map(x=>x.message||x).join('；'):String(problem||'请检查材料后重试。')));
    setAnalysisProcess(check.can_start?'ready':'error',check.can_start?'材料已就绪':'需要补充材料',
      check.can_start?'点击“开始分析”生成报告':'请根据提示修改后重新检查');
    $('#mission-start').disabled=!check.can_start;
    // The active report keeps its own job ID until a completed report is opened.
    renderFileSummary();
  }catch(error){
    if(controller.signal.aborted||S.uploadRevision!==revision)return;
    setUploadMessage(error.message);
    setAnalysisProcess('error','预检未完成','检查材料后重试');
    toast('预检未完成，请查看下方提示');
  }finally{
    if(preflightController===controller){
      preflightController=null;
      $('#mission-preflight').disabled=false;
    }
  }
}
function setAnalysisLocked(locked){
  S.busy=locked;
  $('.analysis-composer-panel').inert=locked;
  $('#inline-demo-cases').inert=locked;
}
function remember(id){S.jobId=id;rememberView();try{if(!project()&&['local','disabled'].includes(S.identity?.mode))localStorage.setItem('astrograph-mission-job-id',id);else localStorage.removeItem('astrograph-mission-job-id')}catch{}}
async function startJob(){
  if(S.busy||!can('operator')||!$('#screen-upload').classList.contains('active')||!S.preflight?.can_start||!S.preflightId)return;
  const revision=S.uploadRevision;
  const id=S.preflightId;
  S.preflightId='';
  setAnalysisLocked(true);
  $('#mission-start').disabled=true;
  $('#mission-progress').hidden=false;
  $('#mission-progress-inner').style.width='12%';
  try{
    setAnalysisProcess('working','正在开始分析','系统将按证据强弱逐步形成判断');
    if(project())await spaces.attach(id);
    if(S.uploadRevision!==revision)return;
    await api(`/v1/platform/jobs/${qs(id)}/start`,{method:'POST'});
    if(S.uploadRevision!==revision)return;
    runningId=id;
    $('#running-task').hidden=false;
    const stagePct={QUEUED:18,EXPANDING_INPUTS:30,CLASSIFYING_ARTIFACT:42,MATERIAL_KNOWLEDGE_FUSION:64,POST_DIAGNOSIS_KNOWLEDGE:81,REPORTING:95,COMPLETED:100};
    const stageText={QUEUED:['分析任务已排队','马上开始读取材料'],EXPANDING_INPUTS:['正在阅读全部材料','把文件内容整理成可核对的证据'],CLASSIFYING_ARTIFACT:['正在识别异常线索','区分诊断判断、运行现象和参考依据'],MATERIAL_KNOWLEDGE_FUSION:['正在交叉核对证据','比较日志、诊断结果与参考资料是否一致'],POST_DIAGNOSIS_KNOWLEDGE:['正在判断证据边界','确认哪些结论有依据、哪些仍需人工核查'],REPORTING:['正在整理分析结果','用通俗语言汇总结论、风险和下一步'],COMPLETED:['分析完成','正在打开结果']};
    let completed=false;for(let tries=0;tries<900;tries++){
      if(S.uploadRevision!==revision)return;
      const status=await api(`/v1/platform/jobs/${qs(id)}`);
      if(S.uploadRevision!==revision)return;
      const spoken=stageText[status.stage]||['正在分析','正在处理当前材料'];setAnalysisProcess('working',spoken[0],spoken[1]);setUploadMessage(spoken[1]);
      $('#mission-progress-inner').style.width=`${stagePct[status.stage]||75}%`;
      if(status.status==='SUCCEEDED'){
        $$('[data-upload-step]').forEach(step=>{
          step.classList.remove('active');
          step.classList.add('done');
        });
        setAnalysisProcess('ready','分析完成','可在任务档案中查看报告');
        setUploadMessage('若需再次分析，请调整问题或材料，或点击“重新检查”。');
        if($('#screen-upload').classList.contains('active'))await openJob(id,'report',()=>$('#screen-upload').classList.contains('active'));
        if(S.uploadRevision===revision)toast('分析结果已生成');
        completed=true;
        break;
      }
      if(status.status==='FAILED')throw new Error(status.error?.message||'后端任务失败');
      await new Promise(resolve=>setTimeout(resolve,900));
    }
    if(!completed)throw new Error('任务等待超时，请到任务记录查询最新状态');
  }catch(error){
    if(S.uploadRevision!==revision)return;
    setUploadMessage(error.message);
    setAnalysisProcess('error','分析未完成','请到任务档案查看状态，或重新检查材料');
    toast('分析没有完成');
  }finally{
    if(S.uploadRevision===revision){
      runningId='';
      $('#running-task').hidden=true;
      setAnalysisLocked(false);
      $('#mission-progress').hidden=true;
    }
  }
}
async function openJob(id,destination='report',current=()=>true,requested=null,checkedWindows=null){
  if(!inProject(id))throw new Error('请先在项目中关联该任务');
  const request=++S.openRequest,originView=panelVersion;
  const currentView=()=>current()&&(!['assistant','report'].includes(destination)||panelVersion===originView);
  const report=await api(`/v1/platform/jobs/${qs(id)}/report`);
  // A slow response must never replace the event or the account selected afterward.
  if(request!==S.openRequest||!currentView())return null;
  if(report?.job_id!==id)throw new Error('报告编号与所选任务不一致');
  const valid=()=>request===S.openRequest&&currentView();
  let snapshot=null;
  if(report.artifact_kind==='R21_NATIVE_SNAPSHOT'){
    if(!workEnabled('plugins'))throw new Error('请在已接入诊断服务的工作台中打开该窗口');
    const {loadWindow,compareWindows}=await import('./mission_windows.js');
    if(!valid())return null;
    // Chat consumes the same validated live snapshots that the operator just selected.
    // Only their digest and index can enter history. Refresh always fetches a fresh copy.
    snapshot=checkedWindows?.[0]||await loadWindow({api,jobId:id,current:valid,requested});
    if(!valid())return null;
    if(checkedWindows&&(snapshot.jobId!==id||snapshot.sha!==requested.sha||snapshot.index!==requested.index)){
      throw Error('本窗与所选任务不一致');
    }
    const reference=checkedWindows?.[1];
    if(reference){
      if(!inProject(reference.jobId))throw Error('参考窗不在当前项目');
      snapshot.comparison=compareWindows(snapshot,reference);
      snapshot.reference={jobId:reference.jobId,index:reference.index,sha:reference.sha};
    }
  }else if(requested)throw new Error('该任务没有绑定的诊断窗口');
  if(['assistant','report'].includes(destination)&&spaces?.writing)throw Error('项目正在保存，请稍后重试');
  if(['assistant','report'].includes(destination)&&disposePanel?.canLeave?.()===false)return null;
  if(['assistant','report'].includes(destination)&&disposePanel?.canLeave)releasePanel();
  const changedEvidence=chatSession && JSON.stringify(findings())!==JSON.stringify(report.analysis?.result_log_review?.evidence||[]);
  if(S.report?.job_id!==id||snapshot?.sha!==S.snapshot?.sha||snapshot?.reference?.sha!==S.snapshot?.reference?.sha||changedEvidence)resetConversation();
  S.snapshot=snapshot;
  S.report=report;remember(id);S.selectedEvent=id;S.reportTab='conclusion';
  $$('[data-report-tab]').forEach(b=>b.classList.toggle('active',b.dataset.reportTab==='conclusion'));
  renderReport();renderWorkbench();renderChat();
  // Event queue already navigated synchronously. Do not pull users back if they left the workbench.
  if(destination==='report'||destination==='assistant')useView(destination);
  return report;
}
function focusTask(id){
  ++S.openRequest;
  if(S.report?.job_id!==id){S.report=null;S.snapshot=null;resetConversation()}
  S.selectedEvent=id;remember(id);renderReport();renderWorkbench();
}
function enterEvent(item){
  if(!item?.job_id||!inProject(item.job_id))return;
  const id=item.job_id;
  if(!useView('workbench',null,id))return;
  if(item.status!=='SUCCEEDED')return; // Failed/queued/running jobs still have a workbench.
  $('#workbench-evidence').innerHTML='<div class="loading-event" role="status">正在读取该事件的分析报告…</div>';
  openJob(id,'workbench').catch(err=>{
    if(S.selectedEvent!==id)return;
    const panel=$('#workbench-evidence');
    panel.innerHTML=`<div class="event-error" role="alert"><strong>无法加载此事件的报告</strong><p>${html(err.message)}</p><button type="button" class="btn" id="event-retry">重新加载报告</button></div>`;
    $('#event-retry').onclick=()=>enterEvent(item);
  });
}
// Highlight only literal diagnostic cues and observed key/value tokens from the source quote.
// Never calculate abnormal thresholds, infer a root cause or treat a highlight as verification.
function emphasizeEvidence(raw){
 const value=String(raw||'').slice(0,900);
 const pattern=/(\b(?:ERROR|WARN|WARNING|CRITICAL|FAIL(?:ED)?|ALARM)\b|[A-Za-z][A-Za-z0-9_.-]{0,46}[A-Za-z_][A-Za-z0-9_.-]{0,12}\s*[:=]\s*[-+]?(?:\d+(?:\.\d+)?)(?:\s*(?:°C|degC|mA|A|V|rpm|Hz|%))?|(?:异常|告警|升高|上升|超限|欠压|过压|失锁|饱和|泄漏|下降))/gi;
 let cursor=0,output='';
 for(const match of value.matchAll(pattern)){
   if(match.index<cursor)continue;
   output+=html(value.slice(cursor,match.index));
   output+='<mark class="evidence-spot">'+html(match[0])+'</mark>';
   cursor=match.index+match[0].length;
 }
 return output+html(value.slice(cursor));
}
function inspectEvidence(index){
 const e=findings()[index];if(!e)return;
 showCitationSource(e,'证据原文定位');
}
function citationSource(id){
 const analysis=S.report?.analysis||{},knowledge=analysis.knowledge_enrichment||{};
 const evidence=(analysis.result_log_review?.evidence||[]).find(item=>item.evidence_id===id);
 if(evidence)return evidence;
 const uploaded=(knowledge.local_retrieval?.hits||[]).find(item=>item.knowledge_id===id);
 if(uploaded)return {evidence_id:id,role:'uploaded_reference',filename:uploaded.filename,locator:(uploaded.source_locators||[]).join('、')||uploaded.section_path?.join(' / '),sha256:uploaded.source_sha256,excerpt:uploaded.quote};
 const literature=(knowledge.paperseek?.documents||[]).find(item=>item.document_id===id);
 if(literature)return {evidence_id:id,role:'public_literature',filename:literature.title||literature.document_id,locator:literature.url||'文献检索结果',excerpt:literature.text||literature.abstract||''};
 const ontology=(knowledge.anything2ontology?.review_material||[]).find(item=>item.ontology_id===id);
 if(ontology)return {evidence_id:id,role:'ontology_candidate',filename:ontology.filename||ontology.source_id||id,locator:ontology.locator||'待审核候选',excerpt:ontology.quote||''};
 for(const candidate of analysis.material_reasoning?.candidates||[]){
   const log=(candidate.log_evidence_matrix?.events||[]).find(item=>item.evidence_id===id);
   if(log)return log;
   const reference=(candidate.reference_retrieval?.hits||[]).find(item=>item.knowledge_id===id);
   if(reference)return {evidence_id:id,role:reference.knowledge_validation_status==='EXPERT_APPROVED_HISTORICAL_REFERENCE'?'approved_reference':'uploaded_reference',filename:reference.filename,locator:(reference.source_locators||[]).join('、')||reference.section_path?.join(' / '),sha256:reference.source_sha256,excerpt:reference.quote};
   const path=(candidate.graph_evidence_paths||[]).find(item=>item.graph_path_id===id);
   if(path)return {evidence_id:id,role:'graph_association',filename:path.knowledge_version||'已审核图谱',locator:path.relation_type||'',excerpt:`${path.fault_id||''} → ${path.evidence_label||path.evidence_definition_id||''}`};
   const historical=(candidate.historical_confirmed_cases?.hits||[]).find(item=>item.case_id===id);
   if(historical)return {evidence_id:id,role:'confirmed_case',filename:historical.case_id,locator:historical.truth_source_ref,excerpt:`${historical.relation_status==='PRIOR_UPSTREAM_MISCLASSIFICATION'?'历史反例／上游误判':'历史已审结论'}：${historical.verified_fault_id||'未记录'}；适用范围：${historical.equipment_scope||'待核对'}`};
 }
 return null;
}
function citationDisplay(id,source){
 if(['uploaded_reference','approved_reference'].includes(source?.role))return [source.filename,source.locator].filter(Boolean).join(' · ')||'参考资料';
 if(source?.role==='public_literature')return source.filename||'公开文献';
 if(source?.role==='graph_association')return '图谱路径';
 if(source?.role==='confirmed_case')return '历史案例 '+id;
 return id.length>28?id.slice(0,18)+'…':id;
}
const gapNames={NO_APPROVED_MODEL_KG:'缺少同型号已审图谱',MISSING_INDEPENDENT_SYMPTOM_OBSERVATION:'缺少独立日志佐证',LOG_CONTRADICTION_REQUIRES_REVIEW:'日志中存在反证',PUBLIC_SEED_REQUIRES_MODEL_SPECIFIC_REVIEW:'公开图谱尚需型号级审核',CONFLICTED_NEGATED_CONDITIONAL_OR_REVERSE_PATH:'图谱存在争议或不能正向推断的路径',INVALID_APPROVED_RELATION_PROVENANCE:'已审关系的来源不完整'};
const citationRoles={diagnosis_results:'诊断结果',log_reports:'运行日志',references:'参考资料',uploaded_reference:'本次上传资料（未经型号级审核）',approved_reference:'历史已审核参考资料',public_literature:'公开文献',ontology_candidate:'待审核知识候选',graph_association:'已审图谱关联',confirmed_case:'历史核验案例'};
function showCitationSource(e,title){
 const sourceLabel=e.role==='graph_association'?'知识版本':e.role==='confirmed_case'?'案例记录':'来源文件';
 const locatorLabel=e.role==='graph_association'?'关系类型':e.role==='confirmed_case'?'独立核验来源':e.role==='public_literature'?'来源网址':'原文定位';
 const entries=[['引用编号',e.evidence_id],['来源类别',citationRoles[e.role]||e.role],[sourceLabel,e.filename===e.evidence_id&&e.role==='confirmed_case'?'':e.filename],[locatorLabel,e.locator],['文件 SHA-256',e.sha256]].filter(([,value])=>value);
 $('#evidence-detail-title').textContent=title;
 $('#evidence-source-meta').innerHTML=entries.map(([label,val])=>`<div><dt>${html(label)}</dt><dd title="${html(val||'未提供')}">${html(val||'未提供')}</dd></div>`).join('');
 $('#evidence-quote-title').textContent=['graph_association','confirmed_case'].includes(e.role)?'报告保留的来源信息':'报告保留的原文摘录';
 $('#evidence-source-quote').innerHTML=emphasizeEvidence(e.excerpt||'');
 const boundaries={uploaded_reference:'这是本次上传资料的检索片段，不是当前卫星遥测或已审核的型号级结论。请以原始文件核验。',approved_reference:'这是历史已审核资料，须核对适用的设备型号和运行工况；不是当前卫星遥测。',graph_association:'这是已审核图谱中的知识关联，不是本次任务的直接观测，也不能单独证明因果关系。',confirmed_case:'这是历史案例的核验记录，须核对设备型号与运行工况，不能直接当作当前任务结论。',ontology_candidate:'这是待审核知识候选，尚未进入已审图谱。'};
 $('.evidence-source-boundary').textContent=boundaries[e.role]||'这里只显示报告保留的原文片段；请以原始文件和适用设备资料核验。';
 const add=$('#source-to-chat');
 const report=S.report;
 add.hidden=typeof e.excerpt!=='string'||!e.excerpt.trim()||!!S.snapshot||!/^[a-zA-Z0-9_-]{1,80}$/.test(e.evidence_id||'')||
   findings().filter(row=>row.evidence_id===e.evidence_id).length!==1;
 add.onclick=add.hidden?null:()=>{
   if(S.report!==report||chatSession?.busy())return toast('请先完成当前问答');
   $('#evidence-detail').close();
   queuedSource=e.evidence_id;
   useView('assistant');
 };
 const board=$('#source-to-board'),status=$('#source-board-status');
 board.hidden=add.hidden||!project()||!can('operator');
 board.disabled=false;
 status.textContent='';
 const manager=spaces;
 const valid=()=>S.report===report&&manager===spaces&&$('#evidence-detail').open&&board.onclick===save;
 const save=async()=>{
   if(!valid()||board.hidden)return;
   board.disabled=true;
   const kind=e.role==='log_reports'?'observation':'note';
   const title=[citationRoles[e.role]||'报告摘录',e.evidence_id].filter(Boolean).join(' · ');
   const source=[e.excerpt.trim(),e.filename,e.locator,e.sha256&&'SHA-256 '+e.sha256].filter(Boolean).join('\n');
   try{
     await manager.saveCard({job_id:report.job_id,kind,title:title.slice(0,100),evidence_ids:[e.evidence_id],
       body:source.length>4000?source.slice(0,3970)+'\n…（部分摘录，请回查原文）':source});
     if(valid())status.textContent='已加入画布的待整理栏';
   }catch(err){if(valid()){status.textContent=err.message;board.disabled=false}}
 };
 board.onclick=board.hidden?null:save;
 const dialog=$('#evidence-detail');if(!dialog.open)dialog.showModal();
}
const candidates=()=>S.report?.analysis?.result_log_review?.candidates||[];
const findings=()=>S.report?.analysis?.result_log_review?.evidence||[];
function renderModelExplanation(report,knowledge,review){
  const engine=report.analysis_engine||{},model=knowledge.model_explanation||{};
  if(engine.kind!=='llm')return '<div class="engine-result-note"><span>本次处理引擎</span><strong>规则引擎</strong><p>依据诊断结果、日志、上传文献和内置已审核图谱生成可复核结论。</p></div>';
  const engineName=engine.name||engine.model||'大模型';
  if(model.status!=='AVAILABLE_REQUIRES_EXPERT_REVIEW')return `<section class="panel model-result model-result-unavailable"><div class="model-result-head"><div><span>大模型处置结果</span><h2>${html(engineName)}</h2></div><span class="chip">已回退到规则引擎</span></div><p>所选模型没有返回通过结构与引用检查的结果。下方仍显示规则引擎结论，避免把失败或无法核验的文本当成处置依据。</p></section>`;
  const claims=(model.claims||[]).filter(x=>x.text);const actions=model.recommended_review_actions||[];
  const uploaded=((knowledge.local_retrieval||{}).hits||[]).length;
  const graphPaths=(review.candidates||[]).reduce((sum,item)=>sum+((item.graph_evidence_paths||[]).length),0);
  const claimKind={OBSERVATION:'任务观测',HYPOTHESIS:'待核验原因',LOCAL_KNOWLEDGE:'上传资料',LITERATURE:'公开文献',ONTOLOGY_CANDIDATE:'待审核知识',MATERIAL_LOG_CUE:'日志线索',MATERIAL_REFERENCE:'参考资料',GRAPH_ASSOCIATION:'图谱关联',CONFIRMED_CASE:'历史核验案例'};
  const claimRows=claims.slice(0,8).map(x=>`<li><span class="model-claim-kind">${html(claimKind[x.kind]||'分析说明')}</span><p>${html(x.text)}</p>${(x.citation_ids||[]).length?`<div class="model-citations">${x.citation_ids.map(id=>{const source=citationSource(id);return source?`<button type="button" data-model-citation="${html(id)}" title="${html(id)}" aria-label="查看引用 ${html(id)} 的来源">${html(citationDisplay(id,source))} · 查看来源</button>`:`<code title="报告未保留该引用的原文片段">${html(id)}</code>`}).join('')}</div>`:''}</li>`).join('');
  const actionRows=actions.slice(0,8).map(x=>`<li>${html(x)}</li>`).join('');
  const limitations=(model.limitations||[]).slice(0,6).map(x=>`<li>${html(x)}</li>`).join('');
  return `<section class="panel model-result"><div class="model-result-head"><div><span>大模型辅助分析</span><h2>${html(engineName)}</h2></div><span class="chip">需专家复核</span></div><div class="model-source-strip"><span>本次上传文献 <b>${uploaded}</b> 条命中</span><span>内置已审核图谱 <b>${graphPaths}</b> 条路径</span><span>引用检查 <b>${html(model.citation_reference_validation||'未评估')}</b></span></div>${claimRows?`<div class="model-result-section"><h3>观测、原因假设与依据</h3><ol>${claimRows}</ol></div>`:''}${actionRows?`<div class="model-result-section"><h3>建议处置与核查</h3><ol>${actionRows}</ol></div>`:''}${limitations?`<details class="technical-details"><summary>查看模型局限与使用边界</summary><ul class="list">${limitations}</ul></details>`:''}<div class="model-safety-line">这是基于证据的辅助研判，不构成自动控制授权；涉及设备操作时仍需人工审批。</div></section>`;
}
// Keep the user's filter across tab changes, scoped to the loaded report only.
const reportEvidenceFilters=new WeakMap();
function renderReportEvidence(host,report,ingest){
  const items=findings();
  const sourceCounts=new Map();
  const searchable=items.map(e=>{
    const source=e.role||'unknown';
    sourceCounts.set(source,(sourceCounts.get(source)||0)+1);
    return [e.evidence_id,e.filename,e.locator,e.excerpt].join(' ').toLowerCase();
  });
  const sourceLabel=key=>citationRoles[key]||(key==='unknown'?'来源未标注':key);
  const rows=items.map((e,index)=>`
    <article class="evidence-row">
      <div class="report-evidence-heading">
        <strong>${html(sourceLabel(e.role||'unknown'))}</strong>
        <code>${html(e.evidence_id)}</code>
        <button class="evidence-inspect" type="button" data-report-evidence-index="${index}"
                aria-label="查看证据 ${html(e.evidence_id||index+1)} 的原文定位">查看原文定位 →</button>
      </div>
      <small>${html([e.filename,e.locator].filter(Boolean).join(' · ')||'原文定位待补充')}</small>
      <p>${html(e.excerpt||'报告未保留原文摘录')}</p>
    </article>`).join('');
  host.innerHTML=`
    <section class="panel report-block">
      <div class="report-evidence-heading">
        <h2>日志与文献证据</h2>
        <span id="report-evidence-count" role="status"></span>
      </div>
      <div class="report-evidence-tools" role="search" aria-label="查找报告证据" ${items.length?'':'hidden'}>
        <input id="report-evidence-search" type="search" autocomplete="off" aria-label="搜索证据" placeholder="搜索原文、文件名、位置或编号">
        <select id="report-evidence-source" aria-label="证据来源">
          <option value="">全部来源</option>
          ${[...sourceCounts].map(([key,count])=>`<option value="${html(key)}">${html(sourceLabel(key))} (${count})</option>`).join('')}
        </select>
        <button type="button" class="text-btn" id="report-evidence-clear">清空筛选</button>
      </div>
      <div id="report-evidence-rows">${rows}</div>
      <div id="report-evidence-empty" class="empty">${items.length?'未找到符合条件的证据。请更换关键词或清空筛选。':'本报告没有可定位的证据片段。请核对上传材料及文档解析结果。'}</div>
    </section>
    <section class="panel report-block"><h2>文档解析与检索</h2>${ingest.map(d=>`<div class="evidence-row"><strong>${html(d.filename)}</strong><small>${html(d.parser||'')} · ${html(d.chunk_count||0)} 片段</small></div>`).join('')||'<div class="empty">当前没有文档解析信息。</div>'}</section>`;
  if(!items.length)return;
  const search=$('#report-evidence-search'),source=$('#report-evidence-source'),clear=$('#report-evidence-clear');
  const list=$('#report-evidence-rows');
  const previous=reportEvidenceFilters.get(report);
  search.value=previous?.query||'';
  source.value=previous?.source||'';
  function filter(){
    reportEvidenceFilters.set(report,{query:search.value,source:source.value});
    const terms=search.value.toLowerCase().split(/\s+/).filter(Boolean);
    let visible=0;
    // Keep original report order and indices even when most rows are hidden.
    items.forEach((item,index)=>{
      const match=(!source.value||source.value===(item.role||'unknown'))&&terms.every(term=>searchable[index].includes(term));
      list.children[index].hidden=!match;
      if(match)visible++;
    });
    $('#report-evidence-count').textContent=`${visible} / ${items.length} 条`;
    $('#report-evidence-empty').hidden=visible>0;
    clear.disabled=!source.value&&!search.value;
  }
  list.onclick=event=>{
    const button=event.target.closest('[data-report-evidence-index]');
    if(button&&report===S.report)inspectEvidence(Number(button.dataset.reportEvidenceIndex));
  };
  search.oninput=filter;
  source.onchange=filter;
  clear.onclick=()=>{search.value='';source.value='';filter();search.focus()};
  filter();
}

function renderWindowReport(host){
  const snap=S.snapshot;
  $('#report-job-label').textContent=S.jobId;
  $('#action-summary').hidden=true;
  $('#screen-report .report-tabs').hidden=true;
  host.removeAttribute('role');
  host.removeAttribute('aria-labelledby');
  host.innerHTML='<section class="panel window-facts"><h2>诊断窗口</h2><label>窗口序号 <select aria-label="选择诊断窗口"></select></label><span></span><dl></dl><p>正式候选来自所选窗口，需结合原始遥测和专家意见复核。</p></section>';
  const select=host.querySelector('select');
  for(const row of snap.windows)select.add(new Option(String(row.binding.window_index),row.snapshot_sha256));
  select.value=snap.sha;
  host.querySelector('span').textContent=snap.interval;
  host.querySelector('dl').innerHTML=snap.fields.map(([k,v])=>`<dt>${html(k)}</dt><dd>${html(v)}</dd>`).join('');
  select.onchange=async()=>{
    select.disabled=true;
    try{
      await openJob(S.jobId,'restore',()=>select.isConnected&&S.snapshot===snap,{sha:select.value,index:snap.windows[select.selectedIndex].binding.window_index});
    }catch(error){if(select.isConnected){select.value=snap.sha;toast(error.message)}}
    finally{select.disabled=false}
  };
}

function renderReport(){
  const host=$('#report-content');
  $('#report-actions').hidden=!S.report;
  $('#screen-report .report-tabs').hidden=!S.report;
  if(!S.report||$('#report-job-label').textContent!==(S.report.job_id||S.jobId)){
    $('#report-actions .report-more').open=false;
    const dialog=$('#evidence-detail');
    if(dialog.open)dialog.close();
    $('#evidence-source-meta').replaceChildren();
    $('#evidence-source-quote').replaceChildren();
    $('.evidence-source-boundary').textContent='';
  }
  $('#report-collaboration').hidden=!!S.snapshot;
  $('#report-review-jump').hidden=!!S.snapshot||!can('reviewer');
  $('#report-export-md').hidden=!!S.snapshot;
  $('#report-actions .report-more').hidden=!!S.snapshot;
  if(S.snapshot){renderWindowReport(host);return}
  updateActionSummary();
  if(!S.report){
    S.reportTab='conclusion';
    host.removeAttribute('role');
    host.removeAttribute('aria-labelledby');
    host.removeAttribute('tabindex');
    host.innerHTML='<div class="panel"><h2>还没有选择报告</h2><p>从任务档案中选择已完成的分析，查看结论和原始依据。</p><button type="button" class="btn primary" id="report-history">选择任务</button></div>';
    $('#report-history').onclick=()=>useView('history');
    $('#report-job-label').textContent='未选择任务';
    return;
  }
  host.setAttribute('role','tabpanel');
  host.tabIndex=0;
  $$('[data-report-tab]').forEach(button=>{
    const active=button.dataset.reportTab===S.reportTab;
    button.classList.toggle('active',active);
    button.setAttribute('aria-selected',String(active));
    button.tabIndex=active?0:-1;
    if(active)host.setAttribute('aria-labelledby',button.id);
  });
  const report=S.report,cases=candidates(),review=report.analysis?.material_reasoning||{},knowledge=report.analysis?.knowledge_enrichment||{};
  $('#report-job-label').textContent=report.job_id||S.jobId;
  if(S.reportTab==='conclusion'){
    const cards=cases.length?cases.map(c=>{const causes=(c.cause_hypotheses||[]),measures=(c.handling_measures||[]),checks=(c.verification_checks||[]);return `<article class="panel report-block report-narrative"><div class="result-lead"><span>目前最值得核查的方向</span><strong>${html(c.fault_name||'尚未形成明确故障方向')}</strong></div><section class="report-section"><h3>为什么会这样判断</h3>${causes.map(x=>`<p>${html(x.text)}</p>`).join('')||'<p>现有材料还不足以支持具体的故障原因，因此系统没有补造解释。</p>'}</section><section class="report-section"><h3>建议先做什么</h3><ul class="list">${measures.map(x=>`<li><span class="measure-tag">${html(/检查|核对|查看|记录|比对|读取/.test(x.action||'')&&!/重启|切换|复位|卸载|执行|发送指令/.test(x.action||'')?'可以先核查':/重启|切换|复位|卸载|执行|发送指令/.test(x.action||'')?'需要审批':'分析建议')}</span>${html(x.action)}</li>`).join('')||'<li>先补充独立证据，再请领域专家复核。</li>'}</ul></section>${checks.length?`<section class="report-section"><h3>怎样确认</h3><ol class="list">${checks.map(x=>`<li>${html(x)}</li>`).join('')}</ol></section>`:''}<details class="detail-row technical-details"><summary>查看技术标识与系统状态</summary><div class="report-meta"><span class="chip">故障标识：${html(c.fault_id)}</span><span class="chip">${html(c.status==='PROVISIONAL_LOG_CUE'?'日志线索仍需核验':'还缺少独立日志佐证')}</span></div></details></article>`}).join(''):'<div class="panel"><div class="empty">现有材料没有形成可信的故障方向。系统不会仅凭零散日志或参考资料编造结论。</div></div>';
    const abstain=review.answer_policy?.all_candidates_abstained!==false;
    const modelNarrative=renderModelExplanation(report,knowledge,review);
    const ruleNarrative=`<div class="warning-strip">${abstain?'规则研判：当前仅支持将该候选列为重点排查方向，尚不能确认根因。':'规则研判：已有待验证的原因假设，仍需结合实际设备状态复核。'}</div>${cards}`;
    const modelAvailable=report.analysis_engine?.kind==='llm'&&knowledge.model_explanation?.status==='AVAILABLE_REQUIRES_EXPERT_REVIEW';
    host.innerHTML=modelAvailable?`${modelNarrative}<details class="panel report-block rule-report-details"><summary>查看规则研判与证据边界</summary>${ruleNarrative}</details>`:`${modelNarrative}${ruleNarrative}`;
  }else if(S.reportTab==='evidence'){
    renderReportEvidence(host,report,knowledge.document_ingestion||[]);
  }else if(S.reportTab==='reasoning'){
    const rs=review.candidates||[];
    const chains=rs.map(item=>{const hop=item.multi_hop||{};
      const paths=(hop.approved_paths||[]).slice(0,8).map((path,i)=>`<div class="hop-path"><div class="report-meta"><strong>知识路径 ${i+1}</strong><span class="chip">${html(path.hop_count)} 跳</span>${path.contains_reverse_association?'<span class="chip">含逆向关联 · 不能作因果证明</span>':''}</div><div class="hop-steps">${(path.hops||[]).map(step=>`<div class="hop-step"><div class="hop-step-top"><strong>${html(step.source?.name||'未知实体')} → ${html(step.target?.name||'未知实体')}</strong><span class="chip">${html(step.relation_type||'关系')}</span></div><div class="hop-reference">${html(step.evidence_quote||step.source_summary_zh||'来源有待补充')}</div><small>${html(step.edge_id||'')} · ${html(step.direction==='FORWARD'?'正向关系':'仅关联查询')}</small></div>`).join('')}</div></div>`).join('');
      const gaps=(hop.knowledge_gap_codes||[]).slice(0,8).map(code=>`<li>${html(gapNames[code]||code)}</li>`).join('');
      const decision=String(hop.decision||'');
      return `<section class="hop-candidate"><h3>${html(item.fault_name||item.fault_id)}</h3><span class="chip">${decision.startsWith('ABSTAIN')?`证据不足 · ${html(decision)}`:'仅支持后续核查'}</span>${paths||'<p>当前没有可用于确诊的完整已审核知识路径。</p>'}${gaps?`<details class="detail-row"><summary>待补充的证据</summary><ul class="list">${gaps}</ul></details>`:''}</section>`
    }).join('');
    host.innerHTML=`<div class="panel"><h2>多跳推理与证据链</h2>${chains||'<div class="empty">没有已审核的型号级图谱路径。</div>'}<div class="warning-strip">图谱路径属于待核查的知识关联，不构成工程确诊，也不授权自动控制。</div></div>`;
  }else{
    host.innerHTML=`<div class="panel"><h2>复核与溯源</h2><div class="evidence-row"><strong>任务编号</strong>${html(report.job_id)}</div><div class="evidence-row"><strong>报告状态</strong>${html(report.status||'SUCCEEDED')}</div><div class="evidence-row"><strong>材料来源</strong>${html(report.artifact_kind||'—')}</div><div class="evidence-row"><strong>自动控制授权</strong>否</div><div id="report-review-status" class="evidence-row">读取专家复核状态…</div>${can('reviewer')?'<button type="button" class="btn primary" id="audit-to-review">进入人工复核</button>':''}</div>`;
    if($('#audit-to-review'))$('#audit-to-review').onclick=()=>useView('review');
    // A later tab or report has its own status node. Never write into that one.
    const status=$('#report-review-status');
    api(`/v1/platform/jobs/${qs(report.job_id||S.jobId)}/manual-review/status`).then(x=>{
      status.textContent='人工复核：'+(statusZH[x.status]||x.status)+' · '+x.reviewed_count+'/'+x.total_count;
    }).catch(()=>{status.textContent='暂无人工复核信息'});
  }
  $$('#report-content [data-model-citation]').forEach(button=>button.onclick=()=>{const source=citationSource(button.dataset.modelCitation);if(source)showCitationSource(source,'引用来源')});
}
function updateActionSummary(){
  const host=$('#action-summary');if(!host)return;
  const report=S.report,cases=candidates();
  if(!report){
    host.hidden=true;
    $('#action-judgment').textContent='等待分析';
    $('#action-evidence').textContent='—';
    $('#action-evidence').dataset.decisionCode='NONE';
    return;
  }
  host.hidden=false;
  const rows=report.analysis?.material_reasoning?.candidates||[];
  const decisions=rows.map(x=>x.multi_hop?.decision||'').filter(Boolean);
  const abstain=decisions.find(x=>x.startsWith('ABSTAIN'))||
    (report.analysis?.material_reasoning?.answer_policy?.all_candidates_abstained!==false?'ABSTAIN':'REVIEW_REQUIRED');
  $('#action-judgment').textContent=cases.length?(cases.length===1?(cases[0].fault_name||'发现一个重点排查方向'):`发现 ${cases.length} 个需要核查的方向`):'还不能判断具体故障';
  const code=decisions.every(x=>x&&!x.startsWith('ABSTAIN'))&&decisions.length?'REVIEW_REQUIRED':abstain;
  const evidence=$('#action-evidence');evidence.dataset.decisionCode=code;
  evidence.innerHTML=code.startsWith('ABSTAIN')?`还不够，不能据此确诊<code>${html(code)}</code>`:`已有线索，还需要人工确认<code>${html(code)}</code>`;
  $('#action-risk').textContent='如果直接按当前方向处置，仍有误判风险';
  $('#action-next').textContent=can('reviewer')?'请领域专家核对证据和原因':'补充独立证据后提交复核';$('#action-approval').textContent='未授权自动执行，处置须经人工审批';
}

async function exportReport(format){
  if(!S.report||!S.jobId)return toast('请先选择已完成的分析报告');
  try{
    const id=S.jobId;
    const payload= format==='md'? await api(`/v1/platform/jobs/${qs(id)}/report.md`): S.report;
    const blob=new Blob([format==='md'?payload:JSON.stringify(payload,null,2)],{type:format==='md'?'text/markdown;charset=utf-8':'application/json;charset=utf-8'});
    const url=URL.createObjectURL(blob);const link=document.createElement('a');
    link.href=url;link.download=`${id}-report.${format==='md'?'md':'json'}`;
    document.body.append(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(url),1500);
  }catch(error){toast('导出失败：'+error.message)}
}
// Keep optional model access isolated from the always-available local report lookup.
let chatSession, queuedSource, chatVersion=0;
function chatVisible(){return $('#screen-assistant').classList.contains('active')}
async function startReportChat(){
  if(!chatVisible()||!S.report||S.snapshot||!findings().length)return;
  const version=++chatVersion,job=S.jobId,identity=S.identity;
  const current=()=>chatVisible()&&identity===S.identity&&S.jobId===job&&!S.snapshot;
  try{
    if(!chatSession){
      const {mountReportChat}=await import('./mission_chat.js');
      if(!current()||version!==chatVersion)return;
      chatSession=mountReportChat({
        job,items:findings(),api,current,sync:syncComposer,answer:showAnswer,toast,
        operator:can('operator')&&S.report.artifact_kind==='RESULT_LOG_REVIEW'&&!document.body.dataset.static
      });
    }else chatSession.resume();
    if(queuedSource){
      const id=queuedSource;queuedSource=null;
      if(chatSession.available.has(id)){
        chatSession.choose([id]);$('#chat-text').focus();
      }else toast('这条证据无法唯一定位，请在报告中核对。');
    }
  }catch{
    if(current()&&version===chatVersion)toast('证据栏暂不可用，仍可本地检索报告。');
  }
}
async function recentReports(){
  const version=++chatVersion,host=$('#chat-recent');
  if(!can('viewer'))return;
  try{
    const data=await scopeApi('/v1/platform/overview?limit=100');
    if(version!==chatVersion||S.report||!chatVisible())return;
    const rows=(data.recent_jobs||[]).filter(row=>row.status==='SUCCEEDED').slice(0,3);
    if(!rows.length)return;
    host.innerHTML='<h2>最近的报告</h2>';
    for(const row of rows){
      const button=messageButton('',async()=>{
        button.disabled=true;
        try{await openJob(row.job_id,'assistant')}
        catch{if(version===chatVersion)toast('报告暂时无法读取，请稍后再试。')}
        finally{button.disabled=false}
      });
      button.innerHTML='<strong></strong><small></small>';
      button.firstChild.textContent=row.fault_name||row.task||'未命名任务';
      button.lastChild.textContent=row.job_id;
      host.append(button);
    }
    host.hidden=false;
  }catch{ /* The report picker provides a manual retry. */ }
}
function resetConversation(){
  ++chatVersion;
  chatSession?.destroy();
  chatSession=queuedSource=null;
  $('#source-to-chat').onclick=null;
  $('#source-to-board').onclick=null;
  $('#memory-dialog').close();
  $('#chat-recent').replaceChildren();
  $('#chat-recent').hidden=true;
  $('#conversation').replaceChildren();
  $('#chat-text').value='';
  $('#chat-target').textContent='';
  $('#chat-job').textContent='';
  $('#chat-workspace').hidden=true;
  $('#chat-empty').hidden=false;
  syncComposer();
}

function syncComposer(){
  $('#chat-form .send-btn').disabled=!$('#chat-text').value.trim()||!S.report||!!chatSession?.busy();
  $('#chat-clear').hidden=!$('#conversation .message');
}

function checkedModel(report){
  const model=report.analysis?.knowledge_enrichment?.model_explanation;
  return report.analysis_engine?.kind==='llm'&&model?.status==='AVAILABLE_REQUIRES_EXPERT_REVIEW'?model:null;
}

function renderChat(){
  if(!S.report||S.jobId!==S.report.job_id){resetConversation();if(chatVisible())recentReports();return}
  $('#chat-workspace').hidden=false;
  $('#chat-empty').hidden=true;
  const engine=S.report.analysis_engine||{};
  const engineLabel=engine.kind==='llm'?(checkedModel(S.report)?(engine.name||engine.model||'大模型'):'模型结果不可用，已回退到规则引擎'):'规则引擎';
  $('#chat-target').textContent=candidates().map(c=>c.fault_name||c.fault_id).join('、')||'当前报告未形成故障候选';
  $('#chat-job').textContent=[S.jobId,engineLabel,findings().length+' 条证据'].join(' · ');
  $('#chat-model').hidden=engine.kind!=='llm'||!!S.snapshot;
  if(S.snapshot){
    $('#chat-target').textContent='诊断窗口 '+S.snapshot.index+' · '+S.snapshot.interval;
    $('#chat-job').textContent=S.jobId+' · '+S.snapshot.sha;
  }
  $$('.welcome-prompts button:not(#chat-model)').forEach(button=>button.hidden=!!S.snapshot);
  $('#chat-window').hidden=!S.snapshot;
  $('#chat-comparison').hidden=!S.snapshot?.comparison;
  $('#back-to-live').hidden=!S.snapshot||!workEnabled('live')||!can('operator');
  $('#project-memory').hidden=!!S.snapshot||!project()?.cards?.some(c=>c.pinned);
  if(S.snapshot?.reference)$('#chat-target').textContent+='　对照窗口 '+S.snapshot.reference.index;
  $('#chat-text').placeholder=S.snapshot?'查询本窗检测结果、候选或定位…':'询问原因、证据缺口，或输入证据编号、关键词…';
  const host=$('#conversation');
  if(!host.childElementCount){
    if(S.snapshot)host.innerHTML='<div id="assistant-welcome"><h2>核对诊断窗口</h2><p>可查询本窗的程序判决、候选和快照编号。</p></div>';
    else host.innerHTML='<div id="assistant-welcome"><h2>想核对报告中的哪一项？</h2><p>可查阅当前报告中的判断与依据。默认使用本地检索。</p></div>';
  }
  syncComposer();
  startReportChat();
}

function materialReply(prompt){
  const report=S.report,analysis=report.analysis||{},review=analysis.result_log_review||{};
  const reasoning=analysis.material_reasoning?.candidates||[];
  const answer=(title,rows,tab='conclusion')=>({title,rows,tab});
  const line=(text,ids=[])=>({text,ids});
  if(S.snapshot){
    if(/(差异|区别|变化|对比|对照|比较|两个窗|参考窗|两窗)/.test(prompt)){
      if(!S.snapshot.comparison)return answer('尚未选择参考窗',[
        line('当前只打开了窗口 '+S.snapshot.index+'。请返回仿真选择两个窗口，核对结果后点击“带对比追问”。')
      ]);
      const ref=S.snapshot.reference;
      return answer('程序判决对比 · 本窗 '+S.snapshot.index+' / 参考窗 '+ref.index,[
        line(S.snapshot.comparison)
      ]);
    }
    const rows=/(本窗|检测|窗口|报警|定位|候选|快照|判决)/.test(prompt)?
      S.snapshot.fields.map(([name,value])=>line(name+' · '+value)):
      [line('本窗仅提供检测、定位、正式候选及快照信息。没有可用于回答该问题的材料报告。')];
    return answer('诊断窗口 '+S.snapshot.index+' · '+S.snapshot.interval,rows);
  }
  if(/(开始|启动|执行|运行|调用|重跑|重新)(.{0,8})(诊断|分析|工具|仿真|插件|任务|模型)/.test(prompt)){
    return answer('未启动任务',[line(can('operator')?'聊天模式只查阅已生成的报告。请切换到工作模式，核对材料或工具参数后再执行。':'聊天模式只查阅已生成的报告。当前身份无权新建任务。')]);
  }
  const model=checkedModel(report);
  if(/(模型|LLM)/i.test(prompt)){
    if(!model)return answer('没有可展示的模型回答',[line('当前报告没有通过检查的模型结果。可在研判结论中查看处理引擎及规则研判。')]);
    const claims=(model.claims||[]).filter(c=>c.text).map(c=>line(c.text,c.citation_ids));
    return answer('报告中的模型陈述与引用 · 待复核',claims.length?claims:[line('本报告未列出可追溯的模型陈述。')]);
  }
  // Resolve an explicit reference before matching general words such as “日志”.
  const direct=citationSource(prompt);
  if(direct)return answer('指定引用',[line(direct.excerpt||'报告未保留原文摘录。',[prompt])],'evidence');
  if(/(缺口|不足|缺少|缺失|补充|补证|未知|拒答|确诊|风险|反证|矛盾|不确定)/.test(prompt)){
    const gaps=new Set(review.evidence_gaps||[]);
    for(const candidate of reasoning){
      for(const code of candidate.multi_hop?.knowledge_gap_codes||[]){
        gaps.add([candidate.fault_name||candidate.fault_id,gapNames[code]||code].filter(Boolean).join(' · '));
      }
    }
    if(!gaps.size)gaps.add('报告未列出具体缺口。仍需独立核验，不能据此确诊。');
    return answer('证据缺口与确诊边界',[...gaps].map(gap=>line(gap)),'reasoning');
  }
  if(/(图谱|多跳|推理|关联路径)/.test(prompt)){
    const paths=reasoning.map(c=>line([c.fault_name||c.fault_id,c.multi_hop?.decision||'无已审完整路径'].join(' · ')));
    return answer('图谱推理 · 关联需核验',paths.length?paths:[line('报告中没有已审核的型号级路径。')],'reasoning');
  }
  const checks=/(措施|处置|怎么做|检查|核查|建议|步骤|核验)/.test(prompt);
  const causes=/(原因|根因|为什么|故障|机理|候选)/.test(prompt);
  if(checks||causes){
    const rows=[];
    for(const c of candidates()){
      const name=c.fault_name||c.fault_id||'候选';
      const items=checks?c.handling_measures:c.cause_hypotheses;
      for(const item of items||[]){
        const text=checks?item.action:item.text;
        if(text)rows.push(line(name+' · '+text,item.basis_ids));
      }
      if(checks)for(const check of c.verification_checks||[])rows.push(line(name+' · '+check));
    }
    if(checks&&!rows.length)for(const item of review.handling_measures||[])rows.push(line(item.action,item.basis_ids));
    if(!rows.length)rows.push(line('报告没有给出相应条目，请核对上游诊断结果和材料完整性。'));
    return answer(checks?'规则研判的核查建议 · 处置需审批':'规则研判的可能原因 · 未确诊',rows);
  }
  const term=prompt.toLowerCase();
  let hits=findings().filter(e=>[e.evidence_id,e.filename,e.locator,e.excerpt].some(v=>String(v||'').toLowerCase().includes(term)));
  if(!hits.length&&/(证据|日志|文献|资料|引文|来源|依据|引用|出处)/.test(prompt)){
    const log=/日志/.test(prompt),ref=/文献|参考资料/.test(prompt);
    hits=findings().filter(e=>!log&&!ref||log&&e.role==='log_reports'||ref&&e.role==='references');
  }
  if(!hits.length)return answer('没有匹配的证据',[line('可尝试报告中的参数名、告警原文或证据编号，也可以在“日志与文献”中按来源筛选。')],'evidence');
  return answer('证据摘录 · '+hits.length+' 条',hits.map(e=>line(e.excerpt||'报告未保留原文摘录。',[e.evidence_id])),'evidence');
}

function messageButton(label,handler){
  const button=document.createElement('button');
  button.type='button';button.className='text-btn';button.textContent=label;button.onclick=handler;
  return button;
}

function showAnswer(prompt,reply){
  const host=$('#conversation'),job=S.jobId;
  $('#assistant-welcome')?.remove();
  const user=document.createElement('div');
  user.className='message user';
  user.innerHTML='<div class="bubble"></div>';
  user.firstElementChild.textContent=prompt;
  user.append(messageButton('编辑问题',()=>{
    if(chatSession?.busy())return toast('请先停止等待或等模型回复');
    if($('#chat-text').value.trim()&&!confirm('用这条问题替换输入框中的草稿？'))return;
    $('#chat-text').value=prompt;syncComposer();$('#chat-text').focus();
  }));
  const result=document.createElement('article');
  result.className='message assistant';
  result.innerHTML='<div class="who">AstroGraph · 报告检索</div><div class="bubble"><strong></strong></div><div class="message-actions"></div>';
  if(reply.model){
    result.querySelector('.who').textContent='AstroGraph · '+reply.model;
    result.classList.add('model-answer');
  }
  const bubble=result.querySelector('.bubble');
  bubble.firstElementChild.textContent=reply.title;
  const copyLines=[job,reply.saved?'个人摘录':reply.model||'报告检索',prompt,reply.title];
  const overflow=document.createElement('details');
  if(reply.rows.length>4)overflow.innerHTML='<summary>展开其余 '+(reply.rows.length-4)+' 条</summary>';
  reply.rows.forEach(({text,ids},i)=>{
    const part=document.createElement('div');
    part.className='answer-part';
    const body=document.createElement('p');body.textContent=text;part.append(body);
    copyLines.push(text);
    const sources=document.createElement('div');
    sources.className='answer-sources';
    for(const id of new Set((ids||[]).filter(Boolean))){
      const source=citationSource(id);
      if(!source){
        const note=document.createElement('span');note.textContent=id+' · 未保留来源';sources.append(note);
        continue;
      }
      const label=[id,source.filename,source.locator].filter(Boolean).join(' · ');
      const button=messageButton(id,()=>{if(S.jobId===job)showCitationSource(source,'问答引用来源')});
      button.setAttribute('aria-label','查看原文 '+label);button.title=label;
      const role={diagnosis_results:'诊断',log_reports:'日志',references:'文献'}[source.role];
      button.dataset.sourceId=id;
      button.textContent=ids.length===1?label:role?role+' '+id:citationDisplay(id,source);
      sources.append(button);copyLines.push(label);
    }
    if(sources.childElementCount)part.append(sources);
    (i<4?bubble:overflow).append(part);
  });
  if(reply.rows.length>4)bubble.append(overflow);
  const actions=result.querySelector('.message-actions');
  const page=S.snapshot?'窗口报告':{conclusion:'研判结论',reasoning:'图谱推理',evidence:'日志与文献'}[reply.tab];
  actions.append(messageButton('查看'+page+' →',()=>showReportTab(reply.tab)),messageButton('复制回答',async()=>{
    try{await navigator.clipboard.writeText(copyLines.join('\n'));toast('已复制回答及引用信息')}
    catch{toast('无法访问剪贴板，请选中回答后复制')}
  }));
  const ids=[...new Set(reply.rows.flatMap(row=>row.ids||[]))].filter(id=>chatSession?.available.has(id));
  if(ids.length&&ids.length<=6)actions.append(messageButton('选用引用',()=>chatSession?.choose(ids)));
  if(reply.saved){
    result.querySelector('.who').textContent='项目摘录 · 请对照原报告核实';
    result.classList.add('saved-answer');
  }else if(project()&&!S.snapshot&&can('operator')){
    const manager=spaces;
    const save=messageButton('保存到成果',async()=>{
      if(S.jobId!==job||manager!==spaces)return;
      save.disabled=true;
      try{
        await manager.saveClip({job_id:job,question:prompt,source:reply.model?'模型追问 · '+reply.model:'报告检索',
          answer:[reply.title,...reply.rows.map(row=>row.text)].join('\n'),
          evidence_ids:[...new Set(reply.rows.flatMap(row=>row.ids||[]).filter(Boolean))]});
        if(manager!==spaces)return;
        save.textContent='已保存至成果';
        toast('已保存问答摘录，可在成果工作区查看');
      }catch(e){if(manager===spaces){save.disabled=false;toast(e.message)}}
    });
    actions.append(save);
  }
  host.append(user,result);
  user.scrollIntoView({block:'nearest'});
  result.scrollIntoView({block:result.offsetHeight>host.clientHeight?'start':'nearest'});
}

function sendChat(suggestion){
  const input=$('#chat-text'),q=(suggestion||input.value).trim();
  if(!q||!S.report||S.report.job_id!==S.jobId||!$('#screen-assistant').classList.contains('active'))return;
  if(chatSession?.submit(q,suggestion))return;
  showAnswer(q,materialReply(q));
  if(!suggestion)input.value='';
  syncComposer();
}

function bindChat(){
  $('#chat-form').onsubmit=e=>{e.preventDefault();sendChat()};
  $('#chat-text').oninput=syncComposer;
  $('#chat-text').onkeydown=e=>{
    if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&!e.repeat){e.preventDefault();sendChat()}
  };
  $$('[data-chat-suggest]').forEach(button=>button.onclick=()=>sendChat(button.dataset.chatSuggest));
  $('#chat-add-material').onclick=()=>useView('upload');
  $('#chat-open-report').onclick=()=>useView('report');
  $('#chat-clear').onclick=()=>{
    if(!confirm('清空当前报告的问答和草稿？原报告将保留。'))return;
    resetConversation();renderChat();$('#chat-text').focus();
  };
  $('#quick-history').onclick=$('#chat-switch').onclick=()=>openPicker('assistant');
}

const eventState = item => {
  const status=item.status||'UNKNOWN';
  if(status==='SUCCEEDED'&&item.manual_review_status==='REVIEWED')return {tone:'complete',label:'复核意见已记录',next:'查看决策报告',rank:4};
  if(status==='SUCCEEDED'&&item.manual_review_status==='REVIEWED_WITH_GAPS')return {tone:'attention',label:'复核后待补证',next:'补齐证据',rank:2};
  if(status==='FAILED')return {tone:'blocked',label:'执行失败',next:'核查失败原因',rank:0};
  if(['RUNNING','QUEUED'].includes(status))return {tone:'progress',label:statusZH[status]||status,next:'查看任务进度',rank:1};
  if(status==='SUCCEEDED'&&(item.requires_human_review||/ABSTAIN|REVIEW|INSUFFICIENT|UNKNOWN|BLOCK/.test(String(item.diagnosis_disposition||''))))return {tone:'attention',label:'待人工复核',next:'复核证据与原因',rank:2};
  if(status==='SUCCEEDED')return {tone:'complete',label:'已生成报告',next:'查看决策报告',rank:3};
  return {tone:'attention',label:'待启动',next:'检查材料',rank:1};
};
function renderCommand(){
  const o=S.overview,host=$('#command-items');if(!host)return;
  const guide=$('#command-first-run'),metrics=$('#command-metrics'),layout=$('#command-layout');
  if(!o){guide.hidden=true;metrics.hidden=true;layout.hidden=false;host.innerHTML='<div class="empty">事件队列暂不可用。<button type="button" class="btn" id="command-try">重试加载</button></div>';$('#command-try').onclick=loadCommand;return;}
  const counts=o.status_counts||{};
  $('#metric-attention').textContent=String(o.review_or_attention_count||0);
  $('#metric-running').textContent=String(o.active_job_count||0);
  $('#metric-done').textContent=String(counts.SUCCEEDED||0);
  $('#metric-failed').textContent=String(counts.FAILED||0);
  const filter=$('#command-filter').value;
  const events=(o.recent_jobs||[]).map(item=>({...item,state:eventState(item)}));events.sort((a,b)=>a.state.rank-b.state.rank);
  const firstRun=events.length===0;
  guide.hidden=!firstRun;metrics.hidden=firstRun;layout.hidden=firstRun;
  $('#command-create').hidden=firstRun||!can('operator'); // The guide owns the sole primary new-analysis action.
  $('#command-first-viewer').hidden=can('operator');
  if(firstRun)return; // A single actionable guide replaces empty KPIs, table and current event.
  let shown=events;
  if(filter==='attention')shown=events.filter(item=>item.state.rank<3);
  if(filter==='running')shown=events.filter(item=>item.state.tone==='progress');
  if(filter==='completed')shown=events.filter(item=>item.status==='SUCCEEDED');
  if(filter==='failed')shown=events.filter(item=>item.status==='FAILED');
  if(filter==='attention'&&!shown.length)shown=events.slice(0,8); // never hide completed events in otherwise empty queue
  host.innerHTML=shown.map(item=>`<button type="button" class="command-event" data-command-job="${html(item.job_id)}" aria-label="打开任务 ${html(item.job_id)}"><span class="event-name"><strong>${html(item.fault_name||item.task||item.job_id)}</strong><small title="${html(item.job_id)}">${html(item.job_id)}</small></span><span class="event-status ${item.state.tone}">${html(item.state.label)}</span><span class="event-chevron" aria-hidden="true">→</span></button>`).join('')||`<div class="empty-state"><strong>本筛选条件下没有事件</strong><button type="button" class="btn primary" id="command-empty-create">新建分析 →</button></div>`;
  const emptyButton=$('#command-empty-create');
  if(emptyButton){
    emptyButton.textContent='查看全部任务';
    emptyButton.onclick=()=>{$('#command-filter').value='all';renderCommand()};
  }
  $$('[data-command-job]').forEach(b=>{
    const item=events.find(x=>x.job_id===b.dataset.commandJob);
    b.onclick=()=>enterEvent(item);
    b.onfocus=()=>renderSelectedEvent(item);
    b.onpointerenter=()=>renderSelectedEvent(item);
  });
  // Do not duplicate the queue's status in three panels. Show details only for a focused/selected event.
  const selected=shown.find(item=>item.job_id===S.selectedEvent);
  renderSelectedEvent(selected||shown[0]||null);
}
function renderSelectedEvent(item){
 const el=$('#command-action-content'),next=$('#command-next-content');if(!el||!next)return;
 if(!item){el.innerHTML='<div class="event-choose">选择一条事件，查看证据与处置状态。</div>';next.innerHTML='<div class="next-step-empty">点击事件直接进入研判</div>';return;}
 const state=item.state||eventState(item);
 const abstain=String(item.diagnosis_disposition||'').startsWith('ABSTAIN');
 const evidence=abstain?'证据不足 · 无法确诊':item.status==='SUCCEEDED'?'报告需复核':'证据待获取';
 el.innerHTML=`<div class="event-focus"><h3>${html(item.fault_name||item.task||item.job_id)}</h3><div class="event-focus-id" title="${html(item.job_id)}">${html(item.job_id)}</div><div class="event-focus-grid"><div><span>证据</span><strong>${html(evidence)}</strong></div><div><span>风险</span><strong>未评定</strong></div><div><span>责任人</span><strong>未指派</strong></div></div></div>`;
 next.innerHTML=`<div class="next-priority"><span>下一步</span><strong>${html(state.next)}</strong></div><div class="next-action-bar"><span class="execution-lock">处置未授权自动执行</span><button type="button" class="btn primary" id="next-open-event">进入研判 →</button></div>`;
 $('#next-open-event').onclick=()=>enterEvent(item);
}
async function loadCommand(){
  const host=$('#command-items');if(!host)return;
  const request=++S.commandRequest,subject=S.identity?.subject;
  host.innerHTML='<div class="empty">正在获取任务…</div>';
  try{
    const overview=await scopeApi('/v1/platform/overview?limit=100');
    if(request!==S.commandRequest || subject!==S.identity?.subject)return;
    S.overview=overview;renderCommand();
  }catch(e){
    if(request!==S.commandRequest || subject!==S.identity?.subject)return;
    S.overview=null;renderCommand();toast('任务队列加载失败：'+e.message);
  }
}
function renderWorkbench(){
 const host=$('#workbench-timeline'),evidence=$('#workbench-evidence'),actions=$('#workbench-actions');if(!host||!evidence||!actions)return;
 const item=(S.overview?.recent_jobs||[]).find(x=>x.job_id===S.selectedEvent);
 const state=item?eventState(item):null;
 const report=S.report&&(!S.selectedEvent||S.report.job_id===S.selectedEvent)?S.report:null;
 const context=$('#workbench-context');
 const evidenceState=report?(report.analysis?.material_reasoning?.answer_policy?.all_candidates_abstained===false?'待核验':'证据不足 / 待核验'):(item?.status==='SUCCEEDED'?'报告读取中':'证据未就绪');
 if(context){context.innerHTML=`<div><span>任务阶段</span><strong>${html(state?.label|| (report?'报告已生成':'尚未选择事件'))}</strong></div><div><span>风险</span><strong>未评定</strong></div><div><span>责任人</span><strong>未指派</strong></div><div><span>证据状态</span><strong>${html(evidenceState)}</strong></div><div><span>下一动作</span><strong>${html(state?.next|| (report?'查看决策包':'选择事件'))}</strong></div>`;}
 if(!report){
   $('#workbench-job').textContent=S.selectedEvent||'未选择事件';
   host.innerHTML=item?`<ol class="case-timeline"><li>任务创建 <b>完成</b></li><li>当前阶段 <b>${html(state.label)}</b></li><li>报告 <b>${item.status==='FAILED'?'任务失败':'尚未就绪'}</b></li></ol>`:'<div class="empty">请先从任务指挥台选择事件</div>';
   const info=item? (item.status==='SUCCEEDED'?'正在读取事件报告…':`当前任务：${state.label}。${state.next}。`):'还没有可研判的事件。';
   evidence.innerHTML=`<div class="loading-event" role="status">${html(info)}</div>`;
   actions.innerHTML=`<h3>下一步</h3><p>${html(state?.next||'新建研判')}</p>${can('operator')?'<button id="workbench-create" type="button" class="btn primary">新建补充研判</button>':''}<button id="workbench-back" type="button" class="btn">返回任务队列</button>`;
   if($('#workbench-create'))$('#workbench-create').onclick=()=>useView('upload');$('#workbench-back').onclick=()=>useView('command');return;
 }
 $('#workbench-job').textContent=report.job_id||S.jobId;
 if(S.snapshot){
   host.textContent='窗口序号 '+S.snapshot.index;
   evidence.textContent='当前任务为窗口诊断。请在报告中核对检测结果、正式候选与快照。';
   actions.replaceChildren(messageButton('查看窗口报告',()=>useView('report')));
   context.textContent=S.snapshot.interval;
   return;
 }
 const cases=candidates(),proof=findings();const reason=report.analysis?.material_reasoning||{};
 const decisions=(reason.candidates||[]).map(c=>c.multi_hop?.decision||'');const abstain=decisions.some(d=>d.startsWith('ABSTAIN'))||reason.answer_policy?.all_candidates_abstained!==false;
 host.innerHTML=`<div class="section-label">任务状态</div><ol class="case-timeline"><li>上传与预检 <b>完成</b></li><li>证据检索 <b>完成</b></li><li>机理研判 <b>${abstain?'证据不足':'待核验'}</b></li><li>专家核验 <b>待复核</b></li></ol><div class="section-label">故障候选</div>${cases.map(c=>`<div class="fault-chip"><strong>${html(c.fault_name||c.fault_id)}</strong><small>${html(c.fault_id)}</small></div>`).join('')||'<div class="empty">未形成候选</div>'}`;
 const category=e=>{const role={diagnosis_results:'diagnosis',log_reports:'log',references:'reference'}[e.role];if(role)return role;const name=String(e.filename||'').toLowerCase();const id=String(e.evidence_id||'').toUpperCase();if(id.startsWith('L')||/\.(log|csv)$/.test(name))return 'log';if(id.startsWith('R')||/\.(pdf|docx|md|txt)$/.test(name))return 'reference';return 'diagnosis'};
 const cueType={all:'全部证据',diagnosis:'诊断结论',log:'运行日志',reference:'参考文献'};
 const tabs=Object.entries(cueType).map(([type,label])=>`<button type="button" class="evidence-filter ${type==='all'?'active':''}" data-evidence-filter="${type}" aria-pressed="${type==='all'}">${label}</button>`).join('');
 const rows=proof.map((e,i)=>`<article class="evidence-tile" data-evidence-type="${category(e)}"><div class="evidence-meta-line"><strong>${html(e.evidence_id||'证据')}</strong><code title="${html(e.filename||'')}">${html(e.filename||'')}</code><span class="source-locator" title="原文定位">${html(e.locator||'定位待补充')}</span></div><p class="evidence-excerpt">${emphasizeEvidence(e.excerpt||'')}</p><button class="evidence-inspect" type="button" data-evidence-index="${i}" aria-label="查看证据 ${html(e.evidence_id||i)} 的原文定位">查看原文定位 →</button></article>`).join('')||'<div class="empty">暂无可定位的证据片段</div>';
 evidence.innerHTML=`<div class="decision-head"><span class="event-status ${abstain?'attention':'progress'}">${abstain?'ABSTAIN · 不能确诊':'候选分析 · 未确认'}</span><h3>${cases.length?html(cases[0].fault_name||cases[0].fault_id):'未识别到故障候选'}</h3><p>${cases.length?html(cases[0].cause_hypotheses?.[0]?.text||'需要独立证据验证可能机理'):'需补充上游诊断结果。'}</p></div><div class="evidence-focus"><div class="panel-head"><h3>证据链</h3><button class="btn small" type="button" id="workbench-evidence-open">查看完整出处 →</button></div><div class="evidence-filters" role="group" aria-label="按来源筛选证据">${tabs}</div><div class="evidence-list" id="workbench-evidence-list">${rows}</div><div class="evidence-none" id="workbench-evidence-none" hidden>该来源暂无可引用证据</div></div><div class="graph-workbench-link"><span>${abstain?'当前没有可证明根因的已审因果路径':'图谱关系待结合设备信息复核'}</span><button class="btn small" id="workbench-reasoning-open" type="button">查看多跳证据 →</button></div>`;
 $('#workbench-evidence-open').onclick=()=>showReportTab('evidence');$('#workbench-reasoning-open').onclick=()=>showReportTab('reasoning');
 $$('[data-evidence-filter]').forEach(button=>button.onclick=()=>{
   const active=button.dataset.evidenceFilter;$$('[data-evidence-filter]').forEach(x=>{x.classList.toggle('active',x===button);x.setAttribute('aria-pressed',String(x===button))});
   let visible=0;$$('#workbench-evidence-list [data-evidence-type]').forEach(row=>{row.hidden=active!=='all'&&row.dataset.evidenceType!==active;if(!row.hidden)visible++});$('#workbench-evidence-none').hidden=visible>0;
 });
 $$('[data-evidence-index]').forEach(button=>button.onclick=()=>inspectEvidence(Number(button.dataset.evidenceIndex)));
 const measures=cases.flatMap(c=>c.handling_measures||[]).slice(0,5);
 actions.innerHTML=`<div class="approval-block"><span>当前处置授权</span><strong>未批准自动执行</strong></div><h3>待完成事项</h3><ul class="workbench-todos">${measures.map(m=>`<li><span class="measure-tag">${html(/检查|核对|查看|记录|比对|读取/.test(m.action||'')&&!/重启|切换|复位|卸载|执行|发送指令/.test(m.action||'')?'可立即核验':/重启|切换|复位|卸载|执行|发送指令/.test(m.action||'')?'需审批后执行':'仅供研判')}</span>${html(m.action)}</li>`).join('')||'<li>补充日志或设备规程，完成专家核查。</li>'}</ul><button type="button" class="btn primary" id="workbench-review-open" ${can('reviewer')?'':'hidden'}>进入专家复核 →</button><button type="button" class="btn" id="workbench-ask">追问当前报告</button><button type="button" class="btn" id="workbench-report-open">查看决策报告 →</button>${can('operator')?'<button type="button" class="btn" id="workbench-supplement">补充材料并新建研判</button>':''}`;
 if($('#workbench-review-open'))$('#workbench-review-open').onclick=()=>useView('review');$('#workbench-report-open').onclick=()=>useView('report');$('#workbench-ask').onclick=()=>useView('assistant');if($('#workbench-supplement'))$('#workbench-supplement').onclick=()=>{
   if(S.busy)return toast('请等待当前分析结束');
   if(fileList().length||$('#mission-task').value!==$('#mission-task').defaultValue||$('#mission-scope').value){
     if(!confirm('新建补充研判会清空当前输入和附件。请重新添加本次要使用的材料。'))return;
     S.files={diagnosis_results:[],log_reports:[],references:[]};$('#mission-scope').value='';
   }
   useView('upload');$('#mission-task').value='基于任务 '+(S.selectedEvent||S.jobId)+' 追加证据，重新分析故障原因与处置建议';$('#mission-task').dispatchEvent(new Event('input'));};
}
function showReportTab(tab){
  S.reportTab=tab;
  if($('#screen-report').classList.contains('active'))renderReport();
  else {
    useView('report');
    const active=$('[data-report-tab][aria-selected="true"]');
    if(active&&S.report){
      active.focus({preventScroll:true});
      active.scrollIntoView({block:'nearest',inline:'nearest'});
    }
  }
}

function bindReportTabs(){
  const tabs=$$('[data-report-tab]');
  tabs.forEach((button,index)=>{
    button.onclick=()=>showReportTab(button.dataset.reportTab);
    button.onkeydown=event=>{
      const next={
        ArrowLeft:(index+tabs.length-1)%tabs.length,
        ArrowRight:(index+1)%tabs.length,
        Home:0,End:tabs.length-1
      }[event.key];
      if(!Number.isInteger(next)||event.altKey||event.ctrlKey||event.metaKey)return;
      event.preventDefault();
      const target=tabs[next];
      showReportTab(target.dataset.reportTab);
      target.focus();
    };
  });
  $('#report-collaboration').onclick=()=>useView('collaboration',S.jobId);
  $('#report-ask').onclick=()=>useView('assistant');
}


// Recent tasks come from the authenticated overview. Picking a job never starts a run.
const recentLists={
  archive:{version:0,items:[]},
  picker:{version:0,items:[],destination:'report'}
};

function clearTaskLists(){
  if($('#task-picker').open)$('#task-picker').close();
  for(const [name,list] of Object.entries(recentLists)){
    list.version++;list.items=[];
    $('#'+name+'-query').value='';
  }
  $('#picker-results').replaceChildren();
  $('#picker-status').textContent='';
  $('#archive-status').value='all';
  $('#archive-count').textContent='';
}

function taskMatches(item,status,query){
  if(status==='completed'&&item.status!=='SUCCEEDED')return false;
  if(status==='running'&&!['QUEUED','RUNNING'].includes(item.status))return false;
  if(status==='failed'&&item.status!=='FAILED')return false;
  const state=eventState(item);
  if(status==='attention'&&state.rank>=3)return false;
  const haystack=[item.job_id,item.task,item.fault_name,item.candidate,state.label].join(' ').toLowerCase();
  return query.toLowerCase().trim().split(/\s+/).every(word=>haystack.includes(word));
}

function renderTaskList(name){
  const picker=name==='picker',list=recentLists[name];
  const host=$(picker?'#picker-results':'#history-items');
  const status=picker?(list.destination==='assistant'?'completed':'all'):$('#archive-status').value;
  const query=$('#'+name+'-query').value;
  const items=list.items.filter(item=>taskMatches(item,status,query));
  $(picker?'#picker-status':'#archive-count').textContent='最近 '+list.items.length+' 项中匹配 '+items.length+' 项';
  host.replaceChildren();
  if(!items.length){
    const empty=document.createElement('p');empty.className='empty';
    empty.textContent=query?'没有匹配项，请调整关键词。':status==='completed'?'暂无可供追问的已完成报告。':'当前筛选下没有任务。';
    host.append(empty);return;
  }
  for(const item of items){
    const row=document.createElement('button'),state=eventState(item);
    row.type='button';row.className='history-item';
    row.dataset.historyJob=item.job_id;
    const date=new Date(item.created_at);
    const when=Number.isFinite(+date)?date.toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit'}):'';
    const title=item.fault_name||item.task||item.candidate||item.job_id;
    row.innerHTML=`<div><strong>${html(title)}</strong><span>${html([when,item.job_id].filter(Boolean).join(' · '))}</span></div><span class="event-status ${state.tone}">${html(state.label)}</span>`;
    row.onclick=async()=>{
      const destination=picker?list.destination:'report';
      if(picker)$('#task-picker').close();
      if(destination==='tools'||item.status!=='SUCCEEDED'){
        S.overview={...S.overview,recent_jobs:list.items};
        if(destination==='tools'){
          if(!useView('tools',null,item.job_id))return;
          if(item.status==='SUCCEEDED')openJob(item.job_id,'restore').catch(()=>toast('该任务的报告暂时无法读取'));
        }else enterEvent(item);
        return;
      }
      const identity=S.identity;
      row.disabled=true;
      try{await openJob(item.job_id,destination)}
      catch(error){if(identity===S.identity)toast('无法打开该报告：'+error.message)}
      finally{row.disabled=false}
    };
    host.append(row);
  }
}

async function loadTaskList(name){
  const picker=name==='picker',list=recentLists[name],version=++list.version;
  const host=$(picker?'#picker-results':'#history-items');
  const count=$(picker?'#picker-status':'#archive-count');
  list.items=[];host.replaceChildren();count.textContent='读取最近任务…';
  try{
    const overview=await scopeApi('/v1/platform/overview?limit=100');
    if(list.version!==version)return;
    list.items=overview.recent_jobs||[];
    renderTaskList(name);
  }catch(error){
    if(list.version!==version)return;
    count.textContent='任务读取失败：'+error.message;
    host.append(messageButton('重新加载',()=>loadTaskList(name)));
  }
}
function loadHistory(){return loadTaskList('archive')}

function openPicker(destination='report'){
  if(!can('viewer')||spaces?.writing||$('dialog[open]'))return;
  recentLists.picker.destination=destination;
  $('#picker-title').textContent=destination==='assistant'?'选择已完成的报告':destination==='tools'?'选择工具任务':'搜索任务';
  $('#picker-query').value='';
  $('#task-picker').showModal();$('#picker-query').focus();
  loadTaskList('picker');
}

function setMobileNavigation(open){
  $('#sidebar').classList.toggle('mobile-open',open);
  $('.nav-shade').hidden=!open;
  $('#mobile-nav').setAttribute('aria-expanded',String(open));
  if(open)$('#nav .nav-link.active')?.focus();
}

// Load work-only modules on demand. The standalone server has no simulation service.
const workPanels={
  tools:()=>import('./mission_tools.js').then(m=>m.mountTools),
  plugins:()=>import('./mission_plugins.js').then(m=>m.mountPlugins),
  live:()=>import('./mission_live.js').then(m=>m.mountLive)
};
let disposePanel, panelVersion=0;
function releasePanel(){
  ++panelVersion;
  disposePanel?.();disposePanel=null;
  for(const name of [...Object.keys(spacePanels),...Object.keys(workPanels)])$('#'+name+'-host').replaceChildren();
}
function workEnabled(view){
  return view==='upload'||view==='tools'||
    (document.body.dataset.extensions==='enabled'&&['plugins','live'].includes(view));
}
async function syncMode(view){
  releasePanel();
  const work=workEnabled(view);
  $('#work-actions').hidden=!work;
  for(const button of $$('[data-mode]')){
    button.setAttribute('aria-pressed',String(button.dataset.mode==='chat'?view==='assistant':work));
  }
  for(const button of $$('[data-work]')){
    button.hidden=!workEnabled(button.dataset.work);
    button.setAttribute('aria-pressed',String(button.dataset.work===view));
  }
  if(!work||view==='upload'||!can('operator'))return;
  const version=panelVersion,identity=S.identity,host=$('#'+view+'-host');
  const current=()=>version===panelVersion&&identity===S.identity&&can('operator');
  host.textContent='正在打开工作区…';
  try{
    const mount=await workPanels[view]();
    if(!current())return;
    host.replaceChildren();
    const manager=spaces,spaceId=project()?.id;
    disposePanel=mount({host,api,current,jobId:S.jobId,inProject,
      saveCard:spaceId?async card=>{
        if(!current()||manager!==spaces||spaceId!==project()?.id||!inProject(card.job_id))throw Error('请重新选择项目');
        return manager.saveCard(card);
      }:undefined,
      navigate:(target,id)=>{if(current()&&target==='board'&&spaceId===project()?.id)useView(target,id)},
      async askWindow(checked,stillLive){
        const valid=()=>current()&&stillLive();
        if(!valid())return;
        const {jobId:id,index,sha}=checked[0];
        const report=await openJob(id,'assistant',valid,{index,sha},checked);
        if(report&&chatVisible()&&S.jobId===id&&S.snapshot?.sha===sha){
          sendChat(checked[1]?'这两个窗口的诊断结果有哪些差异？':'本窗的检测结果和正式候选是什么？');
        }
      },
      chooseJob:()=>{if(current())openPicker('tools')},
      openJob:async (id,requested,stillLive=()=>true)=>{
        if(!current()||!id)return;
        if(!inProject(id)){
          if(!confirm('该任务尚未关联当前项目。关联并打开报告？'))return;
          await spaces.attach(id);
          if(!current())return;
        }
        const report=await openJob(id,'report',()=>current()&&stillLive(),requested);
        if(!report)throw new Error('任务已切换，请重新选择报告');
      }
    });
  }catch{
    if(!current())return;
    host.textContent='未能加载此工具。';
    host.append(messageButton('重试',()=>syncMode(view)));
  }
}
function bindModes(){
  $('[data-mode="chat"]').onclick=()=>useView('assistant');
  $('[data-mode="work"]').onclick=()=>useView('upload');
  for(const button of $$('[data-work]'))button.onclick=()=>useView(button.dataset.work);
}

function bindNavigation(){
  $('#running-task').onclick=()=>useView('plan');
  $('#workflow-resume').onclick=$('#workflow-return').onclick=()=>useView('workflow');
  $('#board-resume').onclick=()=>useView('board');
  $('#back-to-live').onclick=()=>useView('live');
  $('#project-memory').onclick=()=>{
    if(chatSession?.busy())return toast('请先等待当前回复或停止等待');
    spaces?.chooseMemory($('#chat-text'),S.jobId,useView);
  };
  $('#memory-resume').onclick=()=>spaces?.chooseMemory($('#space-goal'),'',useView);
  $('#goal-form').onsubmit=makeGuide;
  $('#guide-close').onclick=closeGuide;
  $('#guide-modal').oncancel=e=>{e.preventDefault();closeGuide()};
  for(const chip of $$('[data-goal]'))chip.onclick=()=>{
    $('#space-goal').value=chip.dataset.goal;
    $('#space-goal').focus();
  };
  $$('.nav-link[data-route]').forEach(b=>b.onclick=()=>useView(b.dataset.route));
  $('#mobile-nav').onclick=()=>setMobileNavigation(true);
  $('.nav-shade').onclick=()=>setMobileNavigation(false);
  $('#archive-query').oninput=$('#archive-status').onchange=()=>renderTaskList('archive');
  $('#task-search').onclick=()=>openPicker();
  $('#picker-close').onclick=()=>$('#task-picker').close();
  $('#picker-query').oninput=()=>renderTaskList('picker');
  $('#task-picker').onkeydown=e=>{
    if(e.isComposing)return;
    const rows=$$('#picker-results button');
    if(!rows.length)return;
    const i=rows.indexOf(e.target);
    if(e.key==='Enter'&&e.target.id==='picker-query'){e.preventDefault();rows[0].click()}
    if(e.key==='ArrowDown'||e.key==='ArrowUp'){
      e.preventDefault();
      const next=e.key==='ArrowDown'?i+1:i-1;
      if(next<0||next>=rows.length)$('#picker-query').focus();else rows[next].focus();
    }
  };
  document.addEventListener('keydown',e=>{
    if(e.isComposing||$('dialog[open]'))return;
    if(e.key==='Escape'&&$('#sidebar').classList.contains('mobile-open')){
      setMobileNavigation(false);$('#mobile-nav').focus();
    }
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'&&can('viewer')){
      e.preventDefault();openPicker();
    }
  });
}

function graphSvg(nodes,edges,focusedId=''){const pos={FAULT_MODE:[120,163],COMPONENT:[120,68],FAILURE_MECHANISM:[360,68],SYMPTOM:[605,68],VERIFICATION:[605,259],ACTION:[365,259],CONDITION:[845,259]};
  const visible=nodes.filter(n=>pos[n.entity_type]);
  const box=new Set(visible.map(n=>n.id));
  const lines=edges.filter(r=>box.has(r.source)&&box.has(r.target)).map(r=>{const a=nodes.find(n=>n.id===r.source),b=nodes.find(n=>n.id===r.target),pa=pos[a.entity_type],pb=pos[b.entity_type];return `<path class="graph-edge ${focusedId&&r.id===focusedId?'focused':focusedId?'dimmed':''}" d="M${pa[0]},${pa[1]} Q${(pa[0]+pb[0])/2},${(pa[1]+pb[1])/2-19} ${pb[0]},${pb[1]}"/>`}).join('');
  const blocks=visible.map(n=>{const [x,y]=pos[n.entity_type];return `<g><title>${html(n.name)}</title><rect class="graph-node" x="${x-91}" y="${y-34}" width="182" height="68" rx="12"/><text class="graph-label" x="${x}" y="${y-7}" font-size="12" text-anchor="middle">${html(kindZH[n.entity_type]||n.entity_type)}</text><text class="graph-label" x="${x}" y="${y+18}" text-anchor="middle">${html(String(n.name).slice(0,12))}</text></g>`}).join('');
  return `<svg viewBox="0 0 955 330" role="img" aria-label="候选故障知识关系图">${lines}${blocks}</svg>`;
}
function renderGraph(){const data=S.graph;if(!data)return;const domain=$('#graph-domain').value,q=$('#graph-search').value.trim().toLowerCase();const entity=new Map(data.entities.map(x=>[x.id,x]));const relation=new Map(data.relations.map(x=>[x.id,x]));const sources=new Map(data.sources.map(x=>[x.id,x]));
  const clusters=data.clusters.filter(c=>(!domain||c.domain===domain)&&(!q||[c.title,c.code,...(c.edge_ids||[]).flatMap(id=>{const r=relation.get(id);return r?[entity.get(r.source)?.name,entity.get(r.target)?.name]:[]})].some(v=>String(v||'').toLowerCase().includes(q))));
  if(!clusters.some(c=>c.code===S.graphCode))S.graphCode=clusters[0]?.code||'';
  $('#graph-topics').innerHTML=clusters.map(c=>`<button class="graph-topic ${c.code===S.graphCode?'active':''}" data-graph-code="${html(c.code)}"><strong>${html(c.title)}</strong><span>${html(domainZH[c.domain]||c.domain)} · ${html(c.code)}</span></button>`).join('')||'<div class="empty">没有匹配主题。</div>';
  $$('[data-graph-code]').forEach(b=>b.onclick=()=>{S.graphCode=b.dataset.graphCode;renderGraph()});
  const cluster=clusters.find(c=>c.code===S.graphCode);if(!cluster){$('#graph-detail').innerHTML='<div class="empty">请选择一个主题。</div>';return}
  const raw=(cluster.edge_ids||[]).map(id=>relation.get(id)).filter(Boolean);
  const selected=$('#graph-evidence')?.value||'all';const edges=raw.filter(e=>selected==='all'||(selected==='supported'?(e.source_ids||[]).length>0:e.review_status!=='APPROVED'));
  const ids=new Set(edges.flatMap(e=>[e.source,e.target])),nodes=[...ids].map(id=>entity.get(id)).filter(Boolean);
  const src=new Set(edges.flatMap(e=>e.source_ids||[]));
  const row=edges.map(e=>`<div class="graph-relation ${S.graphEdgeId===e.id?'selected':''}"><button type="button" class="graph-relation-button" data-focus-edge="${html(e.id)}">查看路径 · ${html(entity.get(e.source)?.name||'未知')} → ${html(entity.get(e.target)?.name||'未知')}</button><div class="graph-source">${html(e.source_summary_zh||'文献归纳，尚未审核')} · ${html(e.source_locator||'')}</div></div>`).join('');
  $('#graph-detail').innerHTML=`<div class="report-meta"><h2>${html(cluster.title)}</h2><span class="chip">${html(cluster.code)}</span></div><div class="warning-strip">公开来源整理的参考图谱，尚未经型号级确认，不参与自动确诊。</div>${graphSvg(nodes,edges,S.graphEdgeId)}<div>${row}</div><h2>参考来源</h2>${[...src].map(id=>{const s=sources.get(id);if(!s)return '';let href=null;try{const u=new URL(s.url);if(['https:','http:'].includes(u.protocol))href=u.href}catch{}return `<div class="graph-source">${html(s.title||id)} ${href?`<a target="_blank" rel="noopener noreferrer" href="${html(href)}">查看原文 ↗</a>`:''}</div>`}).join('')}`;
  $$('[data-focus-edge]').forEach(b=>b.onclick=()=>{S.graphEdgeId=b.dataset.focusEdge;renderGraph();$('#graph-detail').scrollIntoView({behavior:'smooth',block:'nearest'})});
}
async function loadGraph(){if(S.graph){renderGraph();return}try{const data=await api('/v1/platform/knowledge/public-seed');if(data.graph_kind!=='UNREVIEWED_PUBLIC_REFERENCE_SEED'||data.is_flight_qualified!==false)throw new Error('图谱来源与审核状态不符合预期');S.graph=data;renderGraph()}catch(e){$('#graph-detail').textContent='读取知识图谱失败：'+e.message}}
async function loadExpert(){
  if(!can('reviewer'))return;
  const identity=S.identity, view=panelVersion;
  const valid=()=>identity===S.identity&&view===panelVersion;
  $('#review-form-box').replaceChildren();
  $('#review-queue-items').replaceChildren();
  try{
    const expert=await api('/v1/platform/material-knowledge/review-session');
    if(!valid())return;
    S.expert=expert;
    $('#expert-status').textContent=expert.authenticated?'已登录：'+expert.reviewer:'专家未登录';
    $('#expert-login-panel').hidden=S.authMode==='accounts';
    $('#expert-credential').disabled=expert.authenticated;
    $('#expert-login').hidden=expert.authenticated;
    $('#expert-logout').hidden=!expert.authenticated||S.authMode==='accounts';
    $('#review-queue').hidden=!expert.authenticated;
    if(expert.authenticated)await Promise.all([loadReviewQueue(),renderReview()]);
    else $('#review-form-box').textContent='请先登录专家身份。';
  }catch(e){
    if(!valid())return;
    $('#expert-status').textContent='专家会话不可用';
    $('#review-queue').hidden=true;
    $('#review-form-box').textContent=e.message;
  }
}
async function loadReviewQueue(){
  const host=$('#review-queue-items'),expert=S.expert,view=panelVersion;
  const valid=()=>expert===S.expert&&view===panelVersion;
  try{
    const query=project()?'limit=200&space_id='+qs(project().id):'limit=40';
    const data=await api('/v1/platform/material-knowledge/report-reviews?'+query);
    if(!valid())return;
    host.innerHTML=(data.items||[]).filter(x=>inProject(x.job_id)).map(x=>`<button class="history-item" data-review-job="${html(x.job_id)}" type="button"><strong>${html(x.job_id)}</strong><span>${html(statusZH[x.status]||x.status)} · ${html(x.reviewed_count||0)}/${html(x.total_count||0)}</span></button>`).join('')||'<div class="empty">暂无待复核报告。</div>';
    $$('[data-review-job]').forEach(b=>b.onclick=()=>{const id=b.dataset.reviewJob;if(id!==S.jobId){focusTask(id);openJob(id,'review').catch(()=>toast('未能同步决策报告'))}renderReview()});
  }catch(e){if(valid())host.textContent='无法载入待办：'+e.message}
}

async function expertLogin(){const credential=$('#expert-credential').value;if(!credential)return toast('请输入专家凭据');try{await api('/v1/platform/material-knowledge/review-session',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({credential})});$('#expert-credential').value='';await loadExpert();toast('专家登录成功')}catch(e){toast('登录失败：'+e.message)}}
async function expertLogout(){try{await api('/v1/platform/material-knowledge/review-session',{method:'DELETE',expertWrite:true});S.expert=null;await loadExpert()}catch(e){toast(e.message)}}
let reviewRequest=0;
async function renderReview(){
  const host=$('#review-form-box'),jobId=S.jobId,expert=S.expert,view=panelVersion;
  const request=++reviewRequest;
  const valid=()=>request===reviewRequest&&jobId===S.jobId&&expert===S.expert&&view===panelVersion;
  if(!jobId||S.snapshot){
    host.textContent='请从待复核列表选择一份材料分析报告。';
    return;
  }
  host.textContent='正在读取复核事项…';
  const path=`/v1/platform/material-knowledge/report-reviews/${qs(jobId)}`;
  try{
    const detail=await api(path);
    if(!valid())return;
    if(detail.job_id!==jobId)throw new Error('报告与所选任务不一致');
    host.innerHTML=`<h2>${html(jobId)} · ${html(statusZH[detail.status]||detail.status)}</h2>${(detail.candidates||[]).map((c,i)=>`<form class="review-candidate" data-review-fault="${html(c.fault_id)}"><h3>${html(c.fault_name||c.fault_id)}</h3><div class="field"><label for="review-choice-${i}">复核意见</label><select id="review-choice-${i}" name="decision"><option value="EVIDENCE_INSUFFICIENT">证据不足</option><option value="FOLLOW_UP_HYPOTHESIS">支持继续排查</option><option value="NOT_SUPPORTED">不支持候选</option></select></div><div class="field"><label for="review-evidence-${i}">独立核验依据</label><input id="review-evidence-${i}" name="evidence_ref" placeholder="文献编号、检查单或任务记录" /></div><div class="field"><label for="review-note-${i}">复核说明</label><textarea id="review-note-${i}" name="note" rows="3" required minlength="8" placeholder="填写至少 8 个字的具体意见"></textarea></div><button class="btn primary" type="submit">保存复核记录</button></form>`).join('')}`;
    $$('[data-review-fault]').forEach(f=>f.onsubmit=async e=>{
      e.preventDefault();
      const submit=f.querySelector('button[type=submit]');
      if(!valid()||submit.disabled)return;
      const form=new FormData(f);
      const body={
        fault_id:f.dataset.reviewFault,decision:form.get('decision'),
        evidence_ref:String(form.get('evidence_ref')||''),note:String(form.get('note')||''),
        report_sha256:detail.report_sha256,expected_revision:detail.revision
      };
      submit.disabled=true;
      try{
        await api(path+'/decisions',{method:'POST',expertWrite:true,headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
        if(!valid())return;
        toast('已记录复核意见');
        await Promise.all([loadReviewQueue(),renderReview()]);
      }catch(err){
        if(valid()){submit.disabled=false;toast('保存失败：'+err.message)}
      }
    });
  }catch(e){if(valid())host.textContent='无法载入报告复核：'+e.message}
}
async function runGraphBuild(){if(!S.expert?.authenticated){await loadExpert();if(!S.expert?.authenticated)return toast('需要专家身份才能构建候选图谱')};const files=[...$('#graph-build-files').files],scope=$('#graph-build-scope').value.trim();if(!scope||files.length===0)return toast('请填写设备构型并选择参考文献');if(files.length>8)return toast('最多 8 份文献');const body=new FormData();for(const file of files)body.append('reference_files',file,file.name);body.append('equipment_scope',scope);body.append('max_chunks',String($('#graph-build-chunks').value||6));$('#graph-build-run').disabled=true;$('#graph-build-status').textContent='正在抽取候选实体与关系…';
  try{
    const res=await api('/v1/platform/material-knowledge/graph/build',{method:'POST',expertWrite:true,body});
    const statusLabels={SUCCEEDED:'候选关系已生成',PARTIAL:'部分片段处理失败',MODEL_NOT_CONFIGURED:'未配置图谱抽取模型',DISABLED:'图谱构建已停用',NO_VALID_RELATIONS:'未抽取到可审核的关系'};
    const count=Number(res.proposal_count||0),processed=Number(res.chunks_processed||0),total=Number(res.chunks_considered||0);
    const summary=[statusLabels[res.status]||'构建状态：'+res.status,`候选关系 ${count} 条 · 已处理片段 ${processed}/${total}`];
    if(res.chunks_truncated)summary.push(`另有 ${res.chunks_truncated} 个片段未分析`);
    if(res.extraction_errors?.length)summary.push(`部分片段抽取异常 ${res.extraction_errors.length} 条`);
    if(count)summary.push('已进入待审核区，不会自动写入正式图谱。');
    $('#graph-build-status').textContent=summary.join('。');
    if(count)toast('待审核候选关系已生成');
    else if(res.status==='MODEL_NOT_CONFIGURED')toast('请先在系统设置中配置图谱抽取模型');
  }catch(e){$('#graph-build-status').textContent='构建失败：'+e.message}
  finally{$('#graph-build-run').disabled=false}}
async function loadSettings(){if(!can('admin'))return;try{const [llm,engine]=await Promise.all([api('/v1/platform/settings/llm'),api('/v1/platform/settings/knowledge-engine')]);$('#llm-provider').value=llm.provider||'local-openai-compatible';$('#llm-url').value=llm.base_url||'';$('#llm-model').value=llm.model||'';$('#llm-key').value='';$('#llm-persist').checked=false;$('#llm-profile-name-field').hidden=true;$('#llm-mode-state').textContent=llm.persists_across_restart?'当前配置已设为持久化默认服务':'当前为进程配置；如需重启后继续使用，请勾选保存为默认服务';S.engine=engine;fillEngine(engine);}catch(e){$('#llm-result').textContent='配置读取失败：'+e.message}}
function fillEngine(record){
  const settings=record?.settings||{};
  const ids={embedding_model:'engine-embedding',vector_backend:'engine-backend',qdrant_url:'engine-qdrant-url',qdrant_collection:'engine-qdrant-collection',ocr_engine:'engine-ocr',ocr_languages:'engine-ocr-lang',graph_llm_model:'engine-graph-model',vision_endpoint:'engine-vision-url',vision_model:'engine-vision-model',vision_pages:'engine-vision-pages',rag_documents:'engine-docs',rag_sections:'engine-sections',rag_hits:'engine-hits'};
  for(const [field,id] of Object.entries(ids))$('#'+id).value=String(settings[field]??'');
  for(const [field,id] of [['community_llm_enabled','engine-community'],['graph_build_enabled','engine-graph-build'],['vision_enabled','engine-vision']])$('#'+id).checked=!!settings[field];
  $('#engine-state').textContent='向量存储：'+(settings.vector_backend||'sqlite')+' · 配置版本：'+(record?.revision||'默认');
}
function enginePayload(){
  if(!S.engine)throw new Error('请先读取当前引擎配置');
  const settings={...S.engine.settings};
  for(const [field,id] of Object.entries({embedding_model:'engine-embedding',vector_backend:'engine-backend',qdrant_url:'engine-qdrant-url',qdrant_collection:'engine-qdrant-collection',ocr_engine:'engine-ocr',ocr_languages:'engine-ocr-lang',graph_llm_model:'engine-graph-model',vision_endpoint:'engine-vision-url',vision_model:'engine-vision-model'}))settings[field]=$('#'+id).value.trim();
  for(const [field,id] of Object.entries({community_llm_enabled:'engine-community',graph_build_enabled:'engine-graph-build',vision_enabled:'engine-vision'}))settings[field]=$('#'+id).checked;
  for(const [field,id] of Object.entries({vision_pages:'engine-vision-pages',rag_documents:'engine-docs',rag_sections:'engine-sections',rag_hits:'engine-hits'}))settings[field]=Number($('#'+id).value||0);
  return settings;
}
async function saveEngine(e){e.preventDefault();if(!can('admin'))return;$('#engine-result').textContent='正在保存配置…';try{
    const data=await api('/v1/platform/settings/knowledge-engine',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({settings:enginePayload(),expected_revision:S.engine.revision})});
    S.engine=data;fillEngine(data);$('#engine-result').textContent='知识引擎配置已保存；后续任务使用最新版本。';toast('配置已更新');
  }catch(err){$('#engine-result').textContent='保存失败：'+err.message}
}
async function probeEngine(){if(!can('admin'))return;$('#engine-result').textContent='正在检测本地依赖…';try{
  const data=await api('/v1/platform/settings/knowledge-engine/probe',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(enginePayload())});
  $('#engine-result').textContent=JSON.stringify(data).slice(0,1500)
}catch(err){$('#engine-result').textContent='检测失败：'+err.message}}
async function saveLLM(e){
  e.preventDefault();if(!can('admin'))return;
  const body={enabled:true,provider:$('#llm-provider').value,base_url:$('#llm-url').value.trim(),model:$('#llm-model').value.trim(),api_key:$('#llm-key').value||null};
  const persist=$('#llm-persist').checked;
  try{
    if(persist){
      const name=$('#llm-profile-name').value.trim();if(!name)throw new Error('请为默认模型配置填写名称');
      const result=await api('/v1/platform/settings/llm/profiles',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,settings:body,make_default:true,activate:true})});
      $('#llm-mode-state').textContent='已保存为默认配置 · 重新启动仍可读取';
      $('#llm-result').textContent=result.secret_persisted===false?'模型已激活，但密钥未安全持久化；重启后可能需要重新配置密钥。':'模型已检测通过，并已设置为默认配置。';
    }else{
      await api('/v1/platform/settings/llm',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
      $('#llm-mode-state').textContent='仅当前服务进程生效，重启可能丢失';$('#llm-result').textContent='临时模型配置已生效。';
    }
    $('#llm-key').value='';toast('模型配置已更新');
  }catch(err){$('#llm-result').textContent='保存失败：'+err.message}
}
async function testLLM(){const body={enabled:true,provider:$('#llm-provider').value,base_url:$('#llm-url').value.trim(),model:$('#llm-model').value.trim(),api_key:$('#llm-key').value||null};$('#llm-result').textContent='正在检测模型…';try{const data=await api('/v1/platform/settings/llm/test',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});$('#llm-result').textContent=JSON.stringify(data).slice(0,1200)}catch(e){$('#llm-result').textContent='检测失败：'+e.message}}
function bind(){
  bindChat();
  let pTheme='light',pFont='standard';try{pTheme=localStorage.getItem('astrograph-mission-theme-v1')||pTheme;pFont=localStorage.getItem('astrograph-mission-size-v1')||pFont}catch{}applyTheme(pTheme);applySize(pFont);
  $('#theme-select').onchange=e=>applyTheme(e.target.value);$('#font-select').onchange=e=>applySize(e.target.value);window.matchMedia?.('(prefers-color-scheme: light)')?.addEventListener?.('change',()=>{if($('#theme-select').value==='system')applyTheme('system')});
  bindNavigation();bindModes();
  $('#identity-trigger').onclick=()=>{if(S.authMode==='accounts'){if(S.identity)$('#identity-modal').showModal();else $('#account-modal').showModal()}else $('#identity-modal').showModal()};$('#identity-login').onclick=loginToken;$('#identity-logout').onclick=clearToken;$('#account-form').onsubmit=accountLogin;
  $('#command-first-create').onclick=()=>useView('upload');$('#command-first-demo').onclick=()=>{useView('upload');$('#demo-modal').showModal();loadDemos()};$('#command-refresh').onclick=loadCommand;$('#command-filter').onchange=renderCommand;$('#command-create').onclick=()=>useView('upload');$('#command-open-history').onclick=()=>useView('history');$('#command-open-review').onclick=()=>useView('review');$('#workbench-open-report').onclick=()=>useView('report');$('#identity-open-users').onclick=()=>{if($('#identity-modal').open)$('#identity-modal').close();useView('users')};
  $('#analysis-thinking-toggle').onclick=()=>{const body=$('#analysis-thinking-body'),expanded=!body.hidden;body.hidden=expanded;$('#analysis-thinking-toggle').setAttribute('aria-expanded',String(!expanded))};
  bindAnalysisInputs();
  $('#analysis-engine-toggle').onclick=event=>{
    event.stopPropagation();
    const menu=$('#analysis-engine-menu');
    menu.hidden=!menu.hidden;
    $('#analysis-engine-toggle').setAttribute('aria-expanded',String(!menu.hidden));
  };
  $('#analysis-engine-menu').onclick=event=>event.stopPropagation();
  $('.analysis-engine-control').onkeydown=event=>{
    if(event.key==='Escape'){closeEngineMenu();$('#analysis-engine-toggle').focus()}
  };
  document.addEventListener('click',closeEngineMenu);
  $('#open-demo').onclick=()=>{$('#demo-modal').showModal();loadDemos()};$('#mission-preflight').onclick=preflight;$('#mission-start').onclick=startJob;
  bindReportTabs();
  $('#report-review-jump').onclick=()=>useView('review');$('#report-export-json').onclick=()=>exportReport('json');$('#report-export-md').onclick=()=>exportReport('md');
  $('#refresh-history').onclick=loadHistory;$('#graph-search').oninput=renderGraph;$('#graph-domain').onchange=renderGraph;$('#graph-evidence').onchange=renderGraph;
  $('#knowledge-review-refresh').onclick=loadKnowledgeReview;$$('[data-knowledge-tab]').forEach(b=>b.onclick=()=>{S.knowledgeTab=b.dataset.knowledgeTab;$$('[data-knowledge-tab]').forEach(x=>x.classList.toggle('active',x===b));loadKnowledgeReview()});$('#graph-knowledge-review-link').onclick=()=>useView('knowledge-review');$('#users-refresh').onclick=loadUsers;$('#users-create-form').onsubmit=createUser;$('#evidence-detail-close').onclick=()=>$('#evidence-detail').close();$('#service-status-open').onclick=openServiceStatus;$('#service-close').onclick=()=>$('#service-modal').close();$('#service-probe').onclick=probeServices;$('#expert-login').onclick=expertLogin;$('#expert-logout').onclick=expertLogout;$('#graph-build-run').onclick=runGraphBuild;$('#llm-persist').onchange=e=>$('#llm-profile-name-field').hidden=!e.target.checked;$('#llm-form').onsubmit=saveLLM;$('#llm-test').onclick=testLLM;$('#engine-form').onsubmit=saveEngine;$('#engine-probe').onclick=probeEngine;
  window.addEventListener('hashchange',()=>{const route=location.hash.slice(1);if(document.getElementById('screen-'+route))useView(route)});
}
async function main(){bind();
  try{const cfg=await api('/v1/platform/auth/status');S.authMode=cfg.mode||'local';
    if(S.authMode==='accounts'){
      try{S.token=sessionStorage.getItem('astrograph-account-session')||''}catch{}
      S.accountInit=!!cfg.bootstrap_required;
      $('#account-modal-title').textContent=S.accountInit?'初始化系统管理员':'登录 AstroGraph';
      $('#account-submit').textContent=S.accountInit?'创建管理员并登录':'登录';
      $('#account-display-box').hidden=!S.accountInit;$('#account-setup-box').hidden=!S.accountInit;
      $('#identity-modal').querySelector('#identity-close').textContent='关闭';
    }
  }catch{}
  const incomingJob=new URLSearchParams(location.search).get('job');
  let restoreWindow=null;
  await refreshIdentity();
  if(S.identity&&!incomingJob){
    const saved=history.state;
    if(project()){
      if(inProject(saved?.jobId))S.jobId=saved.jobId;
    }else if(!saved?.spaceId){
      try{if(['local','disabled'].includes(S.identity.mode))S.jobId=localStorage.getItem('astrograph-mission-job-id')||'';
        else localStorage.removeItem('astrograph-mission-job-id')}catch{}
      if(saved?.jobId)S.jobId=saved.jobId;
    }
    if(workEnabled('live')&&saved?.jobId===S.jobId&&saved?.snapshot)restoreWindow=saved.snapshot;
  }
  const route=location.hash.slice(1);if(document.getElementById('screen-'+route))useView(route);else useView('command');
  if(incomingJob&&S.identity){
    const view=panelVersion,identity=S.identity;
    const valid=()=>identity===S.identity&&view===panelVersion&&inProject(incomingJob);
    try{
      await loadCommand();
      if(!valid())return;
      let item=S.overview?.recent_jobs?.find(x=>x.job_id===incomingJob);
      if(!item){
        const job=await api('/v1/platform/jobs/'+qs(incomingJob));
        if(!valid()||job.job_id!==incomingJob)return;
        item=job;
        if(S.overview)S.overview.recent_jobs.push(item);
      }
      enterEvent(item);
    }catch(e){if(valid())toast('事件读取失败：'+e.message)}
  }
  if(!incomingJob&&S.identity&&S.jobId){
    try{await openJob(S.jobId,'restore',()=>true,restoreWindow)}
    catch{if(restoreWindow)toast('原诊断窗口暂不可用，请返回仿真重新选择。')}
  }
}
main();
