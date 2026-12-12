// A project plugin is a named configuration of a built-in, read-only adapter.
// No URL, script, or executable instruction can be supplied by a project.
import {executeToolStep,toolCatalog} from './mission_tools.js';

const capacity=24;
const descriptor=kind=>toolCatalog.find(tool=>tool.id===kind);
const id=()=>Array.from(crypto.getRandomValues(new Uint8Array(16)),x=>x.toString(16).padStart(2,'0')).join('');
const isReport=job=>job.status==='SUCCEEDED'&&job.artifact_kind==='RESULT_LOG_REVIEW';
const jobName=row=>(row.fault_name||row.task||row.candidate||'任务').slice(0,42)+' · '+row.job_id.slice(-8);
const inputType=kind=>kind==='graph.search'?'检索关键词':kind==='job.diagnostics'?'项目任务':'已完成的材料报告';
const paths={
  'job.diagnostics':'M2 12h5l3-8 4 16 3-8h5',
  'review.status':'M9 5H5v16h14V5h-4M9 3h6v4H9zM8 14l3 3 5-6',
  'graph.search':'M10 6a3 3 0 1 0 6 0 3 3 0 1 0-6 0M2 18a3 3 0 1 0 6 0 3 3 0 1 0-6 0M16 18a3 3 0 1 0 6 0 3 3 0 1 0-6 0M7 15l4-6m4 0 3 6M8 18h8',
  'report.evidence':'M4 20h16M6 16V9m6 7V4m6 12v-5',
  'report.gaps':'M4 7V4h16v16H4v-3m0-5h8m-3-3 3 3-3 3',
};

function text(tag,value,cls) {
  const el=document.createElement(tag);
  el.textContent=value;
  if(cls)el.className=cls;
  return el;
}

export function mountRegistry({host,space,items=[],jobId,current,api,update,canEdit,createProject,navigate,checkPlugin,toast}) {
  const root=text('div','','mission-registry');
  host.replaceChildren(root);
  const find=selector=>root.querySelector(selector);
  const active=()=>root.parentNode===host&&current();
  const editable=!!space&&canEdit;
  const members=new Set(space?.job_ids);
  const jobs=items.filter(row=>members.has(row.job_id)&&/^JOB-[A-F0-9]{24}$/.test(row.job_id));
  const linked=plugin=>space?.workflow?.steps?.some(step=>step.plugin_id===plugin.id);
  let plugins=space?.plugins||[];
  let selected=plugins[0], kind=selected?.kind||toolCatalog[0].id;
  let writing=false, query=null;
  root.innerHTML=`
    <header class="screen-head">
      <div><h1>插件中心</h1><p data-mr-project></p></div>
      <button class="btn primary" data-mr-register>＋ 注册插件</button>
    </header>
    <div class="mr-grid">
      <section class="mr-panel mr-library">
        <header><h2>内置工具</h2><span class="mr-badge">只读</span></header>
        <div data-mr-tools></div>
        <p>选择工具，配置名称和参数后注册到项目。仅使用平台固定接口，不运行外部脚本。</p>
      </section>
      <div class="mr-workspace">
        <section class="mr-panel mr-project">
          <header><h2>项目插件</h2><small data-mr-count></small></header>
          <div data-mr-plugins></div>
          <p data-mr-feedback role="alert"></p>
        </section>
        <section class="mr-panel mr-preview" aria-label="插件预览"></section>
      </div>
    </div>
    <dialog class="modal mr-settings" aria-labelledby="mr-title">
      <form>
        <h2 id="mr-title"></h2>
        <label>插件名称<input data-mr-name required autocomplete="off" placeholder="为本次核查命名，最多 48 字"></label>
        <label>内置工具<select data-mr-kind></select></label>
        <label>检索关键词<input data-mr-keyword placeholder="例如反作用轮，最多 100 字"></label>
        <p data-mr-description></p>
        <p data-mr-lock></p>
        <label class="mr-switch"><input type="checkbox" data-mr-enabled>启用此插件</label>
        <p>注册只保存配置。试运行和编排均沿用当前账号的任务访问权限。</p>
        <p role="alert" data-mr-error></p>
        <footer><button type="button" class="btn" data-mr-cancel>取消</button>
          <button type="submit" class="btn primary" data-mr-save>保存配置</button></footer>
      </form>
    </dialog>`;
  const tools=find('[data-mr-tools]'), list=find('[data-mr-plugins]'), preview=find('.mr-preview');
  const register=find('[data-mr-register]'),notice=find('[data-mr-feedback]');
  const modal=find('dialog'),form=find('form'),name=find('[data-mr-name]'),type=find('[data-mr-kind]');
  const keyword=find('[data-mr-keyword]'), enabled=find('[data-mr-enabled]'),error=find('[data-mr-error]');
  find('[data-mr-project]').textContent=space?.name||'全部任务';
  register.hidden=!editable;

  function button(label,attribute,run,cls='btn small'){
    const el=text('button',label,cls);
    el.type='button';
    el.setAttribute('data-mr-'+attribute,'');
    el.onclick=()=>{if(active()&&!writing&&root.contains(el))run()};
    return el;
  }
  function cancelQuery(){
    if(query){
      preview.querySelector('[data-mr-result]').replaceChildren();
      preview.querySelector('[data-mr-run]').disabled=false;
    }
    query?.abort();
    query=null;
  }
  function choose(tool,plugin) {
    kind=tool;
    selected=plugin;
    notice.textContent='';
    render();
  }
  for(const tool of toolCatalog) {
    const b=button('','adapter',()=>choose(tool.id),'mr-choice');
    b.dataset.mrAdapter=tool.id;
    b.innerHTML='<svg class="line-icon" viewBox="0 0 24 24" aria-hidden="true"><path/></svg>';
    b.querySelector('path').setAttribute('d',paths[tool.id]);
    const detail=text('span','');
    detail.append(text('strong',tool.name),text('small',inputType(tool.id)));
    b.append(detail);
    tools.append(b);
    type.add(new Option(tool.name,tool.id));
  }

  async function save(next,focus) {
    if(!active()||writing||!editable)return;
    writing=true;
    cancelQuery();
    const feedback=modal.open?error:notice;
    feedback.textContent='';
    form.inert=find('.mr-grid').inert=true;
    register.disabled=true;
    try {
      const saved=await update({plugins:next});
      if(!active())return;
      plugins=saved.plugins;
      if(modal.open)modal.close();
      const item=plugins.find(p=>p.id===focus)||plugins[0];
      choose(item?.kind||kind,item);
      toast('项目插件已更新');
    } catch(err) {
      if(active())feedback.textContent=err.status===409?'项目已更新，请保留草稿并刷新页面。':'未能保存插件配置，请核对名称和参数后重试。';
    } finally {
      writing=false;
      form.inert=find('.mr-grid').inert=false;
      register.disabled=plugins.length>=capacity;
    }
  }

  function edit(plugin) {
    if(!active()||!editable||writing||(!plugin&&plugins.length>=capacity))return;
    cancelQuery();
    const locked=!!plugin&&linked(plugin);
    const original=plugin||{name:descriptor(kind).name,kind,keyword:'',enabled:true};
    find('#mr-title').textContent=plugin?'编辑项目插件':'注册项目插件';
    name.value=original.name;
    type.value=original.kind;
    keyword.value=original.keyword;
    enabled.checked=original.enabled;
    type.disabled=keyword.disabled=locked;
    find('[data-mr-lock]').textContent=locked?'计划正在使用此配置。若需更换工具或参数，请先移除对应步骤并保存计划。':'';
    error.textContent='';
    type.onchange=()=>{
      const tool=descriptor(type.value);
      keyword.parentElement.hidden=tool.input!=='search';
      find('[data-mr-description]').textContent=tool.description+'。输入为'+inputType(tool.id)+'。';
    };
    type.onchange();
    form.onsubmit=event=>{
      event.preventDefault();
      const title=name.value.trim();
      const key=type.value==='graph.search'?keyword.value.trim():'';
      if(!title||[...title].length>48){error.textContent='名称须为 1 至 48 字。';return}
      if(plugins.some(p=>p.id!==plugin?.id&&p.name.toLowerCase()===title.toLowerCase())){
        error.textContent='项目内已有同名插件，请修改名称。';return
      }
      if(type.value==='graph.search'&&(!key||[...key].length>100)){
        error.textContent='检索关键词须为 1 至 100 字。';return
      }
      const item={id:plugin?.id||id(),kind:type.value,keyword:key,name:title,enabled:enabled.checked};
      if(locked&&(item.kind!==plugin.kind||item.keyword!==plugin.keyword))return;
      save(plugin?plugins.map(p=>p.id===item.id?item:p):[item,...plugins],item.id);
    };
    modal.showModal();
    name.select();
  }
  find('[data-mr-cancel]').onclick=()=>{if(!writing)modal.close()};
  modal.oncancel=e=>{if(writing)e.preventDefault()};
  register.onclick=()=>edit();

  function render() {
    cancelQuery();
    register.disabled=plugins.length>=capacity;
    for(const el of tools.children)el.setAttribute('aria-pressed',String(el.dataset.mrAdapter===kind));
    find('[data-mr-count]').textContent=space?'已启用 '+plugins.filter(p=>p.enabled).length+' · '+plugins.length+' / '+capacity:'';
    list.replaceChildren();
    if(!space){
      list.append(text('p','选择一个项目，查看已注册的插件。'));
      if(canEdit)list.append(button('新建项目','create',createProject));
    }else if(!plugins.length){
      list.append(text('p',canEdit?'尚未注册插件。选择内置工具，点击“注册插件”开始配置。':'此项目暂未注册插件。'));
    }
    for(const plugin of plugins){
      const b=button('','instance',()=>{
        choose(plugin.kind,plugin);
        list.querySelector('[aria-pressed=true]')?.focus({preventScroll:true});
      },'mr-choice');
      b.dataset.mrInstance=plugin.id;
      b.title=plugin.name;
      b.setAttribute('aria-pressed',String(plugin===selected));
      const detail=text('span','');
      detail.append(text('strong',plugin.name),text('small',descriptor(plugin.kind).name));
      b.append(detail,text('span',plugin.enabled?'已启用':'已停用',plugin.enabled?'mr-on':'mr-off'));
      list.append(b);
      if(plugin===selected)list.scrollTop=Math.max(0,b.offsetTop-list.clientHeight+b.offsetHeight);
    }
    if(plugins.length>=capacity)list.append(text('p','已达到项目上限，移除闲置配置后可继续注册。'));
    inspect();
  }

  function inspect() {
    const tool=descriptor(kind), item=selected;
    const head=text('header',''),actions=text('div','','mr-actions');
    head.append(text('h2',item?.name||tool.name),text('span',item?'项目配置':'内置工具','mr-badge'));
    preview.replaceChildren(head,text('p',tool.description+'。'),actions);
    actions.append(text('code',kind));
    if(!item){
      preview.append(text('p','输入为'+inputType(kind)+'。注册后可预览参数并单独试运行。'));
      return;
    }
    const locked=linked(item);
    if(editable){
      const remove=button('删除','remove',()=>{
        if(!locked&&confirm('删除项目插件“'+item.name+'”？已保存的运行记录将保留。'))
          save(plugins.filter(p=>p.id!==item.id));
      },'text-btn mr-remove');
      remove.disabled=locked;
      actions.append(button('编辑','edit',()=>edit(item)),
        button(item.enabled?'停用':'启用','toggle',()=>save(plugins.map(p=>p===item?{...p,enabled:!p.enabled}:p),item.id)),remove);
    }
    if(locked)preview.append(text('p','计划中已使用。请先移除对应步骤并保存计划，再更换参数或删除配置。'));
    if(!editable) {
      preview.append(text('p',item.keyword?'检索词 · '+item.keyword:'需要'+inputType(kind)));
      return;
    }
    const block=text('div','','mr-launch'), control=text('div','','mr-actions');
    const search=tool.input==='search';
    const job=text('select','');
    const args=text('small',''), result=text('div','','mr-result');
    result.dataset.mrResult='';
    result.setAttribute('role','status');
    const run=button('只读试运行','run',async()=>{
      if(!item.enabled||!ready()||query)return;
      const token=query=new AbortController();
      const currentRun=()=>active()&&query===token;
      const step={kind:item.kind,keyword:item.keyword,job_id:job.value};
      result.textContent='正在核对插件配置…';
      run.disabled=true;
      try {
        if(checkPlugin)await checkPlugin(item.id);
      }catch{
        if(currentRun()){
          cancelQuery();
          result.textContent='插件配置无法核对，请刷新项目后重试。';
        }
        return;
      }
      if(!currentRun())return;
      result.textContent='正在读取…';
      try {
        const output=await executeToolStep({api,step,members,current:currentRun,signal:token.signal});
        if(!currentRun())return;
        result.replaceChildren(text('strong','试运行结果'),text('p',output));
      }catch(e){
        if(currentRun())result.textContent=e.message;
      }finally{
        if(currentRun()){query=null;run.disabled=false}
      }
    },'btn primary');
    const add=button('加入编排','workflow',()=>{
      if(item.enabled)navigate('workflow',{pluginId:item.id,jobId:job.value});
    },'btn');
    const ready=()=>search||!!job.value;
    const refresh=()=>{
      cancelQuery();
      result.replaceChildren();
      args.textContent=search?'检索词 · '+item.keyword:job.value||'暂无适用任务，可先加入计划后再关联。';
      run.disabled=!item.enabled||!ready();
      add.disabled=!item.enabled;
    };
    if(!search){
      const label=text('label',inputType(kind));
      job.dataset.mrJob='';
      const eligible=jobs.filter(row=>kind==='job.diagnostics'||isReport(row));
      job.replaceChildren(...eligible.map(row=>new Option(jobName(row),row.job_id)));
      if(eligible.some(row=>row.job_id===jobId))job.value=jobId;
      job.disabled=!item.enabled||!eligible.length;
      job.onchange=refresh;
      label.append(job);
      block.append(label);
    }
    control.append(run,add);
    block.append(args,control,text('small',item.enabled?'试运行只读查询，不写入运行记录。加入编排后请核对并保存草稿。':'已停用，请启用后再试运行或加入编排。'));
    preview.append(block,result);
    refresh();
  }
  render();
  function dispose() {
    cancelQuery();
    if(modal.open)modal.close();
    root.remove();
  }
  dispose.canLeave=()=>!writing;
  return dispose;
}
