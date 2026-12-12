// A project stores references, notes and explicitly saved excerpts. The jobs stay in the shared archive.
const base='/v1/platform/mission/spaces';
const $=selector=>document.querySelector(selector);
const node=(tag,text,style='')=>{
  const el=document.createElement(tag);
  el.textContent=text;
  el.className=style;
  return el;
};
function button(text,action,style='btn'){
  const b=node('button',text,style);
  b.type='button';
  b.onclick=action;
  return b;
}
const json=(method,data)=>({method,headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
const conflict='项目已在另一窗口更新，请保留尚未保存的内容并刷新页面。';

const makeId=()=>Array.from(crypto.getRandomValues(new Uint8Array(16)),n=>n.toString(16).padStart(2,'0')).join('');
const cardLabels={observation:'观测记录',hypothesis:'待核验假设',check:'核查项',note:'笔记'};

function displayProgress(space){
  const resume=$('#project-resume');
  resume.hidden=!space;
  if(!space){
    for(const node of resume.querySelectorAll('strong,small'))node.textContent='';
    $('#workflow-resume progress').value=0;
    return;
  }
  const steps=space.workflow?.steps||[],done=steps.filter(step=>step.done).length;
  $('#workflow-count').textContent=steps.length?done+' / '+steps.length:'新建 →';
  $('#workflow-resume strong').textContent=space.workflow?.goal||'安排步骤与工具查询';
  const progress=$('#workflow-resume progress');
  progress.max=steps.length||1;
  progress.value=done;
  const cards=space.cards||[],pins=cards.filter(card=>card.pinned);
  $('#board-count').textContent=cards.length+' 张卡片';
  $('#board-resume strong').textContent=cards.length?'核查中 '+cards.filter(c=>c.lane==='checking').length+' 项':'整理证据与假设';
  $('#board-checking').textContent=cards.length?'待整理 '+cards.filter(c=>c.lane==='inbox').length+' 项 · 已归档 '+cards.filter(c=>c.lane==='archived').length+' 项':'从问答摘录或证据原文开始';
  $('#memory-count').textContent=pins.length+' 条置顶';
  $('#memory-resume strong').textContent=pins[0]?.title||'保留后续核查线索';
  $('#memory-hint').textContent=pins.length?'选择一条带入研判目标 →':'在画布上置顶卡片 →';
}

// Bringing a memory into a draft is an explicit copy, never an invisible model context.
export function chooseMemory({cards,target,jobId='',navigate}){
  const modal=$('#memory-dialog'),select=$('#memory-select'),preview=$('#memory-preview');
  const insert=$('#memory-insert'),locate=$('#memory-locate');
  if(!cards.length)return navigate('board');
  select.replaceChildren(...cards.map(card=>new Option(card.title,card.id)));
  const selected=()=>cards.find(card=>card.id===select.value);
  function show(){
    const card=selected();
    const origin=[cardLabels[card.kind],card.job_id||'项目通用',...card.evidence_ids].join(' · ');
    preview.replaceChildren(node('small',origin),node('p',card.body));
    const different=jobId&&card.job_id&&card.job_id!==jobId;
    insert.hidden=!!different;
    if(different){
      preview.append(node('p','此记录来自另一份报告。请从画布打开原任务核对。','memory-note'));
      return;
    }
    const label=node('label','拟带入的文字');
    const field=node('textarea','');
    field.rows=3;
    field.id='memory-text';
    label.htmlFor=field.id;
    const prefix=target.value.trim()?target.value.trim()+'\n':'';
    const maximum=Math.max(0,target.maxLength-prefix.length);
    field.maxLength=maximum;
    const excerpt='【项目记录，待核验】'+card.title+' · '+card.body;
    field.value=excerpt.slice(0,maximum).replace(/[\uD800-\uDBFF]$/,'');
    const count=node('small','');
    field.oninput=()=>{
      count.textContent=maximum
        ? (excerpt.length>maximum?'原文较长，请核对选段。':'')+'可用 '+maximum+' 字，已选 '+field.value.length+' 字'
        : '输入框已满，请先缩短草稿。';
      insert.disabled=!field.value.trim()||field.value.length>maximum;
    };
    field.oninput();
    preview.append(label,field,count);
    insert.onclick=()=>{
      if(!insert.disabled&&modal.open&&target.isConnected&&target.offsetWidth){
        target.value=prefix+field.value;
        target.dispatchEvent(new Event('input'));
        modal.close();
        target.focus();
      }
    };
  }
  select.onchange=show;
  if(jobId)select.value=(cards.find(c=>c.job_id===jobId)||cards.find(c=>!c.job_id)||cards[0]).id;
  $('#memory-close').onclick=()=>modal.close();
  locate.onclick=()=>{const id=selected().id;modal.close();navigate('board',id)};
  modal.onclose=()=>{
    select.replaceChildren();preview.replaceChildren();
    select.onchange=insert.onclick=locate.onclick=modal.onclose=null;
  };
  show();
  modal.showModal();
}

export async function connectSpaces({api,selected,canEdit,current,canLeave,change,toast,shared}){
  const {spaces}=await api(base,{cache:'no-store'});
  if(!current()||!Array.isArray(spaces))return null;
  let active=spaces.find(item=>item.id===selected)||null;
  let disposed=false, writing=false, version=0;
  const valid=()=>!disposed&&current();
  const dialog=$('#space-modal'),body=$('#space-body'),error=$('#space-error');
  const interactive=['workflow','board'].map(name=>$('[data-route="'+name+'"]'));
  function render(){
    for(const link of interactive)link.hidden=!active&&!canEdit;
    displayProgress(active);
    $('#space-label').textContent=active?.name||'全部任务';
    $('#space-toggle').title='切换项目 · '+$('#space-label').textContent;
    $('#space-heading').textContent=active?.name||'卫星故障诊断智能体空间';
    $('.space-switch').hidden=false;
    $('#space-new').hidden=!canEdit;
    $('#space-manage').hidden=!canEdit;
    $('#space-manage').textContent=active?'管理项目':'新建项目';
    $('#space-link').hidden=!active||!canEdit;
  }
  function show(title){
    if(!valid()||writing)return;
    ++version;
    error.textContent='';
    body.replaceChildren();
    $('#space-title').textContent=title;
    if(!dialog.open)dialog.showModal();
    return version;
  }
  function close(){
    ++version;
    dialog.close();
    body.replaceChildren();
  }
  function select(next,view,seed){
    if(!valid())return;
    active=next;
    render();
    close();
    change(view,seed);
  }
  async function write(fn){
    if(!valid()||!canEdit||writing)throw Error('正在保存项目，请稍后重试。');
    writing=true;
    body.inert=true;
    $('#space-close').disabled=true;
    try{
      return await fn();
    }catch(e){
      if(e.status===409)e.message=conflict;
      throw e;
    }finally{
      writing=false;
      if(valid()){
        body.inert=false;
        $('#space-close').disabled=false;
      }
    }
  }
  async function update(patch){
    const {id,name,revision,note,job_ids,clips}=active;
    const saved=await write(()=>api(base+'/'+id,json('PUT',{name,revision,note,job_ids,clips,...patch})));
    if(!valid()||id!==active.id)throw Error('已切换项目');
    spaces[spaces.findIndex(item=>item.id===id)]=active=saved;
    render();
    return saved;
  }
  async function attach(id){
    if(active&&!active.job_ids.includes(id)){
      if(active.job_ids.length>=200)throw Error('项目已关联 200 个任务，请先移除部分关联。');
      await update({job_ids:[id,...active.job_ids]});
    }
  }
  async function saveClip(clip){
    if(!active?.job_ids.includes(clip.job_id))throw Error('请先切换到该任务所属项目');
    if(active.clips.some(c=>['job_id','question','answer','source'].every(key=>c[key]===clip[key])))return;
    if(active.clips.length>=80)throw Error('项目已有 80 条摘录，请先整理成果。');
    if(clip.answer.length>12000||clip.evidence_ids.length>100)throw Error('回答过长，请缩小问题范围后再保存。');
    const id=makeId();
    await update({clips:[{...clip,id},...active.clips]});
  }
  async function saveCard(fields){
    if(!active||fields.job_id&&!active.job_ids.includes(fields.job_id))throw Error('任务已不在此项目中');
    const cards=active.cards||[];
    const existing=cards.find(c=>['job_id','title','kind','body'].every(k=>c[k]===fields[k])&&
      JSON.stringify(c.evidence_ids)===JSON.stringify(fields.evidence_ids));
    if(existing)return existing;
    if(cards.length>=100)throw Error('画布已满，请先整理卡片。');
    const card={...fields,id:makeId(),pinned:false,lane:'inbox'};
    await update({cards:[card,...cards]});
    return card;
  }
  function visibilityNotice(){
    return node('p',shared?'当前模式共用项目。能访问此平台的用户也能查看这些笔记和问答摘录。':
      '笔记和摘录仅当前身份可见。关联任务不会改变原报告的访问权限。');
  }
  function switcher(){
    if(!show('切换项目'))return;
    const list=node('div','','space-list');
    for(const item of [null,...spaces]){
      const b=button('',()=>{
        if(item===active)return close();
        if(canLeave())select(item);
      },'space-row');
      b.setAttribute('aria-current',String(item===active));
      b.append(node('strong',item?.name||'全部任务'),node('small',item?item.job_ids.length+' 个任务 · '+item.clips.length+' 条摘录':'查看平台任务'));
      list.append(b);
    }
    body.append(visibilityNotice(),list);
    if(canEdit){
      const actions=node('div','','space-buttons');
      if(active)actions.append(button('管理当前项目',()=>edit(active)));
      actions.append(button('＋ 新建项目',()=>edit(null),'btn primary'));
      body.append(actions);
    }
  }
  async function edit(project,view,seed){
    const ticket=show(project?'管理项目':'新建项目');
    if(!ticket)return;
    const visible=()=>valid()&&ticket===version&&dialog.open;
    const form=node('form',''),label=node('label','项目名称'),input=node('input','');
    input.required=true;
    input.maxLength=64;
    input.id='space-name';
    input.value=project?.name||seed?.slice(0,64)||'';
    input.placeholder='例如，姿控分系统异常复核';
    label.htmlFor=input.id;
    form.append(label,input);
    const ids=new Set(project?.job_ids);
    const actions=node('div','','space-buttons');
    const submit=node('button',project?'保存项目':'创建项目','btn primary');
    submit.type='submit';
    if(project){
      const remove=button('删除项目',async()=>{
        if(!confirm('删除此项目及其中的计划、插件配置、调用记录、卡片、笔记和问答摘录？原任务、诊断报告和其他项目均会保留。')||!canLeave())return;
        try{
          await write(()=>api(base+'/'+project.id+'?revision='+project.revision,{method:'DELETE'}));
          if(!visible())return;
          spaces.splice(spaces.indexOf(project),1);
          select(null);
          toast('已删除项目，原任务及报告已保留');
        }catch(e){if(visible())error.textContent=e.message}
      },'text-btn space-remove');
      actions.append(remove);
    }
    actions.append(button('取消',close),submit);
    const hint=node('p',project?'勾选要关联的任务。取消关联也会移除相关摘录、卡片和调用记录，并清空计划中的任务绑定。':'项目可整理任务、笔记和问答摘录。创建后可关联已有任务，或直接新建分析。');
    form.append(hint,visibilityNotice());
    const group=node('div','');
    form.append(group,actions);
    body.append(form);
    input.focus();
    form.onsubmit=async event=>{
      event.preventDefault();
      const name=input.value.trim(),job_ids=[...ids];
      if(!name){error.textContent='请填写项目名称';return}
      if(ids.size>200){error.textContent='一个项目最多关联 200 个任务';return}
      const patch={name,job_ids};
      if(project){
        const retained=x=>!x.job_id||ids.has(x.job_id);
        const removed=[];
        for(const [key,label] of [['clips','条摘录'],['cards','张卡片（含置顶）'],['runs','条调用记录']]){
          const previous=project[key]||[];
          patch[key]=previous.filter(retained);
          if(patch[key].length!==previous.length)removed.push((previous.length-patch[key].length)+' '+label);
        }
        if(project.workflow){
          const old=project.workflow.steps;
          let resetGates=false;
          const steps=old.map(x=>{
            const detached=!retained(x),lostSource=x.basis&&!retained(x.basis);
            if(!detached&&!lostSource)return resetGates&&x.kind==='gate'&&x.done?{...x,done:false}:x;
            resetGates=true;
            const step={...x,done:false};
            if(detached)step.job_id='';
            if(lostSource)delete step.basis;
            return step;
          });
          const count=steps.filter((x,i)=>x!==old[i]).length;
          if(count)removed.push(count+' 个计划步骤的任务关联、建议依据和完成标记');
          patch.workflow={...project.workflow,steps};
        }
        if(removed.length&&!confirm('解除关联将移除本项目的 '+removed.join('、')+'。原任务及报告保留，继续？'))return;
      }
      if(!canLeave())return;
      try{
        const next=project?await update(patch):await write(()=>api(base,json('POST',{name})));
        if(!visible())return;
        if(!project)spaces.unshift(next);
        select(next,view,seed);
        toast(project?'已更新项目':'已创建项目');
      }catch(e){if(visible())error.textContent=e.message}
    };
    if(!project)return;
    group.textContent='正在读取任务…';
    try{
      const data=await api('/v1/platform/overview?limit=200');
      if(!visible())return;
      const jobs=new Map((data.recent_jobs||[]).map(row=>[row.job_id,row]));
      const search=node('input',''),count=node('small',''),list=node('div','','space-list');
      search.type='search';
      search.placeholder='搜索最近 200 个任务，或输入完整任务编号';
      search.setAttribute('aria-label','搜索可关联任务');
      const refresh=()=>count.textContent='关联任务 · 已选 '+ids.size+' / 200';
      const filter=()=>{
        const query=search.value.trim().toUpperCase();
        list.replaceChildren();
        const shown=new Set([...project.job_ids,...jobs.keys()]);
        if(/^JOB-[0-9A-F]{24}$/.test(query))shown.add(query);
        for(const id of shown){
          const item=jobs.get(id);
          const title=item?.task||item?.fault_name||(project.job_ids.includes(id)?'已关联任务':'按编号关联 · 保存时核验');
          if(query&&!(title+' '+id).toUpperCase().includes(query))continue;
          const row=node('label','','space-row'),box=node('input',''),info=node('div','');
          box.type='checkbox';box.value=id;box.checked=ids.has(id);
          box.onchange=()=>{if(box.checked)ids.add(id);else ids.delete(id);refresh()};
          info.append(node('strong',title),node('small',id));
          row.append(box,info);
          list.append(row);
        }
        if(!list.childElementCount)list.append(node('p','没有匹配任务，可输入完整任务编号。'));
      };
      search.oninput=filter;
      search.onkeydown=e=>{if(e.key==='Enter')e.preventDefault()};
      group.replaceChildren(count,search,list);
      refresh();filter();
    }catch{if(visible())group.textContent='任务暂不可用，当前关联将保留。'}
  }
  $('#space-toggle').onclick=switcher;
  $('#space-new').onclick=()=>edit(null);
  $('#space-manage').onclick=$('#space-link').onclick=()=>edit(active);
  $('#space-close').onclick=close;
  dialog.oncancel=event=>{event.preventDefault();if(!writing)close()};
  render();
  return {
    get active(){return active},
    get writing(){return writing},
    attach,update,saveClip,saveCard,
    createProject:(view,seed)=>edit(null,view,seed),
    chooseMemory:(target,jobId,navigate)=>chooseMemory({cards:(active?.cards||[]).filter(c=>c.pinned),target,jobId,navigate}),
    dispose(){
      disposed=true;
      displayProgress(null);
      for(const link of interactive)link.hidden=true;
      close();
      dialog.oncancel=null;
      body.inert=false;
      $('#space-close').disabled=false;
      for(const id of ['space-new','space-toggle','space-link','space-manage','space-close'])$('#'+id).onclick=null;
      $('.space-switch').hidden=$('#space-link').hidden=$('#space-manage').hidden=true;
      $('#space-heading').textContent='卫星故障诊断智能体空间';
      $('#space-label').textContent='全部任务';
      $('#space-toggle').title='';
    }
  };
}
