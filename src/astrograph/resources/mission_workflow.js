// A plan is editable project data. Its only executable actions are the three read-only adapters below.
const labels = {
  manual:'手动核对', upload:'准备分析材料', report:'查看决策报告', assistant:'证据问答', canvas:'整理成果',
  'job.diagnostics':'任务运行状态', 'review.status':'专家复核进度', 'graph.search':'公开图谱检索'
};
const tools = new Set(['job.diagnostics','review.status','graph.search']);
const linked = new Set(['report','assistant','job.diagnostics','review.status']);
const id = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), x=>x.toString(16).padStart(2,'0')).join('');
const step = (kind,title=labels[kind],job_id='',keyword='') => ({id:id(),title,kind,job_id,keyword,done:false});
const complete = row => row.status==='SUCCEEDED';
const material = row => complete(row) && row.artifact_kind==='RESULT_LOG_REVIEW';
const available = (row,kind) => kind==='job.diagnostics' || (kind==='review.status'?material(row):complete(row));
const name = row => row.fault_name || row.task || row.candidate || '任务';
const caption = row => String(name(row)).slice(0,45)+' · '+row.job_id.slice(-8);
const time = at => Number.isNaN(Date.parse(at)) ? at : new Date(at).toLocaleString('zh-CN',{hour12:false});

function suggest(goal,jobs,jobId) {
  const result=[];
  const requested=goal.match(/JOB-[0-9A-F]{24}/i)?.[0].toUpperCase();
  const eligible=requested ? jobs.filter(x=>x.job_id===requested) : jobs;
  const current=eligible.find(x=>x.job_id===jobId);
  const report=current && complete(current) ? current : eligible.find(complete);
  const tracking=eligible.find(x=>['RUNNING','QUEUED','FAILED'].includes(x.status));
  const focus=/状态|进度|排队|卡住|失败/.test(goal)?current||tracking||report:report||current||tracking;
  const keyword=goal.match(/反作用轮|飞轮|星敏感器|太阳翼|母线欠压|电源|陀螺仪|蓄电池|姿态|温度|电流|遥测/)?.[0];
  if (/图谱|检索|查询资料/.test(goal)) {
    result.push(step('graph.search','检索公开参考图谱','',keyword||goal.slice(0,100)));
  }
  if (result.length && !focus && !/新建|上传|导入|重新分析/.test(goal)) {
    result.push(step('manual','核对图谱来源及其与本次异常的相关性'));
  } else if (!focus || /新建|上传|导入|重新分析/.test(goal)) {
    result.push(step('upload','准备诊断结果、日志和参考资料'),step('manual','核对预检结果，确认是否启动分析'));
  } else {
    result.push(step('job.diagnostics','核查任务运行状态',focus.job_id));
    if (complete(focus)) {
      result.push(step('report','核对报告结论与原因假设',focus.job_id),
        step('assistant','查阅证据与原始记录',focus.job_id));
      if (material(focus) && (focus.requires_human_review || /复核/.test(goal))) {
        result.push(step('review.status','查询专家复核进度',focus.job_id));
      }
    } else result.push(step('manual','检查执行阶段，完成后核对报告'));
  }
  result.push(step('canvas',/比较|对比|对照/.test(goal)?'确认工况一致后对照两份报告':'整理证据和待核查事项'));
  return result;
}

function node(tag,text='',className='') {
  const el=document.createElement(tag);
  el.textContent=text;
  el.className=className;
  return el;
}
function field(text,input) {
  const label=node('label');
  label.append(node('span',text),input);
  input.setAttribute('aria-label',text);
  return label;
}

export function mountWorkflow({host,space,items=[],jobId,current,canEdit,update,toast,navigate,openJob,
                               executeTool,seed,saveCard,createProject}) {
  const root=node('div','','mission-workflow');
  host.replaceChildren(root);
  let alive=true, writing=false, controller=null, expanded='', preview=null;
  const active=()=>alive && root.parentNode===host && current();
  const busy=()=>writing || !!controller;
  const editable=!!space && canEdit;
  const $=selector=>root.querySelector(selector);
  function button(text,fn,cls='btn small') {
    const b=node('button',text,cls);
    b.type='button';
    b.onclick=()=>{if (active() && root.contains(b) && !busy()) fn();};
    return b;
  }
  const header=node('div','','screen-head'), heading=node('div');
  heading.append(node('h1','研判编排'),node('p',space?.name || '全部任务'));
  header.append(heading);
  root.append(header);
  if (!space) {
    const empty=node('section','','mw-panel mw-empty');
    empty.append(node('h2','先选择一个项目'),node('p','从侧栏切换到项目，即可查看该项目的研判计划和运行记录。'));
    if (canEdit) empty.append(button('新建项目',createProject,'btn primary'));
    root.append(empty);
    return Object.assign(()=>{alive=false;root.remove();},{canLeave:()=>true});
  }

  const members=new Set(space.job_ids);
  const jobs=new Map(items.filter(x=>members.has(x.job_id) && /^JOB-[0-9A-F]{24}$/.test(x.job_id)).map(x=>[x.job_id,x]));
  const rows=[...jobs.values()];
  const copy=wf=>({goal:wf?.goal||'',steps:(wf?.steps||[]).map(s=>({...s}))});
  let saved=copy(space.workflow), draft=copy(saved), savedRuns=(space.runs||[]).slice(0,40), runs=savedRuns;
  const dirty=()=>editable && (runs!==savedRuns || JSON.stringify(draft)!==JSON.stringify(saved));
  const incoming=editable ? String(seed||'').trim().slice(0,700) : '';
  if (incoming && !space.workflow) draft.goal=incoming;

  const actions=node('div','','mw-actions');
  const state=node('span');
  const save=button('保存计划',()=>savePlan(),'btn primary');
  const revert=button('撤销修改',()=>{
    if (!dirty() || !confirm('放弃未保存的步骤、目标和运行记录，恢复到上次保存的状态？')) return;
    draft=copy(saved);
    runs=savedRuns;
    expanded='';
    goal.value=draft.goal;
    render();
    announce('已恢复上次保存的计划。');
  });
  actions.append(state);
  if (editable) actions.append(revert,save);
  header.append(actions);
  const layout=node('div','','mw-layout');
  layout.innerHTML=`
    <section class="mw-panel mw-plan">
      <div class="mw-line"><label for="mw-goal">研判目标</label></div>
      <textarea id="mw-goal" aria-label="研判目标" rows="2" maxlength="700" placeholder="描述本次要核查的异常或问题"></textarea>
      <small class="mw-hint">建议来自本地规则。打开页面不会启动分析，模型问答需要另行确认。</small>
      <div class="mw-line mw-heading"><h2>计划步骤</h2><span></span></div>
      <ol aria-label="计划步骤"></ol>
    </section>
    <aside>
      <section class="mw-panel mw-next"></section>
      <section class="mw-panel mw-history">
        <div class="mw-line"><h2>运行记录</h2><span></span></div>
        <div class="mw-log"></div>
      </section>
    </aside>`;
  const notice=node('p','','mw-notice');
  notice.setAttribute('role','status');
  notice.hidden=true;
  const dialog=node('dialog','','modal mw-preview');
  dialog.setAttribute('aria-label','确认只读工具');
  root.append(notice,layout,dialog);
  const goal=$('#mw-goal'), list=$('ol'), plan=$('.mw-plan'), next=$('.mw-next');
  const add=button('添加步骤',()=>{
    if (draft.steps.length>=24) return;
    const item=step('manual');
    draft.steps.push(item);
    expanded=item.id;
    render();
    $('[aria-label="步骤标题"]').select();
  },'btn mw-add');
  goal.value=draft.goal;
  goal.readOnly=!editable;
  goal.oninput=()=>{if (editable && !busy()) { draft.goal=goal.value;sync(); }};
  if (editable) {
    plan.append(add);
    $('.mw-line').append(button('生成建议步骤',()=>{
      const target=draft.goal.trim();
      if (!target) {goal.focus();return announce('请先填写研判目标。',true);}
      if (draft.steps.length && !confirm('用本地规则建议替换当前步骤及完成标记？原运行记录会保留。')) return;
      draft.steps=suggest(target,rows,jobId);
      expanded='';
      render();
      announce('已按本地规则生成建议，可展开步骤修改参数。保存计划后才能执行。');
    }));
    if (space.workflow && incoming && incoming!==saved.goal) {
      const banner=node('div','','mw-seed');
      banner.append(node('small','来自项目概览的新目标'),node('p',incoming),
        button('使用新目标',()=>{
          if (!confirm('将研判目标替换为新问题？现有步骤暂时保留，可重新生成。')) return;
          draft.goal=goal.value=incoming;
          banner.remove();
          sync();
        }),button('保留原目标',()=>banner.remove(),'text-btn'));
      plan.prepend(banner);
    }
  }

  function announce(text,error=false) {
    notice.textContent=text;
    notice.hidden=!text;
    notice.classList.toggle('mw-error',error);
    if (error && !dialog.open) notice.scrollIntoView({block:'nearest'});
  }
  function issue(s) {
    if (!s.title.trim()) return '填写步骤标题';
    if (s.kind==='graph.search' && !s.keyword.trim()) return '填写检索关键词';
    if (linked.has(s.kind) && (!jobs.has(s.job_id) || !available(jobs.get(s.job_id),s.kind))) {
      return s.kind==='job.diagnostics'?'选择项目任务':s.kind==='review.status'?'选择已完成的材料报告':'选择已完成的任务';
    }
    return '';
  }
  function description(s) {
    const detail=s.keyword || (jobs.has(s.job_id)?caption(jobs.get(s.job_id)):s.job_id);
    return [labels[s.kind],detail].filter(Boolean).join(' · ');
  }
  function sync() {
    const modified=dirty();
    const count=draft.steps.length;
    const pending=draft.steps.filter(s=>!s.done);
    const remaining=pending.filter(s=>tools.has(s.kind));
    const first=pending[0];
    const blocked=busy() || modified;
    state.textContent=writing?'正在保存':controller?'正在执行':!editable?'只读':modified?'有未保存的修改':saved.goal?'已同步':'新计划';
    if (modified && !notice.classList.contains('mw-error')) announce('');
    save.disabled=revert.disabled=!modified || busy();
    add.disabled=count>=24;
    layout.inert=busy();
    $('.mw-heading span').textContent=count+' / 24';
    for (const b of list.querySelectorAll('[data-launch]')) b.disabled=blocked || b.hasAttribute('data-unavailable');
    next.replaceChildren(node('h2',!count?'开始编排':first?'当前步骤':'计划已完成'));
    if (!count) {
      next.append(node('p',editable?'输入目标后，按需生成建议步骤或手动添加。':'该项目尚未保存计划。'));
      return;
    }
    const meter=node('progress');
    meter.max=count;
    meter.value=count-pending.length;
    meter.setAttribute('aria-label','计划完成进度');
    next.append(meter,node('small','已完成 '+meter.value+' / '+count+' 步'));
    if (first) {
      next.append(node('strong',first.title || '未命名步骤'));
      if (first.kind==='manual') next.append(node('p','完成核查后，勾选该步骤并保存计划。'));
      else next.append(node('p',description(first)));
      const action=launch(first,true);
      if (action) {action.disabled=blocked || !!issue(first);next.append(action);}
    } else next.append(button('查看研判画布',()=>navigate('board')));
    if (editable && remaining.length) {
      const batch=button('预览批量执行',()=>showPreview(remaining),'btn small mw-batch');
      const missing=remaining.some(issue);
      batch.disabled=blocked || missing;
      next.append(batch,node('small',missing?'请先为所有待执行的工具关联任务或填写参数。':
        '剩余 '+remaining.length+' 个只读工具。批量执行会跳过人工步骤。'));
    }
    if (modified) next.append(node('small','请先保存，再打开步骤或运行工具。','mw-warn'));
  }
  function launch(s,main=false) {
    if (s.done || s.kind==='manual' || !editable && (tools.has(s.kind) || s.kind==='upload')) return;
    const tool=tools.has(s.kind);
    const previous=tool && runs.find(r=>r.step_id===s.id && r.kind===s.kind && r.job_id===s.job_id && r.keyword===s.keyword);
    const name=tool ? previous && !previous.ok?'重试':main?'预览当前查询':'预览执行' : main?'继续研判':'打开';
    const b=button(name,async()=>{
      if (dirty() || s.done || !draft.steps.includes(s)) return;
      if (issue(s)) return announce('请先'+issue(s)+'。',true);
      if (tool) return showPreview([s]);
      try {
        if (s.kind==='report' || s.kind==='assistant') await openJob(s.job_id,s.kind);
        else if (s.kind==='upload') navigate('upload',undefined,draft.goal);
        else if (s.kind==='canvas') navigate('canvas');
      } catch { if (active()) announce('打开失败，请检查所选任务后重试。',true); }
    },main?'btn small primary':'btn small');
    b.dataset.launch='';
    if (issue(s)) b.dataset.unavailable='';
    if (tool && !main) b.dataset.runOne='';
    return b;
  }

  function editor(s,index,refresh) {
    const body=node('div','','mw-editor');
    const title=node('input');
    title.value=s.title;
    title.maxLength=100;
    title.oninput=()=>{s.title=title.value;refresh();sync();};
    const kind=node('select');
    for (const [key,label] of Object.entries(labels)) kind.add(new Option(label,key));
    kind.value=s.kind;
    kind.onchange=()=>{
      if (s.title===labels[s.kind]) s.title=labels[kind.value];
      s.kind=kind.value;
      s.done=false;
      if (!linked.has(s.kind) || !jobs.has(s.job_id) || !available(jobs.get(s.job_id),s.kind)) s.job_id='';
      if (s.kind!=='graph.search') s.keyword='';
      renderList();
      $('[aria-label="步骤动作"]').focus();
    };
    body.append(field('步骤标题',title),field('步骤动作',kind));
    if (linked.has(s.kind)) {
      const picker=node('select');
      const usable=rows.filter(row=>available(row,s.kind));
      picker.add(new Option(usable.length?'稍后关联任务':'暂无符合条件的任务，可稍后关联',''));
      for (const row of usable) picker.add(new Option(caption(row),row.job_id));
      picker.value=s.job_id;
      picker.onchange=()=>{s.job_id=picker.value;s.done=false;renderList();};
      body.append(field('关联任务',picker));
    }
    if (s.kind==='graph.search') {
      const keyword=node('input');
      keyword.value=s.keyword;
      keyword.maxLength=100;
      keyword.placeholder='例如，反作用轮';
      keyword.oninput=()=>{s.keyword=keyword.value;s.done=false;refresh();sync();};
      body.append(field('检索关键词',keyword));
    }
    const controls=node('div','','mw-controls');
    function move(offset) {
      const to=index+offset;
      if (to<0 || to>=draft.steps.length) return;
      draft.steps.splice(index,1);
      draft.steps.splice(to,0,s);
      renderList();
      $('[aria-expanded="true"]').focus();
    }
    const up=button('上移',()=>move(-1),'text-btn'),down=button('下移',()=>move(1),'text-btn');
    up.disabled=index===0;
    down.disabled=index===draft.steps.length-1;
    controls.append(up,down,button('删除步骤',()=>{
      if (!confirm('删除当前步骤？已保存的运行记录会保留。')) return;
      draft.steps.splice(index,1);
      expanded='';
      renderList();
    },'text-btn mw-remove'));
    body.append(controls);
    return body;
  }
  function renderList() {
    list.replaceChildren();
    if (!draft.steps.length) list.append(node('li',editable?'添加步骤后，可以调整顺序、操作和关联任务。':'暂无步骤。','mw-placeholder'));
    draft.steps.forEach((s,index)=>{
      const li=node('li'), row=node('div','','mw-row');
      li.dataset.step=s.id;
      const check=node('input');
      check.type='checkbox';
      check.disabled=!editable;
      check.onchange=()=>{if (editable && !busy()) {s.done=check.checked;renderList();}};
      const summary=editable?button('',()=>{
        expanded=expanded===s.id?'':s.id;
        renderList();
        list.children[index].querySelector('[data-edit]').focus({preventScroll:true});
      },'mw-edit'):node('div','','mw-edit');
      if (editable) {
        summary.dataset.edit='';
        summary.setAttribute('aria-expanded',String(expanded===s.id));
      }
      const label=node('strong'), subtitle=node('small');
      summary.append(label,subtitle);
      function refresh() {
        li.classList.toggle('mw-done',s.done);
        check.checked=s.done;
        check.setAttribute('aria-label','完成第 '+(index+1)+' 步 '+s.title);
        label.textContent=String(index+1).padStart(2,'0')+'  '+(s.title||'未命名步骤');
        subtitle.textContent=issue(s)?'请'+issue(s):description(s);
        subtitle.classList.toggle('mw-warn',!!issue(s));
      }
      refresh();
      row.append(check,summary);
      const action=launch(s);
      if (action) row.append(action);
      li.append(row);
      if (editable && expanded===s.id) li.append(editor(s,index,refresh));
      list.append(li);
    });
    sync();
  }

  function history() {
    const log=$('.mw-log');
    log.replaceChildren();
    $('.mw-history .mw-line span').textContent='最近 '+runs.length+' 条';
    if (!runs.length) log.append(node('p','工具执行后，这里将保留最近 40 条记录。'));
    for (const run of runs) {
      const details=node('details'), summary=node('summary');
      details.dataset.run=run.id;
      summary.append(node('span',run.ok?'成功':'失败',run.ok?'mw-ok':'mw-warn'),node('strong',labels[run.kind]),
        node('small',time(run.at)));
      details.append(summary,node('small',run.job_id||run.keyword),node('p',run.summary));
      if (editable && run.ok) {
        const card=button('存为成果卡片',async()=>{
          if (!savedRuns.includes(run)) return announce('请先保存本次运行记录。',true);
          writing=true;
          sync();
          try {
            await saveCard({title:labels[run.kind]+' · '+time(run.at),
              body:[run.job_id||run.keyword,run.summary].join('\n'),kind:'note',job_id:run.job_id,evidence_ids:[]});
            if (active()) {
              card.disabled=true;
              card.textContent='已存入研判画布';
              toast('已存为成果卡片。');
            }
          } catch(e) {
            if (active()) announce(e.status===409?'项目已在其他窗口更新，请保留修改并刷新。':'卡片保存失败，请检查项目容量后重试。',true);
          } finally {writing=false;if (active()) sync();}
        });
        details.append(card);
      }
      log.append(details);
    }
  }
  function render() {renderList();history();}
  async function persist() {
    writing=true;
    sync();
    const patch={workflow:copy(draft)};
    if (runs!==savedRuns) patch.runs=runs.slice();
    try {
      const result=await update(patch);
      if (!active()) return false;
      if (result.id!==space.id || !result.workflow) throw Error();
      saved=copy(result.workflow);
      draft=copy(saved);
      goal.value=draft.goal;
      runs=savedRuns=result.runs.slice(0,40);
      return true;
    } catch(e) {
      if (active()) announce((e.status===409?'项目已在其他窗口更新，请保留修改并刷新。':'保存失败，请重试。')+
        '未保存的内容已留在本页，后续步骤未执行。',true);
      return false;
    } finally {
      writing=false;
      if (active()) render();
    }
  }
  async function savePlan() {
    if (!editable || !dirty() || busy()) return;
    if (!draft.goal.trim()) {goal.focus();return announce('请填写研判目标。',true);}
    if (!draft.steps.length) return announce('请至少添加一个步骤。',true);
    // A plan may be saved before an upload produces a report. An unbound action cannot run.
    const invalid=draft.steps.find(s=>!s.title.trim() || s.kind==='graph.search' && !s.keyword.trim());
    if (invalid) {
      expanded=invalid.id;
      renderList();
      $('[aria-expanded="true"]').focus();
      return announce('第 '+(draft.steps.indexOf(invalid)+1)+' 步，请'+issue(invalid)+'。',true);
    }
    if (await persist()) announce('计划已保存，可继续研判。');
  }
  function showPreview(steps) {
    if (!active() || !editable || dirty() || busy() || !steps.length || dialog.open) return;
    if (steps.some(s=>s.done || !tools.has(s.kind) || issue(s) || !draft.steps.includes(s))) {
      return announce('请检查任务关联或检索关键词后重试。',true);
    }
    const queue=steps.map(s=>({...s}));
    preview=queue;
    const ol=node('ol');
    for (const task of queue) {
      const li=node('li');
      li.append(node('strong',task.title),node('small',[labels[task.kind],task.job_id||task.keyword].join(' · ')));
      ol.append(li);
    }
    const controls=node('div','','mw-actions');
    controls.append(button('返回修改',()=>{preview=null;dialog.close();}),
      button('确认执行',()=>runQueue(queue),'btn primary'));
    dialog.replaceChildren(node('h2','确认执行 '+steps.length+' 项只读查询'),
      node('p','按列表顺序逐项保存结果，遇错即停止。不会调用模型、启动分析或执行其他步骤。'),ol,controls);
    dialog.showModal();
  }
  function cancel() {
    if (!controller) {preview=null;dialog.close();return;}
    controller.abort();
    if (writing) {
      dialog.querySelector('p').textContent='正在保存已返回的结果，后续查询已取消。';
    }
  }
  dialog.oncancel=event=>{event.preventDefault();cancel();};
  async function runQueue(queue) {
    if (!active() || !editable || !dialog.open || queue!==preview || dirty() || busy()) return;
    preview=null;
    controller=new AbortController();
    const {signal}=controller;
    const stopped=new Promise(resolve=>signal.addEventListener('abort',()=>resolve(null),{once:true}));
    const cancelButton=node('button','取消执行','btn');
    cancelButton.type='button';
    cancelButton.onclick=cancel;
    const status=node('p');
    status.setAttribute('role','status');
    dialog.replaceChildren(node('h2','正在执行只读查询'),status,cancelButton);
    cancelButton.focus();
    sync();
    try {
      for (const [index,s] of queue.entries()) {
        if (!active() || signal.aborted) break;
        const row=draft.steps.find(item=>item.id===s.id);
        if (!row || row.done || row.kind!==s.kind || row.job_id!==s.job_id || row.keyword!==s.keyword || issue(row)) {
          return announce('步骤或关联任务已变化，请重新预览。',true);
        }
        status.textContent=(index+1)+' / '+queue.length+' · '+s.title;
        let ok=false,summary;
        try {
          const output=await Promise.race([executeTool({...s},signal),stopped]);
          if (typeof output!=='string' || !output.trim()) throw Error();
          summary=Array.from(output.trim()).slice(0,2000).join('');
          ok=true;
        } catch {
          summary=s.kind==='graph.search'?'检索失败，请检查关键词及图谱服务后重试。':'查询失败，请检查任务状态与访问权限后重试。';
        }
        if (!active() || signal.aborted) break;
        row.done=ok;
        runs=[{id:id(),step_id:s.id,kind:s.kind,job_id:s.job_id,keyword:s.keyword,ok,summary,
          at:new Date().toISOString()},...runs].slice(0,40);
        status.textContent='正在保存 '+(index+1)+' / '+queue.length+' · '+s.title;
        if (!await persist()) return;
        if (!ok) return announce('“'+s.title+'”查询失败，已停止。请查看运行记录后重试。',true);
      }
      if (active()) announce(signal.aborted?'已取消执行，已保存的结果仍会保留。':'已执行并保存 '+queue.length+' 项只读查询。');
    } finally {
      controller=null;
      if (active()) {
        dialog.close();
        sync();
      }
    }
  }

  function warn(event) {
    if (!active() || (!dirty() && !busy())) return;
    event.preventDefault();
    event.returnValue='';
  }
  window.addEventListener('beforeunload',warn);
  render();
  const dispose=()=>{
    alive=false;
    controller?.abort();
    window.removeEventListener('beforeunload',warn);
    if (dialog.open) dialog.close();
    root.remove();
  };
  dispose.canLeave=()=>{
    if (busy()) {toast(writing?'正在保存，请稍后离开。':'查询执行中，请先取消或等待完成。');return false;}
    return !dirty() || confirm('研判计划或运行记录尚未保存。放弃本次修改并离开？');
  };
  return dispose;
}
