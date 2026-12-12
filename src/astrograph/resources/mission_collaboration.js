// Keep the report's citation namespace separate from analysis-only log cues.
import {selectableEvidenceIds} from './mission_evidence.js';
import {timeline} from './mission_plan.js';

const rows = x=>Array.isArray(x)?x:[];
const text = x=>typeof x==='string'?x.trim():'';
const names = x=>rows(x).map(text).filter(Boolean);
const join = (...parts)=>parts.filter(Boolean).join(' · ');
const known = (labels,key,other)=>Object.hasOwn(labels,key)?labels[key]:other;
const types = {RESULT_LOG_REVIEW:'材料分析',PUBLIC_CASE:'公开案例',PIPELINE_RUNTIME:'诊断流水线',OAG_DIAGNOSTIC:'结构化诊断'};
const gaps = {
  MISSING_EQUIPMENT_SCOPE:'需核对设备型号与适用范围',MISSING_APPROVED_FAULT_RELATIONS:'缺少已审核的故障关联',
  INVALID_APPROVED_RELATION_PROVENANCE:'已审关系的来源不完整',CONFLICTED_NEGATED_CONDITIONAL_OR_REVERSE_PATH:'关系有争议或不支持正向推断',
  LOG_CONTRADICTION_REQUIRES_REVIEW:'需核实日志反证',MISSING_INDEPENDENT_SYMPTOM_OBSERVATION:'缺少独立日志佐证',
  PUBLIC_SEED_REQUIRES_MODEL_SPECIFIC_REVIEW:'公开图谱尚需型号级审核',REFERENCE_CORPUS_NOT_FULLY_INDEXED:'参考材料索引不完整',
  APPROVED_GRAPH_READ_FAILED:'无法读取已审核图谱',HISTORICAL_UPSTREAM_MISCLASSIFICATION:'存在历史误判记录，需复核'
};
function node(tag,value='',css=''){
  const el=document.createElement(tag);
  el.className=css;
  el.textContent=value;
  return el;
}
function button(value,fn,css='btn small'){
  const el=node('button',value,css);
  el.type='button';
  el.onclick=fn;
  return el;
}

function branches(review,reasoning,candidate){
  const evidence=rows(review.evidence), eligible=selectableEvidenceIds(evidence);
  const byId=new Map(evidence.filter(item=>eligible.has(item?.evidence_id)).map(item=>[item.evidence_id,item]));
  const matches=rows(reasoning?.candidates).filter(c=>candidate?.fault_id && c?.fault_id===candidate.fault_id);
  const reason=matches.length===1?matches[0]:null;
  const matrix=reason?.log_evidence_matrix, hop=reason?.multi_hop;
  const linked=(ids,role)=>Array.from(new Set(names(ids)),id=>{
    const source=byId.get(id);
    if(!source || source.role!==role)return {id,invalid:true};
    return {id,source,quote:text(source.excerpt),citation:true};
  });
  // Without a candidate, show ungrouped excerpts without drawing a relationship.
  const sources=(field,role)=>linked(candidate?candidate[field]:
    evidence.filter(e=>e?.role===role).map(e=>e.evidence_id),role);
  const upstream=sources('diagnosis_source_ids','diagnosis_results');
  const logs=sources('log_evidence_ids','log_reports');
  const refs=sources('reference_citation_ids','references');
  const hypotheses=rows(candidate?.cause_hypotheses).filter(h=>text(h?.text)).map((h,i)=>({
    id:'假设 '+(i+1),quote:text(h.text),basis:names(h.basis_ids)
  }));
  const counter=new Set([...names(matrix?.contradicting_ids),...names(reason?.evidence_assessment?.contradicting_or_recovery_log_cue_ids)]);
  const events=rows(matrix?.events);
  for(const event of [...events.filter(e=>e?.assessment==='NEGATIVE_OR_RECOVERY_CUE'),...rows(hop?.independent_log_opposition_cues)]){
    if(text(event?.evidence_id))counter.add(event.evidence_id);
  }
  const cues=[...events,...rows(hop?.independent_log_opposition_cues)];
  const opposing=Array.from(counter,id=>{
    const found=cues.filter(e=>e?.evidence_id===id),source=found[0];
    if(!text(source?.excerpt)||found.some(e=>['filename','locator','sha256','excerpt'].some(k=>e[k]!==source[k]))){
      return {id,invalid:true};
    }
    return {id,source,quote:text(source.excerpt)};
  });
  const missing=names(hop?.knowledge_gap_codes).map(code=>({id:'候选缺口',quote:known(gaps,code,code)}));
  missing.push(...names(review.evidence_gaps).map(quote=>({id:'报告缺口',quote})));
  return {hop,groups:[
    {key:'upstream',name:'上游诊断',entries:upstream,hint:'上游报告提供的候选仍需独立核查。'},
    {key:'hypothesis',name:'候选假设',entries:hypotheses,hint:'假设来自报告，需核实适用的设备和工况。'},
    {key:'logs',name:'运行日志',entries:logs,hint:'日志为文本线索，需核对时标和实际遥测。'},
    {key:'refs',name:'参考资料',entries:refs,hint:'请检查型号和适用范围。参考资料不能代替本次观测。'},
    {key:'counter',name:'反证与恢复',entries:opposing,hint:'否定或恢复线索来自日志分析，需复核时间与工况。'},
    {key:'gaps',name:'证据缺口',entries:missing,hint:'候选缺口仅对应所选候选，报告缺口适用于整份报告。'}
  ]};
}

// Deliberately project only known, user-facing fields. Receipts can contain paths and backend errors.
function activity(report,save){
  const execution=report.agent_execution||report.analysis?.agent_execution;
  const actions=rows(execution?.executed_actions).filter(a=>text(a?.tool_id));
  const skipped=execution?.status==='NOT_EXECUTED_MATERIAL_REVIEW_ONLY';
  const trace=node('details','','co-panel co-trace');
  trace.dataset.coTrace='';
  const summary=node('summary','执行轨迹');
  summary.append(node('small',skipped?'材料复核 · 未执行智能体调查':
    actions.length?'已记录 '+actions.length+' 项动作':'未记录智能体动作'));
  const phases=node('section'),details=node('section');
  const body=node('div','','co-timeline');
  body.append(phases,details);
  trace.append(summary,body);
  details.append(node('h3','智能体动作与中间成果'));
  const tools={'diagnosis.fuse':'融合诊断','rag.retrieve':'资料检索','output.structured':'结构化整理','exploration.propose':'探索性提案'};
  const status={COMPLETED:'已完成',COMPLETED_BY_EXISTING_GOVERNED_DIAGNOSTIC_KERNEL:'诊断内核已完成',
    NO_HITS:'未命中',DEGRADED_NO_LLM:'未配置模型，已降级',FAILED:'执行失败'};
  if(skipped||!actions.length){
    details.append(node('p',skipped?'本次材料分析只复核已有诊断结果、日志和资料，未运行额外智能体调查。':'此报告没有可展示的执行动作。'));
    return {trace,phases};
  }
  for(const [i,action] of actions.entries()){
    const event=node('details','','co-action');
    const label=node('summary',join(String(i+1).padStart(2,'0'),known(tools,action.tool_id,'其他工具')));
    label.append(node('small',known(status,action.status,'状态未记录')));
    event.append(label,node('small',action.tool_id));
    for(const [key,title] of [['hit_count','检索命中'],['proposal_count','探索提案']]){
      if(Number.isSafeInteger(action[key])&&action[key]>=0)event.append(node('p',title+' '+action[key]+' 项'));
    }
    details.append(event);
  }
  const investigation=execution.investigation;
  function output(title,value,citations,kind){
    if(!text(value))return;
    const item=node('article','','co-output');
    const ids=names(citations);
    item.append(node('strong',title),node('p',value));
    if(ids.length)item.append(node('small','来源编号 '+ids.join('、')));
    if(save)item.append(save({title,body:[value,...ids].join('\n'),kind,evidence_ids:[]}));
    details.append(item);
  }
  for(const finding of rows(investigation?.findings)){
    output(finding?.kind==='LIMITATION'?'调查限制':'调查线索 · 待核实',finding?.text,finding?.citation_ids,'note');
  }
  for(const observation of names(investigation?.required_observations))output('待补观测',observation,[],'check');
  for(const proposal of rows(execution.exploration?.hypotheses)){
    if(proposal?.status!=='UNVERIFIED'||!text(proposal.hypothesis))continue;
    output('离线探索假设 · 未核验',[proposal.hypothesis,...names(proposal.required_observations),
      text(proposal.falsification_test)].filter(Boolean).join('\n'),proposal.citation_ids,'hypothesis');
  }
  if(text(investigation?.stopping_reason))details.append(node('small','停止依据 · '+investigation.stopping_reason));
  return {trace,phases};
}

export function mountCollaboration({host,space,items=[],jobId,api,current,canEdit,saveCard,navigate,openJob,toast}){
  const root=node('div','','mission-collaboration');
  const jobs=new Map();
  for(const row of items){
    if(row?.status==='SUCCEEDED'&&Object.hasOwn(types,row.artifact_kind)&&/^JOB-[A-F0-9]{24}$/.test(row.job_id)
      &&(!space||space.job_ids.includes(row.job_id)))jobs.set(row.job_id,row);
  }
  root.innerHTML=`
    <header class="screen-head"><div><h1>协同研判</h1><p></p></div>
      <div class="co-controls"><label>任务报告<select data-co-job></select></label>
        <button class="btn" type="button" data-co-report disabled>打开报告</button></div></header>
    <div class="co-content"></div>`;
  host.replaceChildren(root);
  const find=s=>root.querySelector(s),select=find('[data-co-job]'),reader=find('.co-content'),open=find('[data-co-report]');
  find('header p').textContent=space?.name||'全部任务';
  for(const [id,item] of jobs){
    select.add(new Option(join(item.fault_name||item.candidate||item.task||types[item.artifact_kind],id.slice(-8)),id));
  }
  let request,disposed=false,writing=false;
  const active=()=>!disposed&&root.parentNode===host&&current();
  const dispose=()=>{disposed=true;request?.abort();root.remove()};
  if(!jobs.size){
    find('.co-controls').hidden=true;
    reader.append(node('p',space?'请先为项目关联已完成的报告，或完成一次材料分析。':'暂无可核对的报告，请先完成分析。','co-panel'));
    return dispose;
  }
  select.onchange=read;
  if(jobId&&!jobs.has(jobId)){
    const prompt=new Option('请选择报告','',true,true);
    prompt.disabled=true;
    select.prepend(prompt);
    select.value='';
    reader.append(node('p','当前任务暂无可展示的协同记录。请选择一份已完成的报告。','co-panel'));
  }else{
    if(jobId)select.value=jobId;
    read();
  }
  return dispose;

  async function read(){
    if(!active()||writing)return;
    request?.abort();
    const ticket=request=new AbortController();
    const id=select.value,job=jobs.get(id);
    const valid=()=>active()&&ticket===request&&select.value===id;
    const get=suffix=>api('/v1/platform/jobs/'+id+'/'+suffix,{method:'GET',signal:ticket.signal,cache:'no-store'});
    open.disabled=true;
    reader.replaceChildren(node('p','正在核对报告…','co-panel'));
    if(!job){reader.replaceChildren();return}
    let report;
    try{
      report=await get('report');
      if(!valid())return;
      if(report?.job_id!==id||report.status!=='SUCCEEDED'||report.artifact_kind!==job.artifact_kind)throw Error();
      const review=report.analysis?.result_log_review;
      if(report.artifact_kind==='RESULT_LOG_REVIEW' && (!review||typeof review!=='object'||Array.isArray(review)))throw Error();
    }catch{
      if(valid())reader.replaceChildren(node('p','无法读取或核对当前报告。','co-panel'),button('重新读取',()=>{if(valid())read()}));
      return;
    }
    async function jump(view,ref){
      if(!valid()||writing)return;
      select.disabled=open.disabled=reader.inert=true;
      try{await openJob(id,view,ref)}
      catch{if(valid())toast('报告暂不可用，请刷新重试。')}
      finally{if(valid())select.disabled=open.disabled=reader.inert=false}
    }
    open.disabled=false;
    open.onclick=()=>jump('report');
    const save=space&&canEdit&&saveCard?fields=>{
      const control=button('加入研判画布',async()=>{
        if(!valid()||writing||!reader.contains(control))return;
        writing=true;
        select.disabled=true;
        reader.inert=true;
        try{
          const saved=await saveCard({...fields,job_id:id});
          if(valid()){
            control.textContent='在画布中查看 →';
            control.onclick=()=>{if(valid())navigate('board',saved.id)};
            toast('已保存到研判画布。');
          }
        }catch(error){
          if(valid())toast(error?.status===409?'项目已被更新，请刷新后重试。':'卡片保存失败，请检查容量和权限。');
        }finally{
          writing=false;
          if(valid()){select.disabled=false;reader.inert=false}
        }
      });
      control.dataset.coSave='';
      if([...fields.body].length>4000||[...fields.title].length>100){
        control.disabled=true;control.textContent='内容过长，请摘录后保存';
      }
      return control;
    }:null;
    reader.replaceChildren();
    if(report.artifact_kind==='RESULT_LOG_REVIEW')reader.append(evidencePanel(report,save,jump));
    const {trace,phases}=activity(report,save);
    reader.append(trace);
    let loaded=false;
    trace.ontoggle=async()=>{
      if(!valid()||loaded||!trace.open)return;
      loaded=true;
      phases.replaceChildren(node('h3','任务进程'),node('p','正在读取阶段记录…'));
      try{
        const diag=await get('diagnostics');
        if(!valid())return;
        if(diag?.job_id!==id||diag.status!==job.status||diag.schema_version!=='astrograph-platform-job-diagnostics.v1')throw Error();
        phases.replaceChildren(node('h3','任务进程'),timeline(job,diag),node('small','仅显示已记录的阶段，较早的事件可能已截断。'));
      }catch{
        if(valid()){
          loaded=false;
          phases.replaceChildren(node('p','阶段记录暂不可用。'),button('重试',()=>trace.ontoggle()));
        }
      }
    };
    trace.open=report.artifact_kind!=='RESULT_LOG_REVIEW';
  }
}

function evidencePanel(report,save,jump){
  const {result_log_review:review,material_reasoning:reasoning}=report.analysis;
  const candidates=rows(review.candidates).filter(c=>text(c?.fault_name)||text(c?.fault_id));
  const panel=node('section','','co-panel');
  panel.innerHTML=`
    <div class="co-title"><h2>证据关系</h2>
      <label>故障候选<select data-co-candidate></select></label></div>
    <div class="co-pair">
      <div>
        <div class="co-graph" data-co-map role="group" aria-label="选择一组证据查看原文">
          <svg aria-hidden="true" viewBox="0 0 100 100" preserveAspectRatio="none">
            <path data-edge="upstream" d="M21 50 H31"/>
            <path data-edge="logs" d="M59 50 C65 50 61 12.5 69 12.5"/>
            <path data-edge="refs" d="M59 50 C65 50 61 37.5 69 37.5"/>
            <path data-edge="counter" d="M59 50 C65 50 61 62.5 69 62.5"/>
            <path data-edge="gaps" d="M59 50 C65 50 61 87.5 69 87.5"/>
          </svg>
        </div>
        <small class="co-note"></small>
      </div>
      <section data-co-detail aria-live="polite" aria-label="核对依据"></section>
    </div>`;
  const find=s=>panel.querySelector(s),choice=find('select'),graph=find('.co-graph'),detail=find('[data-co-detail]');
  const label=c=>text(c?.fault_name)||text(c?.fault_id);
  candidates.forEach((c,i)=>choice.add(new Option(join(label(c),c.fault_name&&c.fault_id),String(i))));
  if(!candidates.length)choice.parentElement.hidden=true;
  choice.onchange=draw;
  draw();
  return panel;

  function draw(){
    const candidate=candidates[choice.selectedIndex];
    const {groups,hop}=branches(review,reasoning,candidate);
    find('[data-co-paths]')?.remove();
    panel.append(knowledgePaths(hop,review.equipment_scope,candidate?.fault_id));
    graph.replaceChildren(graph.querySelector('svg'));
    graph.classList.toggle('co-no-hypothesis',!candidate);
    find('.co-note').textContent=candidate
      ?'连线表示报告中的核查关系，不能证明因果。点击节点查看依据。'
      :'报告未提出故障候选。可单独查看已有的原文和缺口。';
    for(const edge of graph.querySelectorAll('path')){
      const linked=groups.find(group=>group.key===edge.dataset.edge);
      edge.style.visibility=linked.entries.length?'visible':'hidden';
    }
    const controls=groups.map(group=>{
      const el=button('',()=>activate(group),'co-node');
      el.dataset.coGroup=group.key;
      const heading=node('span',group.name);
      if(group.key==='hypothesis'){
        el.append(heading,node('strong',label(candidate)||'未列出候选'),node('small',candidate?'待复核':'证据不足'));
      }else{
        el.append(heading,node('strong',String(group.entries.length)));
      }
      graph.append(el);
      return el;
    });
    activate(groups.find(g=>g.entries.length)||groups[1]);
    function activate(group){
      controls.forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.coGroup===group.key)));
      for(const edge of graph.querySelectorAll('path'))edge.classList.toggle('co-highlight',edge.dataset.edge===group.key);
      detail.replaceChildren(node('h3',group.name),node('small',group.hint));
      if(!group.entries.length){
        detail.append(node('p','本报告未列出相关记录。'));
        return;
      }
      const tabs=node('div','','co-tabs'),content=node('div','','co-quote');
      detail.append(tabs,content);
      for(const [i,item] of group.entries.entries()){
        const tab=button(group.key==='gaps'?join(item.id,String(i+1)):item.id,()=>reveal(i),'co-tab');
        tab.dataset.coSource=item.id;
        tabs.append(tab);
      }
      function reveal(i){
        const {id,invalid,quote,source,citation,basis}=group.entries[i];
        Array.from(tabs.children).forEach((tab,n)=>tab.setAttribute('aria-pressed',String(n===i)));
        content.replaceChildren();
        if(invalid){
          content.append(node('p','编号缺失、重复或与原文不符，请回到报告核对。'));
          return;
        }
        const meta=source?join(text(source.filename),text(source.locator)):'';
        content.append(node('blockquote',quote));
        if(meta)content.append(node('small',meta));
        if(text(source?.sha256))content.append(node('small','SHA-256 '+source.sha256));
        if(basis?.length)content.append(node('small','报告列出的依据 '+basis.join('、')));
        const actions=node('div','','co-controls');
        if(citation){
          const ask=button('追问此条',()=>jump('assistant',{evidence_id:id}),'btn primary small');
          ask.dataset.coAsk='';
          actions.append(ask);
        }
        if(save){
          const kind={logs:'observation',hypothesis:'hypothesis',gaps:'check'}[group.key]||'note';
          actions.append(save({kind,title:join(group.name,id),evidence_ids:citation?[id]:[],
            body:[quote,meta,source?.sha256&&'SHA-256 '+source.sha256,
              candidate&&id!=='报告缺口'&&'候选 '+label(candidate),group.hint].filter(Boolean).join('\n')}));
        }
        content.append(actions);
      }
      reveal(0);
    }
  }
}

// Preserve the direction and provenance of each reviewed edge, including reverse lookups.
function knowledgePaths(hop,scope,faultId){
  const labels={ASSOCIATED_WITH:'关联',SUSCEPTIBLE_TO:'易发生',MANIFESTS_AS:'表现为',
    INDICATED_BY:'表征线索',CHECKED_BY:'核查方式',MITIGATED_BY:'缓解措施',REQUIRES:'需要条件'};
  function intact(path){
    if(path?.layer!=='EXPERT_APPROVED'||path.causal_proof!==false||!text(path.seed_entity_id)||
      !rows(path.hops).length||path.hops.length!==path.hop_count||path.hop_count>3)return false;
    let cursor=path.seed_entity_id;
    for(const h of path.hops){
      if(!text(h?.source?.name)||!text(h?.target?.name)||!text(h.edge_id)||!text(h.evidence_quote)||
          !Object.hasOwn(labels,h.relation_type)||!['FORWARD','REVERSE_ASSOCIATION_ONLY'].includes(h.direction)||
          !names(h.provenance?.source_locators).length||!/^[a-f0-9]{64}$/i.test(h.provenance?.source_sha256))return false;
      const forward=h.direction==='FORWARD';
      if((forward?h.source:h.target).id!==cursor)return false;
      cursor=(forward?h.target:h.source).id;
      if(!text(cursor))return false;
    }
    return cursor===path.terminal_entity?.id;
  }
  const paths=hop?.fault_id===faultId&&text(scope)&&text(scope).toUpperCase()===hop?.equipment_scope
    ?rows(hop.approved_paths).filter(intact):[];
  const box=node(paths.length?'details':'small','','co-paths');
  box.dataset.coPaths='';
  if(!paths.length){
    box.textContent='当前候选暂无可核对的同型号已审知识路径。';
    return box;
  }
  const summary=node('summary','已审知识路径 · '+paths.length+' 条');
  const label=node('label','选择路径'),select=node('select');
  paths.forEach((p,i)=>select.add(new Option(join('路径 '+(i+1),p.hop_count+' 跳',p.terminal_entity.name),String(i))));
  label.append(select);
  const controls=node('div','','co-title');
  controls.append(node('small',join('型号 '+scope,'知识关联仅供核查，不能证明本次故障的传播因果。')),label);
  const strip=node('div','','co-chain'),detail=node('div','','co-quote');
  detail.setAttribute('aria-live','polite');
  box.append(summary,controls,strip,detail);
  select.onchange=draw;
  draw();
  return box;

  function draw(){
    const path=paths[select.selectedIndex];
    const warnings=path.hops.map(h=>join(
      h.direction!=='FORWARD'&&'逆向关联',
      rows(path.conflict_edge_ids).includes(h.edge_id)&&'关系冲突',
      h.polarity!=='AFFIRMATIVE'&&'否定或未核实',
      h.claim_modality!=='REFERENCE_ASSERTION_REQUIRES_REVIEW'&&'条件或假设'));
    const usable=path.eligible_as_hypothesis_path===true&&!warnings.some(Boolean)&&!path.contains_reverse_association;
    strip.replaceChildren();
    path.hops.forEach((h,i)=>{
      const [a,b]=h.direction==='FORWARD'?[h.source,h.target]:[h.target,h.source];
      const item=button('',()=>inspect(i),'co-hop');
      item.append(node('strong',a.name),node('span',join(labels[h.relation_type],warnings[i])),node('strong',b.name));
      strip.append(item);
    });
    function inspect(i){
      const h=path.hops[i],source=h.provenance;
      Array.from(strip.children).forEach((item,n)=>item.setAttribute('aria-pressed',String(n===i)));
      detail.replaceChildren(
        node('strong',join('第 '+(i+1)+' 跳',usable?'仅作待核验假设':'路径受限，不可用于支持假设')),
        node('small',join('原始关系',h.source.name,h.relation_type,h.target.name,warnings[i])),
        node('blockquote',h.evidence_quote),
        node('small',join(source.filename,names(source.source_locators).join('、'),h.edge_id)),
        node('small','SHA-256 '+source.source_sha256));
    }
    inspect(0);
  }
}
