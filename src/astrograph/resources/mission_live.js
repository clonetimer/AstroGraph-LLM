// The monitor reads the operator's current simulation. Control stays in the simulator.
const sessions = '/v1/platform/simulation/compact/live-sessions';
const labels = {starting:'正在启动', running:'运行中', paused:'已暂停', stopping:'正在结束',
  stopped:'已结束', failed:'运行失败', interrupted:'已中断'};
const terminal = new Set(['stopped','failed','interrupted']);
const secondsPerSample = 2, firstWindow = 512, stride = 256;
const numbers = new Intl.NumberFormat('zh-CN', {maximumSignificantDigits:6});
const format = value => Number.isFinite(value) ? numbers.format(value) : '—';

function plot(container, rows, interval, unit) {
  const valid = rows.filter(r => r.value !== null);
  container.replaceChildren();
  if (!valid.length) {
    container.textContent = rows.length ? '这一段没有有效读数。' : '等待首个遥测采样点。';
    return;
  }
  const low = Math.min(...valid.map(r=>r.value)), high = Math.max(...valid.map(r=>r.value));
  const start = rows[0].time_s, end = rows.at(-1).time_s;
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 440 155');
  svg.setAttribute('preserveAspectRatio', 'none');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', `仿真 ${start} 至 ${end} 秒，最小值 ${format(low)}，最大值 ${format(high)}，${valid.length} 个有效点`);
  const xAt = t => end === start ? 220 : 5 + (t-start)*430/(end-start);
  const yAt = value => high === low ? 77.5 : 145 - (value-low)*135/(high-low);
  let path = '';
  rows.forEach(({time_s, value, seq}, i) => {
    if (value === null) return;
    const last = rows[i-1];
    const joined = last && last.value !== null && last.seq+1 === seq && time_s-last.time_s === interval;
    const x=xAt(time_s), y=yAt(value);
    path += (joined ? 'L' : 'M') + x + ' ' + y + 'l0 0';
  });
  const line = document.createElementNS(svg.namespaceURI, 'path');
  line.setAttribute('d', path);
  svg.append(line);
  const times = document.createElement('div');
  times.className = 'ml-times';
  const range = high === low ? format(low) : format(low) + ' – ' + format(high);
  for (const text of [format(start) + ' s', range + (unit ? ' ' + unit : ''), format(end) + ' s']) {
    const label = document.createElement('span');
    label.textContent = text;
    times.append(label);
  }
  container.append(svg, times);
  const guide=document.createElementNS(svg.namespaceURI,'line');
  const dot=document.createElementNS(svg.namespaceURI,'circle');
  guide.setAttribute('y2',155);
  dot.setAttribute('r',5);
  return {
    mark(index) {
      guide.remove();dot.remove();
      const sample=rows[index];
      if(!sample)return;
      const x=xAt(sample.time_s);
      guide.setAttribute('x1',x);guide.setAttribute('x2',x);
      svg.append(guide);
      if(sample.value===null)return;
      dot.setAttribute('cx',x);dot.setAttribute('cy',yAt(sample.value));
      svg.append(dot);
    },
    nearest(clientX) {
      const box=svg.getBoundingClientRect(), x=(clientX-box.left)*440/box.width;
      const distance=i=>Math.abs(xAt(rows[i].time_s)-x);
      return rows.reduce((best,_,i)=>distance(i)<distance(best)?i:best,0);
    }
  };
}

const uuid = /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i;

// Each completed live window owns its own task. Carry the full address through every action.
function windowActions(panel,{api,active,openJob,askWindow,inProject}) {
  const find = selector => panel.querySelector(selector);
  const list=find('.ml-window-list'), choices=find('.ml-choices'), message=find('[role=alert]');
  const primary=find('[data-primary]'), reference=find('[data-reference]');
  const compare=find('[data-compare]'), output=find('.ml-comparison'), follow=find('[data-follow]');
  const results=output.querySelector('.ml-results');
  let sessionKey, signature, operation, entries=new Map();

  function renderComparison({outcome,differences,facts,episode,limit}){
    const cards=document.createElement('div');
    cards.className='ml-pair';
    for(const fact of facts){
      const card=document.createElement('article');
      card.innerHTML='<h3></h3><span></span><small></small><small></small>';
      card.querySelector('h3').textContent=fact.title;
      card.querySelector('span').textContent=fact.status+' · '+fact.candidates;
      const [job,sha]=card.querySelectorAll('small');
      job.textContent=fact.task;
      sha.textContent=fact.digest;
      cards.append(card);
    }
    const conclusion=document.createElement('strong'), delta=document.createElement('span');
    const provenance=document.createElement('small'), note=document.createElement('small');
    conclusion.textContent=outcome;
    delta.textContent=differences;
    provenance.textContent=episode;
    note.textContent=limit;
    results.replaceChildren(conclusion,delta,cards,provenance,note);
    follow.hidden=typeof askWindow!=='function';
    output.hidden=false;
    if(output.getBoundingClientRect().top>innerHeight-140)output.scrollIntoView({block:'nearest'});
  }

  function clear() {
    operation?.abort();
    operation=null;
    message.textContent='';
    output.hidden=true;
    results.replaceChildren();
    follow.hidden=true;
  }
  function reset() {
    clear();
    sessionKey=signature=null;
    entries.clear();
    list.replaceChildren();
    primary.replaceChildren();
    reference.replaceChildren();
    choices.hidden=true;
  }
  function updateChoices() {
    clear();
    compare.disabled=!primary.value || !reference.value || primary.value===reference.value;
    if(compare.disabled && !choices.hidden) message.textContent='请选择两个不同的窗口。';
  }

  async function run(button,first,second,mode,point) {
    if(!active() || !panel.contains(button) || !first || button.disabled)return;
    const rows=second?[first,second]:[first];
    operation?.abort();
    if(mode==='compare'||mode==='ask')clear();
    if(rows.some(row=>!inProject(row.jobId))){
      message.textContent='所选窗口不在当前项目中。请切换到“全部任务”后再查看。';
      return;
    }
    const ticket=operation=new AbortController();
    const origin=sessionKey;
    const valid=()=>active() && !ticket.signal.aborted && origin===sessionKey && (!point || point.current()) &&
      rows.every(row=>entries.get(row.requested.sha)?.key===row.key && inProject(row.jobId));
    if(!valid())return;
    button.disabled=true;
    message.textContent='';
    point?.error('');
    try {
      if(mode==='report') {
        await openJob(first.jobId,first.requested,valid);
        return;
      }
      const {loadWindow,windowComparison}=await import('./mission_windows.js');
      if(!valid())return;
      const checked=await Promise.all(rows.map(row=>loadWindow({
        jobId:row.jobId,requested:row.requested,current:valid,
        api:(path,options)=>api(path,{...options,signal:ticket.signal})
      })));
      if(!valid())return;
      if(mode==='save')await point.save(checked[0],valid);
      else if(mode==='compare')renderComparison(windowComparison(...checked));
      else await askWindow(checked,valid);
    }catch(error){
      if(valid()){
        clear();
        const reason=[401,403].includes(error?.status)?'请重新登录或核对窗口访问权限。':
          '窗口报告读取或绑定校验失败。请刷新会话后重试。';
        if(point)point.error(reason);
        else message.textContent=reason;
      }
    }finally{
      if(panel.contains(button))button.disabled=button===compare && primary.value===reference.value;
    }
  }
  primary.onchange=reference.onchange=updateChoices;
  compare.onclick=()=>run(compare,entries.get(primary.value),entries.get(reference.value),'compare');
  follow.onclick=()=>run(follow,entries.get(primary.value),entries.get(reference.value),'follow');

  function update(data) {
    const next=data.live_session_id+'/'+data.telemetry_session_id;
    if(next!==sessionKey)reset();
    sessionKey=next;
    const rows=data.windows.map(item=>{
      const index=item?.window_index, sha=item?.snapshot_sha256;
      const start=index*stride*secondsPerSample, stop=firstWindow+index*stride;
      const live={start,end:item?.end_s,telemetry:data.telemetry_session_id,formal:item?.formal_decision};
      const row={jobId:item?.job_id,requested:{index,sha,live},end:live.end,calls:item?.actual_model_calls};
      row.key=JSON.stringify(row);
      row.valid=Number.isSafeInteger(index) && index>=0 && index<data.completed_windows &&
        typeof sha==='string' && /^[0-9a-f]{64}$/i.test(sha) &&
        typeof row.jobId==='string' && /^[a-zA-Z0-9_-]{1,128}$/.test(row.jobId) &&
        stop<=data.accepted_samples && (item.prefix_samples===undefined||item.prefix_samples===stop) &&
        row.end===(stop-1)*secondsPerSample && (item.start_s===undefined||item.start_s===start);
      return row;
    }).reverse();
    const fingerprint=JSON.stringify(rows.map(row=>[row.key,row.valid]));
    if(fingerprint===signature)return;
    signature=fingerprint;
    const selected=primary.value, compared=reference.value;
    const nextEntries=new Map();
    const indices=new Set(), hashes=new Set();
    const ambiguous=new Set();
    for(const row of rows){
      const {index,sha}=row.requested;
      if(indices.has(index))ambiguous.add(index);
      const digest=typeof sha==='string'?sha.toLowerCase():null;
      if(hashes.has(digest))ambiguous.add(digest);
      indices.add(index);hashes.add(digest);
    }
    list.replaceChildren(...rows.map(row=>{
      const {index,sha}=row.requested;
      const item=document.createElement('div');
      item.className='ml-window-row';
      item.innerHTML='<div class="ml-windows"><button type="button"></button></div>';
      const button=item.querySelector('button');
      if(!row.valid || ambiguous.has(index) || ambiguous.has(sha.toLowerCase())){
        button.disabled=true;
        button.textContent='窗口信息不完整，无法核对报告';
        return item;
      }
      row.element=item;
      nextEntries.set(sha,row);
      button.textContent='窗口 '+index+' · '+format(row.end)+' s · '+(row.calls===0?'程序诊断':'诊断')+'报告 →';
      button.onclick=()=>run(button,row,null,'report');
      if(typeof askWindow==='function'){
        const ask=document.createElement('button');
        ask.type='button';ask.className='btn ml-ask';ask.textContent='追问本窗';
        ask.title='在聊天中查看窗口 '+index+' 的程序判决';
        ask.onclick=()=>run(ask,row,null,'ask');
        item.append(ask);
      }
      return item;
    }));
    // A newly completed window must not silently change a pair already being reviewed.
    const unchanged=sha=>nextEntries.has(sha) && nextEntries.get(sha).key===entries.get(sha)?.key;
    const retained=!choices.hidden && [selected,compared].every(unchanged);
    if(!retained && !Array.from(entries.keys()).every(unchanged))clear();
    entries=nextEntries;
    choices.hidden=entries.size<2;
    for(const input of [primary,reference]){
      input.replaceChildren(...Array.from(entries,([sha,row])=>new Option('窗口 '+row.requested.index+' · '+format(row.end)+' s',sha)));
    }
    if(retained){primary.value=selected;reference.value=compared;}
    else if(!choices.hidden){reference.selectedIndex=1;compare.disabled=false;}
  }
  return {
    reset,update,run,canAsk:typeof askWindow==='function',
    at:t=>Array.from(entries.values()).filter(row=>row.requested.live.start<=t && t<=row.end),
    mark:matched=>entries.forEach(row=>row.element.classList.toggle('ml-match',matched.includes(row)))
  };
}

// An observation must occupy one unambiguous time slot before a user can link it.
function validObservations(obs,data) {
  const label=value=>typeof value==='string' && value.trim() && value.length<=256 && !/[\u0000-\u001f\u007f\u2028\u2029]/.test(value);
  return obs?.live_session_id===data.live_session_id && obs.telemetry_session_id===data.telemetry_session_id &&
    label(obs.telemetry_session_id) && obs.sample_interval_s===secondsPerSample &&
    Array.isArray(obs.channels) && obs.channels.every(c=>label(c?.key) && label(c.label) && (!c.unit || label(c.unit))) &&
    new Set(obs.channels.map(c=>c.key)).size===obs.channels.length &&
    Array.isArray(obs.samples) && obs.samples.every((s,i,rows)=>s?.values && typeof s.values==='object' &&
      !Array.isArray(s.values) && Number.isSafeInteger(s.seq) && s.seq>=0 &&
      s.time_s===s.seq*secondsPerSample && (!i || s.seq>rows[i-1].seq));
}

// Keep the cursor on an actual sample, even when the next poll shifts the chart.
function sampleInspector(panel, windows, {active,saveCard,navigate,inProject}) {
  const chart=panel.querySelector('.ml-chart'), point=panel.querySelector('.ml-point');
  const hint=panel.querySelector('.ml-hint');
  let selection, rows=[], cursor, source, describe;
  function clear() {
    selection=null;
    cursor?.mark(-1);
    windows.mark([]);
    point.hidden=true;
    point.replaceChildren();
    hint.hidden=!cursor;
  }
  function choose(index) {
    const sample=rows[index];
    if(!sample || !cursor || !active())return;
    const links=sample.value===null?[]:windows.at(sample.time_s);
    const matches=links.filter(row=>inProject(row.jobId));
    cursor.mark(index);
    windows.mark(matches);
    const key=JSON.stringify([source,sample,matches.map(row=>row.key),links.length]);
    if(selection?.key===key)return;
    const current=()=>active() && selection===selected;
    const selected=selection={key,seq:sample.seq,current};
    hint.hidden=true;
    point.hidden=false;
    point.innerHTML='<div class="ml-point-head"><span></span><strong></strong><button type="button" class="text-btn" aria-label="取消选点">取消选点</button></div>';
    point.querySelector('span').textContent='采样 '+sample.seq+' · '+format(sample.time_s)+' s';
    point.querySelector('strong').textContent=describe(sample);
    point.querySelector('button').onclick=()=>{clear(); chart.focus()};
    const info=document.createElement('small');
    if(!matches.length){
      info.textContent=sample.value===null?'无有效读数，无法关联报告。':links.length?
        '对应窗口不在当前项目内。':'没有已完成且可核对的窗口覆盖该采样点。';
      point.append(info);
      return;
    }
    for(const row of matches){
      const group=document.createElement('div'), title=document.createElement('span');
      group.className='ml-point-link';
      title.textContent='窗口 '+row.requested.index+' · '+format(row.requested.live.start)+' – '+format(row.end)+' s';
      group.append(title);
      const action=(name,label,mode)=>{
        const button=document.createElement('button');
        button.type='button';
        button.className='btn small';
        button.setAttribute('data-point-'+name,'');
        button.textContent=label;
        button.onclick=()=>windows.run(button,row,null,mode,selected);
        group.append(button);
      };
      action('report','查看报告','report');
      if(windows.canAsk)action('ask','追问','ask');
      if(saveCard && /^JOB-[A-F0-9]{24}$/.test(row.jobId))action('save','存入画布','save');
      point.append(group);
    }
    point.append(info);
    selected.error=msg=>{info.textContent=msg};
    // Store the unrounded observation separately from the window decision.
    const {channel,session,telemetry}=source;
    selected.save=async (snapshot,valid)=>{
      const reading=sample.value+(channel.unit?' '+channel.unit:'');
      const card={
        kind:'observation',job_id:snapshot.jobId,evidence_ids:[],
        title:'仿真遥测 · '+sample.time_s+' s · '+Array.from(channel.label).slice(0,56).join(''),
        body:[channel.label+' ('+channel.key+') · '+reading,
          '采样序号 '+sample.seq+' · 仿真时间 '+sample.time_s+' s',
          '窗口 '+snapshot.index+' · '+snapshot.interval+' · '+snapshot.jobId,
          '仿真会话 '+session,'遥测会话 '+telemetry,'快照 SHA-256 '+snapshot.sha,
          '记录来自仿真采样，时间落在该窗口内。单点读数不能作为故障定论。'].join('\n')
      };
      try {
        const saved=await saveCard(card);
        if(!valid())return;
        info.textContent='已保存到当前项目。';
        if(saved?.id && navigate){
          const open=document.createElement('button');
          open.type='button';open.className='text-btn';open.dataset.pointOpen='';
          open.textContent='查看卡片';
          open.onclick=()=>{if(current())navigate('board',saved.id)};
          info.append(open);
        }
      } catch(error){
        if(valid())info.textContent=error?.status===409?'项目已更新，请刷新后重试。':'卡片保存失败，请检查项目权限与容量。';
      }
    };
  }
  chart.onkeydown=event=>{
    if(!cursor||event.altKey||event.metaKey||event.ctrlKey)return;
    const at=rows.findIndex(row=>row.seq===selection?.seq),end=rows.length-1;
    const options={Home:0,End:end,ArrowLeft:at<0?end:Math.max(0,at-1),ArrowRight:Math.min(end,at+1)};
    if(event.key==='Escape')return clear();
    if(!Object.hasOwn(options,event.key))return;
    event.preventDefault();
    choose(options[event.key]);
  };
  chart.onclick=event=>{
    if(!cursor)return;
    chart.focus({preventScroll:true});
    choose(cursor.nearest(event.clientX));
  };
  function update(next,origin,display) {
    source=origin; rows=next; describe=display;
    cursor=plot(chart,rows,secondsPerSample,source.channel?.unit);
    chart.tabIndex=cursor?0:-1;
    const index=rows.findIndex(row=>row.seq===selection?.seq);
    if(cursor && index>=0)choose(index);
    else clear();
  }
  return {update,clear};
}

export function mountLive({host,api,current,openJob,askWindow,inProject=()=>true,saveCard,navigate}) {
  const panel = document.createElement('section');
  panel.setAttribute('aria-label', '实时仿真诊断');
  panel.innerHTML = `
    <div class="ml-top"><span role="status">正在读取当前会话…</span>
      <button class="btn small" type="button" data-refresh>刷新会话</button></div>
    <div class="ml-body" hidden>
      <section class="panel ml-trend">
        <div class="ml-top"><h2>遥测趋势</h2><select aria-label="遥测参数"></select></div>
        <div class="ml-legend"></div><div class="ml-reading"></div>
        <div class="ml-chart" role="group" aria-label="遥测曲线，左右方向键选点，Home 与 End 定位首尾，Esc 取消"></div>
        <div class="ml-hint" hidden>点按曲线或使用 ← → 选择采样点，查看关联窗口</div>
        <div class="ml-point" aria-live="polite" hidden></div>
        <details><summary>查看采样明细</summary>
          <table><thead><tr><th>仿真时间（秒）</th><th>读数</th></tr></thead><tbody></tbody></table>
        </details>
      </section>
      <section class="panel ml-diagnosis"><h2>逐窗诊断</h2><p class="ml-progress"></p>
        <progress aria-label="下一诊断窗采样进度"></progress>
        <p class="ml-note"></p><div class="ml-window-list"></div>
        <div class="ml-choices" hidden>
          <label>本窗<select data-primary></select></label>
          <label>参考窗<select data-reference></select></label>
          <button type="button" class="btn" data-compare>核对两窗</button>
        </div>
        <div role="alert"></div>
      </section>
      <section class="panel ml-comparison" hidden>
        <div class="ml-top"><h2>窗口对比 · 程序判决（B0）</h2><button type="button" class="btn primary" data-follow hidden>带对比追问</button></div>
        <div class="ml-results" aria-live="polite"></div>
      </section>
    </div>`;
  host.replaceChildren(panel);
  const find = selector => panel.querySelector(selector);
  const status = find('[role=status]'), refresh = find('[data-refresh]'), body = find('.ml-body');
  const select = find('.ml-trend select');
  const controller = new AbortController();
  const active = () => !controller.signal.aborted && panel.parentNode === host && current();
  const read = suffix => api(sessions + '/' + suffix, {signal: controller.signal, cache:'no-store'});
  const windows=windowActions(panel,{api,active,openJob,askWindow,inProject});
  const inspector=sampleInspector(panel,windows,{active,saveCard,navigate,inProject});
  let timer, session, telemetry, feed;

  function showChannel() {
    const channel = feed?.channels.find(c => c.key === select.value);
    const rows = channel ? feed.samples.map(({seq,time_s,values,unavailable}) => {
      const value = values[channel.key], reason = unavailable?.[channel.key];
      return {seq, time_s, value: !reason && Number.isFinite(value) ? value : null, reason};
    }) : [];
    const describe = r => r.value === null ? (r.reason === 'unqualified' ? '未通过有效性检查' : '缺测') :
      format(r.value) + (channel.unit ? ' ' + channel.unit : '');
    const latest = rows.at(-1);
    find('.ml-reading').textContent = latest ? describe(latest) : '';
    const kind = {measurement:'测量', derived:'计算', readback:'回读', command:'指令'}[channel?.kind];
    find('.ml-legend').textContent = latest ?
      ['最新读数',kind, `仿真 ${format(latest.time_s)} s`, `最近 ${rows.length} 点`].filter(Boolean).join(' · ') : '';
    const chart = find('.ml-chart');
    inspector.update(rows,{session,telemetry,channel},describe);
    if (!channel) chart.textContent = '遥测暂不可用，请刷新会话后重试。';
    find('details').hidden = !latest;
    find('tbody').replaceChildren(...rows.slice().reverse().map(r => {
      const tr = document.createElement('tr');
      tr.insertCell().textContent = format(r.time_s);
      tr.insertCell().textContent = describe(r);
      return tr;
    }));
  }

  function showSession(data, observations) {
    const changed = data.live_session_id !== session || data.telemetry_session_id !== telemetry;
    telemetry = data.telemetry_session_id;
    session = data.live_session_id;
    body.hidden = false;
    const count = data.completed_windows, n = data.accepted_samples;
    status.textContent = [labels[data.status], `${data.rate}×`, n ? `仿真 ${format((n-1)*secondsPerSample)} 秒` : '等待采样',
      '会话 ' + session.slice(0,8)].join(' · ');
    const target = firstWindow + count*stride;
    const progress = find('progress');
    progress.max = count ? stride : firstWindow;
    progress.value = progress.max - (target - n);
    progress.hidden = terminal.has(data.status);
    find('.ml-progress').textContent = `已接收 ${format(n)} 点 · 已完成 ${count} 窗`;
    find('.ml-note').textContent = progress.hidden ? (data.error || '会话已结束，已生成的报告可继续查看。') :
      n >= target ? '当前窗口已采满，等待诊断结果。' : `距离下一窗还需 ${target-n} 点，采样间隔 ${secondsPerSample} 秒。`;
    feed = observations;
    select.hidden = !feed?.channels.length;
    if (changed || !feed || select.length !== feed.channels.length || feed.channels.some((c,i) => c.key !== select.options[i].value)) {
      select.replaceChildren(...(feed?.channels || []).map(c => new Option(c.label, c.key)));
    }
    showChannel();
  }

  async function poll(discover=false) {
    clearTimeout(timer);
    if (!active()) return;
    if (document.hidden) { timer = setTimeout(poll, 2000); return; }
    refresh.disabled = true;
    let delay = 2000;
    try {
      const data = await read(discover || !session ? 'current' : session);
      if (!active()) return;
      if (data == null || data === '') {
        windows.reset();
        session = null;
        body.hidden = true;
        status.textContent = '当前没有运行中的会话。启动实时仿真后，这里会自动显示遥测与诊断报告。';
        delay = 6000;
        return;
      }
      const id = data.live_session_id;
      if (!uuid.test(id) ||
          (!discover && session && session !== id) || typeof data.telemetry_session_id!=='string' || !data.telemetry_session_id.trim() || !Array.isArray(data.windows) ||
          !Number.isSafeInteger(data.accepted_samples) || data.accepted_samples < 0 ||
          data.completed_windows !== data.windows.length || !Number.isFinite(data.rate) ||
          !Object.hasOwn(labels, data.status)) throw new Error('invalid session');
      if (session !== id || telemetry !== data.telemetry_session_id) {
        inspector.clear();
        windows.reset();
        body.hidden = true;
        status.textContent = '正在同步会话与遥测…';
      }
      let observations;
      try {
        const obs = await read(id + '/observations?limit=60');
        if (validObservations(obs,data)) observations = obs;
      } catch (error) {
        if ([401,403].includes(error.status)) throw error;
      }
      if (!active()) return;
      // Swap telemetry and its associated diagnosis windows in one render.
      windows.update(data);
      showSession(data, observations);
      if (terminal.has(data.status)) delay = 0;
    } catch (error) {
      if (!active()) return;
      body.hidden = true;
      windows.reset();
      session = null;
      delay = 0;
      status.textContent = [401,403].includes(error.status) ? '请使用有操作权限的账号登录。' :
        '实时仿真服务不可用。请确认已连接支持实时诊断的工作台，再刷新会话。';
    } finally {
      if (active()) {
        refresh.disabled = false;
        if (delay) timer = setTimeout(poll, delay);
      }
    }
  }
  select.onchange = () => {inspector.clear(); showChannel()};
  refresh.onclick = () => {inspector.clear();windows.reset();poll(true);};
  poll();
  return () => {
    clearTimeout(timer);
    windows.reset();
    controller.abort();
    panel.remove();
  };
}
