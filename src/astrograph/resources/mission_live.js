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
  let path = '';
  rows.forEach(({time_s, value, seq}, i) => {
    if (value === null) return;
    const last = rows[i-1];
    const joined = last && last.value !== null && last.seq+1 === seq && time_s-last.time_s === interval;
    const x = end === start ? 220 : 5 + (time_s-start)*430/(end-start);
    const y = high === low ? 77.5 : 145 - (value-low)*135/(high-low);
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
}

export function mountLive({host, api, current, openJob}) {
  const panel = document.createElement('section');
  panel.setAttribute('aria-label', '实时仿真诊断');
  panel.innerHTML = `
    <div class="ml-top"><span role="status">正在读取当前会话…</span>
      <button class="btn small" type="button" data-refresh>刷新会话</button></div>
    <div class="ml-body" hidden>
      <section class="panel ml-trend">
        <div class="ml-top"><h2>遥测趋势</h2><select aria-label="遥测参数"></select></div>
        <div class="ml-legend"></div><div class="ml-reading"></div>
        <div class="ml-chart"></div>
        <details><summary>查看采样明细</summary>
          <table><thead><tr><th>仿真时间（秒）</th><th>读数</th></tr></thead><tbody></tbody></table>
        </details>
      </section>
      <section class="panel ml-diagnosis"><h2>逐窗诊断</h2><p class="ml-progress"></p>
        <progress aria-label="下一诊断窗采样进度"></progress>
        <p class="ml-note"></p><div class="ml-windows"></div><div role="alert"></div>
      </section>
    </div>`;
  host.replaceChildren(panel);
  const find = selector => panel.querySelector(selector);
  const status = find('[role=status]'), refresh = find('[data-refresh]'), body = find('.ml-body');
  const select = find('select'), list = find('.ml-windows');
  const controller = new AbortController();
  const active = () => !controller.signal.aborted && panel.parentNode === host && current();
  const read = suffix => api(sessions + '/' + suffix, {signal: controller.signal, cache:'no-store'});
  let timer, session, feed;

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
      [kind, `仿真 ${format(latest.time_s)} s`, `最近 ${rows.length} 点`].filter(Boolean).join(' · ') : '';
    const chart = find('.ml-chart');
    plot(chart, rows, feed?.sample_interval_s, channel?.unit);
    if (!channel) chart.textContent = '遥测暂不可用，请刷新会话后重试。';
    find('details').hidden = !latest;
    find('tbody').replaceChildren(...rows.reverse().map(r => {
      const tr = document.createElement('tr');
      tr.insertCell().textContent = format(r.time_s);
      tr.insertCell().textContent = describe(r);
      return tr;
    }));
  }

  function showSession(data, observations) {
    const changed = data.live_session_id !== session;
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
    if (changed) { list.replaceChildren(); find('[role=alert]').textContent = ''; }
    const signature=JSON.stringify(data.windows.map(w=>[w.window_index,w.end_s,w.job_id,w.snapshot_sha256,w.actual_model_calls]));
    if (changed || list.dataset.signature!==signature) {
      list.dataset.signature=signature;
      list.replaceChildren(...data.windows.slice().reverse().map(item => {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = `窗口 ${item.window_index} · ${format(item.end_s)} s · ${item.actual_model_calls===0?'程序诊断':'诊断'}报告 →`;
        if (!Number.isSafeInteger(item.window_index) || item.window_index < 0 ||
            !/^[a-zA-Z0-9_-]{1,128}$/.test(item.job_id || '') || !/^[0-9a-f]{64}$/i.test(item.snapshot_sha256 || '')) {
          button.disabled = true;
          button.textContent = '窗口信息不完整，无法核对报告';
          return button;
        }
        button.onclick = async () => {
          if (!active() || session !== data.live_session_id) return;
          button.disabled = true;
          try { await openJob(item.job_id,{index:item.window_index,sha:item.snapshot_sha256}); }
          catch { if (active()) find('[role=alert]').textContent = '报告读取失败，请重试。'; }
          finally { button.disabled = false; }
        };
        return button;
      }));
    }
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
        session = null;
        body.hidden = true;
        status.textContent = '当前没有运行中的会话。启动实时仿真后，这里会自动显示遥测与诊断报告。';
        delay = 6000;
        return;
      }
      const id = data.live_session_id;
      if (!/^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(id) ||
          (!discover && session && session !== id) || !data.telemetry_session_id || !Array.isArray(data.windows) ||
          !Number.isSafeInteger(data.accepted_samples) || data.accepted_samples < 0 ||
          data.completed_windows !== data.windows.length || !Number.isFinite(data.rate) ||
          !Object.hasOwn(labels, data.status)) throw new Error('invalid session');
      let observations;
      try {
        const obs = await read(id + '/observations?limit=60');
        if (obs?.live_session_id === id && obs.telemetry_session_id === data.telemetry_session_id &&
            Array.isArray(obs.channels) && Array.isArray(obs.samples) && obs.sample_interval_s === secondsPerSample &&
            obs.samples.every(s=>s?.values && Number.isFinite(s.time_s) && Number.isSafeInteger(s.seq))) observations = obs;
      } catch (error) {
        if ([401,403].includes(error.status)) throw error;
      }
      if (!active()) return;
      showSession(data, observations);
      if (terminal.has(data.status)) delay = 0;
    } catch (error) {
      if (!active()) return;
      body.hidden = true;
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
  select.onchange = showChannel;
  refresh.onclick = () => poll(true);
  poll();
  return () => {
    clearTimeout(timer);
    controller.abort();
    panel.remove();
  };
}
