// The browser selects registered implementations by ID. Only the server executes them.
const catalogPath = '/v1/platform/diagnosis-plugins';
const draftsPath = '/v1/platform/mission/work-drafts';
const stages = ['source', 'diagnosis', 'knowledge', 'analysis'];
const draftLifetime = 30 * 60 * 1000;
const validId = value => typeof value === 'string' && /^[a-zA-Z0-9_-]{1,128}$/.test(value);
const post = body => ({method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body)});

function catalog(data) {
  if (data?.profile !== 'R21' || !Array.isArray(data.slots) || data.slots.length !== stages.length) return null;
  const ordered = stages.map(id => data.slots.find(slot => slot?.id === id));
  for (const slot of ordered) {
    if (!slot?.name || !Array.isArray(slot.options)) return null;
    const ids = new Set();
    for (const option of slot.options) {
      if (!option?.name || !option.id || typeof option.id !== 'string' || !option.version || ids.has(option.id)) return null;
      ids.add(option.id);
    }
    if (!ids.has(slot.default)) return null;
  }
  return ordered;
}

function matchesDraft(draft, sent) {
  const inputs = draft?.inputs;
  return draft?.state === 'draft' && draft.tool === 'run_r21_chain' && validId(draft.draft_id)
    && inputs?.token === sent.token && inputs.window_index === sent.window_index
    && Object.keys(inputs).length === 3 && Object.keys(inputs.selection || {}).length === stages.length
    && stages.every(id => inputs.selection[id] === sent.selection[id]);
}

export function mountPlugins({host, api, current, openJob}) {
  const panel = document.createElement('section');
  panel.className = 'mission-plugins';
  panel.setAttribute('aria-label','插件算法');
  panel.innerHTML = `
    <h2>插件算法</h2>
    <form hidden>
      <fieldset>
        <legend class="sr-only">轨迹与诊断算法</legend>
        <label>轨迹编号
          <input name="trajectory" required pattern="[a-zA-Z0-9]{1,96}" maxlength="96" spellcheck="false"
            autocomplete="off" placeholder="输入服务端已有的轨迹编号" title="1 至 96 位英文字母或数字">
        </label>
        <label>窗口序号
          <input type="number" name="window_index" required min="-1" step="1" value="-1">
        </label>
        <small>窗口从 0 开始，−1 表示最后一个完整窗口。</small>
      </fieldset>
      <button type="submit" class="btn primary">生成草案</button>
    </form>
    <p role="status" aria-live="polite"></p>
    <div class="plugin-controls"></div>`;
  host.replaceChildren(panel);
  const form = panel.querySelector('form');
  const fields = form.querySelector('fieldset');
  const submit = form.querySelector('button');
  const status = panel.querySelector('[role=status]');
  const controls = panel.querySelector('.plugin-controls');
  let controller, timer, closed = false;
  const active = () => !closed && current() && panel.parentNode === host;

  function reset(message) {
    clearTimeout(timer);
    controller?.abort();
    controls.replaceChildren();
    status.textContent = message;
    status.removeAttribute('data-warning');
  }
  function control(label, action, primary = false) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = primary ? 'btn primary' : 'btn';
    button.textContent = label;
    button.onclick = () => {
      if (active() && button.parentNode === controls && !button.disabled) action(button);
    };
    controls.append(button);
  }
  function edit(message, warning = false) {
    reset(message);
    fields.disabled = false;
    submit.hidden = false;
    if (warning) status.dataset.warning = '';
  }
  // Replacing a request also invalidates late answers from non-abortable transports.
  async function request(url, options, success, failure) {
    const ticket = new AbortController();
    controller = ticket;
    let result;
    try {
      result = await api(url, {...options, signal:ticket.signal});
    } catch (error) {
      if (active() && !ticket.signal.aborted) failure(error);
      return;
    }
    if (active() && !ticket.signal.aborted) success(result);
  }
  function unavailable(message) {
    reset(message);
    status.dataset.warning = '';
    control('重新连接', connect);
  }
  function connect() {
    reset('正在读取服务端注册的算法…');
    request(catalogPath, {cache:'no-store'}, data => {
      const slots = catalog(data);
      if (!slots) return unavailable('未取得完整的四环节算法目录，请检查插件服务版本。');
      for (const slot of slots) {
        const label = document.createElement('label');
        label.textContent = slot.name;
        const select = document.createElement('select');
        select.name = slot.id;
        for (const item of slot.options) {
          const suffix = item.id === slot.default ? ' · 默认' : '';
          select.add(new Option(`${item.name} v${item.version}${suffix}`, item.id));
        }
        select.value = slot.default;
        label.append(select);
        fields.append(label);
      }
      form.hidden = false;
      edit('请核对四个环节的算法。生成草案后还需确认，才会启动诊断。');
    }, error => {
      const denied = [401,403].includes(error.status);
      unavailable(denied ? '当前账号无法读取插件目录，请检查登录状态和权限。' : '当前站点未接入插件服务或服务不可用，无法生成草案。');
    });
  }

  form.onsubmit = event => {
    event.preventDefault();
    if (!active() || form.hidden || fields.disabled || !form.reportValidity()) return;
    const values = new FormData(form);
    const sent = {
      token:values.get('trajectory'),
      window_index:Number(values.get('window_index')),
      selection:Object.fromEntries(stages.map(id => [id,values.get(id)]))
    };
    if (!Number.isSafeInteger(sent.window_index)) return edit('请输入有效的整数窗口序号。', true);
    const deadline = Date.now() + draftLifetime;
    fields.disabled = true;
    submit.hidden = true;
    reset('正在生成草案，尚未执行诊断。');
    control('取消', () => edit('已停止等待草案，未发送执行请求。'));
    request(draftsPath, post(sent), draft => {
      if (!matchesDraft(draft, sent)) return edit('草案与所选输入不一致，已阻止执行。请检查服务版本。', true);
      const expire = () => edit('草案已过期，请重新生成。', true);
      if (Date.now() >= deadline) return expire();
      reset('草案待确认。请复核上方轨迹、窗口和四项算法，草案有效期为 30 分钟。');
      timer = setTimeout(() => { if (active()) expire(); }, deadline - Date.now());
      control('取消草案', () => edit('已放弃本次草案，未执行诊断。'));
      control('确认执行', () => {
        if (Date.now() >= deadline) return expire();
        reset('已发送确认，正在等待任务回执。离开页面不会终止服务端任务。');
        request(`${draftsPath}/${draft.draft_id}/confirm`, post({mode:'work', confirmed:true}), receipt => {
          showResult(receipt, sent);
        }, error => {
          if (error.status === 410) return expire();
          if ([401,403].includes(error.status)) return edit('无执行权限，请检查登录状态和角色。', true);
          if (error.status === 422) return edit('服务端拒绝了本次输入。请检查轨迹、窗口和所选算法。', true);
          const stale = [404,409].includes(error.status) || /过期/.test(error.message);
          reset(stale ? '草案已失效或任务正在执行。请先在任务档案中确认是否已提交。' :
            '尚未取得执行结果。请先在任务档案中核对状态，避免重复提交。');
          status.dataset.warning = '';
          control('返回配置', () => edit('请先核对已有任务，再创建新草案。'));
        });
      }, true);
    }, error => {
      const denied = [401,403].includes(error.status);
      edit(denied ? '当前账号无法生成草案，请检查登录状态和权限。' : '未能生成草案，请检查输入和工作模式服务。', true);
    });
  };

  function showResult(receipt, sent) {
    const id = receipt?.job_id;
    const completed = validId(id) && (!receipt.job_status || receipt.job_status === 'SUCCEEDED')
      && Number.isSafeInteger(receipt.window) && receipt.window >= 0
      && (sent.window_index === -1 || sent.window_index === receipt.window)
      && typeof receipt.analysis_status === 'string' && receipt.analysis_status
      && stages.every(key => receipt.selection?.[key]?.id === sent.selection[key]);
    if (!completed) {
      const label = validId(id) ? `任务 ${id}` : '任务';
      const state = {FAILED:'执行失败', RUNNING:'执行中', QUEUED:'排队中'}[receipt?.job_status];
      reset(`${label} ${state || '尚无可核对的完整回执'}，请先查看任务档案。`);
      status.dataset.warning = '';
    } else {
      reset(`任务 ${id} · 窗口 ${receipt.window} · 分析状态 ${receipt.analysis_status}`);
      control('查看任务报告', async button => {
        button.disabled = true;
        try {
          await openJob(id,{index:receipt.window});
        } catch {
          if (active() && button.parentNode === controls) status.textContent = `任务 ${id} 的报告暂时无法读取，请稍后重试。`;
        } finally {
          button.disabled = false;
        }
      }, true);
    }
    control('返回配置', () => edit('请核对参数后生成下一份草案。'));
  }
  if (active()) connect();
  return () => {
    closed = true;
    clearTimeout(timer);
    controller?.abort();
    panel.remove();
  };
}
