// Match the report-chat service. A repeated ID cannot unambiguously identify a quote.
const LIMIT = 6;
const roles = new Map([
  ['diagnosis_results','诊断结果'], ['log_reports','运行日志'], ['references','参考资料'],
]);
const text = value => typeof value === 'string' ? value : '';

export function selectableEvidenceIds(items) {
  const seen = new Set(), eligible = new Set();
  for (const item of items) {
    const id = text(item?.evidence_id);
    if (seen.has(id)) eligible.delete(id);
    else if (/^[A-Za-z0-9_-]{1,80}$/.test(id) && text(item?.excerpt).trim()) eligible.add(id);
    seen.add(id);
  }
  return eligible;
}

export function mountEvidence({host, items = [], selected = [], onSelect, onAsk}) {
  const root = document.createElement('div');
  root.className = 'ev-browser';
  root.innerHTML = `
    <div class="ev-filters" role="search" aria-label="查找原文">
      <input type="search" aria-label="筛选证据原文" placeholder="搜索编号、文件或原文" autocomplete="off">
      <select aria-label="按来源筛选证据"><option value="">全部来源</option></select>
    </div>
    <div class="ev-actions">
      <span role="status"></span>
      <button type="button" data-selected aria-pressed="false">只看已选</button>
      <button type="button" data-clear>清空选择</button>
    </div>
    <p class="ev-limit" hidden>已选满 6 条，取消一条后可继续选择。</p>
    <div class="ev-list"></div>
    <div class="ev-empty" hidden><p></p><button type="button">重置筛选</button></div>`;
  host.replaceChildren(root);
  const current = () => root.parentNode === host;
  const get = selector => root.querySelector(selector);
  const search = get('input'), source = get('select'), status = get('[role=status]');
  const only = get('[data-selected]'), clear = get('[data-clear]'), limit = get('.ev-limit');
  const empty = get('.ev-empty'), list = get('.ev-list');
  const eligible = selectableEvidenceIds(items);
  const rows = [];
  const seen = new Set(), sources = new Set();
  let chosen = new Set(), selectedOnly = false;
  // A short excerpt may fit on desktop but wrap at larger text sizes or on a narrow screen.
  const overflow = new ResizeObserver(entries => {
    if (!current()) return overflow.disconnect();
    for (const {target: card} of entries) {
      if (card.classList.contains('is-open') || !card.clientWidth) continue;
      const clipped = [...card.querySelectorAll('code, p')].some(node =>
        node.scrollHeight > node.clientHeight + 1 || node.scrollWidth > node.clientWidth + 1);
      card.querySelector('[aria-expanded]').hidden = !clipped;
    }
  });

  for (const item of items) {
    if (!item) continue;
    const id = text(item.evidence_id);
    if (id && seen.has(id)) continue;
    seen.add(id);
    const kind = roles.has(item.role) ? item.role : 'other';
    const label = roles.get(kind) || '其他来源';
    if (!sources.has(kind)) {
      source.add(new Option(label, kind));
      sources.add(kind);
    }
    const quote = text(item.excerpt);
    const location = [text(item.filename), text(item.locator)].filter(Boolean).join(' · ');
    const valid = eligible.has(id);
    const card = document.createElement('article');
    card.className = 'ev-card';
    card.dataset.role = kind;
    card.innerHTML = `
      <label><span></span><code></code><input type="checkbox"></label>
      <p class="ev-location"></p>
      <p class="ev-quote" dir="auto"></p>
      <div class="ev-foot">
        <button type="button" aria-expanded="false">展开原文</button>
        <button type="button" data-ask>追问此条</button>
      </div>`;
    const check = card.querySelector('input');
    const expand = card.querySelector('[aria-expanded]'), ask = card.querySelector('[data-ask]');
    const place = card.querySelector('.ev-location');
    const code = card.querySelector('code');
    card.querySelector('label span').textContent = label;
    code.textContent = id || '缺少编号';
    code.title = id;
    place.textContent = location || '未提供原文位置';
    place.title = location;
    card.querySelector('.ev-quote').textContent = quote.trim() ? quote : '报告未保留原文摘录';
    check.setAttribute('aria-label', '选择证据 ' + id);
    ask.setAttribute('aria-label', '追问此条 ' + id);
    ask.hidden = !valid;
    if (!valid) {
      const note = document.createElement('span');
      note.textContent = quote.trim() ? '编号重复或无效，无法选择' : '缺少摘录，无法选择';
      card.querySelector('.ev-foot').append(note);
    }
    expand.onclick = () => {
      const open = card.classList.toggle('is-open');
      expand.setAttribute('aria-expanded', String(open));
      expand.textContent = open ? '收起原文' : '展开原文';
    };
    ask.onclick = () => { if (current() && valid) onAsk(id); };
    check.onchange = () => {
      if (!current() || !valid) return;
      if (check.checked && chosen.size < LIMIT) chosen.add(id);
      else if (!check.checked) chosen.delete(id);
      update();
      onSelect([...chosen]);
    };
    rows.push({card, check, valid, id, kind, content:[id, label, location, quote].join(' ').toLowerCase()});
    list.append(card);
    overflow.observe(card);
  }

  function update() {
    if (!chosen.size) selectedOnly = false;
    only.setAttribute('aria-pressed', String(selectedOnly));
    only.disabled = clear.disabled = !chosen.size;
    limit.hidden = chosen.size < LIMIT;
    const terms = search.value.toLowerCase().split(/\s+/).filter(Boolean);
    let visible = 0;
    for (const row of rows) {
      const checked = chosen.has(row.id);
      row.check.checked = checked;
      row.check.disabled = !row.valid || (!checked && chosen.size >= LIMIT);
      row.card.classList.toggle('is-chosen', checked);
      row.card.hidden = (selectedOnly && !checked) || (source.value && row.kind !== source.value)
        || !terms.every(term => row.content.includes(term));
      if (!row.card.hidden) visible++;
    }
    status.textContent = `${visible} 条 · 已选 ${chosen.size}/${LIMIT}`;
    empty.hidden = visible > 0;
    empty.querySelector('p').textContent = rows.length ? '没有匹配的证据' : '这份报告未提供可定位的证据。';
    empty.querySelector('button').hidden = !rows.length;
    search.disabled = source.disabled = !rows.length;
  }
  function setSelected(ids) {
    if (!current()) return [];
    chosen = new Set([...new Set(ids)].filter(id => eligible.has(id)).slice(0, LIMIT));
    update();
    return [...chosen];
  }
  search.oninput = source.onchange = update;
  only.onclick = () => { selectedOnly = !selectedOnly; update(); };
  clear.onclick = () => {
    if (!current()) return;
    setSelected([]);
    onSelect([]);
  };
  empty.querySelector('button').onclick = () => {
    search.value = source.value = '';
    selectedOnly = false;
    update();
    search.focus();
  };
  setSelected(selected);
  return {setSelected, destroy() { overflow.disconnect(); root.remove(); }};
}
