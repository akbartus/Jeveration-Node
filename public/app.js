// Jeveration page: Create (talk and draw), Edit (one picture, step by step, with versions) and Maps & 3D (room maps,
// 3D view, new pictures with the same shape). All three share "Your pictures". Plain JavaScript, no build step.
'use strict';
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const icon = (n) => `<svg class="i" aria-hidden="true"><use href="#i-${n}"/></svg>`;
const secs = (ms) => (ms / 1000).toFixed(1) + ' s';
// the model's answers use a little markdown: **bold** and "- " lists (shown as bullets); everything else stays text
const md = (t) => esc(t).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/^(\s*)[-*] /gm, '$1• ');
const rnd = () => Math.floor(Math.random() * 2 ** 31);
const S = { info: null, busy: false, pics: [], seq: 0, tab: 'create' };

// ---- server ---------------------------------------------------------------------------------------------------------------
async function call(name, body) {
  let r;
  try { r = await fetch('/api/' + name, body ? { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) } : {}); }
  catch { offline(); throw new Error('Can’t reach the model server.'); }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

// any picture the browser can open -> PNG data URL (long side at most 1024 px)
function toPng(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const k = Math.min(1, 1024 / Math.max(img.naturalWidth, img.naturalHeight));
      const c = document.createElement('canvas');
      c.width = Math.round(img.naturalWidth * k); c.height = Math.round(img.naturalHeight * k);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      resolve(c.toDataURL('image/png'));
    };
    img.onerror = () => reject(new Error('That file could not be opened as a picture.'));
    img.src = src;
  });
}
// wide / tall from the middle of a square, as the server does for chat pictures (16:9, 9:16)
function cropTo(url, shape) {
  if (shape !== 'wide' && shape !== 'tall') return Promise.resolve(url);
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const W = img.naturalWidth, H = img.naturalHeight;
      const w = shape === 'wide' ? W : Math.round(H * 9 / 16), h = shape === 'wide' ? Math.round(W * 9 / 16) : H;
      const c = document.createElement('canvas'); c.width = w; c.height = h;
      c.getContext('2d').drawImage(img, (W - w) >> 1, (H - h) >> 1, w, h, 0, 0, w, h);
      resolve(c.toDataURL('image/png'));
    };
    img.onerror = () => resolve(url);
    img.src = url;
  });
}

// ---- toasts ---------------------------------------------------------------------------------------------------------------
function toast(text, o = {}) {
  const t = document.createElement('div');
  t.className = 'toast' + (o.err ? ' err' : '');
  if (o.err) t.setAttribute('role', 'alert');
  t.innerHTML = `<span>${esc(text)}</span>`;
  let timer;
  const close = () => { clearTimeout(timer); t.remove(); };
  if (o.action) {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'btn btn-secondary btn-sm'; b.textContent = o.action;
    b.onclick = () => { close(); o.onAction(); };
    t.append(b);
  }
  $('toasts').append(t);
  const arm = () => { timer = setTimeout(close, o.ms || (o.action ? 7000 : 4000)); };
  t.onmouseenter = () => clearTimeout(timer); t.onmouseleave = arm;
  t.addEventListener('focusin', () => clearTimeout(timer));
  if (!o.err || o.action) arm(); else timer = setTimeout(close, 9000);
}

// ---- one job at a time: the busy bar, and every [data-work] control waits --------------------------------------------------
let busyTimer = null;
async function work(label, estS, fn) {
  if (S.busy) { toast('One thing at a time: please wait for the current job to finish.'); return undefined; }
  S.busy = true;
  const t0 = performance.now();
  $('busy-what').textContent = label;
  $('busybar').hidden = false; document.body.classList.add('busy-on');
  setStatus('busy', 'Working…');
  const tick = () => {
    const el = (performance.now() - t0) / 1000;
    $('busy-time').textContent = `${Math.floor(el)} s` + (el < estS ? ` · about ${Math.max(1, Math.round(estS))} s` : ' · almost done…');
    $('busy-p').style.width = Math.min(95, (el / estS) * 90) + '%';
  };
  tick(); busyTimer = setInterval(tick, 250);
  refresh();
  try { return await fn(); }
  finally {
    clearInterval(busyTimer); S.busy = false;
    $('busybar').hidden = true; document.body.classList.remove('busy-on'); $('busy-p').style.width = '0';
    if (S.info) showInfo(S.info);
    refresh();
  }
}
// enable / disable controls from the current state (busy, picture chosen, text written)
function refresh() {
  const b = S.busy, hasEd = ed.versions.length > 0, hasMp = !!mp.pic;
  document.querySelectorAll('[data-work]').forEach((x) => { x.disabled = b; });
  $('ed-go').disabled = b || !hasEd;
  document.querySelectorAll('[data-ed]').forEach((x) => { x.disabled = b || !hasEd; });
  $('ed-again').disabled = b || ed.cur < 1;
  $('ed-undo').disabled = ed.cur < 1;
  $('ed-redo').disabled = ed.cur >= ed.versions.length - 1;
  $('ed-cmp').disabled = ed.cur < 1;
  $('mp-go').disabled = b || !hasMp;
  $('gd-go').disabled = b || !hasMp || !$('gd-in').value.trim();
  $('build').disabled = b || !S.info || !(S.info.builds || []).some((x) => x.available && x.id !== S.info.build);
  document.querySelectorAll('input[name=proc]').forEach((x) => { x.disabled = b || !S.info; });
  $('chat-go').setAttribute('aria-disabled', String(b));
}

// ---- your pictures ---------------------------------------------------------------------------------------------------------
const KIND = { made: 'Made', edit: 'Edit', added: 'Photo', shape: 'Shape' };
function addPic(p) {
  p.id = ++S.seq; S.pics.unshift(p);
  renderTray(p.id); renderPickers();
  return p;
}
function dropPic(p) { S.pics = S.pics.filter((x) => x !== p); renderTray(); renderPickers(); }
function renderTray(fresh) {
  $('tray').hidden = S.pics.length === 0;
  $('tray-n').textContent = `(${S.pics.length})`;
  const list = $('tray-list'); list.innerHTML = '';
  for (const p of S.pics) {
    const b = document.createElement('button');
    b.type = 'button'; b.setAttribute('role', 'listitem');
    b.setAttribute('aria-label', `${KIND[p.origin] || 'Picture'}: ${p.label}. Show actions`);
    b.title = p.label;
    if (p.id === fresh) b.className = 'new';
    b.innerHTML = `<img alt="" src="${p.url}"><span class="kind">${KIND[p.origin] || ''}</span>`;
    b.onclick = () => openMenu(p, b, S.pics);
    list.append(b);
  }
}
// "or pick one of your pictures" in the empty Edit and Maps tabs
function renderPickers() {
  document.querySelectorAll('[data-pick]').forEach((box) => {
    box.innerHTML = '';
    if (!S.pics.length) return;
    box.insertAdjacentHTML('beforeend', '<span class="lbl">or pick one of your pictures:</span>');
    for (const p of S.pics.slice(0, 8)) {
      const b = document.createElement('button'); b.type = 'button'; b.setAttribute('aria-label', 'Use ' + p.label);
      b.innerHTML = `<img alt="" src="${p.url}">`;
      b.onclick = () => (box.dataset.pick === 'edit' ? edSet(p) : mpSet(p));
      box.append(b);
    }
  });
}
const fname = (p) => 'jeveration-' + (String(p.prompt || p.label || 'picture').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').split('-').slice(0, 5).join('-') || 'picture') + (p.seed != null ? '-' + p.seed : '') + '.png';
function download(url, name) { const a = document.createElement('a'); a.href = url; a.download = name; document.body.append(a); a.click(); a.remove(); }

// what can be done with a picture: the same everywhere (cards, tray, viewer)
const act = {
  open: (p, group) => lbOpen(group || S.pics, p),
  save: (p) => download(p.url, fname(p)),
  edit: (p) => { lbClose(); edSet(p); showTab('edit'); },
  more: (p) => { lbClose(); moreLike(p); },
  maps: (p) => { lbClose(); mpSet(p); showTab('maps'); },
  chat: (p) => { lbClose(); attach(p.url); showTab('create'); },
  copy: (p) => navigator.clipboard?.writeText(p.prompt).then(() => toast('Description copied'), () => toast('Could not copy', { err: true })),
};

// a picture card: click to open; Edit, More like this, Save and a menu with the rest
function picCard(p, group) {
  const f = document.createElement('figure'); f.className = 'pic';
  f.innerHTML = `<button type="button" class="open" aria-label="Open big: ${esc(p.label)}"><img alt="${esc(p.label)}"></button>
    <div class="bar">
      <button type="button" class="btn btn-ghost" data-a="edit" aria-label="Edit this picture" data-tip="Edit">${icon('edit')}<span class="lbl">Edit</span></button>
      ${p.prompt ? `<button type="button" class="btn btn-ghost" data-a="more" data-work aria-label="More like this">${icon('spark')}<span class="lbl">More like this</span></button>` : ''}
      <button type="button" class="btn btn-ghost btn-icon" data-a="save" aria-label="Save this picture" data-tip="Save">${icon('save')}</button>
      <button type="button" class="btn btn-ghost btn-icon more" aria-label="More actions" aria-haspopup="menu">${icon('more')}</button>
    </div>`;
  const img = f.querySelector('img');
  img.onload = () => img.classList.add('loaded'); img.src = p.url;
  if (p.shape === 'wide') img.style.aspectRatio = '16/9'; else if (p.shape === 'tall') img.style.aspectRatio = '9/16'; else if (p.origin !== 'added') img.style.aspectRatio = '1';
  f.querySelector('.open').onclick = () => act.open(p, group);
  f.querySelectorAll('[data-a]').forEach((b) => { b.onclick = () => act[b.dataset.a](p); });
  f.querySelector('.more').onclick = (e) => openMenu(p, e.currentTarget, group);
  if (S.busy) f.querySelectorAll('[data-work]').forEach((b) => { b.disabled = true; });
  return f;
}

// ---- the picture menu --------------------------------------------------------------------------------------------------------
let menuFrom = null;
function openMenu(p, anchor, group) {
  const m = $('menu');
  const items = [
    ['open', 'open', 'Open big'], ['save', 'save', 'Save'], ['edit', 'edit', 'Edit it step by step'],
    p.prompt && ['more', 'spark', 'More like this'], ['maps', 'cube', 'Maps & 3D'],
    ['chat', 'chat', 'Ask about it in Create'], p.prompt && ['copy', 'copy', 'Copy its description'],
  ].filter(Boolean);
  m.innerHTML = `<div class="mhead"><img alt="" src="${p.url}"><span>${esc(p.label)}</span></div>` +
    items.map(([a, i, t]) => `<button type="button" role="menuitem" data-a="${a}" ${a === 'more' && S.busy ? 'disabled' : ''}>${icon(i)}${t}</button>`).join('');
  m.querySelectorAll('button').forEach((b) => { b.onclick = () => { closeMenu(false); act[b.dataset.a](p, group); }; });
  m.hidden = false; menuFrom = anchor;
  const r = anchor.getBoundingClientRect(), mw = m.offsetWidth, mh = m.offsetHeight;
  let x = Math.min(r.left, innerWidth - mw - 8), y = r.bottom + 6;
  if (y + mh > innerHeight - 8) y = Math.max(8, r.top - mh - 6);
  m.style.left = Math.max(8, x) + 'px'; m.style.top = y + 'px';
  m.querySelector('button').focus();
}
function closeMenu(refocus = true) { const m = $('menu'); if (m.hidden) return; m.hidden = true; if (refocus) menuFrom?.focus(); }
document.addEventListener('pointerdown', (e) => { if (!$('menu').hidden && !e.target.closest('#menu') && !e.target.closest('.more, .tray-list button')) closeMenu(false); });
$('menu').addEventListener('keydown', (e) => {
  const bs = [...$('menu').querySelectorAll('button:not(:disabled)')], i = bs.indexOf(document.activeElement);
  if (e.key === 'ArrowDown') { e.preventDefault(); bs[(i + 1) % bs.length].focus(); }
  else if (e.key === 'ArrowUp') { e.preventDefault(); bs[(i - 1 + bs.length) % bs.length].focus(); }
  else if (e.key === 'Escape' || e.key === 'Tab') { e.preventDefault(); closeMenu(); }
});
addEventListener('resize', () => closeMenu(false));
addEventListener('scroll', () => closeMenu(false), true);

// ---- picture viewer --------------------------------------------------------------------------------------------------------
const lb = { el: $('lightbox'), list: [], i: 0, from: null };
function lbShow(i) {
  lb.i = i;
  const p = lb.list[i], img = lb.el.querySelector('img');
  img.src = p.url; img.alt = p.label;
  img.onload = () => { lb.el.querySelector('figcaption').textContent = `${p.label}${lb.list.length > 1 ? `  ·  ${i + 1} of ${lb.list.length}` : ''}  ·  ${img.naturalWidth}×${img.naturalHeight}`; };
  lb.el.querySelector('figcaption').textContent = p.label;
  lb.el.querySelector('.lb-prev').disabled = i === 0;
  lb.el.querySelector('.lb-next').disabled = i === lb.list.length - 1;
  const bar = lb.el.querySelector('.lb-bar');
  bar.innerHTML = [['save', 'save', 'Save'], ['edit', 'edit', 'Edit'], p.prompt && ['more', 'spark', 'More like this'], ['maps', 'cube', 'Maps & 3D']]
    .filter(Boolean).map(([a, ic, t]) => `<button type="button" class="btn" data-a="${a}" ${a === 'more' && S.busy ? 'disabled' : ''}>${icon(ic)}${t}</button>`).join('');
  bar.querySelectorAll('button').forEach((b) => { b.onclick = () => act[b.dataset.a](p); });
}
function lbOpen(list, p) {
  lb.list = list.length ? list : [p]; lb.from = document.activeElement;
  if (!lb.el.open) lb.el.showModal();
  lbShow(Math.max(0, lb.list.indexOf(p)));
  lb.el.querySelector('.lb-close').focus();
}
function lbClose() { if (lb.el.open) lb.el.close(); }
lb.el.addEventListener('close', () => { lb.el.querySelector('img').removeAttribute('src'); lb.from?.focus?.(); });
lb.el.querySelector('.lb-close').onclick = lbClose;
lb.el.querySelector('.lb-prev').onclick = () => { if (lb.i > 0) lbShow(lb.i - 1); };
lb.el.querySelector('.lb-next').onclick = () => { if (lb.i < lb.list.length - 1) lbShow(lb.i + 1); };
lb.el.onclick = (e) => { if (e.target === lb.el) lbClose(); };
lb.el.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowLeft' && lb.i > 0) lbShow(lb.i - 1);
  else if (e.key === 'ArrowRight' && lb.i < lb.list.length - 1) lbShow(lb.i + 1);
});
{ // swipe on touch screens
  let x0 = null;
  lb.el.querySelector('figure').addEventListener('pointerdown', (e) => { x0 = e.clientX; });
  lb.el.querySelector('figure').addEventListener('pointerup', (e) => {
    if (x0 === null) return; const dx = e.clientX - x0; x0 = null;
    if (dx > 40 && lb.i > 0) lbShow(lb.i - 1); else if (dx < -40 && lb.i < lb.list.length - 1) lbShow(lb.i + 1);
  });
}

// ---- tabs ------------------------------------------------------------------------------------------------------------------
const TABS = ['create', 'edit', 'maps'];
function showTab(name, focus = true) {
  if (S.tab === 'maps' && name !== 'maps') stop3d();
  S.tab = name;
  for (const t of TABS) {
    const b = $('tab-' + t), on = t === name;
    b.setAttribute('aria-selected', String(on)); b.tabIndex = on ? 0 : -1;
    $('p-' + t).hidden = !on;
  }
  if (name === 'maps' && mp.result && mp.view === '3d') mpView('3d');
  closeMenu(false);
  if (focus) ({ create: $('chat-in'), edit: ed.versions.length ? $('ed-in') : null, maps: null })[name]?.focus({ preventScroll: true });
}
TABS.forEach((t, k) => {
  const b = $('tab-' + t);
  b.onclick = () => showTab(t);
  b.onkeydown = (e) => {
    const n = e.key === 'ArrowRight' ? k + 1 : e.key === 'ArrowLeft' ? k - 1 : e.key === 'Home' ? 0 : e.key === 'End' ? 2 : null;
    if (n === null) return;
    e.preventDefault(); const to = TABS[(n + 3) % 3]; showTab(to, false); $('tab-' + to).focus();
  };
});
document.querySelectorAll('[data-go]').forEach((b) => {
  b.onclick = () => {
    if (attached) { const p = S.pics.find((x) => x.url === attached); if (p) { if (b.dataset.go === 'edit') edSet(p); else mpSet(p); } }
    showTab(b.dataset.go);
  };
});

// ---- adding pictures: files, drag and drop, paste --------------------------------------------------------------------------
async function addFile(f, target) {
  if (!f || !f.type.startsWith('image/')) { toast('That is not a picture file.', { err: true }); return; }
  let url;
  try { url = await toPng(URL.createObjectURL(f)); } catch (e) { toast(e.message, { err: true }); return; }
  const p = addPic({ url, origin: 'added', label: f.name && f.name !== 'image.png' ? f.name : 'Your photo' });
  if (target === 'edit') edSet(p);
  else if (target === 'maps') mpSet(p);
  else if (target === 'create') attach(url);
  else toast('Added to your pictures. Click it to edit it or see it in 3D.');
}
let fileTarget = 'create';
const choose = (target) => { fileTarget = target; $('file').click(); };
$('file').onchange = () => { const f = $('file').files[0]; if (f) addFile(f, fileTarget); $('file').value = ''; };
$('chat-file').onclick = () => choose('create');
$('tray-add').onclick = () => choose('tray');
document.querySelectorAll('[data-choose]').forEach((b) => { b.onclick = () => choose(b.dataset.choose); });
$('ed-other').onclick = () => { ed.versions = []; ed.cur = -1; edRender(); };
$('mp-other').onclick = () => { mp.pic = null; mp.result = null; stop3d(); mpRender(); };
// drop anywhere: the picture goes to the tab that is open
let dragDepth = 0;
const dropZone = () => $('p-' + S.tab);
document.addEventListener('dragenter', (e) => { if ([...e.dataTransfer.types].includes('Files')) { dragDepth++; dropZone().classList.add('over'); } });
document.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; document.querySelectorAll('.over').forEach((x) => x.classList.remove('over')); } });
document.addEventListener('dragover', (e) => e.preventDefault());
document.addEventListener('drop', (e) => {
  e.preventDefault(); dragDepth = 0; document.querySelectorAll('.over').forEach((x) => x.classList.remove('over'));
  const f = e.dataTransfer.files[0]; if (f) addFile(f, S.tab);
});
document.addEventListener('paste', (e) => {
  const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith('image/'));
  if (!f) return;
  e.preventDefault(); addFile(f, S.tab);
});

// ---- CREATE ----------------------------------------------------------------------------------------------------------------
const EXAMPLES = ['a red fox in the snow', 'a cosy living room with a green sofa', 'a lighthouse at night', 'two cats on a blue sofa', 'a bowl of ramen, top view', 'a wide photo of a mountain lake at sunrise'];
const log = $('log'), welcome = $('welcome');
$('examples').innerHTML = EXAMPLES.map((x) => `<button type="button" class="chip" data-work data-send="${esc(x)}">${esc(x)}</button>`).join('');
$('examples').querySelectorAll('button').forEach((b) => { b.onclick = () => { $('chat-in').value = b.dataset.send; send(); }; });

const opt = (name) => document.querySelector(`input[name=${name}]:checked`).value;
// remember the settings
try { const o = JSON.parse(localStorage.getItem('jev.opts') || '{}'); for (const [k, v] of Object.entries(o)) { const r = document.querySelector(`input[name=${k}][value="${v}"]`); if (r) r.checked = true; } } catch {}
document.querySelectorAll('#opts input[type=radio]').forEach((r) => r.addEventListener('change', () => {
  try { localStorage.setItem('jev.opts', JSON.stringify({ count: opt('count'), shape: opt('shape'), size: opt('size'), best: opt('best') })); } catch {}
  estimate();
}));

// the words that win over the settings (the same rules as the server's chatOptions)
const NUM = { one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, 'couple of': 2, few: 3, several: 4 };
const MANY = /\b(\d{1,2}|one|two|three|four|five|six|seven|eight|a couple of|a few|several)\s+(?:(?:more|different|new|other|wide|tall|vertical|square|landscape|large|big|small|hd|nice|cute|beautiful|realistic)\s+){0,3}(?:pictures?|images?|versions?|variations?|variants?|drawings?|photos?|options?|takes?)\b/i;
function wanted(text) {
  const m = MANY.exec(text);
  const n = m ? (Number(m[1]) || NUM[m[1].toLowerCase().replace(/^a /, '')] || 1) : 0;
  return {
    count: Math.min(8, Math.max(1, n || Number(opt('count')))),
    size: /\b(1024|hd|high[- ]?res(olution)?)\b/i.test(text) ? 1024 : /\b512\b/.test(text) ? 512 : Number(opt('size')),
    best: Number(opt('best')),
  };
}
// on the processor pictures take about 5x as long, and reading a picture (edits, maps) about 20x (measured on an M-series Mac)
const onCpu = () => S.info?.device === 'CPU';
const picSecs = () => (onCpu() ? 5 : 1);
// per picture, measured (README, Speed): 512 about 1 s on the GPU and 5 s on the CPU; Sharp 1024 about 14 s and 250 s
const sharpSecs = () => (onCpu() ? 250 : 14);
const drawSecs = (w) => 2 + w.count * (w.size === 1024 ? sharpSecs() : picSecs()) * w.best;
function estimate() {
  $('opts-sum').textContent = `${opt('count')} · ${opt('shape')} · ${opt('size') === '1024' ? 'sharp' : 'standard'}${opt('best') !== '1' ? ' · best of ' + opt('best') : ''}`;
  const text = $('chat-in').value, w = wanted(text), s = drawSecs(w);
  const e = $('est');
  if (attached) { e.textContent = ''; return; }
  e.textContent = `${w.count} picture${w.count > 1 ? 's' : ''} ≈ ${s < 60 ? Math.round(s) + ' s' : Math.floor(s / 60) + ' min ' + Math.round(s % 60) + ' s'}`;
  e.classList.toggle('slow', s > 30);
  e.title = s > 30 ? 'Sharp pictures are redrawn in 9 tiles: about 14 s each on the GPU, about 4 minutes on the CPU' : '';
}

// the attached picture
let attached = null;
function attach(url) {
  attached = url;
  $('attach-bar').hidden = !url;
  if (url) $('attach-bar').querySelector('img').src = url;
  $('chat-in').placeholder = url ? 'Ask about it, or say what to change…' : (log.querySelector('.pic') ? (innerWidth < 640 ? 'Change it, or describe a new one…' : 'Say what to change (“make it night”), or describe something new…') : 'Describe a picture, or ask a question…');
  $('chat-go').querySelector('.label').textContent = url ? 'Send' : 'Create';
  estimate();
  if (url && S.tab === 'create') $('chat-in').focus();
}
$('opts-toggle').onclick = () => { const o = $('opts').classList.toggle('open'); $('opts-toggle').setAttribute('aria-expanded', String(o)); };
$('attach-x').onclick = () => attach(null);

// the composer grows with the text; tips appear while typing
const grow = (ta) => { ta.style.height = 'auto'; ta.style.height = Math.min(ta.scrollHeight + 2, innerHeight * 0.4) + 'px'; };
function tip(el, html, kind) { el.hidden = !html; el.className = 'tip' + (kind ? ' ' + kind : ''); el.innerHTML = html || ''; }
$('chat-in').addEventListener('input', () => {
  const t = $('chat-in').value; grow($('chat-in')); estimate();
  const words = t.trim().split(/\s+/).filter(Boolean).length, parts = (t.match(/,|\band\b/gi) || []).length;
  if (!attached && words > 28) tip($('chat-tip'), 'Long descriptions get muddled: try just the main things, e.g. “a red bicycle by a blue door”.');
  else if (!attached && parts > 3) tip($('chat-tip'), 'Many things at once: the model draws two or three things best.', 'info');
  else tip($('chat-tip'), '');
});
$('chat-in').onkeydown = (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } };
$('chat-form').onsubmit = (e) => { e.preventDefault(); send(); };

const talk = [];   // the conversation as the model sees it (its picture turns as "IMAGE: description")
function say(cls, text) {
  welcome.remove();
  const d = document.createElement('div');
  d.className = 'msg ' + cls; if (text != null) d.textContent = text;
  log.append(d); d.scrollIntoView({ block: 'end', behavior: 'smooth' });
  return d;
}
function waiting(text) {
  const d = say('bot wait');
  d.innerHTML = `<span class="typing" aria-hidden="true"><i></i><i></i><i></i></span><span>${esc(text)}</span>`;
  return d;
}
const looksLikeDraw = (t) => /\b(draw|paint|sketch|picture|image|photo|render|illustrat\w*|show me)\b/i.test(t);
const TASKS = { ghibli: 'Restyled in Ghibli style', anime: 'Restyled as anime', watercolor: 'Restyled as watercolor', colorize: 'Colorized', hed: 'New picture with the same outlines', depth: 'New picture with the same layout' };

async function send() {
  const box = $('chat-in'), text = box.value.trim(), image = attached;
  if (S.busy) { toast('One thing at a time: your message is kept, send it when the current job is done.'); return; }
  if (!text && !image) { box.focus(); tip($('chat-tip'), 'Type what you would like to see, or click an example.', 'info'); return; }
  const message = text || 'Describe this picture.';
  const o = { count: opt('count'), size: opt('size'), shape: opt('shape'), best: opt('best') };
  const w = wanted(message);
  const est = image ? 5 : message.trim().endsWith('?') ? 4 : drawSecs(w);
  box.value = ''; grow(box); tip($('chat-tip'), '');
  const mine = say('user', message);
  if (image) { const im = document.createElement('img'); im.className = 'att'; im.src = image; im.alt = 'attached picture'; mine.prepend(im); }
  attach(null);
  talk.push({ role: 'user', content: image ? `[attached a picture] ${message}` : message });
  const wait = waiting(image ? 'Looking at your picture…' : 'Thinking…');
  const short = message.length > 40 ? message.slice(0, 38) + '…' : message;
  await work(image ? `Working on your picture: “${short}”` : `Working on “${short}”`, est, async () => {
    try {
      const r = await call('chat', { messages: talk, image, ...o });
      wait.className = 'msg bot'; wait.innerHTML = '';
      if (r.kind === 'images') showImages(wait, r, image);
      else if (r.kind === 'maps') {
        talk.push({ role: 'assistant', content: 'I made the room maps (segmentation, depth and surface directions) of the attached picture.' });
        const p = S.pics.find((x) => x.url === image) || addPic({ url: image, origin: 'added', label: 'Your photo' });
        showMapsResult(r, p);
        wait.innerHTML = 'The room maps and the 3D view are ready. ';
        const b = document.createElement('button'); b.type = 'button'; b.className = 'btn btn-secondary btn-sm'; b.innerHTML = icon('cube') + 'Open Maps & 3D';
        b.onclick = () => showTab('maps'); wait.append(b);
      } else {
        talk.push({ role: 'assistant', content: r.text });
        wait.innerHTML = md(r.text || '(no answer)');
        if (!image && looksLikeDraw(message) && !message.endsWith('?')) {
          const line = document.createElement('div'); line.className = 'acts-line';
          const b = document.createElement('button'); b.type = 'button'; b.className = 'chip'; b.dataset.work = ''; b.textContent = 'Draw it instead';
          b.onclick = () => { $('chat-in').value = 'draw ' + message.replace(/^(please\s+)?(can you\s+)?/i, ''); send(); };
          line.append(b); wait.append(line);
        }
      }
    } catch (err) {
      talk.pop();
      wait.className = 'msg bot error'; wait.setAttribute('role', 'alert');
      wait.innerHTML = `<b>That didn’t work.</b> ${esc(err.message)} `;
      const b = document.createElement('button'); b.type = 'button'; b.className = 'btn btn-secondary btn-sm'; b.innerHTML = icon('retry') + 'Try again';
      b.onclick = () => { wait.remove(); mine.remove(); box.value = text; if (image) attach(image); send(); };
      wait.append(b);
      if (!box.value) { box.value = text; grow(box); }
      if (image && !attached) attach(image);
    }
  });
  if (S.tab === 'create') box.focus({ preventScroll: true });
}

function showImages(msg, r, image) {
  const label = r.edit ? r.edit.to : r.task ? (TASKS[r.task] || r.task) + (r.prompt && r.prompt !== r.task ? ': ' + r.prompt : '') : r.prompt;
  talk.push({ role: 'assistant', content: 'IMAGE: ' + (r.edit ? r.edit.to : r.task ? `${label} (from the attached picture)` : r.prompt) });
  const origin = r.edit ? 'edit' : r.task ? 'shape' : 'made';
  const pics = r.images.map((im) => addPic({ url: im.url, seed: im.seed, prompt: r.prompt, size: r.size, shape: r.shape, origin, label }));
  pics.reverse();   // addPic puts the newest first; keep the answer in drawing order
  msg.classList.add('pics'); if (pics.length === 1) msg.classList.add('one');
  const said = document.createElement('div'); said.className = 'said';
  said.innerHTML = r.edit ? `<b>Changed</b> (${r.edit.guide === 'none' ? 'redrawn' : 'layout kept'}): “${esc(r.edit.to)}”`
    : r.task ? `<b>${esc(TASKS[r.task] || r.task)}</b>${r.prompt && r.prompt !== r.task ? `: “${esc(r.prompt)}”` : ''}`
    : `<b>Drew</b> “${esc(r.prompt)}”`;
  said.insertAdjacentHTML('beforeend', ` <span class="hint">· ${r.images.length} × ${r.size} ${r.shape} · ${secs(r.ms)}${r.images[0]?.of ? ` · best of ${r.images[0].of}` : ''}</span>`);
  const grid = document.createElement('div'); grid.className = 'grid';
  pics.forEach((p) => grid.append(picCard(p, pics)));
  msg.append(said, grid);
  if (r.edit && r.edit.guide === 'none') {
    const t = document.createElement('div'); t.className = 'tip';
    t.textContent = 'Adding or removing things redraws the picture, so the layout changed. For step-by-step changes with undo, use Edit.';
    msg.append(t);
  }
  attach(null);
  msg.scrollIntoView({ block: 'nearest' });
}

// more like this: the exact description again with new seeds (/api/t2i, square; wide and tall cut in the browser)
async function moreLike(p) {
  const count = Number(opt('count')), size = p.size || 512, shape = p.shape || 'square', best = Number(opt('best'));
  showTab('create');
  say('user', `More like this: “${p.prompt}”`);
  const wait = waiting('Drawing…');
  await work(`Drawing ${count} more like this`, 1 + count * (size === 1024 ? sharpSecs() : picSecs()) * best, async () => {
    try {
      const r = await call('t2i', { prompt: p.prompt, seed: rnd(), count, best, size });
      const images = await Promise.all(r.images.map(async (im) => ({ ...im, url: await cropTo(im.url, shape) })));
      wait.className = 'msg bot'; wait.innerHTML = '';
      talk.push({ role: 'user', content: 'more like this' });
      showImages(wait, { kind: 'images', prompt: p.prompt, images, size, shape, ms: r.ms }, null);
    } catch (err) {
      wait.className = 'msg bot error'; wait.textContent = 'That didn’t work: ' + err.message;
    }
  });
}

$('chat-new').onclick = () => {
  talk.length = 0; log.innerHTML = ''; log.append(welcome); attach(null);
  toast(S.pics.length ? 'New chat. Your pictures are still at the top.' : 'New chat.');
  $('chat-in').focus();
};

// ---- EDIT ------------------------------------------------------------------------------------------------------------------
const ed = { versions: [], cur: -1, cmp: false };   // version: { pic, label, redrawn, from, to }
function edSet(p) {
  ed.versions = [{ pic: p, label: 'Start' }]; ed.cur = 0; ed.cmp = false;
  $('ed-note').textContent = ''; tip($('ed-tip'), '');
  edRender();
  if (S.tab === 'edit') $('ed-in').focus();
}
function edRender() {
  const has = ed.versions.length > 0;
  $('ed-empty').hidden = has; $('ed-view').hidden = !has;
  if (!has) { refresh(); return; }
  const v = ed.versions[ed.cur], prev = ed.versions[ed.cur - 1];
  const after = $('ed-after'); after.src = v.pic.url; after.alt = ed.cur ? `Version ${ed.cur}: ${v.label}` : 'The start picture';
  const cmp = ed.cmp && !!prev;
  $('ed-before-wrap').hidden = !cmp; $('cmp-range').hidden = !cmp; $('tag-before').hidden = !cmp; $('tag-after').hidden = !cmp;
  if (prev) $('ed-before').src = prev.pic.url;
  $('ed-cmp').setAttribute('aria-pressed', String(cmp));
  const badge = $('ed-badge'); badge.hidden = cmp;
  badge.textContent = ed.cur === 0 ? 'Start' : `Version ${ed.cur} · ${v.redrawn ? 'redrawn' : 'layout kept'}`;
  badge.className = 'badge' + (v.redrawn ? ' redrawn' : '');
  const h = $('ed-hist'); h.innerHTML = '';
  ed.versions.forEach((x, k) => {
    const b = document.createElement('button'); b.type = 'button'; b.setAttribute('role', 'listitem');
    b.title = x.label + (k ? (x.redrawn ? ' (redrawn)' : ' (layout kept)') : '');
    if (k === ed.cur) b.setAttribute('aria-current', 'true');
    b.innerHTML = `<img alt="" src="${x.pic.url}"><span>${k ? `<i class="dotk${x.redrawn ? ' redrawn' : ''}" aria-hidden="true"></i>${k}. ${esc(x.label)}` : 'Start'}</span>`;
    b.setAttribute('aria-label', k ? `Version ${k}: ${x.label}` : 'Start picture');
    b.onclick = () => { ed.cur = k; edRender(); };
    h.append(b);
  });
  h.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  refresh();
}
$('ed-after').onclick = () => act.open(ed.versions[ed.cur].pic, ed.versions.map((v) => v.pic));
$('ed-undo').onclick = () => { if (ed.cur > 0) { ed.cur--; edRender(); } };
$('ed-redo').onclick = () => { if (ed.cur < ed.versions.length - 1) { ed.cur++; edRender(); } };
$('ed-cmp').onclick = () => { ed.cmp = !ed.cmp; edRender(); if (ed.cmp) $('cmp-range').focus(); };
$('cmp-range').oninput = (e) => $('cmp').style.setProperty('--cut', e.target.value + '%');
$('ed-save').onclick = () => act.save(ed.versions[ed.cur].pic);
$('ed-again').onclick = () => { if (ed.cur > 0) edRun(ed.versions[ed.cur].label, ed.cur - 1, true); };

// what the server will do with these words (the same rules as its pictureTask), to explain it before Apply
function routeOf(text) {
  const t = text.toLowerCase();
  if (/ghibli|anime|manga|water ?colou?r|colou?ri[sz]|add colou?r|in colou?r/.test(t)) return 'style';
  if (/\b(room maps?|maps?|segment\w*|3d|analy[sz]e( the room)?)\b/.test(t) && !/\b(use|from)\b.*\bdepth\b/.test(t)) return 'dense';
  if (/\b(edges?|outlines?|sketch|line ?art|lines|hed)\b/.test(t)) return 'shape';
  if (/\bdepth\b/.test(t)) return 'shape';
  if (/\?\s*$/.test(t) || /^\s*(what|who|where|when|why|how|which|is|are|was|were|does|do|did|can you (tell|see|describe|read|count)|could you (tell|describe)|describe|tell me|count|explain|identify|read)\b/.test(t)) return 'ask';
  return /\b(add|adds|adding|put|place|remove|delete|erase|without|replace|swap|turn\w* (it |him |her |them )?into|into an?\b|change (it|him|her|them) (into|to) an?\b|bigger|smaller|taller|longer|shorter|wearing|holding|hat|glasses)\b/i.test(text) ? 'redraw' : 'edit';
}
function edTip() {
  const t = $('ed-in').value.trim(), r = t ? routeOf(t) : '';
  const go = '<button type="button" class="btn btn-secondary btn-sm" data-go-maps>Open Maps &amp; 3D</button>';
  if (r === 'redraw') tip($('ed-tip'), '<span><b>Heads-up:</b> adding, removing or swapping things redraws the whole picture, so the layout will change. Colours, light, season and style keep it.</span>');
  else if (r === 'dense') tip($('ed-tip'), `<span>Words like “map”, “3D” or “segment” make room maps instead of an edit. Rephrase, or:</span>${go}`, 'info');
  else if (r === 'shape') tip($('ed-tip'), `<span>“Edges”, “outline”, “sketch” or “depth” make a new picture from the shape. Rephrase, or:</span>${go}`, 'info');
  else if (r === 'ask') tip($('ed-tip'), '<span>That is a question: you will get a written answer, not a new version.</span>', 'info');
  else tip($('ed-tip'), '');
  $('ed-tip').querySelector('[data-go-maps]')?.addEventListener('click', () => { if (ed.versions.length) mpSet(ed.versions[ed.cur].pic); showTab('maps'); });
}
let edTipT = 0;
$('ed-in').addEventListener('input', () => { grow($('ed-in')); clearTimeout(edTipT); edTipT = setTimeout(edTip, 250); });
$('ed-in').onkeydown = (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); $('ed-form').requestSubmit(); } };
$('ed-form').onsubmit = (e) => {
  e.preventDefault();
  const text = $('ed-in').value.trim();
  if (!ed.versions.length) { toast('Choose a picture first.'); return; }
  if (!text) { $('ed-in').focus(); tip($('ed-tip'), 'Say what should change, e.g. “make the walls light blue”, or click a quick change.', 'info'); return; }
  const r = routeOf(text);
  if (r === 'dense' || r === 'shape') { edTip(); $('ed-tip').animate?.([{ translate: '-4px 0' }, { translate: '4px 0' }, { translate: '0 0' }], 200); return; }
  edRun(text, ed.cur, false);
};
document.querySelectorAll('[data-ed]').forEach((c) => { c.onclick = () => { $('ed-in').value = c.dataset.ed; edTip(); edRun(c.dataset.ed, ed.cur, false); }; });
document.querySelectorAll('[data-fill]').forEach((c) => {
  c.onclick = () => {
    const box = $('ed-in'); box.value = c.dataset.fill; box.focus();
    const i = box.value.indexOf('___'); if (i >= 0) box.setSelectionRange(i, i + 3);
    tip($('ed-tip'), 'Type the thing to colour in place of ___, e.g. “sofa” or “walls”, then press Enter.', 'info');
  };
});

// apply a change to version `from`; the result becomes the next version (or replaces it, for Try again)
async function edRun(text, from, replace) {
  if (!ed.versions.length) return;
  const src = ed.versions[from].pic;
  $('ed-veil').hidden = false; $('ed-veil-txt').textContent = `Changing: “${text}”`;
  $('ed-note').textContent = ''; $('ed-note').classList.remove('err');
  await work(`Changing: “${text}”`, onCpu() ? 50 : 5, async () => {
    try {
      const r = await call('chat', { messages: [{ role: 'user', content: '[attached a picture] ' + text }], image: src.url, count: 1, size: 512, shape: 'square', best: 1, seed: rnd() });
      if (r.kind === 'images') {
        const redrawn = r.edit ? r.edit.guide === 'none' : false;
        const pic = addPic({ url: r.images[0].url, seed: r.images[0].seed, prompt: r.prompt, size: 512, shape: 'square', origin: 'edit', label: text });
        const v = { pic, label: text, redrawn, from: r.edit?.from, to: r.edit?.to };
        if (replace) { dropPic(ed.versions[from + 1].pic); ed.versions[from + 1] = v; ed.cur = from + 1; }
        else {
          const later = ed.versions.slice(from + 1);
          if (later.length) {
            const keep = ed.versions.slice();
            toast(`Applied to version ${from || 'start'}: ${later.length} later version${later.length > 1 ? 's were' : ' was'} replaced.`, { action: 'Undo', onAction: () => { ed.versions = keep; ed.cur = keep.length - 1; edRender(); } });
          }
          ed.versions = ed.versions.slice(0, from + 1); ed.versions.push(v); ed.cur = ed.versions.length - 1;
        }
        $('ed-in').value = ''; grow($('ed-in')); tip($('ed-tip'), '');
        if (redrawn) tip($('ed-tip'), '<span>Redrawn: adding or removing things cannot keep the old layout.</span><button type="button" class="btn btn-secondary btn-sm" id="ed-tip-undo">Undo</button>');
        $('ed-tip-undo')?.addEventListener('click', () => { $('ed-undo').click(); tip($('ed-tip'), ''); });
        $('ed-note').textContent = `Done in ${secs(r.ms)}. Keep going, compare, or undo.`;
        ed.cmp = false; edRender();
      } else if (r.kind === 'maps') {
        showMapsResult(r, src); toast('That made room maps: they are in Maps & 3D.', { action: 'Open', onAction: () => showTab('maps') });
      } else {
        $('ed-note').innerHTML = md(r.text || '(no answer)');
      }
    } catch (err) { $('ed-note').textContent = 'That didn’t work: ' + err.message; $('ed-note').classList.add('err'); }
    $('ed-veil').hidden = true;
  });
  $('ed-veil').hidden = true;
  if (S.tab === 'edit') $('ed-in').focus({ preventScroll: true });
}

// ---- MAPS & 3D ---------------------------------------------------------------------------------------------------------------
const mp = { pic: null, result: null, view: 'seg', room: null };
function mpSet(p) {
  if (mp.pic !== p) { mp.result = null; stop3d(); $('gd-res').innerHTML = ''; }
  mp.pic = p; mpRender();
}
function mpRender() {
  $('mp-empty').hidden = !!mp.pic; $('mp-have').hidden = !mp.pic;
  if (mp.pic) $('mp-img').src = mp.pic.url;
  $('mp-out').hidden = !mp.result;
  if (mp.result) mpView(mp.view);
  refresh();
}
function stop3d() { mp.room?.dispose(); mp.room = null; }
$('mp-img').onclick = () => mp.pic && act.open(mp.pic, [mp.pic]);
$('mp-go').onclick = () => {
  if (!mp.pic) return;
  const p = mp.pic;
  work('Mapping the room', onCpu() ? 45 : 4, async () => {
    try { showMapsResult(await call('dense', { image: p.url }), p); }
    catch (err) { toast('Room maps didn’t work: ' + err.message, { err: true }); }
  });
};
function showMapsResult(r, p) {
  mp.pic = p; mp.result = r; if (mp.view === '3d' && S.tab !== 'maps') mp.view = 'seg';
  stop3d(); mpRender();
}
const VIEW_CAP = {
  seg: 'Objects: each kind of thing in its own colour, with how much of the picture it covers.',
  normal: 'Surfaces: which way things face. Red: left or right, green: up or down, blue: towards you.',
};
function mpView(v) {
  mp.view = v; const r = mp.result; if (!r) return;
  document.querySelectorAll('#mp-tabs button').forEach((b) => { const on = b.dataset.v === v; b.setAttribute('aria-selected', String(on)); b.tabIndex = on ? 0 : -1; });
  stop3d();
  const view = $('mp-view'); view.innerHTML = '';
  $('ctl3d').hidden = v !== '3d'; $('mp-save').hidden = v === '3d';
  $('mp-legend').innerHTML = v === 'seg' ? r.legend.filter((l) => l.share > 0.005).map((l) => `<span style="--c:${l.color}">${esc(l.name)} ${(100 * l.share).toFixed(0)}%</span>`).join('') : '';
  if (v !== '3d') {
    const img = document.createElement('img'); img.src = r[v];
    img.alt = { seg: 'Objects map', depth: 'Depth map', normal: 'Surface directions map' }[v];
    view.append(img);
    $('mp-cap').textContent = v === 'depth' ? `Depth: from about ${r.depth_m[0].toFixed(1)} m (near) to ${r.depth_m[1].toFixed(1)} m (far). ${secs(r.ms)}.` : VIEW_CAP[v];
    return;
  }
  if (!r.raw) { $('mp-cap').textContent = 'No 3D data came back: the server may be older than this page.'; return; }
  const box = document.createElement('div'); box.className = 'view3d'; box.setAttribute('role', 'img');
  box.setAttribute('aria-label', '3D view of the room. Drag to turn, scroll to zoom, right-drag to move.');
  view.append(box);
  $('mp-cap').textContent = 'Loading the 3D view…';
  import('/room3d.js').then(({ showRoom }) => {
    if (mp.view !== '3d' || !box.isConnected) return;
    mp.room = showRoom(box, r.raw);
    const h = document.createElement('div'); h.className = 'hint3d';
    h.textContent = matchMedia('(pointer: coarse)').matches ? 'One finger: turn · two fingers: zoom and move' : 'Drag: turn · scroll: zoom · right-drag: move';
    box.append(h);
    box.addEventListener('pointerdown', () => { h.style.opacity = '0'; }, { once: true });
    $('c3d').value = 'photo'; $('l3d').checked = true; fv(60);
    $('mp-cap').textContent = 'If the walls look bent, try Advanced › Auto-fit.';
  }).catch((e) => { $('mp-cap').textContent = '3D view unavailable: ' + e.message + ' (run npm install for three.js)'; });
}
document.querySelectorAll('#mp-tabs button').forEach((b, k, all) => {
  b.onclick = () => mpView(b.dataset.v);
  b.onkeydown = (e) => {
    const n = e.key === 'ArrowRight' ? k + 1 : e.key === 'ArrowLeft' ? k - 1 : null;
    if (n === null) return; e.preventDefault();
    const to = all[(n + all.length) % all.length]; mpView(to.dataset.v); to.focus();
  };
});
const fv = (d) => { $('f3d').value = d; $('fv3d').textContent = d + '°'; };
$('f3d').oninput = (e) => { mp.room?.setFov(Number(e.target.value)); fv(e.target.value); };
$('fit3d').onclick = () => { if (!mp.room) return; const r = mp.room.fitFov(); mp.room.setFov(r.fov); fv(r.fov); $('mp-cap').textContent = `Best guess: ${r.fov}° (surfaces agree within about ${r.err.toFixed(0)}°). Walls still bent? Try the slider.`; };
$('c3d').onchange = (e) => mp.room?.setColour(e.target.value);
$('l3d').onchange = (e) => mp.room?.setLit(e.target.checked);
$('h3d').onclick = () => mp.room?.home();
$('mp-save').onclick = () => { if (mp.result && mp.view !== '3d') download(mp.result[mp.view], `room-${{ seg: 'objects', depth: 'depth', normal: 'surfaces' }[mp.view]}.png`); };

// new picture with the same shape: edges or depth of the picture as a guide (through the chat, as the server routes it)
$('gd-in').addEventListener('input', refresh);
$('gd-form').onsubmit = (e) => {
  e.preventDefault();
  const text = $('gd-in').value.trim(), guide = document.querySelector('input[name=guide]:checked').value;
  if (!mp.pic) { toast('Choose a picture first.'); return; }
  if (!text) { $('gd-in').focus(); return; }
  if (/\b(room maps?|maps?|segment\w*|3d|analy[sz]e)\b/i.test(text)) { toast('Leave out words like “map” or “3D”: they start room maps instead.', { err: true }); return; }
  const src = mp.pic;
  work(`New picture with the same ${guide === 'edges' ? 'outlines' : 'layout'}`, onCpu() ? 28 : 3, async () => {
    try {
      const r = await call('chat', { messages: [{ role: 'user', content: `[attached a picture] use the ${guide} for ${text}` }], image: src.url, count: 2, size: 512, shape: 'square', best: 1, seed: rnd() });
      if (r.kind !== 'images') { toast(r.text || 'No picture came back.', { err: true }); return; }
      const label = `${text} (same ${guide === 'edges' ? 'outlines' : 'layout'})`;
      const pics = r.images.map((im) => addPic({ url: im.url, seed: im.seed, prompt: r.prompt, size: 512, shape: 'square', origin: 'shape', label })).reverse();
      const out = $('gd-res'); out.innerHTML = `<p class="hint">“${esc(r.prompt)}” · ${secs(r.ms)}</p>`;
      const grid = document.createElement('div'); grid.className = 'grid';
      pics.forEach((p) => grid.append(picCard(p, pics)));
      out.append(grid);
    } catch (err) { toast('That didn’t work: ' + err.message, { err: true }); }
  });
};

// ---- help ------------------------------------------------------------------------------------------------------------------
const help = $('help');
function openHelp(id) {
  if (!help.open) help.showModal();
  if (id) { const s = $(id); s.scrollIntoView({ block: 'start' }); s.classList.remove('flash'); void s.offsetWidth; s.classList.add('flash'); }
  else help.scrollTop = 0;
  $('help-x').focus({ preventScroll: true });
}
$('help-btn').onclick = () => openHelp();
$('help-x').onclick = () => help.close();
help.onclick = (e) => { if (e.target === help) help.close(); };
help.querySelectorAll('.help-toc a').forEach((a) => { a.onclick = (e) => { e.preventDefault(); openHelp(a.getAttribute('href').slice(1)); }; });
document.querySelectorAll('[data-help]').forEach((b) => { b.onclick = () => openHelp(b.dataset.help); });

// ---- keyboard ----------------------------------------------------------------------------------------------------------------
const typing = (el) => el && (el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT' && el.type === 'text') || el.tagName === 'SELECT' || el.isContentEditable);
document.addEventListener('keydown', (e) => {
  if (lb.el.open || help.open) return;
  if (typing(document.activeElement)) return;
  if ((e.key === '?' || (e.key === '/' && e.shiftKey)) && !e.metaKey && !e.ctrlKey) { e.preventDefault(); openHelp(); }
  else if (e.key === '/') { e.preventDefault(); ({ create: $('chat-in'), edit: $('ed-in'), maps: $('gd-in') })[S.tab].focus(); }
  else if (S.tab === 'edit' && (e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); (e.shiftKey ? $('ed-redo') : $('ed-undo')).click(); }
});
addEventListener('beforeunload', (e) => { if (S.pics.length) { e.preventDefault(); e.returnValue = ''; } });

// ---- theme: automatic, light or dark -------------------------------------------------------------------------------------------
const THEMES = ['auto', 'light', 'dark'];
function applyTheme(t) {
  if (t === 'auto') delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = t;
  const b = $('theme-btn');
  b.querySelector('use').setAttribute('href', { auto: '#i-auto', light: '#i-sun', dark: '#i-moon' }[t]);
  b.setAttribute('aria-label', `Theme: ${t === 'auto' ? 'automatic' : t}. Click to change.`);
  b.dataset.tip = `Theme: ${t === 'auto' ? 'automatic' : t}`;
}
let theme = 'auto';
try { theme = localStorage.getItem('jev.theme') || 'auto'; } catch {}
applyTheme(THEMES.includes(theme) ? theme : 'auto');
$('theme-btn').onclick = () => {
  theme = THEMES[(THEMES.indexOf(theme) + 1) % 3]; applyTheme(theme);
  try { localStorage.setItem('jev.theme', theme); } catch {}
  toast(`Theme: ${theme === 'auto' ? 'automatic (follows your system)' : theme}`);
};

// ---- model and status --------------------------------------------------------------------------------------------------------
function setStatus(state, text, title) {
  const s = $('status'); s.dataset.state = state; s.querySelector('.txt').textContent = text; s.title = title || text;
}
function banner(html) { $('banner').hidden = !html; $('banner').querySelector('.txt').innerHTML = html || ''; }
function offline() {
  setStatus('offline', 'Offline');
  banner('<b>Can’t reach the model server.</b> Is it running? Start it with <code>npm start</code> in the project folder, then press Try again.');
}
function showInfo(i) {
  S.info = i;
  const dev = i.device === 'CPU' ? 'CPU' : 'GPU';
  setStatus('ready', `Ready · ${dev}`, `Ready on ${i.device} · loaded in ${(i.loadMs / 1000).toFixed(1)} s · ${(i.files || []).join(' + ')}`);
  const notes = [];
  if (!i.edit) notes.push('<b>The server is older than this page.</b> Stop it (Ctrl+C) and run <code>npm start</code> again, or edits will come back as text.');
  else if (!i.chat) notes.push('<b>This model file cannot talk.</b> Pick a model with chat in the Model menu.');
  banner(notes.join(' '));
  const sel = $('build');
  sel.innerHTML = (i.builds || []).map((b) => `<option value="${esc(b.id)}"${b.available ? '' : ' disabled'}>${esc(b.label)}${b.available ? '' : ' · files missing'}</option>`).join('');
  sel.value = i.build;
  const onGpu = i.device !== 'CPU';
  document.querySelectorAll('input[name=proc]').forEach((x) => { x.checked = (x.value === 'gpu') === onGpu; });
  $('about-txt').textContent = `Running on ${i.device}, loaded in ${(i.loadMs / 1000).toFixed(1)} s. Files: ${(i.files || []).join(', ')}. Guide maps: ${i.guides || 'simple'}.${i.dense ? '' : ' No vision part: attached pictures can only be restyled.'}`;
  refresh(); estimate();
}
$('build').onchange = () => {
  const sel = $('build'), want = sel.value, label = sel.selectedOptions[0].textContent;
  work(`Loading ${label}`, 20, async () => {
    setStatus('busy', 'Loading model…');
    try { showInfo(await call('select', { build: want })); toast('Model loaded: ' + label); }
    catch (e) { toast(e.message, { err: true }); try { showInfo(await call('info')); } catch {} }
  });
};
document.querySelectorAll('input[name=proc]').forEach((r) => { r.onchange = () => {
  const gpu = r.value === 'gpu';
  work(gpu ? 'Moving the model to the graphics card' : 'Moving the model to the processor', 6, async () => {
    setStatus('busy', 'Loading model…');
    try {
      const i = await call('select', { gpu }); showInfo(i);
      if (gpu && i.device === 'CPU') toast('No graphics card found: running on the processor.', { err: true });
      else toast(gpu ? 'Running on the graphics card (fast).' : 'Running on the processor: pictures take about 5 s, edits and maps much longer.');
    } catch (e) { toast(e.message, { err: true }); try { showInfo(await call('info')); } catch {} }
  });
}; });
async function connect() {
  setStatus('loading', 'Connecting…');
  try { showInfo(await call('info')); } catch { offline(); }
}
$('banner-retry').onclick = connect;

// ---- start ---------------------------------------------------------------------------------------------------------------------
edRender(); mpRender(); estimate(); refresh(); connect();
