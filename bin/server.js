#!/usr/bin/env -S node --experimental-ffi --no-warnings
// Local test server: loads the model once and serves the test page (public/) and a small JSON API.
//   POST /api/t2i    { prompt, seed, count, rounds, best, size }   best: keep the best of that many seeds; size 1024: redraw tiles                  -> { images: [dataURL], ms }
//   POST /api/i2i    { image: dataURL (PNG), task, caption, seed, rounds } -> { image, source, ms }
//   POST /api/dense  { image: dataURL (PNG) }                 -> { seg, depth, normal, classes, legend, depth_m, ms }
//   POST /api/chat   { messages, seed, count, size, shape, best, image? }  talk; asking for pictures draws them; an attached
//                    picture is restyled, mapped or described  -> { kind: text | images | maps, ... , ms }
//   GET  /api/info                                            -> device, tasks, classes, builds, build
//   POST /api/select { build, gpu }                           -> switch model build (original-8bit, ...) and/or GPU (true) / CPU (false)
// Listens on 127.0.0.1 (HOST=0.0.0.0 to serve other machines, e.g. in a container). One request at a time (one model, one GPU).
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Jeveration, DEFAULT_ROUNDS } from '../src/jeveration.js';
import { upscale1024, edges } from '../src/upscale.js';
import { decodePng, encodePng, centerSquare } from '../src/image.js';
import { segView, depthView, normalView, PALETTE } from '../src/dense_view.js';
import { hedMap, depthMap as daDepth, hasAnnotators } from '../src/annotators.js';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const PORT = Number(process.env.PORT || 7860);
const MODELS = process.env.JEVERATION_MODELS || path.join(ROOT, 'models');
const MODEL = process.env.JEVERATION_MODEL || path.join(MODELS, 'Jeveration-8bit.gguf');
const PUBLIC = path.join(ROOT, 'public');
const THREE = path.join(path.dirname(fileURLToPath(import.meta.resolve('three'))), '..');
let GPU = !process.argv.includes('--cpu');   // --cpu starts on the processor; the page can switch (POST /api/select { gpu })

// The builds the page can switch between: each is listed when its files are in models/ (see README).
const M = (f) => path.join(MODELS, f);
// the guide-map networks (HED edges, Depth Anything V2 Small): inside the loaded model file, or a separate annotators.gguf
let ANNOTATORS = null;
const findAnnotators = (b) => [b.files.model, M('annotators.gguf')].find((f) => f && fs.existsSync(f) && hasAnnotators(f)) || null;
// CLIP with its image tower, for "best of" picking (optional, not shipped: without it the model's own judge picks alone)
const CLIP = fs.existsSync(M('open_clip_model.safetensors')) ? M('open_clip_model.safetensors') : null;
// The original, 8-bit, in one file: the plain Qwen3.5-4B, the LoRA as its adapter part (on for pictures, off
// for talking), the image part and the vision tower.
const BUILDS = [
  { id: 'original-8bit', label: 'Original, 8-bit, with chat (7.1 GB)', files: { model: MODEL } },
  { id: 'mix-4bit', label: '4-bit mix with importance data, with chat (6.0 GB)', files: { model: M('Jeveration-4bit-mix.gguf') } },
];
const available = (b) => Object.values(b.files).every((f) => f && fs.existsSync(f));

// files given on the command line (--backbone / --mmproj / --image PATH, or JEVERATION_BACKBONE / _MMPROJ / _IMAGE) form
// their own build; --build ID picks one of the list; otherwise the 8-bit original
const opt = (name, env) => { const i = process.argv.indexOf(name); return i > 0 ? process.argv[i + 1] : (process.env[env] || null); };
const custom = { backbone: opt('--backbone', 'JEVERATION_BACKBONE'), adapter: opt('--adapter', 'JEVERATION_ADAPTER'), mmproj: opt('--mmproj', 'JEVERATION_MMPROJ'), image: opt('--image', 'JEVERATION_IMAGE') };
if (custom.backbone || custom.mmproj || custom.image) {
  if (!(custom.image && custom.backbone)) custom.model = MODEL;
  BUILDS.unshift({ id: 'custom', label: 'From the command line', files: Object.fromEntries(Object.entries(custom).filter(([, v]) => v)) });
}
let build = BUILDS.find((b) => b.id === (opt('--build', 'JEVERATION_BUILD') || (custom.backbone || custom.mmproj || custom.image ? 'custom' : 'original-8bit')) && available(b))
  || BUILDS.find(available);
if (!build) { console.error(`no model file: build ${path.basename(MODEL)} in ${MODELS} (download it, see README)`); process.exit(1); }

let jev = null, FILES = [];
function load(b) {
  if (jev) { jev.close(); jev = null; }
  jev = new Jeveration({ ...b.files, clip: CLIP, gpu: GPU });
  build = b;
  ANNOTATORS = findAnnotators(b);
  FILES = [...new Set(Object.values(jev.files).filter(Boolean).map((f) => path.basename(f)))];
  console.log(`${b.label}: loaded in ${(jev.loadMs / 1000).toFixed(1)} s on ${jev.device} (${FILES.join(' + ')})`);
}
load(build);

const png = (w, h, px, ch = 3) => 'data:image/png;base64,' + encodePng(w, h, px, ch).toString('base64');
const imgUrl = (im) => png(im.width, im.height, im.rgb);

function fromDataUrl(url) {
  const m = /^data:image\/png;base64,(.+)$/.exec(url || '');
  if (!m) throw new Error('send the picture as a PNG data URL');
  return decodePng(Buffer.from(m[1], 'base64'));
}

// correction rounds after the single pass (default 2; 0 = the model as published)
const roundsOf = (v) => (v === undefined || v === null || v === '' ? DEFAULT_ROUNDS : Math.min(32, Math.max(0, Math.trunc(Number(v)) || 0)));
const seedOf = (v) => (Number.isFinite(Number(v)) && String(v).trim() !== '' ? Math.trunc(Number(v)) : Math.floor(Math.random() * 1e9));

// ---- chat helpers: what the message asks for ------------------------------------------------------------------------------
const NUM = { one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, a: 1, single: 1, couple: 2, few: 3, several: 4 };
const MANY = /\b(\d{1,2}|one|two|three|four|five|six|seven|eight|a couple of|a few|several)\s+(?:(?:more|different|new|other|wide|tall|vertical|square|landscape|large|big|small|hd|nice|cute|beautiful|realistic)\s+){0,3}(?:pictures?|images?|versions?|variations?|variants?|drawings?|photos?|options?|takes?)\b/i;
function chatOptions(text, b) {
  const m = MANY.exec(text);
  const fromText = m ? (Number(m[1]) || NUM[m[1].toLowerCase().replace(/^a (couple of|few)$/, '$1')] || 1) : 0;
  const count = Math.min(8, Math.max(1, fromText || Number(b.count) || 1));
  const size = /\b(1024|hd|high[- ]?res(olution)?|large size|big size)\b/i.test(text) ? 1024 : /\b512\b/.test(text) ? 512 : Number(b.size) === 1024 ? 1024 : 512;
  const shape = /\b(wide|landscape|widescreen|16\s*[:x]\s*9|panorama)\b/i.test(text) ? 'wide'
    : /\b(tall|vertical|portrait (format|orientation)|9\s*[:x]\s*16|phone wallpaper)\b/i.test(text) ? 'tall'
    : /\bsquare\b/i.test(text) ? 'square' : ['wide', 'tall'].includes(b.shape) ? b.shape : 'square';
  const best = Math.min(8, Math.max(1, Math.trunc(Number(b.best)) || 1));
  return { count, size, shape, best };
}
// the picture order without the count, size and shape words ("4 wide pictures of a fox in 1024" -> "a fox")
const MANY_OF = new RegExp(MANY.source + '(\\s+(of|showing))?', 'i');
const cleanPrompt = (p) => p.replace(MANY_OF, '').replace(/\b(in\s+)?(1024|512)(\s*(px|x\s*1024|x\s*512))?\b/gi, '')
  .replace(/\b(in\s+)?(hd|high[- ]?res(olution)?|widescreen|16\s*[:x]\s*9|9\s*[:x]\s*16|portrait (format|orientation)|phone wallpaper)\b/gi, '')
  .replace(/\b(wide|tall|vertical|landscape|square)\s+(?=(photo|picture|image|shot|drawing|painting|wallpaper|version|format|of)\b)/gi, '')
  .replace(/^\s*(of|showing)\s+/i, '').replace(/\s{2,}/g, ' ').replace(/^[\s,.:;-]+|[\s,.:;-]+$/g, '') || p;
// what to do with an attached picture
function pictureTask(text) {
  const t = text.toLowerCase();
  if (/ghibli/.test(t)) return 'ghibli';
  if (/anime|manga/.test(t)) return 'anime';
  if (/water ?colou?r/.test(t)) return 'watercolor';
  if (/colou?ri[sz]|add colou?r|in colou?r/.test(t)) return 'colorize';
  if (/\b(room maps?|maps?|segment\w*|3d|analy[sz]e( the room)?)\b/.test(t) && !/\b(use|from)\b.*\bdepth\b/.test(t)) return 'dense';
  if (/\b(edges?|outlines?|sketch|line ?art|lines|hed)\b/.test(t)) return 'hed';
  if (/\bdepth\b/.test(t)) return 'depth';
  // a question about the picture, or a request to change it
  if (/\?\s*$/.test(t) || /^\s*(what|who|where|when|why|how|which|is|are|was|were|does|do|did|can you (tell|see|describe|read|count)|could you (tell|describe)|describe|tell me|count|explain|identify|read)\b/.test(t)) return 'describe';
  return 'edit';
}
// Editing by instruction, built from the model's own parts (it has no edit task): the vision part describes the picture,
// the chat model rewrites the description with the change, and the picture is drawn again from the new description,
// guided by the old picture's edges (layout kept) or, for things added, removed or turned into something else, its depth.
function editPlan(src, instruction, seed) {
  const desc = jev.describe(src, 'Describe this picture for an image generator in at most 30 words: the main subject with its colours, the setting, the lighting and the style (photo, painting, illustration). Write only the description.', seed, { max: 70 })
    .replace(/\s+/g, ' ').trim();
  const reply = jev.chat([
    { role: 'system', content: 'You edit picture descriptions for an image generator that reads only the first 40 words. You get a description and a change. Write the new description in at most 40 words: put the changed part FIRST and state it clearly and strongly (for night: "at night, dark sky, moonlight, lamps glowing"; for an added thing: "a cat sitting on the sofa" at the start), then the rest of the description unchanged. If the change removes something, leave it out. Write only the new description, no quotes.' },
    { role: 'user', content: `Description: ${desc}\nChange: ${instruction}` },
  ], seed, { max: 140, temperature: 0.2 });
  const caption = reply.split('\n').map((x) => x.trim()).filter(Boolean)[0]?.replace(/^(new description|description)\s*:\s*/i, '').replace(/^["']|["']$/g, '') || desc;
  const loose = /\b(add|adds|adding|put|place|remove|delete|erase|without|replace|swap|turn\w* (it |him |her |them )?into|into an?\b|change (it|him|her|them) (into|to) an?\b|bigger|smaller|taller|longer|shorter|wearing|holding|hat|glasses)\b/i.test(instruction);
  return { desc, caption, task: loose ? 'new' : 'hed' };
}
// the caption for edges/depth: what comes after "into", "as", "for", "of" or "make it", else the whole message
function captionOf(text) {
  const m = /\b(?:into|as|for|to make|make it|make this|showing|of)\s+(.+)$/i.exec(text);
  return (m ? m[1] : text).replace(MANY, '').replace(/\b(use|the|these|this|its)?\s*(edges?|outlines?|sketch|line ?art|lines|depth( map)?)\b/gi, '').replace(/\s{2,}/g, ' ').replace(/^[\s,.:;-]+|[\s,.:;-]+$/g, '');
}
// a grey picture that is mostly dark (an edge map) or grey all over (a depth map), rather than a photo
function isMap(im) {
  let col = 0, sum = 0; const n = im.width * im.height, step = Math.max(1, Math.floor(n / 20000));
  let k = 0;
  for (let i = 0; i < n; i += step, k++) { const r = im.rgb[i * 3], g = im.rgb[i * 3 + 1], b = im.rgb[i * 3 + 2]; col += Math.max(r, g, b) - Math.min(r, g, b); sum += r; }
  return col / k < 6;
}
// a photo's edges as the guide wants them, white on black: ControlNet's HED network as the original does
function edgeMap(im) {
  return ANNOTATORS ? hedMap(centerSquare(im, 512), ANNOTATORS) : edges(im);
}
// a photo's depth as the guide wants it, grey with bright = near: Depth Anything V2 Small as the original does,
// else the model's own depth estimate (trained on rooms)
function depthMap(im) {
  if (ANNOTATORS) return daDepth(centerSquare(im, 512), ANNOTATORS);
  const sq = centerSquare(im, 512), r = jev.densePredict(sq), d = r.depth, n = d.length;
  const s = Float32Array.from(d).sort(), lo = s[Math.floor(0.02 * (n - 1))], hi = s[Math.floor(0.98 * (n - 1))];
  const rgb = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) { const v = 255 * (1 - Math.min(1, Math.max(0, (d[i] - lo) / Math.max(hi - lo, 1e-3)))); rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = v; }
  return { width: r.width, height: r.height, rgb };
}
// size and shape: 1024 redraws the picture in tiles for detail; wide and tall are cut from the middle of the square
function finish(im, prompt, seed, o) {
  let out = o.size === 1024 ? upscale1024(jev, im, prompt, seed) : im;
  if (o.shape === 'square') return out;
  const W = out.width, H = out.height, w = o.shape === 'wide' ? W : Math.round(H * 9 / 16), h = o.shape === 'wide' ? Math.round(W * 9 / 16) : H;
  const x0 = (W - w) >> 1, y0 = (H - h) >> 1, rgb = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) rgb.set(out.rgb.subarray(((y0 + y) * W + x0) * 3, ((y0 + y) * W + x0 + w) * 3), y * w * 3);
  return { width: w, height: h, rgb };
}

const api = {
  info: () => ({
    device: jev.device, loadMs: jev.loadMs, files: FILES, tasks: jev.tasks, dense: !!jev.vision, edit: 2, guides: ANNOTATORS ? 'hed+depth-anything' : 'simple', classes: jev.net.dense_classes,
    chat: jev.canChat, gpu: GPU, build: build.id, builds: BUILDS.map((x) => ({ id: x.id, label: x.label, available: available(x) })),
  }),

  // switch to another build: frees the current one first (one model in memory at a time)
  select: (b) => {
    const next = b.build ? BUILDS.find((x) => x.id === b.build) : build;
    if (!next) throw new Error('no such build');
    if (!available(next)) throw new Error(`the files of "${next.label}" are not in models/ (see README)`);
    const gpu = typeof b.gpu === 'boolean' ? b.gpu : GPU;
    if (next.id !== build.id || gpu !== GPU) {
      const prev = build, prevGpu = GPU;
      GPU = gpu;
      try { load(next); } catch (e) { GPU = prevGpu; load(prev); throw e; }
    }
    return api.info();
  },

  t2i: (b) => {
    const prompt = String(b.prompt || '').trim();
    if (!prompt) throw new Error('write a prompt');
    const count = Math.min(8, Math.max(1, Number(b.count) || 1)), seed = seedOf(b.seed);
    const best = Math.min(8, Math.max(1, Math.trunc(Number(b.best)) || 1)), rounds = roundsOf(b.rounds);
    const big = Number(b.size) === 1024, sized = (im, s) => (big ? upscale1024(jev, im, prompt, s) : im);
    const images = [];
    const t = performance.now();
    for (let i = 0; i < count; i++) {
      if (best === 1) { images.push({ url: imgUrl(sized(jev.textToImage(prompt, seed + i, { rounds }), seed + i)), seed: seed + i }); continue; }
      const r = jev.bestOf(prompt, seed + i * best, best, { rounds });
      images.push({ url: imgUrl(sized(r.image, r.seed)), seed: r.seed, of: best });
    }
    return { images, ms: performance.now() - t };
  },

  // one turn of the conversation. Without a picture: the model answers, or draws when asked (count pictures, size 512 or
  // 1024, shape square / wide / tall). With a picture (image: PNG data URL): the words pick what happens to it: a style
  // (ghibli, anime, watercolor), colorize, edges or depth as a guide for a new picture, room maps, or else a question
  // about it. "4 pictures", "1024", "wide" or "tall" in the message override the settings.
  chat: (b) => {
    const messages = (Array.isArray(b.messages) ? b.messages : []).slice(-24)
      .map((m) => ({ role: m.role === 'assistant' ? 'assistant' : 'user', content: String(m.content || '').slice(0, 4000) })).filter((m) => m.content.trim());
    if (!messages.length || messages[messages.length - 1].role !== 'user') throw new Error('write a message');
    const text = messages[messages.length - 1].content, o = chatOptions(text, b), seed = seedOf(b.seed);
    const t = performance.now(), done = (r) => ({ ...r, ms: performance.now() - t });
    const many = (make) => Array.from({ length: o.count }, (_, i) => {
      if (o.best > 1 && !b.image) { const r = jev.bestOf(make.prompt, seed + i * o.best, o.best); return { url: imgUrl(finish(r.image, make.prompt, r.seed, o)), seed: r.seed, of: o.best }; }
      return { url: imgUrl(finish(make(seed + i), make.prompt, seed + i, o)), seed: seed + i };
    });
    if (b.image) {
      const src = fromDataUrl(b.image), task = pictureTask(text);
      if (task === 'dense') return done({ kind: 'maps', ...api.dense({ image: b.image }) });
      if (task === 'describe') return done({ kind: 'text', text: jev.describe(src, text, seed, { max: 400 }) });
      if (task === 'edit') {
        const plan = editPlan(src, text, seed);
        // adding, removing or turning into something changes shapes the old edges or depth would hold on to: draw anew
        const guide = plan.task === 'hed' ? (isMap(src) ? src : edgeMap(src)) : null;
        const make = Object.assign((s) => (guide ? jev.imageToImage(guide, 'hed', plan.caption, s) : jev.textToImage(plan.caption, s)), { prompt: plan.caption });
        return done({ kind: 'images', task: 'edit', edit: { from: plan.desc, to: plan.caption, guide: guide ? 'edges' : 'none' }, prompt: plan.caption, images: many(make), count: o.count, size: o.size, shape: o.shape });
      }
      const caption = ['hed', 'depth'].includes(task) ? cleanPrompt(captionOf(text)) : '';
      if (['hed', 'depth'].includes(task) && !caption) return done({ kind: 'text', text: `Say what the new picture should show, for example: "use the ${task === 'hed' ? 'edges' : 'depth'} for a red sports car on a beach".` });
      // edges and depth want a map (white on black, or bright = near); a photo is turned into one first
      const guide = task === 'hed' && !isMap(src) ? edgeMap(src) : task === 'depth' && !isMap(src) ? depthMap(src) : src;
      const make = Object.assign((s) => jev.imageToImage(guide, task, caption, s), { prompt: caption || task });
      return done({ kind: 'images', task, prompt: caption || task, images: many(make), count: o.count, size: o.size, shape: o.shape });
    }
    let order = null;
    const r = jev.converse(messages, seed, { draw: (prompt) => (order = prompt) });
    if (!order) return done({ kind: 'text', text: r.text });
    const prompt = cleanPrompt(order);
    const make = Object.assign((s) => jev.textToImage(prompt, s), { prompt });
    return done({ kind: 'images', prompt, images: many(make), count: o.count, size: o.size, shape: o.shape });
  },

  i2i: (b) => {
    const src = fromDataUrl(b.image), seed = seedOf(b.seed);
    const t = performance.now();
    const out = jev.imageToImage(src, String(b.task), String(b.caption || ''), seed, { rounds: roundsOf(b.rounds) });
    return { image: imgUrl(out), source: imgUrl(centerSquare(src, 512)), seed, ms: performance.now() - t };
  },

  dense: (b) => {
    const src = fromDataUrl(b.image);
    const t = performance.now();
    const r = jev.densePredict(src);
    const ms = performance.now() - t;
    const { width: W, height: H } = r, n = W * H;
    const count = new Map();
    for (let i = 0; i < n; i++) count.set(r.seg[i], (count.get(r.seg[i]) || 0) + 1);
    const seg = segView(r.seg, src.rgb), dv = depthView(r.depth), normal = normalView(r.normal);
    const lo = dv.lo, hi = dv.hi;
    const legend = [...count.entries()].sort((a, b2) => b2[1] - a[1]).map(([c, k]) => ({
      name: r.classes[c], color: `rgb(${PALETTE[c % PALETTE.length].join(',')})`, share: k / n,
    }));
    return { seg: png(W, H, seg), depth: png(W, H, dv.rgb), normal: png(W, H, normal), legend, depth_m: [lo, hi], width: W, height: H, ms,
      raw: rawMaps(r, src, PALETTE) };
  },
};


// the maps for the 3D view, sampled down to at most RAW_MAX pixels on the long side (base64 of little-endian arrays):
// depth in metres (f32), unit normals in the model's camera frame x right, y forward, z up (3 x f32), class (u8), photo (rgb u8)
const RAW_MAX = 320;
function rawMaps(r, src, palette) {
  const { width: W, height: H } = r, step = Math.max(1, Math.ceil(Math.max(W, H) / RAW_MAX));
  const w = Math.floor(W / step), h = Math.floor(H / step), n = w * h;
  const depth = new Float32Array(n), normal = new Float32Array(n * 3), seg = new Uint8Array(n), rgb = new Uint8Array(n * 3);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x, j = (y * step + (step >> 1)) * W + x * step + (step >> 1);
      depth[i] = r.depth[j]; seg[i] = r.seg[j];
      for (let k = 0; k < 3; k++) { normal[i * 3 + k] = r.normal[j * 3 + k]; rgb[i * 3 + k] = src.rgb[j * 3 + k]; }
    }
  const b64 = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString('base64');
  return { width: w, height: h, depth: b64(depth), normal: b64(normal), seg: b64(seg), rgb: b64(rgb), palette, classes: r.classes };
}

let queue = Promise.resolve();
const serialized = (fn) => (queue = queue.then(fn, fn));

const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.png': 'image/png', '.svg': 'image/svg+xml' };

const HOST = process.env.HOST || '127.0.0.1';
const LOCAL = ['127.0.0.1', 'localhost', '::1'].includes(HOST);
// Only this page may use the API. Another website open in the same browser could otherwise send it requests
// (cross-site requests) or reach it under its own name (DNS rebinding); on 127.0.0.1 the Host must also be local.
function allowed(req) {
  const host = String(req.headers.host || '').toLowerCase();
  if (LOCAL && !/^(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$/.test(host)) return false;
  const origin = req.headers.origin;
  if (origin === undefined) return true;                       // same-origin GET, curl and the like
  try { return new URL(origin).host.toLowerCase() === host; } catch { return false; }
}

const server = http.createServer(async (req, res) => {
  const send = (code, body, type = 'application/json') => {
    res.writeHead(code, { 'content-type': type, 'cache-control': 'no-store', 'x-content-type-options': 'nosniff' });
    res.end(type === 'application/json' ? JSON.stringify(body) : body);
  };
  try {
    if (!allowed(req)) return send(403, { error: 'forbidden' });
    const url = new URL(req.url, 'http://localhost');
    if (url.pathname.startsWith('/api/')) {
      const name = url.pathname.slice(5);
      if (!Object.hasOwn(api, name)) return send(404, { error: 'no such call' });
      if (req.method !== 'POST' && name !== 'info') return send(405, { error: 'use POST' });
      let body = {};
      if (req.method === 'POST') {
        const chunks = [];
        let size = 0;
        for await (const c of req) { size += c.length; if (size > 40e6) throw new Error('request too large'); chunks.push(c); }
        body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {};
      }
      const out = await serialized(() => api[name](body));
      return send(200, out);
    }
    // three.js for the 3D room view: only its build/ and examples/jsm/ folders, from node_modules (npm install)
    let file;
    if (url.pathname.startsWith('/three/')) {
      const rel = path.normalize(url.pathname.slice(7)).replace(/^[/\\]+/, '');
      file = path.join(THREE, rel);
      if (!(file.startsWith(path.join(THREE, 'build') + path.sep) || file.startsWith(path.join(THREE, 'examples', 'jsm') + path.sep)))
        return send(404, 'not found', 'text/plain');
    } else {
      file = path.join(PUBLIC, url.pathname === '/' ? 'index.html' : path.normalize(url.pathname).replace(/^[/\\]+/, ''));
      if (!file.startsWith(PUBLIC + path.sep)) return send(404, 'not found', 'text/plain');
    }
    if (!fs.existsSync(file) || fs.statSync(file).isDirectory()) return send(404, 'not found', 'text/plain');
    send(200, fs.readFileSync(file), TYPES[path.extname(file)] || 'application/octet-stream');
  } catch (e) {
    send(400, { error: e.message });
  }
});

server.listen(PORT, HOST, () => console.log(`open http://${HOST === '0.0.0.0' ? '127.0.0.1' : HOST}:${PORT}`));
const stop = (code = 0) => { try { server.close(); } catch {} try { jev?.close(); } catch {} process.exit(code); };
process.on('SIGINT', () => stop(0));
process.on('SIGTERM', () => stop(0));
// a clear message instead of a crash: the model is freed first (exiting with it still on the GPU aborts in ggml's Metal code)
server.on('error', (e) => {
  console.error(e.code === 'EADDRINUSE'
    ? `Port ${PORT} is already in use: another Jeveration server is probably running. Stop it, or start this one on another port:  PORT=${Number(PORT) + 1} npm start`
    : `server error: ${e.message}`);
  stop(1);
});
process.on('uncaughtException', (e) => { console.error(e); stop(1); });
