// The guide maps of the hed and depth tasks, computed from a photo with the same networks the original uses
// (jeveration/annotators.py of the authors' demo):
//   hed    soft edges of ControlNet's HED annotator (lllyasviel/Annotators ControlNetHED.pth), white on black
//   depth  relative inverse depth of Depth Anything V2 Small (depth-anything/Depth-Anything-V2-Small-hf), bright = near
// Both live in the model file (tensor names "ann.hed.", "ann.depth.") or in models/annotators.gguf ("hed.", "depth."), f16.
// Plain JavaScript; the matrix products go to Apple's Accelerate (cblas_sgemm) through node:ffi on macOS, elsewhere (or
// with JEVERATION_NO_ACCELERATE=1) to ggml's CPU backend (ggml_mul_mat, all cores) from native/lib.
import fs from 'node:fs';
import os from 'node:os';
import ffi from 'node:ffi';

const ACCELERATE = process.platform === 'darwin' && !process.env.JEVERATION_NO_ACCELERATE;
// ggml only when Accelerate isn't used (so on macOS this module still loads without native/lib, as before)
const native = ACCELERATE ? null : await import('./ffi.js');

// ---- GGUF: name -> float32 weights (F32 or F16 tensors), read once per file -----------------------------------------------------
// The networks live in the model file itself (tensor names "ann.hed." and "ann.depth."; the native loader skips "ann.") or in
// a separate annotators.gguf ("hed.", "depth."). Only the header and the tensors asked for are read, so a 7 GB model file is
// never loaded whole.
function ggufIndex(file) {
  const fd = fs.openSync(file, 'r');
  try {
    for (let size = 1 << 24; ; size *= 4) {                 // the header (metadata + tensor list) is a few MB; grow if needed
      const b = Buffer.alloc(Math.min(size, fs.fstatSync(fd).size));
      fs.readSync(fd, b, 0, b.length, 0);
      try { return { ...parseHeader(b, file), fd: null }; }
      catch (e) { if (!(e instanceof RangeError) || b.length < size) throw e; }
    }
  } finally { fs.closeSync(fd); }
}
function parseHeader(b, file) {
  if (b.toString('latin1', 0, 4) !== 'GGUF') throw new Error(file + ': not a GGUF file');
  let o = 8;
  const u32 = () => { const v = b.readUInt32LE(o); o += 4; return v; }, u64 = () => { const v = Number(b.readBigUInt64LE(o)); o += 8; return v; };
  const str = () => { const n = u64(); if (o + n > b.length) throw new RangeError('header'); const v = b.toString('utf8', o, o + n); o += n; return v; };
  const SZ = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
  const skip = (t) => { if (t === 8) str(); else if (t === 9) { const at = u32(), n = u64(); for (let i = 0; i < n; i++) at === 8 ? str() : (o += SZ[at]); } else o += SZ[t]; };
  const nT = u64(), nKV = u64();
  let align = 32;
  for (let i = 0; i < nKV; i++) { const k = str(), t = u32(); if (k === 'general.alignment') align = u32(); else skip(t); }
  const info = new Map();
  for (let i = 0; i < nT; i++) { const name = str(), nd = u32(), dims = Array.from({ length: nd }, u64), type = u32(); info.set(name, { dims, type, off: u64() }); }
  if (o > b.length) throw new RangeError('header');
  return { info, data: Math.ceil(o / align) * align };
}
// true when the file carries the guide-map networks (a model file with them folded in, or annotators.gguf)
export function hasAnnotators(file) {
  try { const { info } = ggufIndex(file); return [...info.keys()].some((k) => k.startsWith('ann.hed.') || k.startsWith('hed.')); }
  catch { return false; }
}
// names inside a model file: "ann." + a shortened name, because ggml allows tensor names of at most 63 characters
export const foldedName = (n) => 'ann.' + n.replace('fusion_stage.layers.', 'fuse.').replace('residual_layer', 'res').replace(/convolution/g, 'conv')
  .replace('reassemble_stage.layers.', 'reasm.').replace('.attention.attention.', '.attn.').replace('encoder.layer.', 'enc.').replace('.patch_embeddings.', '.patch.');
const files = new Map();
export function ggufWeights(file) {
  if (files.has(file)) return files.get(file);
  const { info, data } = ggufIndex(file), cache = new Map();
  const get = (name) => {
    if (cache.has(name)) return cache.get(name);
    const t = info.get(foldedName(name)) || info.get(name);
    if (!t) throw new Error(`${file}: no tensor ${name}`);
    if (t.type !== 0 && t.type !== 1) throw new Error(`${file}: ${name} is ggml type ${t.type}; only F32 and F16 are read here`);
    const n = t.dims.reduce((a, x) => a * x, 1), bytes = n * (t.type === 0 ? 4 : 2), raw = Buffer.alloc(bytes), out = new Float32Array(n);
    const fd = fs.openSync(file, 'r');
    try { fs.readSync(fd, raw, 0, bytes, data + t.off); } finally { fs.closeSync(fd); }
    if (t.type === 0) out.set(new Float32Array(raw.buffer, raw.byteOffset, n));
    else for (let i = 0; i < n; i++) out[i] = half(raw.readUInt16LE(2 * i));
    cache.set(name, out);
    return out;
  };
  files.set(file, get);
  return get;
}
function half(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  return e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
}
const weights = (path) => {
  if (!fs.existsSync(path)) throw new Error(`${path} is missing: download models/annotators.gguf (see README)`);
  return ggufWeights(path);
};

// ---- matrix product ---------------------------------------------------------------------------------------------------------
let blas = null;
export const sgemmBackend = ACCELERATE ? 'accelerate' : 'ggml-cpu';
function sgemm(ta, tb, m, n, k, A, B, C, beta = 0) {       // C[m x n] = op(A)[m x k] op(B)[k x n] (+ beta C), row-major
  if (!ACCELERATE) return ggmlSgemm(ta, tb, m, n, k, A, B, C, beta);
  if (!blas) {
    const lib = new ffi.DynamicLibrary('/System/Library/Frameworks/Accelerate.framework/Accelerate');
    const P = 'pointer', I = 'int32', F = 'float';
    blas = lib.getFunctions({ cblas_sgemm: { arguments: [I, I, I, I, I, I, F, P, I, P, I, F, P, I], return: 'void' } });
  }
  blas.cblas_sgemm(101, ta ? 112 : 111, tb ? 112 : 111, m, n, k, 1, A, ta ? m : k, B, tb ? k : n, beta, C, n);
  return C;
}

// The same through ggml on the CPU: ggml_mul_mat(a, b) gives r[i][j] = sum over k of a[j][k] b[i][k] (rows of length k),
// so a = op(B) as n rows of k, b = op(A) as m rows of k, and r is C, row-major [m x n]. A transposed operand is
// copied to rows of k in the graph (ggml_cont of ggml_transpose).
let gg = null;
const GRAPH_NODES = 16;
function ggmlSgemm(ta, tb, m, n, k, A, B, C, beta) {
  const { N, GGML } = native;
  if (!gg) {
    const cpu = N.ggml_backend_init_by_type(GGML.DEV_CPU, null);
    if (!cpu) throw new Error('no ggml CPU backend');
    N.ggml_backend_cpu_set_n_threads(cpu, Number(process.env.JEVERATION_THREADS) || os.availableParallelism());
    const list = new BigUint64Array([cpu]);
    const size = Number(N.ggml_tensor_overhead()) * GRAPH_NODES + Number(N.ggml_graph_overhead_custom(GRAPH_NODES, false));
    gg = { cpu, list, sched: N.ggml_backend_sched_new(list, null, 1, GRAPH_NODES, false, false), mem: Buffer.alloc(size), size };
  }
  const ctx = N.jn_ggml_init(gg.size, gg.mem, 1);
  try {
    const rows = (data, cols, nrows, transposed) => {     // a [nrows x cols] operand, stored as [cols x nrows] when transposed
      const t = transposed ? N.ggml_new_tensor_4d(ctx, GGML.F32, nrows, cols, 1, 1) : N.ggml_new_tensor_4d(ctx, GGML.F32, cols, nrows, 1, 1);
      N.ggml_set_input(t);
      return { t, data, v: transposed ? N.ggml_cont(ctx, N.ggml_transpose(ctx, t)) : t };
    };
    const a = rows(B, k, n, !tb), b = rows(A, k, m, ta);
    const r = N.ggml_mul_mat(ctx, a.v, b.v);
    N.ggml_set_output(r);
    const gf = N.ggml_new_graph_custom(ctx, GRAPH_NODES, false);
    N.ggml_build_forward_expand(gf, r);
    N.ggml_backend_sched_reset(gg.sched);
    if (!N.ggml_backend_sched_alloc_graph(gg.sched, gf)) throw new Error('sgemm: cannot allocate the graph');
    for (const x of [a, b]) N.ggml_backend_tensor_set(x.t, x.data, 0, N.ggml_nbytes(x.t));
    if (N.ggml_backend_sched_graph_compute(gg.sched, gf) !== 0) throw new Error('sgemm: graph compute failed');
    if (beta) {
      const res = new Float32Array(m * n);
      N.ggml_backend_tensor_get(r, res, 0, m * n * 4);
      for (let i = 0; i < m * n; i++) C[i] = res[i] + beta * C[i];
    } else N.ggml_backend_tensor_get(r, C, 0, m * n * 4);
  } finally {
    N.ggml_free(ctx);
  }
  return C;
}

// ---- layers on [C, H, W] feature maps (Float32Array, channel-major) -------------------------------------------------------------
const map = (c, h, w, data = new Float32Array(c * h * w)) => ({ c, h, w, data });

// convolution, square kernel k, stride s, padding p; weight [O, C, k, k], bias [O] or null
function conv(x, weight, bias, O, k, s = 1, p = (k - 1) >> 1) {
  const { c: C, h: H, w: W } = x, Ho = Math.floor((H + 2 * p - k) / s) + 1, Wo = Math.floor((W + 2 * p - k) / s) + 1;
  const out = map(O, Ho, Wo), K = C * k * k;
  if (k === 1 && s === 1 && p === 0) sgemm(false, false, O, H * W, C, weight, x.data, out.data);
  else {
    // im2col over bands of output rows, so the column buffer stays near 32 M floats
    const rows = Math.max(1, Math.min(Ho, Math.floor((32 << 20) / (K * Wo)))), col = new Float32Array(K * rows * Wo), tmp = new Float32Array(O * rows * Wo);
    for (let y0 = 0; y0 < Ho; y0 += rows) {
      const nr = Math.min(rows, Ho - y0), n = nr * Wo;
      for (let ci = 0; ci < C; ci++) for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) {
        const r = (ci * k + ky) * k + kx, src = ci * H * W;
        for (let yy = 0; yy < nr; yy++) {
          const iy = (y0 + yy) * s - p + ky, o = r * n + yy * Wo;
          if (iy < 0 || iy >= H) { col.fill(0, o, o + Wo); continue; }
          for (let xx = 0; xx < Wo; xx++) { const ix = xx * s - p + kx; col[o + xx] = ix < 0 || ix >= W ? 0 : x.data[src + iy * W + ix]; }
        }
      }
      sgemm(false, false, O, n, K, weight, col.subarray(0, K * n), tmp.subarray(0, O * n));
      for (let o = 0; o < O; o++) out.data.set(tmp.subarray(o * n, o * n + n), o * Ho * Wo + y0 * Wo);
    }
  }
  if (bias) for (let o = 0; o < O; o++) { const b = bias[o], a = out.data.subarray(o * Ho * Wo, (o + 1) * Ho * Wo); for (let i = 0; i < a.length; i++) a[i] += b; }
  return out;
}

// transposed convolution with kernel = stride (no overlap); weight [C, O, k, k] as in PyTorch
function convT(x, weight, bias, O, k) {
  const { c: C, h: H, w: W } = x, out = map(O, H * k, W * k), n = H * W;
  const Wij = new Float32Array(C * O), t = new Float32Array(O * n);
  for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
    for (let ci = 0; ci < C; ci++) for (let o = 0; o < O; o++) Wij[ci * O + o] = weight[((ci * O + o) * k + i) * k + j];
    sgemm(true, false, O, n, C, Wij, x.data, t);
    for (let o = 0; o < O; o++) for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++)
      out.data[(o * H * k + y * k + i) * W * k + xx * k + j] = t[o * n + y * W + xx] + (bias ? bias[o] : 0);
  }
  return out;
}

const relu = (x) => { const d = Float32Array.from(x.data); for (let i = 0; i < d.length; i++) if (d[i] < 0) d[i] = 0; return map(x.c, x.h, x.w, d); };
const add = (a, b) => { const d = Float32Array.from(a.data); for (let i = 0; i < d.length; i++) d[i] += b.data[i]; return map(a.c, a.h, a.w, d); };
function maxPool2(x) {
  const h = x.h >> 1, w = x.w >> 1, out = map(x.c, h, w);
  for (let c = 0; c < x.c; c++) for (let y = 0; y < h; y++) for (let xx = 0; xx < w; xx++) {
    const b = c * x.h * x.w + 2 * y * x.w + 2 * xx;
    out.data[(c * h + y) * w + xx] = Math.max(x.data[b], x.data[b + 1], x.data[b + x.w], x.data[b + x.w + 1]);
  }
  return out;
}
// bilinear resize as torch's interpolate (align_corners true or false)
function resize(x, H, W, alignCorners) {
  const out = map(x.c, H, W);
  const src = (o, n, N) => (alignCorners ? (N > 1 ? (o * (n - 1)) / (N - 1) : 0) : Math.max(0, ((o + 0.5) * n) / N - 0.5));
  for (let y = 0; y < H; y++) {
    const fy = src(y, x.h, H), y0 = Math.min(Math.floor(fy), x.h - 1), y1 = Math.min(y0 + 1, x.h - 1), ay = fy - y0;
    for (let xx = 0; xx < W; xx++) {
      const fx = src(xx, x.w, W), x0 = Math.min(Math.floor(fx), x.w - 1), x1 = Math.min(x0 + 1, x.w - 1), ax = fx - x0;
      for (let c = 0; c < x.c; c++) {
        const b = c * x.h * x.w, d = x.data;
        out.data[(c * H + y) * W + xx] = (d[b + y0 * x.w + x0] * (1 - ax) + d[b + y0 * x.w + x1] * ax) * (1 - ay) + (d[b + y1 * x.w + x0] * (1 - ax) + d[b + y1 * x.w + x1] * ax) * ay;
      }
    }
  }
  return out;
}

// ---- HED ------------------------------------------------------------------------------------------------------------------------
let hedNet = null;
function loadHed(file) {
  const g0 = weights(file), g = (k) => g0('hed.' + k);
  const blocks = [[3, 64, 2], [64, 128, 2], [128, 256, 3], [256, 512, 3], [512, 512, 3]].map(([, o, n], b) => ({
    o, convs: Array.from({ length: n }, (_, i) => ({ w: g(`block${b + 1}.convs.${i}.weight`), b: g(`block${b + 1}.convs.${i}.bias`) })),
    pw: g(`block${b + 1}.projection.weight`), pb: g(`block${b + 1}.projection.bias`),
  }));
  return { norm: g('norm'), blocks };
}

// picture { width, height, rgb } -> soft edge map, white on black, same size
// file: the annotators GGUF
export function hedMap(picture, file) {
  hedNet ??= loadHed(file);
  const { width: W, height: H, rgb } = picture, n = W * H;
  let h = map(3, H, W);
  for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) h.data[c * n + i] = rgb[i * 3 + c] - hedNet.norm[c];
  const acc = new Float32Array(n);
  hedNet.blocks.forEach((b, k) => {
    if (k > 0) h = maxPool2(h);
    for (const cv of b.convs) h = relu(conv(h, cv.w, cv.b, b.o, 3));
    const side = conv(h, b.pw, b.pb, 1, 1, 1, 0), up = resize(side, H, W, false);
    for (let i = 0; i < n; i++) acc[i] += up.data[i];
  });
  const out = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) out[i * 3] = out[i * 3 + 1] = out[i * 3 + 2] = Math.round(255 / (1 + Math.exp(-acc[i] / 5)));
  return { width: W, height: H, rgb: out };
}

// ---- Depth Anything V2 Small -------------------------------------------------------------------------------------------------------
let depthNet = null;
const S = 518, P = 14, G = S / P, D = 384, HEADS = 6;      // 37 x 37 patches of 384 numbers

function layerNorm(x, rows, w, b, eps = 1e-6) {
  const out = new Float32Array(x.length);
  for (let r = 0; r < rows; r++) {
    let m = 0, v = 0;
    for (let i = 0; i < D; i++) m += x[r * D + i];
    m /= D;
    for (let i = 0; i < D; i++) { const d = x[r * D + i] - m; v += d * d; }
    const k = 1 / Math.sqrt(v / D + eps);
    for (let i = 0; i < D; i++) out[r * D + i] = (x[r * D + i] - m) * k * w[i] + b[i];
  }
  return out;
}
function linear(x, rows, w, b, out, nout, nin) {           // x [rows, nin] · w[nout, nin]ᵀ + b
  sgemm(false, true, rows, nout, nin, x, w, out);
  for (let r = 0; r < rows; r++) for (let o = 0; o < nout; o++) out[r * nout + o] += b[o];
  return out;
}
const erf = (x) => {                                       // Abramowitz-Stegun 7.1.26, error below 1.5e-7
  const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a));
};

// picture -> relative inverse depth map, grey, bright = near, same size as the picture
export function depthMap(picture, file) {
  if (!depthNet) { const g0 = weights(file); depthNet = (k) => g0('depth.' + k); }
  const g = depthNet, T = G * G + 1;
  // the picture at 518 x 518 (bilinear), scaled to 0..1 and normalised with the ImageNet mean and spread
  const src = map(3, picture.height, picture.width);
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225], n0 = picture.width * picture.height;
  for (let c = 0; c < 3; c++) for (let i = 0; i < n0; i++) src.data[c * n0 + i] = (picture.rgb[i * 3 + c] / 255 - mean[c]) / std[c];
  const img = resize(src, S, S, false);
  // patches -> tokens, with the class token in front and the position embeddings added
  const pe = conv(img, g('backbone.embeddings.patch_embeddings.projection.weight'), g('backbone.embeddings.patch_embeddings.projection.bias'), D, P, P, 0);
  let x = new Float32Array(T * D);
  const cls = g('backbone.embeddings.cls_token'), pos = g('backbone.embeddings.position_embeddings');
  for (let i = 0; i < D; i++) x[i] = cls[i] + pos[i];
  for (let t = 0; t < G * G; t++) for (let i = 0; i < D; i++) x[(t + 1) * D + i] = pe.data[i * G * G + t] + pos[(t + 1) * D + i];
  // 12 transformer layers; the outputs of layers 3, 6, 9 and 12 go on (after the final layer norm)
  const q = new Float32Array(T * D), k = new Float32Array(T * D), v = new Float32Array(T * D), att = new Float32Array(T * T);
  const ctx = new Float32Array(T * D), hd = D / HEADS, qh = new Float32Array(T * hd), kh = new Float32Array(T * hd), vh = new Float32Array(T * hd), oh = new Float32Array(T * hd);
  const tmp = new Float32Array(T * D), mid = new Float32Array(T * 4 * D), feats = [];
  for (let l = 0; l < 12; l++) {
    const L = (s) => g(`backbone.encoder.layer.${l}.${s}`);
    const h = layerNorm(x, T, L('norm1.weight'), L('norm1.bias'));
    linear(h, T, L('attention.attention.query.weight'), L('attention.attention.query.bias'), q, D, D);
    linear(h, T, L('attention.attention.key.weight'), L('attention.attention.key.bias'), k, D, D);
    linear(h, T, L('attention.attention.value.weight'), L('attention.attention.value.bias'), v, D, D);
    for (let hh = 0; hh < HEADS; hh++) {
      for (let t = 0; t < T; t++) for (let i = 0; i < hd; i++) { qh[t * hd + i] = q[t * D + hh * hd + i]; kh[t * hd + i] = k[t * D + hh * hd + i]; vh[t * hd + i] = v[t * D + hh * hd + i]; }
      sgemm(false, true, T, T, hd, qh, kh, att);
      for (let r = 0; r < T; r++) {
        let mx = -Infinity; const row = att.subarray(r * T, r * T + T);
        for (let j = 0; j < T; j++) { row[j] /= Math.sqrt(hd); if (row[j] > mx) mx = row[j]; }
        let sum = 0; for (let j = 0; j < T; j++) { row[j] = Math.exp(row[j] - mx); sum += row[j]; }
        for (let j = 0; j < T; j++) row[j] /= sum;
      }
      sgemm(false, false, T, hd, T, att, vh, oh);
      for (let t = 0; t < T; t++) for (let i = 0; i < hd; i++) ctx[t * D + hh * hd + i] = oh[t * hd + i];
    }
    linear(ctx, T, L('attention.output.dense.weight'), L('attention.output.dense.bias'), tmp, D, D);
    let ls = L('layer_scale1.lambda1');
    for (let t = 0; t < T; t++) for (let i = 0; i < D; i++) x[t * D + i] += ls[i] * tmp[t * D + i];
    const h2 = layerNorm(x, T, L('norm2.weight'), L('norm2.bias'));
    linear(h2, T, L('mlp.fc1.weight'), L('mlp.fc1.bias'), mid, 4 * D, D);
    for (let i = 0; i < mid.length; i++) mid[i] = 0.5 * mid[i] * (1 + erf(mid[i] / Math.SQRT2));
    linear(mid, T, L('mlp.fc2.weight'), L('mlp.fc2.bias'), tmp, D, 4 * D);
    ls = L('layer_scale2.lambda1');
    for (let t = 0; t < T; t++) for (let i = 0; i < D; i++) x[t * D + i] += ls[i] * tmp[t * D + i];
    if ((l + 1) % 3 === 0) feats.push(layerNorm(x, T, g('backbone.layernorm.weight'), g('backbone.layernorm.bias')));
  }
  // reassemble: drop the class token, tokens back to a 37 x 37 map, project, and resize to 148, 74, 37 and 19
  const sizes = [48, 96, 192, 384], maps = feats.map((f, i) => {
    let m = map(D, G, G);
    for (let t = 0; t < G * G; t++) for (let c = 0; c < D; c++) m.data[c * G * G + t] = f[(t + 1) * D + c];
    const R = (s) => g(`neck.reassemble_stage.layers.${i}.${s}`);
    m = conv(m, R('projection.weight'), R('projection.bias'), sizes[i], 1, 1, 0);
    if (i === 0) m = convT(m, R('resize.weight'), R('resize.bias'), 48, 4);
    else if (i === 1) m = convT(m, R('resize.weight'), R('resize.bias'), 96, 2);
    else if (i === 3) m = conv(m, R('resize.weight'), R('resize.bias'), 384, 3, 2, 1);
    return conv(m, g(`neck.convs.${i}.weight`), null, 64, 3);
  });
  // fusion, from the coarsest map up
  const unit = (z, pre) => conv(relu(conv(relu(z), g(`${pre}.convolution1.weight`), g(`${pre}.convolution1.bias`), 64, 3)), g(`${pre}.convolution2.weight`), g(`${pre}.convolution2.bias`), 64, 3);
  const rev = [...maps].reverse();
  let fused = null;
  rev.forEach((m, idx) => {
    const F = `neck.fusion_stage.layers.${idx}`;
    let h = m;
    // as transformers' DepthAnythingFeatureFusionLayer: previous + residual_layer1(this map), where a residual layer is x + unit(x)
    if (fused) { let r = fused; if (r.h !== m.h || r.w !== m.w) r = resize(r, m.h, m.w, false); h = add(r, add(m, unit(m, `${F}.residual_layer1`))); }
    h = add(h, unit(h, `${F}.residual_layer2`));
    const next = rev[idx + 1];
    h = resize(h, next ? next.h : h.h * 2, next ? next.w : h.w * 2, true);
    fused = conv(h, g(`${F}.projection.weight`), g(`${F}.projection.bias`), 64, 1, 1, 0);
  });
  // head: 64 -> 32, up to 518, 32 -> 32, ReLU, 32 -> 1, ReLU
  let d = conv(fused, g('head.conv1.weight'), g('head.conv1.bias'), 32, 3);
  d = resize(d, S, S, true);
  d = relu(conv(d, g('head.conv2.weight'), g('head.conv2.bias'), 32, 3));
  d = relu(conv(d, g('head.conv3.weight'), g('head.conv3.bias'), 1, 1, 1, 0));
  // back to the picture's size (bicubic in the original; bilinear here), then 0..255 by min and max as the original does
  const out = resize(d, picture.height, picture.width, false).data;
  let lo = Infinity, hi = -Infinity;
  for (const val of out) { if (val < lo) lo = val; if (val > hi) hi = val; }
  const rgb = new Uint8Array(out.length * 3), k2 = 255 / Math.max(hi - lo, 1e-6);
  for (let i = 0; i < out.length; i++) rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = Math.round((out[i] - lo) * k2);
  return { width: picture.width, height: picture.height, rgb };
}
