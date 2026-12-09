// Everything of the model that is not the language model or the vision tower, described as ggml graphs from JS:
// decision-token inputs, image head, CLIP text tower, 512-px decoder, dense heads. The GPU does the math; JS only builds
// the graphs and does the small host-side steps. Reads the "image" part of the one-file GGUF.
import fs from 'node:fs';
import { N, T, GGML, readI32 } from './ffi.js';

const f = Math.fround;

function kvId(g, key) {
  const id = N.gguf_find_key(g, key);
  if (id < 0n) throw new Error('image GGUF lacks ' + key);
  return id;
}
const kvU32 = (g, k) => N.gguf_get_val_u32(g, kvId(g, k));
const kvF32 = (g, k) => N.gguf_get_val_f32(g, kvId(g, k));
function kvInts(g, k) {
  const id = kvId(g, k);
  const n = Number(N.gguf_get_arr_n(g, id));
  return n ? Array.from(readI32(N.gguf_get_arr_data(g, id), n)) : [];
}
function kvStrs(g, k) {
  const id = kvId(g, k);
  const n = Number(N.gguf_get_arr_n(g, id));
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = N.gguf_get_arr_str(g, id, i);
  return out;
}

const GRAPH_N = 16384;

class Graph {
  constructor() {
    const size = Number(N.ggml_tensor_overhead()) * GRAPH_N + Number(N.ggml_graph_overhead_custom(GRAPH_N, false));
    this.mem = Buffer.alloc(size);                        // kept alive with the graph: ggml builds its tensors in it
    this.ctx = N.jn_ggml_init(size, this.mem, 1);
    this.gf = N.ggml_new_graph_custom(this.ctx, GRAPH_N, false);
    this.inputs = [];
  }
  input(data, d0, d1 = 1, d2 = 1, d3 = 1) {
    if (data.length !== d0 * d1 * d2 * d3) throw new Error('graph input of the wrong size');
    const t = N.ggml_new_tensor_4d(this.ctx, GGML.F32, d0, d1, d2, d3);
    N.ggml_set_input(t);
    this.inputs.push([t, data instanceof Float32Array ? data : Float32Array.from(data)]);
    return t;
  }
  free() { N.ggml_free(this.ctx); }
}

export class ImageNet {
  load(path, useGpu, nThreads) {
    this.backendCpu = N.ggml_backend_init_by_type(GGML.DEV_CPU, null);
    if (!this.backendCpu) throw new Error('no CPU backend');
    N.ggml_backend_cpu_set_n_threads(this.backendCpu, nThreads);
    this.backend = 0n;
    if (useGpu) {
      this.backend = N.ggml_backend_init_by_type(GGML.DEV_GPU, null);
      if (!this.backend) this.backend = N.ggml_backend_init_by_type(GGML.DEV_IGPU, null);
    }
    const list = [];
    if (this.backend) list.push(this.backend); else this.backend = this.backendCpu;
    list.push(this.backendCpu);
    this.backendArr = new BigUint64Array(list);
    this.sched = N.ggml_backend_sched_new(this.backendArr, null, list.length, GRAPH_N, false, true);

    const metaOut = new BigUint64Array(1);
    const g = N.jn_gguf_init(path, 1, metaOut);
    if (!g) throw new Error('cannot read ' + path);
    const meta = metaOut[0];

    this.n_codes = kvU32(g, 'teveration.num_codes');
    this.code_dim = kvU32(g, 'teveration.code_dim');
    this.codebook_size = kvU32(g, 'teveration.codebook_size');
    this.head_width = kvU32(g, 'teveration.head.width');
    this.head_depth = kvU32(g, 'teveration.head.depth');
    this.head_heads = kvU32(g, 'teveration.head.heads');
    this.max_prompt_tokens = kvU32(g, 'teveration.max_prompt_tokens');
    this.mask_prob = kvF32(g, 'teveration.mask_prob');
    this.state_noise = kvF32(g, 'teveration.state_noise');
    this.t2i_head = kvInts(g, 'teveration.t2i.head');
    this.t2i_tail = kvInts(g, 'teveration.t2i.tail');
    this.src_head = kvInts(g, 'teveration.src.head');
    this.src_mid = kvInts(g, 'teveration.src.mid');
    this.src_tail = kvInts(g, 'teveration.src.tail');
    this.i2i_tasks = kvStrs(g, 'teveration.i2i.tasks');
    this.i2i_instruction = kvStrs(g, 'teveration.i2i.instruction');
    this.i2i_decoder_text = kvStrs(g, 'teveration.i2i.decoder_text');
    this.i2i_decoder_task = kvInts(g, 'teveration.i2i.decoder_task');
    this.dense_tasks = kvStrs(g, 'teveration.dense.tasks');
    this.dense_instruction = kvStrs(g, 'teveration.dense.instruction');
    this.dense_classes = kvStrs(g, 'teveration.dense.classes');
    this.dense_channels = kvInts(g, 'teveration.dense.channels');
    this.dense_input_hw = kvInts(g, 'teveration.dense.input_hw');
    this.dense_cell = kvU32(g, 'teveration.dense.cell');
    this.dense_sub = kvU32(g, 'teveration.dense.sub');
    this.clip_vocab = kvStrs(g, 'clip.vocab');
    this.clip_merges = kvStrs(g, 'clip.merges');

    const n = Number(N.gguf_get_n_tensors(g));
    this.ctxData = N.jn_ggml_init(Number(N.ggml_tensor_overhead()) * (n + 1), null, 1);
    this.tensors = new Map();
    const widen = new Array(n);
    const names = new Array(n);
    for (let i = 0; i < n; i++) {
      const name = N.gguf_get_tensor_name(g, i);
      names[i] = name;
      const m = N.ggml_get_tensor(meta, name);
      // storage-only F16: norms, biases (1-D) and position tables are widened to F32 on load
      widen[i] = T.type(m) === GGML.F16 && (N.ggml_n_dims(m) === 1 || name === 'head.pos' || name.includes('positional_embedding'));
      const t = widen[i] ? N.ggml_new_tensor(this.ctxData, GGML.F32, 4, m + 16n) : N.ggml_dup_tensor(this.ctxData, m);
      N.ggml_set_name(t, name);
      this.tensors.set(name, t);
    }
    this.buf = N.ggml_backend_alloc_ctx_tensors(this.ctxData, this.backend);
    if (!this.buf) throw new Error('cannot allocate the image weights');
    N.ggml_backend_buffer_set_usage(this.buf, GGML.USAGE_WEIGHTS);
    const fd = fs.openSync(path, 'r');
    const base = Number(N.gguf_get_data_offset(g));
    try {
      for (let i = 0; i < n; i++) {
        const t = this.tensors.get(names[i]);
        const nb = Number(N.gguf_get_tensor_size(g, i));
        const tmp = Buffer.allocUnsafe(nb);
        const got = fs.readSync(fd, tmp, 0, nb, base + Number(N.gguf_get_tensor_offset(g, i)));
        if (got !== nb) throw new Error('truncated tensor data in ' + path);
        if (widen[i]) {
          const ne = Number(N.ggml_nelements(t));
          const wide = new Float32Array(ne);
          N.ggml_fp16_to_fp32_row(tmp, wide, ne);
          N.ggml_backend_tensor_set(t, wide, 0, N.ggml_nbytes(t));
        } else {
          N.ggml_backend_tensor_set(t, tmp, 0, nb);
        }
      }
    } finally {
      fs.closeSync(fd);
    }
    N.gguf_free(g);
    N.ggml_free(meta);

    this.codebook = this.host('gen.codebook');
    this.codebook_std = this.host('gen.codebook_std');
    this.mask_emb = this.host('gen.mask_emb');
    this.z_in_w = this.host('gen.z_in.weight');
    this.z_in_b = this.host('gen.z_in.bias');
    this.z_pos = this.host('gen.z_pos');
    this.tc = this.host('gen.tc');
    this.ada = this.host('head.ada');
    this.ada_f = this.host('head.ada_f');
    this.dense_queries = this.has('gen.dense_queries') ? this.host('gen.dense_queries') : null;
    this.clip_pos = this.host('clip.positional_embedding');
    this.hidden = this.z_in_b.length;
    this.dec_width = T.ne(this.get('decoder.ln_pre.weight'), 0);
    this.text_width = T.ne(this.get('clip.ln_final.weight'), 0);
    this.dec_layers = 0;
    while (this.has(`decoder.transformer.${this.dec_layers}.ln_1.weight`)) this.dec_layers++;
    this.clip_layers = 0;
    while (this.has(`clip.transformer.resblocks.${this.clip_layers}.ln_1.weight`)) this.clip_layers++;
    this.dec_heads = this.dec_width / 64;
    this.clip_heads = this.text_width / 64;

    // the decoder's constant tokens: [class] + 1024 mask tokens, with their positions
    const cls = this.host('decoder.class_embedding'), pos = this.host('decoder.positional_embedding'), mk = this.host('decoder.mask_token');
    const W = this.dec_width, np = pos.length / W;
    this.dec_mask_tokens = new Float32Array(pos.length);
    for (let i = 0; i < np; i++)
      for (let d = 0; d < W; d++) this.dec_mask_tokens[i * W + d] = (i === 0 ? cls[d] : mk[d]) + pos[i * W + d];
    this.clipEmb = null;
  }

  free() {
    if (this.sched) N.ggml_backend_sched_free(this.sched);
    if (this.buf) N.ggml_backend_buffer_free(this.buf);
    if (this.ctxData) N.ggml_free(this.ctxData);
    if (this.backend && this.backend !== this.backendCpu) N.ggml_backend_free(this.backend);
    if (this.backendCpu) N.ggml_backend_free(this.backendCpu);
    this.sched = this.buf = this.ctxData = this.backend = this.backendCpu = 0n;
  }

  backendName() { return N.ggml_backend_name(this.backend); }
  has(name) { return this.tensors.has(name); }
  get(name) {
    const t = this.tensors.get(name);
    if (!t) throw new Error('image GGUF lacks tensor ' + name);
    return t;
  }

  // a weight as float32 on the host (any stored type)
  host(name) {
    const t = this.get(name);
    const nb = N.ggml_nbytes(t);
    const ne = Number(N.ggml_nelements(t));
    const out = new Float32Array(ne);
    const type = T.type(t);
    if (type === GGML.F32) {
      N.ggml_backend_tensor_get(t, out, 0, nb);
      return out;
    }
    const raw = Buffer.allocUnsafe(Number(nb));
    N.ggml_backend_tensor_get(t, raw, 0, nb);
    if (type === GGML.F16) N.ggml_fp16_to_fp32_row(raw, out, ne);
    else if (!N.jn_to_float(type, raw, out, ne)) throw new Error('cannot read tensor type of ' + name);
    return out;
  }

  run(g, out) {
    N.ggml_set_output(out);
    N.ggml_build_forward_expand(g.gf, out);
    N.ggml_backend_sched_reset(this.sched);
    if (!N.ggml_backend_sched_alloc_graph(this.sched, g.gf)) throw new Error('cannot allocate a compute graph');
    for (const [t, data] of g.inputs) N.ggml_backend_tensor_set(t, data, 0, N.ggml_nbytes(t));
    if (N.ggml_backend_sched_graph_compute(this.sched, g.gf) !== 0) throw new Error('graph compute failed');
    const res = new Float32Array(Number(N.ggml_nelements(out)));
    N.ggml_backend_tensor_get(out, res, 0, N.ggml_nbytes(out));
    return res;
  }

  // run a graph built by fn(g, c) and free it
  graph(fn) {
    const g = new Graph();
    try { return this.run(g, fn(g, g.ctx)); } finally { g.free(); }
  }

  // ---- generator side -----------------------------------------------------------------------------------------------------
  // input embeddings of the decision tokens [n_codes * hidden] for a random state [n_codes * code_dim] with k masked
  decisionInputs(state, k) {
    const { n_codes, hidden, code_dim, z_in_w, z_in_b, z_pos, tc } = this;
    const out = new Float32Array(n_codes * hidden);
    const tck = k * hidden;
    for (let i = 0; i < n_codes; i++) {
      const s = i * code_dim, o = i * hidden;
      for (let h = 0; h < hidden; h++) {
        const w = h * code_dim;
        let acc = z_in_b[h];
        for (let d = 0; d < code_dim; d++) acc = f(acc + f(z_in_w[w + d] * state[s + d]));
        out[o + h] = f(f(acc + z_pos[i * hidden + h]) + tc[tck + h]);
      }
    }
    return out;
  }

  // final hidden states of the decision tokens + the state -> code logits [n_codes * codebook_size]
  codeLogits(hq, state, k) {
    const W = this.head_width, depth = this.head_depth, n = this.n_codes;
    // adaLN rows of this masked share: per block [shift1, scale1, gate1, shift2, scale2, gate2], stored as (1 + scale)
    const a = new Float32Array(depth * 6 * W), af = new Float32Array(2 * W);
    for (let b = 0; b < depth; b++) {
      const src = (b * (n + 1) + k) * 6 * W;
      for (let j = 0; j < 6; j++)
        for (let d = 0; d < W; d++) a[(b * 6 + j) * W + d] = this.ada[src + j * W + d] + ((j === 1 || j === 4) ? 1 : 0);
    }
    for (let d = 0; d < W; d++) {
      af[d] = this.ada_f[k * 2 * W + d];
      af[W + d] = this.ada_f[k * 2 * W + W + d] + 1;
    }
    return this.graph((g, c) => {
      const h = g.input(hq, this.hidden, n);
      const st = g.input(state, this.code_dim, n);
      const A = g.input(a, W, depth * 6);
      const AF = g.input(af, W, 2);
      const row = (t, j) => N.ggml_view_1d(c, t, W, j * W * 4);
      const G = (s) => this.get(s);
      let x = N.ggml_add(c, lin(c, h, G('head.inp.weight'), G('head.inp.bias')), lin(c, st, G('head.zin.weight'), G('head.zin.bias')));
      x = N.ggml_add(c, x, f32(c, G('head.pos')));
      for (let b = 0; b < depth; b++) {
        const p = `head.blocks.${b}.`;
        let y = N.ggml_add(c, N.ggml_mul(c, N.ggml_norm(c, x, 1e-6), row(A, b * 6 + 1)), row(A, b * 6 + 0));
        y = attention(c, lin(c, y, G(p + 'qkv.weight'), G(p + 'qkv.bias')), W, this.head_heads, 0n);
        y = lin(c, y, G(p + 'proj.weight'), G(p + 'proj.bias'));
        x = N.ggml_add(c, x, N.ggml_mul(c, y, row(A, b * 6 + 2)));
        y = N.ggml_add(c, N.ggml_mul(c, N.ggml_norm(c, x, 1e-6), row(A, b * 6 + 4)), row(A, b * 6 + 3));
        y = lin(c, y, G(p + 'mlp.0.weight'), G(p + 'mlp.0.bias'));
        y = lin(c, N.ggml_gelu(c, y), G(p + 'mlp.2.weight'), G(p + 'mlp.2.bias'));
        x = N.ggml_add(c, x, N.ggml_mul(c, y, row(A, b * 6 + 5)));
      }
      const u = N.ggml_add(c, N.ggml_mul(c, N.ggml_norm(c, x, 1e-6), row(AF, 1)), row(AF, 0));
      const proj = lin(c, u, G('head.out.weight'), G('head.out.bias'));
      return N.ggml_add(c, lin(c, proj, G('code_head.weight'), G('code_head.bias')), lin(c, u, G('code_wide.weight'), G('code_wide.bias')));
    });
  }

  // spatial queries of dense prediction: queries + dense_q_vis(visual tokens) -> [n * hidden]
  denseInputs(vis, n) {
    if (!this.dense_queries) throw new Error('this model has no dense heads (a text-to-image-only file)');
    return this.graph((g, c) => {
      const v = g.input(vis, this.hidden, n);
      const q = g.input(this.dense_queries, this.hidden, n);
      return N.ggml_add(c, q, lin(c, v, this.get('dense_q_vis.weight'), this.get('dense_q_vis.bias')));
    });
  }

  // a task's head on the queries' final states -> { map: raw [C, gh * sub, gw * sub], channels }
  denseReadout(task, hq, gh, gw) {
    const n = gh * gw, p = this.dense_sub, w = 2 * p, pre = `dense_heads.${task}.`;
    let channels = 0;
    const o = this.graph((g, c) => {
      let y = lin(c, g.input(hq, this.hidden, n), this.get(pre + '0.weight'), this.get(pre + '0.bias'));
      y = lin(c, N.ggml_silu(c, y), this.get(pre + '2.weight'), this.get(pre + '2.bias'));
      channels = T.ne(y, 0) / (w * w);
      return y;                                                    // [n, w * w * C], feature = (wy * w + wx) * C + ch
    });
    // each query predicts a window of 2 x 2 cells centred on its own cell; overlapping windows are blended with a tent
    const C = channels, H = gh * p, Wd = gw * p, pad = p / 2;
    const tent = new Float32Array(w), num = new Float32Array(C * H * Wd), den = new Float32Array(H * Wd);
    for (let i = 0; i < w; i++) tent[i] = 1 - Math.abs(i + 0.5 - p) / p;
    for (let ly = 0; ly < gh; ly++)
      for (let lx = 0; lx < gw; lx++) {
        const q = (ly * gw + lx) * w * w * C;
        for (let wy = 0; wy < w; wy++) {
          const Y = ly * p - pad + wy;
          if (Y < 0 || Y >= H) continue;
          for (let wx = 0; wx < w; wx++) {
            const X = lx * p - pad + wx;
            if (X < 0 || X >= Wd) continue;
            const k = f(tent[wy] * tent[wx]);
            den[Y * Wd + X] += k;
            for (let ch = 0; ch < C; ch++) num[(ch * H + Y) * Wd + X] += f(k * o[q + (wy * w + wx) * C + ch]);
          }
        }
      }
    for (let ch = 0; ch < C; ch++)
      for (let i = 0; i < H * Wd; i++) num[ch * H * Wd + i] /= den[i];
    return { map: num, channels: C };
  }

  // ---- decoder side -------------------------------------------------------------------------------------------------------
  // CLIP token ids [77] -> per-token text features [77 * 768]
  textGuidance(ids) {
    const n = ids.length, W = this.text_width;
    if (!this.clipEmb) this.clipEmb = this.host('clip.token_embedding.weight');
    const x = new Float32Array(n * W), mask = new Float32Array(n * n);
    for (let i = 0; i < n; i++)
      for (let d = 0; d < W; d++) x[i * W + d] = this.clipEmb[ids[i] * W + d] + this.clip_pos[i * W + d];
    for (let q = 0; q < n; q++)
      for (let k = q + 1; k < n; k++) mask[q * n + k] = -Infinity;       // causal: a query sees keys k <= q
    return this.graph((g, c) => {
      let cur = g.input(x, W, n);
      const m = g.input(mask, n, n);
      const G = (s) => this.get(s);
      for (let l = 0; l < this.clip_layers; l++) {
        const p = `clip.transformer.resblocks.${l}.`;
        let y = layerNorm(c, cur, G(p + 'ln_1.weight'), G(p + 'ln_1.bias'), 1e-5);
        y = attention(c, lin(c, y, G(p + 'attn.in_proj_weight'), G(p + 'attn.in_proj_bias')), W, this.clip_heads, m);
        cur = N.ggml_add(c, cur, lin(c, y, G(p + 'attn.out_proj.weight'), G(p + 'attn.out_proj.bias')));
        y = layerNorm(c, cur, G(p + 'ln_2.weight'), G(p + 'ln_2.bias'), 1e-5);
        y = lin(c, y, G(p + 'mlp.c_fc.weight'), G(p + 'mlp.c_fc.bias'));
        cur = N.ggml_add(c, cur, lin(c, N.ggml_gelu_quick(c, y), G(p + 'mlp.c_proj.weight'), G(p + 'mlp.c_proj.bias')));
      }
      return layerNorm(c, cur, G('clip.ln_final.weight'), G('clip.ln_final.bias'), 1e-5);
    });
  }

  // codes + text features (+ source RGB in [0, 1], [3 * 512 * 512] channel-major, and its task id > 0)
  // -> image [3 * 512 * 512], channel-major, not clamped
  decode(codes, tg, source = null, task = 0) {
    const W = this.dec_width, nLat = this.n_codes, nTxt = tg.length / this.text_width, cd = this.code_dim;
    const nPatch = this.dec_mask_tokens.length / W - 1, grid = Math.round(Math.sqrt(nPatch));
    const size = grid * 16;
    const z = new Float32Array(nLat * cd);
    for (let i = 0; i < nLat; i++) z.set(this.codebook.subarray(codes[i] * cd, codes[i] * cd + cd), i * cd);
    const tokens = this.graph((g, c) => {
      const D = (s) => this.get('decoder.' + s);
      const lat = N.ggml_add(c, lin(c, g.input(z, cd, nLat), D('decoder_embed.weight'), D('decoder_embed.bias')),
        f32(c, D('latent_token_positional_embedding')));
      const txt = N.ggml_add(c, lin(c, g.input(tg, this.text_width, nTxt), D('text_guidance_proj.weight'), D('text_guidance_proj.bias')),
        f32(c, D('text_guidance_positional_embedding')));
      let x = N.ggml_concat(c, N.ggml_concat(c, g.input(this.dec_mask_tokens, W, nPatch + 1), lat, 1), txt, 1);
      x = layerNorm(c, x, D('ln_pre.weight'), D('ln_pre.bias'), 1e-5);
      const n = T.ne(x, 1);

      let ce = 0n;                                               // the source image as one feature per patch [W, n_patch]
      if (source) {
        const im = g.input(source, size, size, 3, 1);            // ggml: [width, height, channels, batch]
        const conv = (t, idx, s, pad) => {
          const p = `cond_in.${idx}.`;
          const b = D(p + 'bias');
          t = N.ggml_conv_2d(c, D(p + 'weight'), t, s, s, pad, pad, 1, 1);
          return N.ggml_add(c, t, N.ggml_reshape_4d(c, b, 1, 1, T.ne(b, 0), 1));
        };
        let t = N.ggml_gelu_erf(c, conv(im, 0, 2, 1));
        t = N.ggml_gelu_erf(c, conv(t, 2, 2, 1));
        t = N.ggml_gelu_erf(c, conv(t, 4, 2, 1));
        t = conv(t, 6, 2, 0);                                    // [grid, grid, W, 1]
        ce = N.ggml_cont(c, N.ggml_transpose(c, N.ggml_reshape_2d(c, t, nPatch, W)));   // [W, n_patch], raster order
        const te = this.host('decoder.cond_task.weight');
        ce = N.ggml_add(c, ce, g.input(te.slice(task * W, (task + 1) * W), W));
      }
      let gate = 0;
      for (let l = 0; l < this.dec_layers; l++) {
        const p = `transformer.${l}.`;
        const xIn = x;
        let y = layerNorm(c, x, D(p + 'ln_1.weight'), D(p + 'ln_1.bias'), 1e-5);
        y = attention(c, lin(c, y, D(p + 'attn.in_proj_weight'), D(p + 'attn.in_proj_bias')), W, this.dec_heads, 0n);
        x = N.ggml_add(c, x, lin(c, y, D(p + 'attn.out_proj.weight'), D(p + 'attn.out_proj.bias')));
        y = layerNorm(c, x, D(p + 'ln_2.weight'), D(p + 'ln_2.bias'), 1e-5);
        y = lin(c, y, D(p + 'mlp.c_fc.weight'), D(p + 'mlp.c_fc.bias'));
        x = N.ggml_add(c, x, lin(c, N.ggml_gelu_erf(c, y), D(p + 'mlp.c_proj.weight'), D(p + 'mlp.c_proj.bias')));
        if (source && (l + 1) % 4 === 0) {
          // gated branch: part of every patch token is replaced by the source feature of its patch
          const q = `cond_gates.${gate++}.`;
          const patches = (t) => N.ggml_cont(c, N.ggml_view_2d(c, t, W, nPatch, T.nb(t, 1), T.nb(t, 1)));
          const xp = patches(x);
          const sx = N.ggml_sigmoid(c, lin(c, patches(xIn), D(q + 'gx.weight'), D(q + 'gx.bias')));
          const sc = N.ggml_sigmoid(c, lin(c, ce, D(q + 'gc.weight'), D(q + 'gc.bias')));
          const hq = N.ggml_add(c, N.ggml_sub(c, xp, N.ggml_mul(c, xp, sx)), N.ggml_mul(c, lin(c, ce, D(q + 'proj.weight'), D(q + 'proj.bias')), sc));
          const first = N.ggml_cont(c, N.ggml_view_2d(c, x, W, 1, T.nb(x, 1), 0));
          const rest = N.ggml_cont(c, N.ggml_view_2d(c, x, W, n - 1 - nPatch, T.nb(x, 1), (1 + nPatch) * T.nb(x, 1)));
          x = N.ggml_concat(c, N.ggml_concat(c, first, hq, 1), rest, 1);
        }
      }
      let out = N.ggml_cont(c, N.ggml_view_2d(c, x, W, nPatch, T.nb(x, 1), T.nb(x, 1)));
      out = layerNorm(c, out, D('ln_post.weight'), D('ln_post.bias'), 1e-5);
      return lin(c, out, D('ffn.0.weight'), D('ffn.0.bias'));     // [n_patch, 16 * 16 * 3]
    });
    // patches to pixels: feature = (py * 16 + px) * 3 + channel
    const img = new Float32Array(3 * size * size);
    for (let gy = 0; gy < grid; gy++)
      for (let gx = 0; gx < grid; gx++) {
        const t = (gy * grid + gx) * 768;
        for (let py = 0; py < 16; py++)
          for (let px = 0; px < 16; px++)
            for (let ch = 0; ch < 3; ch++)
              img[(ch * size + gy * 16 + py) * size + gx * 16 + px] = tokens[t + (py * 16 + px) * 3 + ch];
      }
    // the final 3 x 3 convolution over the three channels
    const cw = this.host('decoder.conv_out.weight'), cb = this.host('decoder.conv_out.bias');
    const out = new Float32Array(3 * size * size);
    for (let o = 0; o < 3; o++)
      for (let y = 0; y < size; y++)
        for (let x = 0; x < size; x++) {
          let acc = cb[o];
          for (let i = 0; i < 3; i++)
            for (let ky = 0; ky < 3; ky++) {
              const yy = y + ky - 1;
              if (yy < 0 || yy >= size) continue;
              for (let kx = 0; kx < 3; kx++) {
                const xx = x + kx - 1;
                if (xx < 0 || xx >= size) continue;
                acc = f(acc + f(cw[((o * 3 + i) * 3 + ky) * 3 + kx] * img[(i * size + yy) * size + xx]));
              }
            }
          out[(o * size + y) * size + x] = acc;
        }
    return out;
  }
}

// ---- graph pieces -------------------------------------------------------------------------------------------------------------
// position tables may be stored in F16 (or quantized): the add wants both operands in F32
const f32 = (c, t) => (T.type(t) === GGML.F32 ? t : N.ggml_cast(c, t, GGML.F32));

export function lin(c, x, w, b) {
  const y = N.ggml_mul_mat(c, w, x);
  return b ? N.ggml_add(c, y, b) : y;
}

export function layerNorm(c, x, w, b, eps) {
  x = N.ggml_norm(c, x, eps);
  if (w) x = N.ggml_mul(c, x, w);
  if (b) x = N.ggml_add(c, x, b);
  return x;
}

// self-attention from a packed projection qkv [3 d, n] (q, k, v stacked along the features, heads major inside each)
export function attention(c, qkv, d, heads, mask) {
  const n = T.ne(qkv, 1), hd = d / heads, nb1 = T.nb(qkv, 1);
  const part = (k) => N.ggml_reshape_3d(c, N.ggml_cont(c, N.ggml_view_2d(c, qkv, d, n, nb1, k * d * 4)), hd, heads, n);
  const q = N.ggml_permute(c, part(0), 0, 2, 1, 3);                         // [hd, n, heads]
  const k = N.ggml_permute(c, part(1), 0, 2, 1, 3);
  const v = N.ggml_cont(c, N.ggml_permute(c, part(2), 1, 2, 0, 3));         // [n, hd, heads]
  let kq = N.ggml_mul_mat(c, k, q);                                         // [n_k, n_q, heads]
  kq = N.ggml_soft_max_ext(c, kq, mask, 1 / Math.sqrt(hd), 0);
  const kqv = N.ggml_mul_mat(c, v, kq);                                     // [hd, n_q, heads]
  return N.ggml_cont_2d(c, N.ggml_permute(c, kqv, 0, 2, 1, 3), d, n);
}
