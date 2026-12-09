// CLIP's image tower (ViT-L/14 at 336 px, OpenAI weights from open_clip_model.safetensors) on the same GPU as the image
// part, to score how well a picture matches its prompt: cosine of the CLIP image and text embeddings. The text side
// reuses the image part's CLIP text tower (ImageNet.textGuidance) and adds the text projection.
//   const clip = new ClipScore(jev.net, 'models/open_clip_model.safetensors');
//   clip.score(picture512, jev.bpe.encode(prompt))   -> about 0.15-0.35; higher = closer to the prompt
import fs from 'node:fs';
import { N, GGML } from './ffi.js';
import { lin, layerNorm, attention } from './imagenet.js';
import { resizeBilinear } from './image.js';

const MEAN = [0.48145466, 0.4578275, 0.40821073], STD = [0.26862954, 0.26130258, 0.27577711];
const EOT = 49407;

export class ClipScore {
  constructor(net, path) {
    this.net = net;
    const fd = fs.openSync(path, 'r');
    try {
      const hb = Buffer.alloc(8); fs.readSync(fd, hb, 0, 8, 0);
      const hl = Number(hb.readBigUInt64LE()), hj = Buffer.alloc(hl); fs.readSync(fd, hj, 0, hl, 8);
      const H = JSON.parse(hj.toString('utf8'));
      const read = (k) => {
        const v = H[k];
        if (!v) throw new Error(`${path} lacks ${k}`);
        if (v.dtype !== 'F32') throw new Error(`${k}: expected F32`);
        const [a, b] = v.data_offsets, buf = Buffer.alloc(b - a);
        fs.readSync(fd, buf, 0, b - a, 8 + hl + a);
        return { data: new Float32Array(buf.buffer, buf.byteOffset, (b - a) / 4), shape: v.shape };
      };
      this.layers = 0;
      while (H[`visual.transformer.resblocks.${this.layers}.ln_1.weight`]) this.layers++;
      const conv = read('visual.conv1.weight'), cls = read('visual.class_embedding').data;
      this.width = conv.shape[0]; this.patch = conv.shape[2];
      this.pos = read('visual.positional_embedding');
      this.grid = Math.round(Math.sqrt(this.pos.shape[0] - 1));
      this.size = this.grid * this.patch;
      this.heads = this.width / 64;
      this.textProj = read('text_projection');                        // [text width, embed]: x @ text_projection
      const proj = read('visual.proj');                               // [width, embed]: x @ proj
      this.embed = proj.shape[1];

      // the weights on the GPU: matrices in F16, the rest in F32. The patch embedding gets one more input feature that
      // carries the class token, so one matmul makes [class; patches].
      const P = 3 * this.patch * this.patch, W = this.width;
      const pe = new Float32Array((P + 1) * W);
      for (let o = 0; o < W; o++) {
        pe.set(conv.data.subarray(o * P, o * P + P), o * (P + 1));
        pe[o * (P + 1) + P] = cls[o];
      }
      const projT = new Float32Array(W * this.embed);                 // as ggml wants it: [embed rows][width]
      for (let i = 0; i < W; i++) for (let j = 0; j < this.embed; j++) projT[j * W + i] = proj.data[i * this.embed + j];
      const list = [['patch', pe, [P + 1, W], true], ['pos', this.pos.data, [W, this.pos.shape[0]], false],
        ['proj', projT, [W, this.embed], true]];
      for (const n of ['ln_pre', 'ln_post']) for (const s of ['weight', 'bias']) list.push([`${n}.${s}`, read(`visual.${n}.${s}`).data, [W], false]);
      for (let l = 0; l < this.layers; l++) {
        const p = `visual.transformer.resblocks.${l}.`;
        for (const n of ['attn.in_proj_weight', 'attn.out_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']) {
          const t = read(p + n); list.push([`${l}.${n}`, t.data, [t.shape[1], t.shape[0]], true]);
        }
        for (const n of ['attn.in_proj_bias', 'attn.out_proj.bias', 'mlp.c_fc.bias', 'mlp.c_proj.bias', 'ln_1.weight', 'ln_1.bias', 'ln_2.weight', 'ln_2.bias'])
          list.push([`${l}.${n}`, read(p + n).data, [read(p + n).shape[0]], false]);
      }
      this.ctx = N.jn_ggml_init(Number(N.ggml_tensor_overhead()) * (list.length + 1), null, 1);
      this.t = new Map();
      for (const [name, , ne, half] of list) {
        const t = N.ggml_new_tensor_4d(this.ctx, half ? GGML.F16 : GGML.F32, ne[0], ne[1] || 1, 1, 1);
        N.ggml_set_name(t, 'clipv.' + name);
        this.t.set(name, t);
      }
      this.buf = N.ggml_backend_alloc_ctx_tensors(this.ctx, net.backend);
      if (!this.buf) throw new Error('cannot allocate the CLIP image tower');
      N.ggml_backend_buffer_set_usage(this.buf, GGML.USAGE_WEIGHTS);
      for (const [name, data, , half] of list) {
        const t = this.t.get(name);
        if (half) {
          const h = Buffer.allocUnsafe(data.length * 2);
          N.ggml_fp32_to_fp16_row(data, h, data.length);
          N.ggml_backend_tensor_set(t, h, 0, h.length);
        } else N.ggml_backend_tensor_set(t, data, 0, data.length * 4);
      }
    } finally { fs.closeSync(fd); }
  }

  // picture (any size, square works best) -> unit CLIP image embedding
  imageEmbedding(im) {
    const S = this.size, p = this.patch, g = this.grid, P = 3 * p * p, W = this.width, n = g * g + 1;
    const r = resizeBilinear(im, S, S).rgb;
    const x = new Float32Array((P + 1) * n);
    x[P] = 1;                                                         // token 0: the class token
    for (let gy = 0; gy < g; gy++)
      for (let gx = 0; gx < g; gx++) {
        const o = (1 + gy * g + gx) * (P + 1);
        for (let ch = 0; ch < 3; ch++)
          for (let ky = 0; ky < p; ky++)
            for (let kx = 0; kx < p; kx++)
              x[o + ch * p * p + ky * p + kx] = (r[((gy * p + ky) * S + gx * p + kx) * 3 + ch] / 255 - MEAN[ch]) / STD[ch];
      }
    const T = (s) => this.t.get(s);
    const e = this.net.graph((gr, c) => {
      let cur = N.ggml_add(c, N.ggml_mul_mat(c, T('patch'), gr.input(x, P + 1, n)), T('pos'));
      cur = layerNorm(c, cur, T('ln_pre.weight'), T('ln_pre.bias'), 1e-5);
      for (let l = 0; l < this.layers; l++) {
        const q = (s) => T(`${l}.${s}`);
        let y = layerNorm(c, cur, q('ln_1.weight'), q('ln_1.bias'), 1e-5);
        y = attention(c, lin(c, y, q('attn.in_proj_weight'), q('attn.in_proj_bias')), W, this.heads, null);
        cur = N.ggml_add(c, cur, lin(c, y, q('attn.out_proj.weight'), q('attn.out_proj.bias')));
        y = layerNorm(c, cur, q('ln_2.weight'), q('ln_2.bias'), 1e-5);
        y = lin(c, y, q('mlp.c_fc.weight'), q('mlp.c_fc.bias'));
        cur = N.ggml_add(c, cur, lin(c, N.ggml_gelu_quick(c, y), q('mlp.c_proj.weight'), q('mlp.c_proj.bias')));
      }
      const first = N.ggml_view_2d(c, cur, W, 1, W * 4, 0);
      return N.ggml_mul_mat(c, T('proj'), layerNorm(c, first, T('ln_post.weight'), T('ln_post.bias'), 1e-5));
    });
    return unit(e);
  }

  // CLIP token ids (77) -> unit CLIP text embedding
  textEmbedding(ids) {
    const tw = this.net.text_width, feats = this.net.textGuidance(ids);
    let at = 0;
    for (let i = 0; i < ids.length; i++) if (ids[i] === EOT) { at = i; break; }
    const e = new Float32Array(this.embed), tp = this.textProj.data;
    for (let i = 0; i < tw; i++) { const v = feats[at * tw + i]; for (let j = 0; j < this.embed; j++) e[j] += v * tp[i * this.embed + j]; }
    return unit(e);
  }

  score(im, ids, text = null) {
    const a = this.imageEmbedding(im), b = text || this.textEmbedding(ids);
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  close() {
    if (this.buf) N.ggml_backend_buffer_free(this.buf);
    if (this.ctx) N.ggml_free(this.ctx);
    this.buf = this.ctx = 0n;
  }
}

function unit(v) {
  let s = 0;
  for (const x of v) s += x * x;
  s = Math.sqrt(s) || 1;
  return Float32Array.from(v, (x) => x / s);
}
