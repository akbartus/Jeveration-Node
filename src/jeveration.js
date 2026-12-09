// Jeveration in Node: the whole model behind four calls. One forward pass of the backbone per picture (three for dense).
//
//   const jev = new Jeveration({ model: 'models/Jeveration-8bit.gguf' });
//   const img = jev.textToImage('A lighthouse on a rocky cliff.', 0);       // { width, height, rgb }
//   const out = jev.imageToImage(picture, 'ghibli', '', 0);
//   const plain = jev.textToImage('A man jumps into a pool.', 0, { rounds: 0 });    // the single pass only
//   const maps = jev.densePredict(picture);                                  // { seg, depth, normal, classes }
//   jev.close();
import os from 'node:os';
import { N } from './ffi.js';
import { ImageNet } from './imagenet.js';
import { Backbone } from './backbone.js';
import { ClipBpe } from './clip_bpe.js';
import { Rng } from './rng.js';
import { ClipScore } from './clip_score.js';
import { toImage, toPlanes, interp, resizeBilinear, centerSquare, toGray } from './image.js';

const now = () => performance.now();

// correction rounds after the single pass (see refine); 0 = the model exactly as published
export const DEFAULT_ROUNDS = 2;
// randomness of the codes refilled in those rounds: 0.6 gave cleaner hands, faces and water than 1 (README)
export const DEFAULT_TEMPERATURE = 0.6;

// The chat pieces around a prompt or a picture, as text. Teveration's file stores them as token ids of its own renumbered
// vocabulary; with another backbone file they are tokenized again with that file's vocabulary (checked: same ids for
// Teveration's file).
const CHAT_TAIL = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n';
const CHAT = {
  t2i_head: '<|im_start|>user\nGenerate an image: ', t2i_tail: CHAT_TAIL,
  src_head: '<|im_start|>user\n<|vision_start|>', src_mid: '<|vision_end|>', src_tail: CHAT_TAIL,
};

const PAINTER = `You are a friendly assistant that can also draw. Answer questions and talk normally, in short plain text.
When the user asks for a picture, drawing, photo, image or illustration of something, or asks to change the last picture, do not describe what you will do: reply with exactly one line in this form and nothing else:
IMAGE: <what the user asked for, in the user's own words>
Copy the user's description of the picture word for word and only drop the asking part ("can you draw", "show me a picture of"). Do not add a style, a mood, lighting or an action the user did not say, and do not turn a picture into an illustration: plain short descriptions draw best.
Examples: "can you show me a picture of a puppy in his house" -> IMAGE: a puppy in his house
"draw a red fox in the snow, watercolor" -> IMAGE: a red fox in the snow, watercolor
For a change to the last picture ("make it night"), write the last description with only that change: IMAGE: a puppy in his house at night`;

export class Jeveration {
  // model: one file with every part (e.g. models/Jeveration-8bit.gguf): backbone, adapter, image part, vision
  // backbone: optional plain GGUF of Qwen3.5-4B with Jeveration's LoRA merged in (e.g. Meshwa/Jeveration-GGUF, F16 or Q8_0)
  // adapter: with a plain Qwen3.5-4B as `backbone` (bin/lora-merge.js --to 0): Jeveration's LoRA as an adapter GGUF
  //   On for pictures, off for chat(): this is what lets the model talk.
  // mmproj: optional plain vision tower GGUF (e.g. ggml-org/Qwen3.5-4B-GGUF mmproj BF16)
  // image: optional plain image part GGUF (e.g. full precision)
  // clip: optional open_clip_model.safetensors (OpenAI ViT-L/14-336): its image tower scores pictures in bestOf
  constructor({ model, backbone = null, adapter = null, mmproj = null, image = null, clip = null, gpu = true, threads = 0, verbose = false } = {}) {
    if (!model && !(image && backbone)) throw new Error('pass { model: path to Jeveration-8bit.gguf } or { image, backbone, adapter, mmproj }');
    this.modelPath = model;
    // one file whose backbone is the plain Qwen3.5-4B with the LoRA as its adapter part: it can talk
    const plainOne = !backbone && !!model && this.#hasKey('single.chat');
    this.clipPath = clip; this.clip = null; this.adapterPath = backbone ? adapter : plainOne ? model : null;
    this.threads = threads > 0 ? threads : Math.max(1, Math.floor(os.availableParallelism() / 2));
    this.timing = process.env.JEVERATION_TIMING === '1';
    if (!verbose) N.jn_quiet_logs();
    N.llama_backend_init();
    const t0 = now();

    // every loader reads its own part of the one file (gguf_set_part, native/patches/0002)
    this.net = new ImageNet();
    N.gguf_set_part(image ? '' : 'image');
    try { this.net.load(image || model, gpu, this.threads); } finally { N.gguf_set_part(''); }
    this.bpe = new ClipBpe(this.net.clip_vocab, this.net.clip_merges);
    this.bb = new Backbone();
    this.bb.load(backbone || model, gpu ? -1 : 0, this.threads, { separate: !!backbone, adapter: backbone ? adapter : null });
    if (this.bb.n_embd !== this.net.hidden) throw new Error('the backbone and the image part do not belong together');
    if (backbone || plainOne) for (const [k, text] of Object.entries(CHAT)) this.net[k] = this.bb.tokenize(text, true);
    this.files = { image: image || model, backbone: backbone || model, mmproj: mmproj || (model && this.#hasPart('mmproj') ? model : null) };

    // a text-to-image-only file has no vision part
    this.vision = 0n;
    if (this.files.mmproj) {
      N.gguf_set_part(mmproj ? '' : 'mmproj');
      try { this.vision = N.jn_clip_init(this.files.mmproj, gpu && process.env.JEVERATION_VISION_CPU !== '1' ? 1 : 0, 432, process.env.JEVERATION_FLASH_ATTN === '1' ? 1 : 0); }
      finally { N.gguf_set_part(''); }
      if (!this.vision) throw new Error('cannot load the vision tower');
      if (N.jn_clip_n_embd(this.vision) !== this.net.hidden) throw new Error('the vision tower does not belong to this backbone');
    }
    this.loadMs = now() - t0;
    this.device = this.net.backendName();
  }

  #hasPart(part) { return this.#hasKey(`single.${part}.offset`); }

  #hasKey(key) {
    N.gguf_set_part('');
    const g = N.jn_gguf_init(this.modelPath, 1, null);
    if (!g) return false;
    const ok = N.gguf_find_key(g, key) >= 0n;
    N.gguf_free(g);
    return ok;
  }

  // ---- talking -------------------------------------------------------------------------------------------------------------
  // The backbone as the language model it was before the LoRA: needs { backbone: plain Qwen3.5-4B, adapter }. A backbone
  // with the LoRA merged in cannot talk, and neither can Teveration's ternary one with its adapter off (tried: noise).
  get canChat() { return !!this.bb.lora && !!this.adapterPath; }

  // messages: [{ role: 'system' | 'user' | 'assistant', content }] -> the assistant's next message
  chat(messages, seed = 0, opts = {}) {
    if (!this.canChat) throw new Error('this build cannot talk: it needs the plain backbone and the LoRA adapter (see README)');
    const text = messages.map((m) => `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`).join('') + '<|im_start|>assistant\n<think>\n\n</think>\n\n';
    this.bb.setLora(0);
    try { return this.bb.generate(this.bb.tokenize(text, true), new Rng(seed), opts).trim(); }
    finally { this.bb.setLora(1); }
  }

  // One turn of a conversation in which asking for a picture draws it: the language model answers, and when its answer
  // is a picture order ("IMAGE: description") the description is drawn. history: [{ role, content }], the assistant's
  // earlier picture turns as "IMAGE: description". -> { text } or { prompt, image, seed }
  converse(history, seed = 0, { draw = (prompt, s) => this.textToImage(prompt, s), ...opts } = {}) {
    const reply = this.chat([{ role: 'system', content: PAINTER }, ...history], seed, { temperature: 0.3, ...opts });
    const m = /(?:^|\n)\s*\**IMAGE\**\s*:\s*\**\s*([^\n]+)/i.exec(reply);       // the first order only (asked for several, it may repeat it)
    if (!m) return { text: reply };
    const prompt = m[1].replace(/\s+/g, ' ').replace(/^["'*\s]+|["'*\s]+$/g, '');
    return { prompt, image: draw(prompt, seed), seed };
  }

  // ---- image to text ---------------------------------------------------------------------------------------------------------
  // The plain language model looks at a picture (centre-cropped to 512 x 512) and answers a question about it (LoRA off).
  describe(picture, question = 'Describe this picture.', seed = 0, opts = {}) {
    return this.#withPicture(picture, question, (prefix, last) => this.bb.generateAfter(prefix, last + 1, new Rng(seed), { temperature: 0, ...opts }).trim());
  }

  // How sure the plain model is that the answer to a yes/no question about the picture is yes: P(yes) / (P(yes) + P(no))
  // over the first answer token
  yesProbability(picture, question) {
    if (!this.yesNo) this.yesNo = [['Yes', 'yes', ' Yes'], ['No', 'no', ' No']].map((ws) => [...new Set(ws.map((w) => this.bb.tokenize(w, false)[0]))]);
    return this.#withPicture(picture, question + ' Answer yes or no.', (prefix) => {
      const l = this.bb.prefixLogits(prefix), mx = Math.max(...this.yesNo.flat().map((t) => l[t]));
      const [y, n] = this.yesNo.map((ts) => ts.reduce((a, t) => a + Math.exp(l[t] - mx), 0));
      return y / (y + n);
    });
  }

  #withPicture(picture, question, fn) {
    if (!this.canChat) throw new Error('this build cannot talk: it needs the plain backbone and the LoRA adapter (see README)');
    if (!this.vision) throw new Error('reading pictures needs the vision tower (mmproj)');
    const { vis, gh, gw } = this.visionTokens(centerSquare(picture, 512));
    const { prefix, last } = this.#imagePrefix(vis, gh, gw, this.bb.tokenize(question, true));
    this.bb.setLora(0);
    try { return fn(prefix, last); }
    finally { N.llama_set_embeddings(this.bb.ctx, true); this.bb.setLora(1); }
  }

  close() {
    if (this.vision) N.jn_clip_free(this.vision);
    this.vision = 0n;
    this.clip?.close();
    this.clip = null;
    this.bb?.free();
    this.net?.free();
  }

  // ---- random draws -----------------------------------------------------------------------------------------------------------
  // the random state of one picture: [n_codes * code_dim] and how many positions are masked
  sampleState(rng) {
    const { n_codes: n, code_dim: d, mask_prob, state_noise, mask_emb, codebook_std, codebook_size } = this.net;
    const masked = new Uint8Array(n), code = new Array(n);
    let k = 0;
    for (let i = 0; i < n; i++) k += (masked[i] = rng.uniform() < mask_prob ? 1 : 0);
    for (let i = 0; i < n; i++) code[i] = Number(rng.next() % BigInt(codebook_size));
    const state = new Float32Array(n * d);
    const f = Math.fround, noise = f(state_noise), keep = f(Math.sqrt(f(1 - f(noise * noise))));
    for (let i = 0; i < n; i++) {
      const src = masked[i] ? 0 : code[i] * d, table = masked[i] ? mask_emb : codebook_std;
      // keep * src + noise * z, the first product fused into the add as the C++ build compiles it: same bits, same codes
      for (let j = 0; j < d; j++) state[i * d + j] = f(keep * table[src + j] + f(noise * f(rng.normal())));
    }
    return { state, k };
  }

  // one code per position from the logits [n_codes * codebook_size]
  // temperature < 1 samples less randomly (1 = the model's own distribution, bit for bit)
  sampleCodes(logits, rng, temperature = 1) {
    const n = this.net.n_codes, K = this.net.codebook_size;
    if (temperature !== 1) logits = logits.map((v) => v / temperature);
    const draw = new Float64Array(n);
    for (let i = 0; i < n; i++) draw[i] = rng.uniform();
    const codes = new Int32Array(n), p = new Float64Array(K);
    for (let i = 0; i < n; i++) {
      const o = i * K;
      let mx = -Infinity;
      for (let k = 0; k < K; k++) if (logits[o + k] > mx) mx = logits[o + k];
      let sum = 0;
      for (let k = 0; k < K; k++) sum += (p[k] = Math.exp(logits[o + k] - mx));
      const target = draw[i] * sum;
      let acc = 0, pick = K - 1;
      for (let k = 0; k < K; k++) {
        acc += p[k];
        if (acc >= target) { pick = k; break; }
      }
      codes[i] = pick;
    }
    return codes;
  }

  // log probability of each chosen code under its logits
  codeConfidence(logits, codes) {
    const n = this.net.n_codes, K = this.net.codebook_size, conf = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const o = i * K;
      let mx = -Infinity, sum = 0;
      for (let k = 0; k < K; k++) if (logits[o + k] > mx) mx = logits[o + k];
      for (let k = 0; k < K; k++) sum += Math.exp(logits[o + k] - mx);
      conf[i] = logits[o + codes[i]] - mx - Math.log(sum);
    }
    return conf;
  }

  // a random state holding the given codes, with mask embeddings where masked[i] (same recipe as sampleState)
  stateFor(codes, masked, rng) {
    const { n_codes: n, code_dim: d, state_noise, mask_emb, codebook_std } = this.net;
    const state = new Float32Array(n * d), f = Math.fround, noise = f(state_noise), keep = f(Math.sqrt(f(1 - f(noise * noise))));
    let k = 0;
    for (let i = 0; i < n; i++) {
      k += masked[i];
      const table = masked[i] ? mask_emb : codebook_std, src = masked[i] ? 0 : codes[i] * d;
      for (let j = 0; j < d; j++) state[i * d + j] = f(keep * table[src + j] + f(noise * f(rng.normal())));
    }
    return { state, k };
  }

  // Correction rounds, the step the paper uses only in training (Sec. 3.3), done at run time: the least confident half of
  // the codes is masked again and refilled over `rounds` passes, fixing the most confident new codes first (cosine
  // schedule, as in MaskGIT). Each round is one more backbone pass. logitsOf(state, k) -> logits.
  // temperature: randomness of the refilled codes; guidance > 1 with uncondOf(state, k): classifier-free guidance in the
  // rounds (the paper's training-time correction uses 3), one more pass per round
  // Returns { codes, conf }: conf = log probability of each final code when it was chosen.
  refine(codes, logits, logitsOf, rounds, rng, { temperature = 1, guidance = 1, uncondOf = null } = {}) {
    const n = this.net.n_codes;
    const conf = this.codeConfidence(logits, codes);
    if (!(rounds > 0)) return { codes, conf };
    const masked = new Uint8Array(n);
    [...conf.keys()].sort((a, b) => conf[a] - conf[b]).slice(0, n >> 1).forEach((i) => (masked[i] = 1));
    return this.fill(codes, masked, conf, logitsOf, rounds, rng, { temperature, guidance, uncondOf });
  }

  // refill the masked codes over `rounds` passes, the most confident new codes first (cosine schedule)
  fill(codes, masked, conf, logitsOf, rounds, rng, { temperature = 1, guidance = 1, uncondOf = null } = {}) {
    codes = Int32Array.from(codes); masked = Uint8Array.from(masked); conf = Float64Array.from(conf);
    const total = masked.reduce((a, b) => a + b, 0);
    rounds = Math.max(1, rounds);
    for (let r = 1; r <= rounds && total; r++) {
      const { state, k } = this.stateFor(codes, masked, rng);
      let lg = logitsOf(state, k);
      if (guidance !== 1 && uncondOf) {
        const lu = uncondOf(state, k);
        lg = lg.map((v, i) => lu[i] + guidance * (v - lu[i]));
      }
      const drawn = this.sampleCodes(lg, rng, temperature), c = this.codeConfidence(lg, drawn);
      const open = [...masked.keys()].filter((i) => masked[i]).sort((a, b) => c[b] - c[a]);
      const left = r === rounds ? 0 : Math.floor(total * Math.cos((Math.PI / 2) * (r / rounds)));
      for (const i of open.slice(0, Math.max(1, open.length - left))) { codes[i] = drawn[i]; conf[i] = c[i]; masked[i] = 0; }
    }
    return { codes, conf };
  }

  // How sure the model is of a finished picture, as its own judge (the paper's masked model judges pictures the same
  // way): half of the codes are hidden, the model predicts them from the rest, and the mean log probability of the
  // actual codes is taken, then the same for the other half. Two backbone passes. Higher = more consistent picture.
  judge(codes, logitsOf) {
    const c = this.codeScores(codes, logitsOf);
    return c.reduce((a, b) => a + b, 0) / c.length;
  }

  // per code: log probability of the actual code when it is hidden and predicted from the other half (two passes)
  codeScores(codes, logitsOf) {
    const n = this.net.n_codes, rng = new Rng(12345), order = [...Array(n).keys()], out = new Float64Array(n);
    for (let i = n - 1; i > 0; i--) { const j = Number(rng.next() % BigInt(i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    for (const part of [order.slice(0, n >> 1), order.slice(n >> 1)]) {
      const masked = new Uint8Array(n);
      for (const i of part) masked[i] = 1;
      const { state, k } = this.stateFor(codes, masked, rng);
      const c = this.codeConfidence(logitsOf(state, k), codes);
      for (const i of part) out[i] = c[i];
    }
    return out;
  }

  // ---- text to image ------------------------------------------------------------------------------------------------------
  t2iTokens(prompt) {
    let p = this.bb.tokenize(prompt);
    if (p.length > this.net.max_prompt_tokens) p = p.slice(0, this.net.max_prompt_tokens);
    return [...this.net.t2i_head, ...p, ...this.net.t2i_tail];
  }

  decodeCodes(codes, text, source = null, task = 0) {
    const tg = this.net.textGuidance(this.bpe.encode(text));
    return toImage(this.net.decode(codes, tg, source ? toPlanes(source, 1 / 255) : null, task), 512);
  }

  // rounds: correction rounds after the single pass (0 = the model as published; about 0.17 s more each on a Mac)
  textToImage(prompt, seed = 0, { returnCodes = false, rounds = DEFAULT_ROUNDS, temperature = DEFAULT_TEMPERATURE, guidance = 1 } = {}) {
    const rng = new Rng(seed);
    const { state, k } = this.sampleState(rng);
    const tokens = this.t2iTokens(prompt), n = tokens.length;
    const t0 = now();
    const din = this.net.decisionInputs(state, k);
    const t1 = now();
    const hq = this.bb.forward([{ tokens, pos: Backbone.textPos(0, n) }], din, Backbone.textPos(n, this.net.n_codes));
    const t2 = now();
    const logits = this.net.codeLogits(hq, state, k);
    const t3 = now();
    let codes = this.sampleCodes(logits, rng);
    const pass = (tk) => (st, kk) => this.net.codeLogits(
      this.bb.forward([{ tokens: tk, pos: Backbone.textPos(0, tk.length) }], this.net.decisionInputs(st, kk), Backbone.textPos(tk.length, this.net.n_codes)), st, kk);
    const done = this.refine(codes, logits, pass(tokens), rounds, rng,
      { temperature, guidance, uncondOf: pass([...this.net.t2i_head, ...this.net.t2i_tail]) });
    codes = done.codes;
    const t4 = now();
    const image = this.decodeCodes(codes, prompt);
    if (this.timing) console.error(`timing t2i tokens ${n}: inputs ${(t1 - t0).toFixed(1)} ms, backbone ${(t2 - t1).toFixed(1)} ms, head ${(t3 - t2).toFixed(1)} ms, sample ${(t4 - t3).toFixed(1)} ms, decode ${(now() - t4).toFixed(1)} ms`);
    if (!returnCodes) return image;
    let s = 0;
    for (const v of done.conf) s += v;
    return { image, codes, confidence: s / codes.length, judge: () => this.judge(codes, pass(tokens)) };
  }

  // Best of n: makes the pictures of seeds seed .. seed + n - 1 and keeps the one ranked best by the model's own judge
  // (consistency, see judge) plus, when the CLIP file was given, CLIP's match with the prompt (rank sum). About 0.4 s
  // more per picture than textToImage. Returns { image, seed, scores: [{ seed, judge, clip }] }.
  bestOf(prompt, seed = 0, n = 4, opts = {}) {
    if (this.clipPath && !this.clip) this.clip = new ClipScore(this.net, this.clipPath);
    const text = this.clip ? this.clip.textEmbedding(this.bpe.encode(prompt)) : null, all = [];
    for (let i = 0; i < n; i++) {
      const r = this.textToImage(prompt, seed + i, { ...opts, returnCodes: true });
      all.push({ seed: seed + i, image: r.image, judge: r.judge(), clip: text ? this.clip.score(r.image, null, text) : null });
    }
    const rank = (k) => { const o = [...all.keys()].sort((a, b) => all[b][k] - all[a][k]); o.forEach((i, r) => (all[i].rank = (all[i].rank || 0) + r)); };
    rank('judge');
    if (text) rank('clip');
    const best = all.reduce((a, b) => (b.rank < a.rank || (b.rank === a.rank && b.judge > a.judge) ? b : a));
    return { image: best.image, seed: best.seed, scores: all.map(({ seed: s, judge, clip }) => ({ seed: s, judge, clip })) };
  }

  // ---- vision -------------------------------------------------------------------------------------------------------------------
  visionTokens(im) {
    if (!this.vision) throw new Error('this file is text-to-image only (it has no vision tower): image-to-image and dense prediction need a file with the vision part (mmproj)');
    const buf = new Float32Array(im.width * im.height * 3);
    for (let i = 0; i < buf.length; i++) buf[i] = im.rgb[i] / 127.5 - 1;
    const grid = new Int32Array(3);
    N.jn_clip_grid(this.vision, im.width, im.height, grid);
    const [gw, gh, total] = grid;
    if (total !== gh * gw) throw new Error('unexpected number of visual tokens');
    const out = new Float32Array(total * this.net.hidden);
    if (!N.jn_clip_encode(this.vision, this.threads, buf, im.width, im.height, out, out.length)) throw new Error('the vision tower failed');
    return { vis: out, gh, gw };
  }

  // the prefix of a request with a picture: [chat head] [visual tokens] [end of vision] instruction [chat tail]
  #imagePrefix(vis, gh, gw, instr) {
    const net = this.net, s = net.src_head.length;
    const head = { tokens: net.src_head, pos: Backbone.textPos(0, s) };
    const pos = new Int32Array(gh * gw * 3);
    for (let r = 0; r < gh; r++)
      for (let c = 0; c < gw; c++) {
        const o = (r * gw + c) * 3;
        pos[o] = s; pos[o + 1] = s + r; pos[o + 2] = s + c;
      }
    const img = { embd: vis, pos };
    const tokens = [...net.src_mid, ...instr, ...net.src_tail];
    const after = s + Math.max(gh, gw);
    const rest = { tokens, pos: Backbone.textPos(after, tokens.length) };
    return { prefix: [head, img, rest], last: after + tokens.length - 1 };
  }

  // ---- image to image -------------------------------------------------------------------------------------------------------
  get tasks() { return this.net.i2i_tasks; }

  // source: any size (centre-cropped to 512 x 512); task: hed, depth, colorize, anime, ghibli, watercolor; caption for hed / depth
  imageToImage(sourceIn, task, caption = '', seed = 0, { rounds = DEFAULT_ROUNDS, temperature = DEFAULT_TEMPERATURE } = {}) {
    const net = this.net, ti = net.i2i_tasks.indexOf(task);
    if (ti < 0) throw new Error(`unknown image-to-image task ${task} (tasks: ${net.i2i_tasks.join(', ')})`);
    let source = centerSquare(sourceIn, 512);
    if (task === 'colorize') source = toGray(source);
    const rng = new Rng(seed);
    const { state, k } = this.sampleState(rng);
    const { vis, gh, gw } = this.visionTokens(source);
    let instr = this.bb.tokenize(withCaption(net.i2i_instruction[ti], caption));
    if (instr.length > net.max_prompt_tokens) instr = instr.slice(0, net.max_prompt_tokens);
    const { prefix, last } = this.#imagePrefix(vis, gh, gw, instr);
    const hq = this.bb.forward(prefix, net.decisionInputs(state, k), Backbone.textPos(last + 1, net.n_codes));
    const logits = net.codeLogits(hq, state, k);
    let codes = this.sampleCodes(logits, rng);
    codes = this.refine(codes, logits, (st, kk) => net.codeLogits(
      this.bb.forward(prefix, net.decisionInputs(st, kk), Backbone.textPos(last + 1, net.n_codes)), st, kk), rounds, rng, { temperature }).codes;
    return this.decodeCodes(codes, withCaption(net.i2i_decoder_text[ti], caption), source, net.i2i_decoder_task[ti]);
  }

  // ---- checks against a reference: logits for a given random state ------------------------------------------------------------
  // t2i: tokens = the whole chat sequence; i2i: source picture (512 x 512) and the full instruction
  logitsFor({ tokens = null, source = null, instruction = '' }, state, k) {
    const net = this.net;
    if (tokens) {
      const n = tokens.length;
      const hq = this.bb.forward([{ tokens, pos: Backbone.textPos(0, n) }], net.decisionInputs(state, k), Backbone.textPos(n, net.n_codes));
      return net.codeLogits(hq, state, k);
    }
    const { vis, gh, gw } = this.visionTokens(source);
    let instr = this.bb.tokenize(instruction);
    if (instr.length > net.max_prompt_tokens) instr = instr.slice(0, net.max_prompt_tokens);
    const { prefix, last } = this.#imagePrefix(vis, gh, gw, instr);
    const hq = this.bb.forward(prefix, net.decisionInputs(state, k), Backbone.textPos(last + 1, net.n_codes));
    return net.codeLogits(hq, state, k);
  }

  // ---- dense prediction -----------------------------------------------------------------------------------------------------
  // segmentation, depth (metres) and surface normals of a picture of any size, at that size
  densePredict(picture) {
    const net = this.net, H = picture.height, W = picture.width;
    const x = resizeBilinear(picture, net.dense_input_hw[1], net.dense_input_hw[0]);
    const { vis, gh, gw } = this.visionTokens(x);
    const n = gh * gw, s = net.src_head.length;
    const queries = net.denseInputs(vis, n);
    const res = { width: W, height: H, classes: net.dense_classes, seg: null, depth: null, normal: null };
    const px = H * W;
    for (let t = 0; t < net.dense_tasks.length; t++) {
      const { prefix, last } = this.#imagePrefix(vis, gh, gw, this.bb.tokenize(net.dense_instruction[t]));
      const pos = new Int32Array(n * 3);                  // the queries share one time step and sit on the picture's grid
      for (let r = 0; r < gh; r++)
        for (let c = 0; c < gw; c++) {
          const o = (r * gw + c) * 3;
          pos[o] = last + 1; pos[o + 1] = s + r; pos[o + 2] = s + c;
        }
      const hq = this.bb.forward(prefix, queries, pos);
      const { map, channels: C } = net.denseReadout(net.dense_tasks[t], hq, gh, gw);
      const full = interp(map, C, gh * net.dense_sub, gw * net.dense_sub, H, W);
      const task = net.dense_tasks[t];
      if (task === 'seg') {
        res.seg = new Uint8Array(px);
        for (let i = 0; i < px; i++) {
          let best = 0;
          for (let c = 1; c < C; c++) if (full[c * px + i] > full[best * px + i]) best = c;
          res.seg[i] = best;
        }
      } else if (task === 'depth') {
        res.depth = new Float32Array(px);
        for (let i = 0; i < px; i++) res.depth[i] = Math.exp(Math.min(5, Math.max(-5, full[i])));
      } else {
        res.normal = new Float32Array(px * 3);
        for (let i = 0; i < px; i++) {
          const a = full[i], b = full[px + i], c = full[2 * px + i];
          const len = Math.max(1e-12, Math.sqrt(a * a + b * b + c * c));
          res.normal[i * 3] = a / len; res.normal[i * 3 + 1] = b / len; res.normal[i * 3 + 2] = c / len;
        }
      }
    }
    return res;
  }
}

function withCaption(text, caption) {
  const p = text.indexOf('{cap}');
  return p < 0 ? text : text.slice(0, p) + caption + text.slice(p + 5);
}
