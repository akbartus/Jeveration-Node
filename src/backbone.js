// The language model (ternary Qwen3.5-4B + LoRA) through llama.cpp's C API. One forward pass per picture: the prefix (prompt
// tokens, or chat head + visual tokens + instruction) with causal attention, then the decision tokens as one physical batch
// without the causal mask, so each sees the prefix and all the others. The output is their final hidden states.
import { N, readF32 } from './ffi.js';

const N_CTX = 4096;        // pictures need about 600; the rest is room for a conversation

export class Backbone {
  // separate: a plain llama.cpp GGUF of the backbone: with the LoRA already merged in (no adapter: pictures only), or the
  // plain Qwen3.5-4B with `adapter`, the LoRA as a llama.cpp adapter GGUF (pictures with it on, talking with it off)
  load(modelPath, nGpuLayers, nThreads, { separate = false, adapter = null } = {}) {
    N.gguf_set_part(separate ? '' : 'backbone');
    this.model = N.jn_model_load(modelPath, nGpuLayers < 0 ? 999 : nGpuLayers);
    N.gguf_set_part('');
    if (!this.model) throw new Error('cannot load the backbone from ' + modelPath);
    this.n_embd = N.llama_model_n_embd(this.model);
    // n_ctx: prompt (at most 128 tokens + template) or image prefix + 128 / 432 decision tokens; the decision block must be
    // one physical batch (n_ubatch 512). Plain attention, not flash attention (same choice as the C++ engine).
    const flash = process.env.JEVERATION_FLASH_ATTN === '1' ? 1 : 0;
    this.ctx = N.jn_context_new(this.model, N_CTX, 512, 512, 432, nThreads, flash);
    if (!this.ctx) throw new Error('cannot create the backbone context');
    if (!separate || adapter) {
      N.gguf_set_part(adapter ? '' : 'adapter');
      this.lora = N.llama_adapter_lora_init(this.model, adapter || modelPath);
      N.gguf_set_part('');
      if (!this.lora) throw new Error('cannot load the adapter');
      this.loraArr = new BigUint64Array([this.lora]);
      this.scale = new Float32Array([1]);
      if (N.llama_set_adapters_lora(this.ctx, this.loraArr, 1, this.scale) !== 0) throw new Error('cannot apply the adapter');
    }
    this.vocab = N.llama_model_get_vocab(this.model);
  }

  // how much of the LoRA is on: 1 for pictures, 0 for the plain language model (times each adapter's dial)
  setLora(scale) {
    if (!this.lora || this.scale[0] === scale) return;
    this.scale[0] = scale;
    this.#applyLora();
  }

  // more adapters next to the first (each a part of the LoRA), and one strength ("dial") per adapter, all 1 by default
  addAdapters(paths) {
    const more = paths.map((p) => { const a = N.llama_adapter_lora_init(this.model, p); if (!a) throw new Error('cannot load the adapter ' + p); return a; });
    this.loraArr = new BigUint64Array([...this.loraArr, ...more]);
    this.dials = new Float32Array(this.loraArr.length).fill(1);
    this.#applyLora();
  }
  setDials(d) {
    if (!this.dials || d.length !== this.dials.length) throw new Error(`${this.dials?.length ?? 1} dials, got ${d.length}`);
    this.dials.set(d);
    this.#applyLora();
  }
  #applyLora() {
    const n = this.loraArr.length, s = new Float32Array(n);
    for (let i = 0; i < n; i++) s[i] = this.scale[0] * (this.dials ? this.dials[i] : 1);
    if (N.llama_set_adapters_lora(this.ctx, this.loraArr, n, s) !== 0) throw new Error('cannot apply the adapter');
  }

  // Continues `tokens` as text (the plain language model: call with the LoRA off). Stops at an end token or after `max`
  // tokens. Sampling: temperature, then the top_k most likely, then the smallest set holding top_p of the probability.
  generate(tokens, rng, opts = {}) {
    return this.generateAfter([{ tokens, pos: Backbone.textPos(0, tokens.length) }], tokens.length, rng, opts);
  }

  // The same after a prefix of text and picture parts ([{ tokens, pos } | { embd, pos }], positions as in forward());
  // next: the first free position.
  generateAfter(prefix, next, rng, { max = 400, temperature = 0.7, topK = 20, topP = 0.8 } = {}) {
    const V = N.llama_vocab_n_tokens(this.vocab), bytes = [], piece = Buffer.alloc(256);
    max = Math.min(max, N_CTX - next - 1);
    if (max < 1) throw new Error('the conversation is too long');
    try {
      let l = this.prefixLogits(prefix), pos = next;
      for (let s = 0; s < max; s++) {
        let tok = 0;
        if (temperature <= 0) { for (let i = 1; i < V; i++) if (l[i] > l[tok]) tok = i; }
        else {
          const top = [];                                               // the topK largest, kept sorted
          for (let i = 0; i < V; i++) {
            if (top.length === topK && l[i] <= l[top[topK - 1]]) continue;
            let j = top.length; top.push(i);
            while (j > 0 && l[top[j - 1]] < l[i]) { top[j] = top[j - 1]; j--; }
            top[j] = i;
            if (top.length > topK) top.pop();
          }
          const p = top.map((i) => Math.exp((l[i] - l[top[0]]) / temperature)), sum = p.reduce((a, b) => a + b, 0);
          let keep = 0, acc = 0;
          while (keep < p.length && acc < topP * sum) acc += p[keep++];
          let t = rng.uniform() * acc; tok = top[keep - 1];
          for (let i = 0; i < keep; i++) { t -= p[i]; if (t <= 0) { tok = top[i]; break; } }
        }
        if (N.llama_vocab_is_eog(this.vocab, tok)) break;
        const n = N.llama_token_to_piece(this.vocab, tok, piece, piece.length, 0, false);
        for (let i = 0; i < n; i++) bytes.push(piece[i]);
        if (N.jn_decode(this.ctx, 1, Int32Array.of(tok), null, Int32Array.of(pos++), 1) !== 0) throw new Error('backbone: decode failed');
        l = readF32(N.llama_get_logits_ith(this.ctx, -1), V);
      }
    } finally { N.llama_set_embeddings(this.ctx, true); }
    return Buffer.from(bytes).toString('utf8');
  }

  // next-token logits after a prefix of text and picture parts (the last part must be text). Leaves the context in
  // language-model mode (embeddings off): generateAfter continues from here, and switches it back.
  prefixLogits(prefix) {
    const end = prefix.reduce((a, s) => a + (s.tokens ? s.tokens.length : s.embd.length / this.n_embd), 0);
    if (end + 8 > N_CTX) throw new Error('the conversation is too long');
    N.llama_memory_clear(N.llama_get_memory(this.ctx), true);
    N.llama_set_causal_attn(this.ctx, true);
    N.llama_set_embeddings(this.ctx, false);
    prefix.forEach((s, k) => {
      const lastPart = k === prefix.length - 1;
      if (s.embd) { if (this.#decodeEmbd(s.embd, s.pos, s.embd.length / this.n_embd, false) !== 0) throw new Error('backbone: decode failed'); return; }
      // text in batches of 512; only the very last token gives logits
      for (let i = 0; i < s.tokens.length; i += 512) {
        const n = Math.min(512, s.tokens.length - i), last = lastPart && i + n === s.tokens.length;
        const pos = new Int32Array(n); for (let j = 0; j < n; j++) pos[j] = s.pos[(i + j) * 3];
        if (last && n > 1 && N.jn_decode(this.ctx, n - 1, Int32Array.from(s.tokens.slice(i, i + n - 1)), null, pos.subarray(0, n - 1), 0) !== 0) throw new Error('backbone: decode failed');
        const rc = last ? N.jn_decode(this.ctx, 1, Int32Array.of(s.tokens[i + n - 1]), null, pos.subarray(n - 1), 1)
          : N.jn_decode(this.ctx, n, Int32Array.from(s.tokens.slice(i, i + n)), null, pos, 0);
        if (rc !== 0) throw new Error('backbone: decode failed');
      }
    });
    return readF32(N.llama_get_logits_ith(this.ctx, -1), N.llama_vocab_n_tokens(this.vocab));
  }

  free() {
    if (this.ctx) N.llama_free(this.ctx);
    if (this.model) N.llama_model_free(this.model);          // frees the adapter with it
    this.ctx = this.model = 0n;
  }

  // special: read <|im_start|> and the like as the special tokens they name (chat templates)
  tokenize(text, special = false) {
    const bytes = Buffer.from(text + '\0', 'utf8');
    const len = bytes.length - 1;
    let out = new Int32Array(len + 8);
    let n = N.llama_tokenize(this.vocab, bytes, len, out, out.length, false, special);
    if (n < 0) {
      out = new Int32Array(-n);
      n = N.llama_tokenize(this.vocab, bytes, len, out, out.length, false, special);
    }
    return Array.from(out.subarray(0, Math.max(n, 0)));
  }

  // positions of text tokens: t = h = w, as [n * 3]
  static textPos(first, n) {
    const p = new Int32Array(n * 3);
    for (let i = 0; i < n; i++) p[i * 3] = p[i * 3 + 1] = p[i * 3 + 2] = first + i;
    return p;
  }

  #decodeTokens(tokens, pos3) {
    const n = tokens.length;
    const pos = new Int32Array(n);
    for (let i = 0; i < n; i++) pos[i] = pos3[i * 3];       // a text token has t = h = w
    return N.jn_decode(this.ctx, n, Int32Array.from(tokens), null, pos, 0);
  }

  // an embedding batch: llama.cpp wants the positions section-major, [t..., h..., w..., 0...]
  #decodeEmbd(embd, pos3, n, outputs) {
    const pos = new Int32Array(n * 4);
    for (let i = 0; i < n; i++) for (let j = 0; j < 3; j++) pos[j * n + i] = pos3[i * 3 + j];
    return N.jn_decode(this.ctx, n, null, embd, pos, outputs ? 1 : 0);
  }

  // prefix: [{ tokens, pos } | { embd, pos }]; block: decision inputs [n * n_embd]; blockPos: [n * 3]
  forward(prefix, block, blockPos) {
    N.llama_memory_clear(N.llama_get_memory(this.ctx), true);
    N.llama_set_causal_attn(this.ctx, true);
    for (const s of prefix) {
      const n = s.tokens ? s.tokens.length : s.embd.length / this.n_embd;
      if (n === 0) continue;
      const rc = s.tokens ? this.#decodeTokens(s.tokens, s.pos) : this.#decodeEmbd(s.embd, s.pos, n, false);
      if (rc !== 0) throw new Error(`backbone: the prefix failed to decode (${rc})`);
    }
    const n = block.length / this.n_embd;
    N.llama_set_causal_attn(this.ctx, false);
    const rc = this.#decodeEmbd(block, blockPos, n, true);
    N.llama_set_causal_attn(this.ctx, true);
    if (rc !== 0) throw new Error(`backbone: the decision tokens failed to decode (${rc})`);
    const out = new Float32Array(n * this.n_embd);
    for (let i = 0; i < n; i++) {
      const e = N.llama_get_embeddings_ith(this.ctx, i);
      if (!e) throw new Error('backbone: no hidden state for decision token ' + i);
      out.set(readF32(e, this.n_embd), i * this.n_embd);
    }
    return out;
  }
}
