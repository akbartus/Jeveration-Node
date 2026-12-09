// CLIP's byte-pair tokenizer (77 tokens) for the decoder's text guidance. Vocabulary and merges come from the GGUF.
export class ClipBpe {
  constructor(vocab, merges) {
    this.encoder = new Map();
    vocab.forEach((v, i) => this.encoder.set(v, i));
    this.ranks = new Map();
    merges.forEach((m, i) => {
      const sp = m.indexOf(' ');
      this.ranks.set(m.slice(0, sp) + '\u0000' + m.slice(sp + 1), i);
    });
    // bytes_to_unicode of the original tokenizer: printable bytes map to themselves, the rest to 256, 257, ...
    this.byteStr = new Array(256);
    let n = 0;
    for (let b = 0; b < 256; b++) {
      const keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      this.byteStr[b] = String.fromCodePoint(keep ? b : 256 + n++);
    }
    if (!this.encoder.has('<start_of_text>') || !this.encoder.has('<end_of_text>')) throw new Error('CLIP vocabulary lacks its start / end tokens');
    this.sot = this.encoder.get('<start_of_text>');
    this.eot = this.encoder.get('<end_of_text>');
  }

  #bpe(wordBytes, out) {
    let w = Array.from(wordBytes, (b) => this.byteStr[b]);
    if (!w.length) return;
    w[w.length - 1] += '</w>';
    while (w.length > 1) {
      let best = Infinity, at = 0;
      for (let i = 0; i + 1 < w.length; i++) {
        const r = this.ranks.get(w[i] + '\u0000' + w[i + 1]);
        if (r !== undefined && r < best) { best = r; at = i; }
      }
      if (best === Infinity) break;
      const a = w[at], b = w[at + 1];
      const m = [];
      for (let i = 0; i < w.length;) {                         // merge every occurrence of the pair, left to right
        if (i + 1 < w.length && w[i] === a && w[i + 1] === b) { m.push(a + b); i += 2; } else { m.push(w[i]); i += 1; }
      }
      w = m;
    }
    for (const t of w) {
      const id = this.encoder.get(t);
      if (id !== undefined) out.push(id);
    }
  }

  encode(text, context = 77) {
    // clean: collapse white space, lower case (ASCII); work on UTF-8 bytes like the original
    const src = Buffer.from(text, 'utf8');
    const s = [];
    let space = false;
    for (const ch of src) {
      if (ch === 32 || ch === 9 || ch === 10 || ch === 13 || ch === 12 || ch === 11) { space = s.length > 0; continue; }
      if (space) { s.push(32); space = false; }
      s.push(ch >= 65 && ch <= 90 ? ch + 32 : ch);
    }
    const isLetter = (c) => (c >= 97 && c <= 122) || c >= 0x80;     // bytes of non-ASCII text count as letters
    const isDigit = (c) => c >= 48 && c <= 57;
    const contractions = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"].map((k) => Array.from(k, (c) => c.charCodeAt(0)));
    const ids = [this.sot];
    for (let i = 0; i < s.length;) {
      const c = s[i];
      if (c === 32) { i++; continue; }
      let j = i, matched = false;
      if (c === 39) {
        for (const k of contractions) {
          if (k.every((v, q) => s[i + q] === v)) { j = i + k.length; matched = true; break; }
        }
      }
      if (!matched) {
        if (isLetter(c)) { while (j < s.length && isLetter(s[j])) j++; }
        else if (isDigit(c)) { j = i + 1; }
        else { while (j < s.length && s[j] !== 32 && !isLetter(s[j]) && !isDigit(s[j])) j++; }
      }
      this.#bpe(s.slice(i, j), ids);
      i = j;
    }
    ids.push(this.eot);
    if (ids.length > context) {
      ids.length = context;
      ids[context - 1] = this.eot;
    }
    while (ids.length < context) ids.push(0);
    return ids;
  }
}
