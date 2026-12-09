// 1024 x 1024 from a 512 picture with Jeveration itself: the picture is enlarged, cut into 9 overlapping 512 tiles, and
// each tile is redrawn through the "edges -> image" task from its own soft edges and the prompt. The redrawn tile gives
// the fine detail; the enlarged picture keeps the colours and the large shapes (low frequencies), so tiles agree and the
// seams vanish under a raised-cosine blend. 9 image-to-image passes, about 11 s on this Mac.
// Works on photos and painted styles; flat cartoons get halos and invented shading (README).
import { resizeBilinear } from './image.js';

// box blur x3 ~ gaussian, on float planes [C][H][W]
function blur(a, w, h, C, r) {
  const out = Float32Array.from(a), tmp = new Float32Array(w * h);
  for (let c = 0; c < C; c++) for (let pass = 0; pass < 3; pass++) {
    const o = c * w * h;
    for (let y = 0; y < h; y++) { let s = 0; for (let x = -r; x <= r; x++) s += out[o + y * w + Math.min(w - 1, Math.max(0, x))];
      for (let x = 0; x < w; x++) { tmp[y * w + x] = s / (2 * r + 1); s += out[o + y * w + Math.min(w - 1, x + r + 1)] - out[o + y * w + Math.max(0, x - r)]; } }
    for (let x = 0; x < w; x++) { let s = 0; for (let y = -r; y <= r; y++) s += tmp[Math.min(h - 1, Math.max(0, y)) * w + x];
      for (let y = 0; y < h; y++) { out[o + y * w + x] = s / (2 * r + 1); s += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x]; } }
  }
  return out;
}
const planes = (im) => { const n = im.width * im.height, p = new Float32Array(3 * n); for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) p[c * n + i] = im.rgb[i * 3 + c]; return p; };
export function edges(im) {                             // soft white edges on black, like HED
  const w = im.width, h = im.height, n = w * h, g = new Float32Array(n);
  for (let i = 0; i < n; i++) g[i] = 0.299 * im.rgb[i * 3] + 0.587 * im.rgb[i * 3 + 1] + 0.114 * im.rgb[i * 3 + 2];
  const b = blur(g, w, h, 1, 1), m = new Float32Array(n);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x, gx = b[i + 1] - b[i - 1] + 0.5 * (b[i - w + 1] - b[i - w - 1] + b[i + w + 1] - b[i + w - 1]);
    const gy = b[i + w] - b[i - w] + 0.5 * (b[i + w - 1] - b[i - w - 1] + b[i + w + 1] - b[i - w + 1]);
    m[i] = Math.hypot(gx, gy);
  }
  const s = Float32Array.from(m).sort(), hi = s[Math.floor(0.98 * (n - 1))] || 1;
  const e = blur(Float32Array.from(m, (v) => Math.pow(Math.min(1, v / hi), 0.7) * 255), w, h, 1, 1), rgb = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = Math.min(255, e[i]);
  return { width: w, height: h, rgb };
}
export function upscale1024(jev, img, prompt, seed = 0, { strength = 1 } = {}) {
  const S = 1024, T = 512, up = resizeBilinear(img, S, S), U = planes(up), n = S * S;
  const acc = new Float32Array(3 * n), wsum = new Float32Array(n);
  const win = (t) => 0.5 - 0.5 * Math.cos((2 * Math.PI * (t + 0.5)) / T);   // raised cosine across the tile
  let k = 0;
  for (const oy of [0, 256, 512]) for (const ox of [0, 256, 512]) {
    const tile = { width: T, height: T, rgb: new Uint8Array(T * T * 3) };
    for (let y = 0; y < T; y++) tile.rgb.set(up.rgb.subarray(((oy + y) * S + ox) * 3, ((oy + y) * S + ox + T) * 3), y * T * 3);
    const gen = jev.imageToImage(edges(tile), 'hed', prompt, seed + k++);
    const G = planes(gen), Gl = blur(G, T, T, 3, 4), Tl = blur(planes(tile), T, T, 3, 4);
    for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) {
      // weight 1 at the picture's own border, raised cosine towards the tile edges shared with other tiles
      const wy = (oy === 0 && y < T / 2) || (oy === 512 && y >= T / 2) ? 1 : win(y);
      const wx = (ox === 0 && x < T / 2) || (ox === 512 && x >= T / 2) ? 1 : win(x);
      const wgt = Math.max(1e-4, wy * wx);
      const j = (oy + y) * S + ox + x, i = y * T + x;
      for (let c = 0; c < 3; c++) acc[c * n + j] += wgt * (Tl[c * T * T + i] + strength * (G[c * T * T + i] - Gl[c * T * T + i]));
      wsum[j] += wgt;
    }
  }
  const rgb = new Uint8Array(n * 3);
  for (let j = 0; j < n; j++) for (let c = 0; c < 3; c++) rgb[j * 3 + c] = Math.max(0, Math.min(255, Math.round(acc[c * n + j] / wsum[j])));
  return { width: S, height: S, rgb };
}
