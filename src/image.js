// Pictures: { width, height, rgb: Uint8Array (interleaved RGB) }. PNG read / write with node:zlib, resizing, grey.
import zlib from 'node:zlib';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

// ---- float planes <-> pictures --------------------------------------------------------------------------------------------------
export function toImage(chw, size) {
  const rgb = new Uint8Array(size * size * 3);
  for (let c = 0; c < 3; c++)
    for (let i = 0; i < size * size; i++) {
      const v = Math.min(1, Math.max(0, chw[c * size * size + i]));
      rgb[i * 3 + c] = Math.round(Math.fround(v * 255));
    }
  return { width: size, height: size, rgb };
}

export function toPlanes(im, scale = 1) {
  const n = im.width * im.height, p = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) p[c * n + i] = im.rgb[i * 3 + c] * scale;
  return p;
}

// bilinear with half-pixel centres on float planes [C, H, W] (PyTorch's F.interpolate, align_corners = False)
export function interp(src, C, H, W, oh, ow) {
  const out = new Float32Array(C * oh * ow);
  const f = Math.fround;
  for (let y = 0; y < oh; y++) {
    const fy = Math.max(0, f(f(f(f(y + 0.5) * H) / oh) - 0.5));
    const y0 = Math.min(Math.trunc(fy), H - 1), y1 = Math.min(y0 + 1, H - 1);
    const wy = f(fy - y0);
    for (let x = 0; x < ow; x++) {
      const fx = Math.max(0, f(f(f(f(x + 0.5) * W) / ow) - 0.5));
      const x0 = Math.min(Math.trunc(fx), W - 1), x1 = Math.min(x0 + 1, W - 1);
      const wx = f(fx - x0);
      for (let c = 0; c < C; c++) {
        const o = c * H * W;
        out[(c * oh + y) * ow + x] = (1 - wy) * ((1 - wx) * src[o + y0 * W + x0] + wx * src[o + y0 * W + x1])
          + wy * ((1 - wx) * src[o + y1 * W + x0] + wx * src[o + y1 * W + x1]);
      }
    }
  }
  return out;
}

export function resizeBilinear(src, width, height) {
  const p = interp(toPlanes(src), 3, src.height, src.width, height, width);
  const n = width * height, rgb = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) rgb[i * 3 + c] = Math.min(255, Math.max(0, Math.round(p[c * n + i])));
  return { width, height, rgb };
}

// shorter side to `size`, centre crop
export function centerSquare(src, size) {
  if (src.width === size && src.height === size) return src;
  let cur = src;
  // shrink by whole factors first (box filter), so that the final bilinear step never skips pixels
  while (Math.min(cur.width, cur.height) >= 2 * size) {
    const w = cur.width >> 1, h = cur.height >> 1, rgb = new Uint8Array(w * h * 3);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        for (let c = 0; c < 3; c++) {
          const at = (yy, xx) => cur.rgb[(yy * cur.width + xx) * 3 + c];
          rgb[(y * w + x) * 3 + c] = (at(2 * y, 2 * x) + at(2 * y, 2 * x + 1) + at(2 * y + 1, 2 * x) + at(2 * y + 1, 2 * x + 1) + 2) >> 2;
        }
    cur = { width: w, height: h, rgb };
  }
  const s = size / Math.min(cur.width, cur.height);
  const w = Math.max(size, Math.round(cur.width * s)), hh = Math.max(size, Math.round(cur.height * s));
  const r = resizeBilinear(cur, w, hh);
  const rgb = new Uint8Array(size * size * 3);
  const l = (w - size) >> 1, t = (hh - size) >> 1;
  for (let y = 0; y < size; y++) rgb.set(r.rgb.subarray(((y + t) * w + l) * 3, ((y + t) * w + l + size) * 3), y * size * 3);
  return { width: size, height: size, rgb };
}

export function toGray(src) {
  const rgb = new Uint8Array(src.rgb.length);
  for (let i = 0; i < src.width * src.height; i++) {
    const y = 0.299 * src.rgb[i * 3] + 0.587 * src.rgb[i * 3 + 1] + 0.114 * src.rgb[i * 3 + 2];
    const v = Math.min(255, Math.max(0, roundEven(y)));
    rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = v;
  }
  return { width: src.width, height: src.height, rgb };
}

function roundEven(x) {                                     // std::nearbyint in the default rounding mode
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : r;
}

// ---- PNG ----------------------------------------------------------------------------------------------------------------------
const CRC = new Int32Array(256).map((_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1;
  return c;
});
function crc32(buf) {
  let c = -1;
  for (const b of buf) c = CRC[(c ^ b) & 0xFF] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}
function chunk(type, data) {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const td = Buffer.concat([Buffer.from(type, 'ascii'), data]);
  const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td));
  return Buffer.concat([len, td, crc]);
}

// channels: 1 (grey) or 3 (RGB), 8-bit
export function encodePng(width, height, pixels, channels = 3) {
  const stride = width * channels, raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0;
    raw.set(pixels.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0); ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; ihdr[9] = channels === 1 ? 0 : 2;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}

export function writePng(file, im) {
  fs.mkdirSync(path.dirname(path.resolve(file)), { recursive: true });
  fs.writeFileSync(file, encodePng(im.width, im.height, im.rgb, 3));
}

// 8-bit, non-interlaced PNG: grey, grey + alpha, RGB, RGBA, palette. Alpha is dropped.
export function decodePng(buf) {
  if (buf.readUInt32BE(0) !== 0x89504E47) throw new Error('not a PNG file');
  let p = 8, width = 0, height = 0, depth = 0, ctype = 0, interlace = 0, palette = null;
  const idat = [];
  while (p < buf.length) {
    const len = buf.readUInt32BE(p), type = buf.toString('ascii', p + 4, p + 8), data = buf.subarray(p + 8, p + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0); height = data.readUInt32BE(4); depth = data[8]; ctype = data[9]; interlace = data[12];
      if (!width || !height || width > 8192 || height > 8192) throw new Error('the picture is too large (at most 8192 x 8192)');
    }
    else if (type === 'PLTE') palette = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
    p += 12 + len;
  }
  if (depth !== 8 || interlace) throw new Error('only 8-bit, non-interlaced PNG is supported (convert the picture first)');
  const ch = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[ctype];
  const raw = zlib.inflateSync(Buffer.concat(idat)), stride = width * ch;
  const px = new Uint8Array(stride * height);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)], line = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    for (let x = 0; x < stride; x++) {
      const a = x >= ch ? px[y * stride + x - ch] : 0, b = y ? px[(y - 1) * stride + x] : 0, c = x >= ch && y ? px[(y - 1) * stride + x - ch] : 0;
      let v = line[x];
      if (ft === 1) v += a; else if (ft === 2) v += b; else if (ft === 3) v += (a + b) >> 1;
      else if (ft === 4) { const pp = a + b - c, pa = Math.abs(pp - a), pb = Math.abs(pp - b), pc = Math.abs(pp - c); v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      px[y * stride + x] = v & 255;
    }
  }
  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    if (ctype === 3) { const k = px[i] * 3; rgb[i * 3] = palette[k]; rgb[i * 3 + 1] = palette[k + 1]; rgb[i * 3 + 2] = palette[k + 2]; }
    else if (ch <= 2) rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = px[i * ch];
    else { rgb[i * 3] = px[i * ch]; rgb[i * 3 + 1] = px[i * ch + 1]; rgb[i * 3 + 2] = px[i * ch + 2]; }
  }
  return { width, height, rgb };
}

// PNG directly; other formats (JPEG, HEIC ...) through macOS's own `sips` converter; the server never calls
// this: the page sends PNG.
export function readImage(file) {
  const buf = fs.readFileSync(file);
  if (buf.readUInt32BE(0) === 0x89504E47) {
    try { return decodePng(buf); } catch (e) { if (process.platform !== 'darwin') throw e; }
  }
  if (process.platform !== 'darwin') throw new Error(`${file}: only PNG is read here; convert it to PNG first`);
  const tmp = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'jev-')), 'in.png');
  execFileSync('sips', ['-s', 'format', 'png', '-s', 'formatOptions', 'default', file, '--out', tmp], { stdio: 'ignore' });
  const im = decodePng(fs.readFileSync(tmp));
  fs.rmSync(path.dirname(tmp), { recursive: true, force: true });
  return im;
}
