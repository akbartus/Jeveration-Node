// Pictures of the dense predictions, drawn exactly as the original Jeveration does it
// (github.com/Carol-lyh/Jeveration, jeveration/dense.py: seg_view, depth_view, normal_view).

// one colour per NYU-13 class, as in the paper's figures
export const PALETTE = [[230, 159, 0], [204, 121, 167], [240, 228, 186], [213, 94, 0], [166, 118, 82], [86, 180, 233], [0, 158, 115],
  [240, 200, 60], [180, 70, 110], [120, 90, 200], [40, 40, 40], [200, 205, 215], [110, 200, 230]];
const DEPTH_RAMP = [[252, 253, 191], [252, 137, 97], [183, 55, 121], [81, 18, 124], [0, 0, 4]];       // near to far

// class indices -> RGB; the picture (same size), when given, shows through at 15 %
export function segView(seg, picture = null) {
  const out = new Uint8Array(seg.length * 3);
  for (let i = 0; i < seg.length; i++) {
    const c = PALETTE[seg[i] % PALETTE.length];
    for (let k = 0; k < 3; k++) {
      const v = picture ? Math.fround(Math.fround(0.85 * c[k]) + Math.fround(0.15 * picture[i * 3 + k])) : c[k];
      out[i * 3 + k] = Math.trunc(v);
    }
  }
  return out;
}

function percentile(values, q) {                         // numpy's default (linear interpolation)
  const s = Float64Array.from(values).sort();
  const pos = (s.length - 1) * q / 100, lo = Math.floor(pos), hi = Math.min(lo + 1, s.length - 1);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

// depth in metres -> RGB: nearer is brighter, over the picture's 2-98 % range; returns the range too
export function depthView(depth) {
  const lo = percentile(depth, 2), hi = percentile(depth, 98);
  const out = new Uint8Array(depth.length * 3), n = DEPTH_RAMP.length;
  for (let p = 0; p < depth.length; p++) {
    const v = Math.min(1, Math.max(0, (depth[p] - lo) / Math.max(hi - lo, 1e-3))) * (n - 1);
    const i = Math.min(Math.trunc(v), n - 2), f = v - i;
    for (let k = 0; k < 3; k++) out[p * 3 + k] = Math.trunc(DEPTH_RAMP[i][k] * (1 - f) + DEPTH_RAMP[i + 1][k] * f);
  }
  return { rgb: out, lo, hi };
}

// unit normals -> RGB: (n + 1) / 2
export function normalView(normal) {
  const out = new Uint8Array(normal.length);
  for (let i = 0; i < normal.length; i++) out[i] = Math.trunc((Math.min(1, Math.max(-1, normal[i])) + 1) * 127.5);
  return out;
}
