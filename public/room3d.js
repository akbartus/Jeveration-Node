// 3D view of a room from Jeveration's dense maps: the depth map back-projected into a surface, shaded with the predicted
// surface normals, coloured by the photo, the segmentation, the normals or the depth.
//   const view = showRoom(container, raw);   raw: /api/dense's `raw` (base64 arrays)   ...   view.dispose()
//
// The camera's field of view is not known: 60 degrees by default (the NYU-style cameras the model learned from), set by
// hand, or fitted so that the back-projected surface agrees best with the predicted normals (a wrong field of view bends
// walls and floors, and the two then disagree).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const DEPTH_RAMP = [[252, 253, 191], [252, 137, 97], [183, 55, 121], [81, 18, 124], [0, 0, 4]];

function decode(b64, Type) {
  const bin = atob(b64), u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Type(u8.buffer);
}

// the model's normals: x right, y forward (away from the camera), z up  ->  three.js: x right, y up, z towards the viewer
const toThree = (n, i) => [n[i * 3], n[i * 3 + 2], -n[i * 3 + 1]];

function backProject(depth, w, h, f) {
  const p = new Float32Array(w * h * 3), cx = w / 2, cy = h / 2;
  for (let v = 0; v < h; v++)
    for (let u = 0; u < w; u++) {
      const i = v * w + u, z = depth[i];
      p[i * 3] = ((u + 0.5 - cx) / f) * z;
      p[i * 3 + 1] = -((v + 0.5 - cy) / f) * z;
      p[i * 3 + 2] = -z;
    }
  return p;
}

// median angle (degrees) between the normals of the surface at focal length f and the predicted normals, on locally flat
// pixels; the differences span K pixels so the depth map's small ripples do not dominate
function normalError(depth, normal, w, h, f) {
  const p = backProject(depth, w, h, f), K = Math.max(3, Math.round(w / 48)), ang = [];
  for (let v = K; v < h - K; v += 2)
    for (let u = K; u < w - K; u += 2) {
      const i = v * w + u, l = i - K, r = i + K, t = i - K * w, b = i + K * w, d = depth[i];
      if (Math.abs(2 * d - depth[l] - depth[r]) > 0.01 * d || Math.abs(2 * d - depth[t] - depth[b]) > 0.01 * d) continue;
      const ax = p[r * 3] - p[l * 3], ay = p[r * 3 + 1] - p[l * 3 + 1], az = p[r * 3 + 2] - p[l * 3 + 2];
      const bx = p[t * 3] - p[b * 3], by = p[t * 3 + 1] - p[b * 3 + 1], bz = p[t * 3 + 2] - p[b * 3 + 2];
      const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx, len = Math.hypot(nx, ny, nz);
      if (!len) continue;
      const q = toThree(normal, i), c = (nx * q[0] + ny * q[1] + nz * q[2]) / len;
      ang.push(Math.acos(Math.max(-1, Math.min(1, c))));
    }
  if (ang.length < 50) return 180;
  ang.sort((x, y) => x - y);
  return (ang[ang.length >> 1] * 180) / Math.PI;
}

// 3x3 median: the depth map has about 1 % pixel-to-pixel noise, which would leave pinholes at the depth-jump test
function median3(d, w, h) {
  const out = new Float32Array(d.length), k = new Float32Array(9);
  for (let v = 0; v < h; v++)
    for (let u = 0; u < w; u++) {
      let m = 0;
      for (let dv = -1; dv <= 1; dv++)
        for (let du = -1; du <= 1; du++)
          k[m++] = d[Math.min(h - 1, Math.max(0, v + dv)) * w + Math.min(w - 1, Math.max(0, u + du))];
      k.sort();
      out[v * w + u] = k[4];
    }
  return out;
}

const focal = (w, fov) => w / 2 / Math.tan((fov * Math.PI) / 360);

// the horizontal field of view (degrees) whose surface agrees best with the predicted normals. Measured on the reference
// rooms the optimum is broad (70-90 degrees, median error about 17-27 degrees), so this is a hint, not a calibration.
function fitFov(depth, normal, w, h) {
  let best = { err: 1e9, fov: 60 };
  for (let fov = 45; fov <= 100; fov += 2) {
    const err = normalError(depth, normal, w, h, focal(w, fov));
    if (err < best.err) best = { err, fov };
  }
  return best;
}

export function showRoom(container, raw, opts = {}) {
  const w = raw.width, h = raw.height, n = w * h;
  const depth = median3(decode(raw.depth, Float32Array), w, h), normal = decode(raw.normal, Float32Array);
  const seg = decode(raw.seg, Uint8Array), rgb = decode(raw.rgb, Uint8Array);
  // the model learned depth from NYU-style room photos (about 60 degrees wide), so that is the default field of view
  let fov = opts.fov || 60;
  const pos = backProject(depth, w, h, focal(w, fov));

  // the surface: two triangles per pixel square, except across depth jumps (object edges)
  const idx = [];
  const jump = (a, b) => Math.abs(depth[a] - depth[b]) > 0.08 * Math.min(depth[a], depth[b]) + 0.03;
  for (let v = 0; v < h - 1; v++)
    for (let u = 0; u < w - 1; u++) {
      const a = v * w + u, b = a + 1, c = a + w, d = c + 1;
      if (!jump(a, b) && !jump(a, c) && !jump(b, c)) idx.push(a, c, b);
      if (!jump(b, d) && !jump(c, d) && !jump(b, c)) idx.push(b, c, d);
    }
  const nrm = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) nrm.set(toThree(normal, i), i * 3);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  geo.setIndex(n > 65535 ? new THREE.Uint32BufferAttribute(idx, 1) : new THREE.Uint16BufferAttribute(idx, 1));
  const colors = new Float32Array(n * 3);
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  // depth range for the depth colouring: 2-98 % as in the 2D map
  const sorted = Float32Array.from(depth).sort();
  const lo = sorted[Math.floor(0.02 * (n - 1))], hi = sorted[Math.floor(0.98 * (n - 1))];
  const med = sorted[Math.floor(0.5 * (n - 1))];
  const col = new THREE.Color();
  function paint(mode) {
    for (let i = 0; i < n; i++) {
      let r, g, b;
      if (mode === 'seg') [r, g, b] = raw.palette[seg[i] % raw.palette.length];
      else if (mode === 'normal') [r, g, b] = [0, 1, 2].map((k) => (Math.max(-1, Math.min(1, normal[i * 3 + k])) + 1) * 127.5);
      else if (mode === 'depth') {
        const t = Math.min(1, Math.max(0, (depth[i] - lo) / Math.max(hi - lo, 1e-3))) * (DEPTH_RAMP.length - 1);
        const k = Math.min(Math.floor(t), DEPTH_RAMP.length - 2), fr = t - k;
        [r, g, b] = [0, 1, 2].map((c) => DEPTH_RAMP[k][c] * (1 - fr) + DEPTH_RAMP[k + 1][c] * fr);
      } else [r, g, b] = [rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]];
      col.setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace);
      colors[i * 3] = col.r; colors[i * 3 + 1] = col.g; colors[i * 3 + 2] = col.b;
    }
    geo.attributes.color.needsUpdate = true;
  }

  const lit = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.9, metalness: 0 });
  const flat = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
  const mesh = new THREE.Mesh(geo, lit);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(opts.background || '#111');
  scene.add(mesh);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 1.6));
  const camera = new THREE.PerspectiveCamera((2 * Math.atan(h / 2 / focal(w, fov)) * 180) / Math.PI, w / h, 0.05, 100);
  const head = new THREE.DirectionalLight(0xffffff, 1.4);          // a light at the camera, so the normals show
  head.position.set(0.3, 0.5, 1);
  camera.add(head);
  scene.add(camera);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  container.innerHTML = '';
  container.append(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  function home() {                                               // the photo's own viewpoint, orbiting the room's middle
    camera.position.set(0, 0, 0);
    controls.target.set(0, 0, -med);
    camera.lookAt(controls.target);
    controls.update();
  }
  home();

  function size() {
    const cw = container.clientWidth || 640, ch = Math.min(Math.round((cw * h) / w), Math.round(window.innerHeight * 0.75));
    renderer.setSize(cw, ch);
    camera.aspect = cw / ch;
    camera.updateProjectionMatrix();
  }
  const ro = new ResizeObserver(size);
  ro.observe(container);
  size();
  paint(opts.colour || 'photo');
  let alive = true;
  renderer.setAnimationLoop(() => { if (alive) { controls.update(); renderer.render(scene, camera); } });

  // a new field of view: the same depths, spread over a wider or narrower cone
  function setFov(deg) {
    fov = deg;
    pos.set(backProject(depth, w, h, focal(w, fov)));
    geo.attributes.position.needsUpdate = true;
    geo.computeBoundingSphere();
    camera.fov = (2 * Math.atan(h / 2 / focal(w, fov)) * 180) / Math.PI;
    camera.updateProjectionMatrix();
  }

  return {
    get fov() { return fov; },
    triangles: idx.length / 3,
    setFov,
    fitFov: () => fitFov(depth, normal, w, h),
    setColour: paint,
    setLit: (on) => { mesh.material = on ? lit : flat; },
    home,
    dispose() {
      alive = false;
      renderer.setAnimationLoop(null);
      ro.disconnect();
      controls.dispose();
      geo.dispose(); lit.dispose(); flat.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}
