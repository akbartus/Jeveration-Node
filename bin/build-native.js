#!/usr/bin/env node
// Builds the native libraries into native/lib, on macOS, Linux and Windows (needs git, cmake and a C++ compiler):
//   1. clones PrismML's llama.cpp fork into vendor/llama.cpp at the pinned commit (if missing)
//   2. applies native/patches/*.patch (each checked first; one already applied is skipped)
//   3. configures native/CMakeLists.txt (the fork as a subproject + the shim) and builds Release
//   4. copies the shared libraries (.dylib / .so* / .dll) and the shim into native/lib
// Usage: node bin/build-native.js [--cuda] [--vulkan] [--cpu] [--out DIR] [--flat] [--build-dir DIR] [--jobs N] [-DSOME_CMAKE=OPTION ...]
//   macOS: Metal (--cpu turns it off). Windows / Linux: CPU unless --cuda or --vulkan. EXTRA_CMAKE (env) adds options too.
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const REPO = 'https://github.com/PrismML-Eng/llama.cpp';
const COMMIT = '43f31f400c66dd44ce52a044119db77c271fed06';

const argv = process.argv.slice(2);
const flag = (f) => argv.includes(f);
const value = (f, d) => { const i = argv.indexOf(f); return i >= 0 && argv[i + 1] ? argv[i + 1] : d; };
const LL = path.resolve(value('--llama-dir', path.join(ROOT, 'vendor', 'llama.cpp')));
const BUILD = path.resolve(value('--build-dir', path.join(ROOT, 'vendor', 'build')));
const OUT = path.resolve(value('--out', path.join(ROOT, 'native', 'lib')));
const JOBS = value('--jobs', String(Math.max(1, Math.min(os.availableParallelism(), 16))));
const win = process.platform === 'win32', mac = process.platform === 'darwin';

const run = (cmd, args, opts = {}) => {
  console.log('> ' + [cmd, ...args].join(' '));
  return execFileSync(cmd, args, { stdio: 'inherit', ...opts });
};
const quiet = (cmd, args, opts = {}) => execFileSync(cmd, args, { stdio: ['pipe', 'pipe', 'pipe'], ...opts });
const tool = (cmd) => { try { quiet(cmd, ['--version']); } catch { die(`${cmd} not found on PATH (needs git, cmake and a C++ compiler; see README)`); } };
function die(msg) { console.error('build-native: ' + msg); process.exit(1); }

tool('git');
tool('cmake');

// ---- 1. the fork at the pinned commit -----------------------------------------------------------------------------------------
if (!fs.existsSync(path.join(LL, 'CMakeLists.txt'))) {
  fs.mkdirSync(path.dirname(LL), { recursive: true });
  // autocrlf off: the patches have LF line ends and must match the checkout on Windows too
  run('git', ['clone', '-c', 'core.autocrlf=false', REPO, LL]);
  run('git', ['-C', LL, 'checkout', '-q', COMMIT]);
} else {
  const head = quiet('git', ['-C', LL, 'rev-parse', 'HEAD']).toString().trim();
  if (head !== COMMIT) console.warn(`build-native: ${LL} is at ${head.slice(0, 12)}, not the pinned ${COMMIT.slice(0, 12)}; building it anyway`);
}

// ---- 2. patches (read here and passed on stdin with LF line ends, whatever git did to the patch files on checkout) ---------------
const PATCHES = path.join(ROOT, 'native', 'patches');
for (const name of fs.readdirSync(PATCHES).filter((f) => f.endsWith('.patch')).sort()) {
  const input = fs.readFileSync(path.join(PATCHES, name), 'utf8').replace(/\r\n/g, '\n');
  const ok = (args) => { try { quiet('git', ['-C', LL, 'apply', ...args, '-'], { input }); return true; } catch { return false; } };
  if (ok(['--check'])) { quiet('git', ['-C', LL, 'apply', '-'], { input }); console.log('applied ' + name); }
  else if (ok(['--check', '--reverse'])) console.log('already applied ' + name);
  else die(`${name} neither applies nor is applied to ${LL}`);
}

// ---- 3. configure and build --------------------------------------------------------------------------------------------------
const opts = ['-DCMAKE_BUILD_TYPE=Release', `-DLLAMA_DIR=${LL.replace(/\\/g, '/')}`];
if (mac) opts.push(flag('--cpu') ? '-DGGML_METAL=OFF' : '-DGGML_METAL=ON');
if (flag('--cuda')) opts.push('-DGGML_CUDA=ON');
if (flag('--vulkan')) opts.push('-DGGML_VULKAN=ON');
if (win && !argv.some((a) => a === '-A' || a.startsWith('-G'))) {
  // Visual Studio generators default to the host architecture; say x64 explicitly unless on ARM64 Windows
  if (process.arch === 'x64' && !fs.existsSync(path.join(BUILD, 'CMakeCache.txt'))) opts.push('-A', 'x64');
}
opts.push(...argv.filter((a) => a.startsWith('-D') || a.startsWith('-G')));
const gi = argv.indexOf('-A'); if (gi >= 0 && argv[gi + 1]) opts.push('-A', argv[gi + 1]);
if (process.env.EXTRA_CMAKE) opts.push(...process.env.EXTRA_CMAKE.split(/\s+/).filter(Boolean));

run('cmake', ['-S', path.join(ROOT, 'native'), '-B', BUILD, ...opts]);
run('cmake', ['--build', BUILD, '--config', 'Release', '--parallel', JOBS, '--target', 'jnshim']);

// ---- 4. copy the libraries ---------------------------------------------------------------------------------------------------
// single-config generators (Makefiles, Ninja): <build>/bin; Visual Studio / Xcode: <build>/bin/Release
const BIN = [path.join(BUILD, 'bin', 'Release'), path.join(BUILD, 'bin')].find((d) => fs.existsSync(d) && fs.readdirSync(d).some(isLib));
if (!BIN) die(`no libraries found in ${path.join(BUILD, 'bin')}`);
function isLib(f) {
  if (win) return f.toLowerCase().endsWith('.dll');
  if (mac) return f.endsWith('.dylib');
  return /\.so(\.\d+)*$/.test(f);
}
fs.mkdirSync(OUT, { recursive: true });
let n = 0;
const libs = fs.readdirSync(BIN).filter(isLib), link = (f) => fs.lstatSync(path.join(BIN, f)).isSymbolicLink();
// --flat (for packages: npm drops symlinks): one real file per library, under the name the others load it by
// (libllama.0.dylib / libllama.so.0, the link that points at the real file); src/ffi.js finds those names too
const flatKeep = (f) => link(f) ? !link(path.join(path.dirname(f), fs.readlinkSync(path.join(BIN, f)))) : !libs.some((g) => link(g) && fs.readlinkSync(path.join(BIN, g)) === f);
for (const f of libs) {
  const src = path.join(BIN, f), dst = path.join(OUT, f);
  if (flag('--flat') && !flatKeep(f)) continue;
  fs.rmSync(dst, { force: true });
  if (link(f) && !flag('--flat')) fs.symlinkSync(fs.readlinkSync(src), dst);  // libllama.dylib -> libllama.0.dylib ...
  else fs.copyFileSync(src, dst);                                              // copyFileSync follows links
  n++;
}
const shim = ['libjnshim', 'jnshim'].map((b) => `${b}.${win ? 'dll' : mac ? 'dylib' : 'so'}`).find((f) => fs.existsSync(path.join(OUT, f)));
if (!shim) die(`the shim was not built (no jnshim library in ${BIN})`);
console.log(`copied ${n} libraries from ${BIN} to ${OUT} (shim: ${shim})`);
