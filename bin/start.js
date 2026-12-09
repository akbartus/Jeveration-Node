#!/usr/bin/env node
// The `jeveration` command (package bin). npm's launchers (jeveration.cmd on Windows, the symlink elsewhere) run plain
// `node bin/start.js`, without --experimental-ffi, so this starts the server in a child Node with the flags it needs.
//   jeveration [--models DIR] [--cpu] [--build ID] [...]   start the web server (PORT, HOST as for bin/server.js)
//   jeveration build-native [--cuda | --vulkan]            build the native libraries from source (git, cmake, C++)
// Models: --models DIR, else JEVERATION_MODELS, else ./models in the current folder if it exists, else the package's models/.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);

if (args[0] === '-h' || args[0] === '--help') {
  console.log(`jeveration [--models DIR] [--cpu] [--build ID]   start the web page server (PORT=7860, HOST=127.0.0.1)
jeveration build-native [--cuda | --vulkan]      build the native libraries from source (needs git, cmake, a C++ compiler)
Models: --models DIR, or JEVERATION_MODELS, or ./models here, or the package's models folder.`);
  process.exit(0);
}

const major = Number(process.versions.node.split('.')[0]);
if (major < 26) { console.error(`jeveration needs Node 26 or newer (node:ffi); this is Node ${process.versions.node}`); process.exit(1); }

let script = path.join(ROOT, 'bin', 'server.js'), flags = ['--experimental-ffi', '--no-warnings'];
const env = { ...process.env };
if (args[0] === 'build-native') {
  args.shift();
  script = path.join(ROOT, 'bin', 'build-native.js'); flags = [];
} else {
  const i = args.indexOf('--models');
  let models = env.JEVERATION_MODELS || null;
  if (i >= 0) { models = args[i + 1]; args.splice(i, 2); if (!models) { console.error('--models needs a folder'); process.exit(1); } }
  if (!models && fs.existsSync(path.join(process.cwd(), 'models'))) models = path.join(process.cwd(), 'models');
  models = path.resolve(models || path.join(ROOT, 'models'));
  if (!fs.existsSync(models)) { console.error(`no models folder at ${models} (see README: put Jeveration-8bit.gguf there)`); process.exit(1); }
  env.JEVERATION_MODELS = models;
  // the server reads JEVERATION_MODEL for the 8-bit file; point it into the models folder unless it was set
  if (!env.JEVERATION_MODEL) env.JEVERATION_MODEL = path.join(models, 'Jeveration-8bit.gguf');
}

const child = spawn(process.execPath, [...flags, script, ...args], { stdio: 'inherit', env });
// Ctrl+C reaches the child too (same console / process group); other signals are passed on
const forward = (sig) => () => { if (!(process.platform === 'win32' && sig === 'SIGINT')) child.kill(sig); };
const sigs = process.platform === 'win32' ? ['SIGINT', 'SIGBREAK'] : ['SIGINT', 'SIGTERM', 'SIGHUP'];
for (const sig of sigs) process.on(sig, forward(sig));
child.on('error', (e) => { console.error(e.message); process.exit(1); });
child.on('exit', (code, signal) => {
  if (signal) { for (const sig of sigs) process.removeAllListeners(sig); process.kill(process.pid, signal); }
  else process.exit(code ?? 1);
});
