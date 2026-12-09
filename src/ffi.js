// The native libraries, through Node's built-in FFI (node:ffi, Node 26+, still experimental).
// llama.cpp / ggml / gguf / mtmd are PrismML's fork, built by bin/build-native.js (npm run build-native); libjnshim forwards the few calls that take a
// struct by value. Pointers are BigInt; 0n is NULL. 64-bit integer arguments take BigInt or Number (converted here).
import ffi from 'node:ffi';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const EXT = ffi.suffix;                                    // dylib, so or dll
const WIN = process.platform === 'win32';
// a library's file: libllama.dylib / libllama.so (and MinGW's libllama.dll), or llama.dll as MSVC names it; in a flat
// folder without symlinks (a prebuilt package, npm drops symlinks) the soname file: libllama.0.dylib / libllama.so.0
const esc = (x) => x.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
function fileOf(dir, name) {
  const plain = [`${name}.${EXT}`, `${name.replace(/^lib/, '')}.${EXT}`].map((f) => path.join(dir, f)).find((f) => fs.existsSync(f));
  if (plain || WIN || !fs.existsSync(dir)) return plain;
  const soname = new RegExp(`^${esc(name)}\\.(\\d+\\.${esc(EXT)}|${esc(EXT)}\\.\\d+)$`);
  const f = fs.readdirSync(dir).find((x) => soname.test(x));
  return f && path.join(dir, f);
}
// where the libraries are, first found with the shim in it: JEVERATION_LIB_DIR, native/lib (npm run build-native), or
// a prebuilt per-platform package (jeveration-node-<platform>-<arch>/lib) when one is installed
function libDir() {
  const tried = [];
  if (process.env.JEVERATION_LIB_DIR) tried.push(path.resolve(process.env.JEVERATION_LIB_DIR));
  tried.push(path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'native', 'lib'));
  const pkg = `jeveration-node-${process.platform}-${process.arch}`;
  try { tried.push(path.join(path.dirname(createRequire(import.meta.url).resolve(`${pkg}/package.json`)), 'lib')); } catch { /* not installed */ }
  const dir = tried.find((d) => fileOf(d, 'libjnshim'));
  if (!dir) throw new Error(`the native libraries are missing (looked in ${tried.join(', ')}): run \`npm run build-native\` (see README) or install ${pkg}`);
  return dir;
}
const LIB = libDir();

const P = 'pointer', I32 = 'int32', U32 = 'uint32', I64 = 'int64', U64 = 'uint64', F32 = 'float', V = 'void', S = 'string', B = 'bool';

const defs = {
  'libggml-base': {
    ggml_tensor_overhead: [U64, []],
    ggml_graph_overhead_custom: [U64, [U64, B]],
    ggml_free: [V, [P]],
    ggml_get_tensor: [P, [P, S]],
    ggml_n_dims: [I32, [P]],
    ggml_nbytes: [U64, [P]],
    ggml_nelements: [I64, [P]],
    ggml_new_tensor: [P, [P, I32, I32, P]],
    ggml_new_tensor_4d: [P, [P, I32, I64, I64, I64, I64]],
    ggml_dup_tensor: [P, [P, P]],
    ggml_set_name: [P, [P, S]],
    ggml_set_input: [V, [P]],
    ggml_set_output: [V, [P]],
    ggml_new_graph_custom: [P, [P, U64, B]],
    ggml_build_forward_expand: [V, [P, P]],
    ggml_fp16_to_fp32_row: [V, [P, P, I64]],
    ggml_fp32_to_fp16_row: [V, [P, P, I64]],
    ggml_row_size: [U64, [I32, I64]],
    ggml_cast: [P, [P, P, I32]],
    ggml_mul_mat: [P, [P, P, P]],
    ggml_add: [P, [P, P, P]],
    ggml_sub: [P, [P, P, P]],
    ggml_mul: [P, [P, P, P]],
    ggml_norm: [P, [P, P, F32]],
    ggml_view_1d: [P, [P, P, I64, U64]],
    ggml_view_2d: [P, [P, P, I64, I64, U64, U64]],
    ggml_reshape_2d: [P, [P, P, I64, I64]],
    ggml_reshape_3d: [P, [P, P, I64, I64, I64]],
    ggml_reshape_4d: [P, [P, P, I64, I64, I64, I64]],
    ggml_cont: [P, [P, P]],
    ggml_cont_2d: [P, [P, P, I64, I64]],
    ggml_permute: [P, [P, P, I32, I32, I32, I32]],
    ggml_transpose: [P, [P, P]],
    ggml_soft_max_ext: [P, [P, P, P, F32, F32]],
    ggml_gelu: [P, [P, P]],
    ggml_gelu_quick: [P, [P, P]],
    ggml_gelu_erf: [P, [P, P]],
    ggml_silu: [P, [P, P]],
    ggml_sigmoid: [P, [P, P]],
    ggml_concat: [P, [P, P, P, I32]],
    ggml_conv_2d: [P, [P, P, P, I32, I32, I32, I32, I32, I32]],
    ggml_backend_init_by_type: [P, [I32, P]],
    ggml_backend_name: [S, [P]],
    ggml_backend_free: [V, [P]],
    ggml_backend_sched_new: [P, [P, P, I32, U64, B, B]],
    ggml_backend_sched_free: [V, [P]],
    ggml_backend_sched_reset: [V, [P]],
    ggml_backend_sched_alloc_graph: [B, [P, P]],
    ggml_backend_sched_graph_compute: [I32, [P, P]],
    ggml_backend_alloc_ctx_tensors: [P, [P, P]],
    ggml_backend_buffer_set_usage: [V, [P, I32]],
    ggml_backend_buffer_free: [V, [P]],
    ggml_backend_tensor_set: [V, [P, P, U64, U64]],
    ggml_backend_tensor_get: [V, [P, P, U64, U64]],
    gguf_set_part: [V, [S]],
    gguf_free: [V, [P]],
    gguf_find_key: [I64, [P, S]],
    gguf_get_arr_n: [U64, [P, I64]],
    gguf_get_arr_data: [P, [P, I64]],
    gguf_get_arr_str: [S, [P, I64, U64]],
    gguf_get_val_u32: [U32, [P, I64]],
    gguf_get_val_f32: [F32, [P, I64]],
    gguf_get_n_tensors: [I64, [P]],
    gguf_get_tensor_name: [S, [P, I64]],
    gguf_get_data_offset: [U64, [P]],
    gguf_get_tensor_offset: [U64, [P, I64]],
    gguf_get_tensor_size: [U64, [P, I64]],
  },
  'libggml-cpu': {
    ggml_backend_cpu_set_n_threads: [V, [P, I32]],
  },
  'libllama': {
    llama_backend_init: [V, []],
    llama_model_n_embd: [I32, [P]],
    llama_model_n_layer: [I32, [P]],
    llama_model_get_vocab: [P, [P]],
    llama_model_free: [V, [P]],
    llama_free: [V, [P]],
    llama_tokenize: [I32, [P, P, I32, P, I32, B, B]],
    llama_adapter_lora_init: [P, [P, S]],
    llama_set_adapters_lora: [I32, [P, P, U64, P]],
    llama_get_memory: [P, [P]],
    llama_memory_clear: [V, [P, B]],
    llama_set_causal_attn: [V, [P, B]],
    llama_get_embeddings_ith: [P, [P, I32]],
    llama_set_embeddings: [V, [P, B]],
    llama_get_logits_ith: [P, [P, I32]],
    llama_vocab_n_tokens: [I32, [P]],
    llama_vocab_is_eog: [B, [P, I32]],
    llama_token_to_piece: [I32, [P, I32, P, I32, I32, B]],
  },
  'libjnshim': {
    jn_quiet_logs: [V, []],
    jn_model_load: [P, [S, I32]],
    jn_context_new: [P, [P, I32, I32, I32, I32, I32, I32]],
    jn_decode: [I32, [P, I32, P, P, P, I32]],
    jn_ggml_init: [P, [U64, P, I32]],
    jn_context_new_capture: [P, [P, I32, I32, I32, I32, I32]],
    jn_capture_set: [V, [S]],
    jn_capture_get: [I64, [S, P, I64, P]],
    jn_capture_accumulate: [V, [I32]],
    jn_capture_sum: [I64, [S, P, I64, P]],
    jn_gguf_init: [P, [S, I32, P]],
    jn_to_float: [I32, [I32, P, P, I64]],
    jn_quantize: [U32, [S, S, I32, I32]],
    jn_quantize_ex: [U32, [S, S, I32, I32, S, S]],
    ggml_quantize_chunk: [U64, [I32, P, P, I64, I64, I64, P]],
    jn_clip_init: [P, [S, I32, I32, I32]],
    jn_clip_free: [V, [P]],
    jn_clip_n_embd: [I32, [P]],
    jn_clip_grid: [V, [P, I32, I32, P]],
    jn_clip_encode: [I32, [P, I32, P, I32, I32, P, I64]],
  },
};

const libs = [];
const fns = {};
// every symbol is looked up in each library in turn (ggml's registry functions sit in libggml, the tensor ops in
// libggml-base). macOS / Linux: the shim links the others, so opening it first resolves them from the same folder
// through its rpath. Windows has no rpath: the folder goes on PATH, and the DLLs are opened in dependency order
// (ggml-base, the backends, ggml, llama, mtmd, the shim) so each finds the ones it needs already loaded.
const LOOKUP = ['libjnshim', 'libllama', 'libggml', 'libggml-base', 'libggml-cpu', 'libmtmd'];
const open = (name) => {
  const file = fileOf(LIB, name);
  if (!file) throw new Error(`${name}.${EXT} is missing in ${LIB}: run \`npm run build-native\``);
  const lib = new ffi.DynamicLibrary(file);
  libs.push(lib);
  return lib;
};
let opened;
if (WIN) {
  const key = Object.keys(process.env).find((k) => k.toUpperCase() === 'PATH') || 'PATH';
  if (!(process.env[key] || '').split(path.delimiter).includes(LIB)) process.env[key] = LIB + path.delimiter + (process.env[key] || '');
  const backends = fs.readdirSync(LIB).filter((f) => /^(lib)?ggml-(?!base\.)[\w-]+\.dll$/i.test(f)).map((f) => f.slice(0, -4))
    .sort((a, b) => (/ggml-cpu$/i.test(b) ? 1 : 0) - (/ggml-cpu$/i.test(a) ? 1 : 0));        // ggml-cpu first, then cuda / vulkan / ...
  const byName = new Map();
  for (const name of ['libggml-base', ...backends, 'libggml', 'libllama', 'libmtmd', 'libjnshim']) {
    const id = name.replace(/^lib/, '').toLowerCase();
    if (!byName.has(id)) byName.set(id, open(name));
  }
  opened = LOOKUP.map((name) => byName.get(name.replace(/^lib/, '').toLowerCase()));
} else {
  opened = LOOKUP.map(open);
}
for (const group of Object.values(defs)) {
  for (const [k, v] of Object.entries(group)) {
    if (!v) continue;
    let raw = null;
    for (const lib of opened) {
      try { raw = lib.getFunctions({ [k]: { arguments: v[1], return: v[0] === S ? P : v[0] } })[k]; break; } catch { /* not in this one */ }
    }
    if (!raw) throw new Error('native symbol not found: ' + k);
    const big = v[1].map((t) => t === I64 || t === U64);
    const ptr = v[1].map((t) => t === P);
    const bool = v[1].map((t) => t === B);
    const str = v[0] === S;
    fns[k] = (...a) => {
      for (let i = 0; i < a.length; i++) {
        if (big[i] && typeof a[i] === 'number') a[i] = BigInt(a[i]);
        else if (ptr[i] && (a[i] === null || a[i] === undefined)) a[i] = 0n;
        else if (bool[i]) a[i] = a[i] ? 1 : 0;
      }
      const r = raw(...a);
      return str ? (r ? ffi.toString(r) : null) : r;
    };
  }
}

export const N = fns;

// ---- memory helpers ---------------------------------------------------------------------------------------------------------
export const readF32 = (ptr, n) => new Float32Array(ffi.toArrayBuffer(ptr, n * 4));
export const readI32 = (ptr, n) => new Int32Array(ffi.toArrayBuffer(ptr, n * 4));
export const readPtr = (ptr, off = 0) => ffi.getUint64(ptr, off);

// struct ggml_tensor: type (int32) at 0, buffer at 8, ne[4] (int64) at 16, nb[4] (size_t) at 48
export const T = {
  type: (t) => ffi.getInt32(t, 0),
  ne: (t, i) => Number(ffi.getInt64(t, 16 + 8 * i)),
  nb: (t, i) => Number(ffi.getUint64(t, 48 + 8 * i)),
};

export const GGML = { F32: 0, F16: 1, DEV_CPU: 0, DEV_GPU: 1, DEV_IGPU: 2, USAGE_WEIGHTS: 1 };
