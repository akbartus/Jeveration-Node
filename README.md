<p align="center"><img src="public/img/logo-wordmark.svg" alt="Jeveration Node" width="420"></p>

# Jeveration Node

The Jeveration image model in one GGUF file, run fully locally from Node.js with a web page: draw pictures, change them
by instruction, and talk to the model. Runs on the graphics card or on the processor (switch in the page).

| File | Size | What |
|---|---|---|
| [`Jeveration-8bit.gguf`](https://huggingface.co/Akbartus/Jeveration-Node-GGUF/resolve/main/Jeveration-8bit.gguf) | 7.2 GB | the original model in 8 bits: backbone, LoRA, image part, vision tower, chat, guide-map networks |
| [`Jeveration-4bit-mix.gguf`](https://huggingface.co/Akbartus/Jeveration-Node-GGUF/resolve/main/Jeveration-4bit-mix.gguf) | 6.0 GB | the same in a 4-bit mix (importance-weighted); a little less faithful |

Each file is complete: it also carries the two guide-map networks (HED edges and Depth Anything V2 Small, 79 MB, as
tensors `ann.*` that the native loader skips). Download them from [Hugging Face](https://huggingface.co/Akbartus/Jeveration-Node-GGUF) (each file page shows its SHA-256) and put them in
`models/` (see `models/README.md`); they are too big for GitHub. Pick the model and **GPU / CPU** in the page
(top right).

## What it does

Three tabs that share one **Your pictures** strip:

- **Create:** describe a picture or ask anything ("4 pictures of a lighthouse at night", "a wide photo of a lake").
  Settings as buttons: how many, shape (square, wide, tall), detail (512, or Sharp: 1024 redrawn in 9 tiles), best of.
  Every picture has Edit, More like this, Save and more.
- **Edit:** change one picture step by step ("make the sofa red", then "make it night"). Quick buttons for light, season,
  style (Ghibli, anime, watercolor, colorize) and colour; Undo/Redo, before/after Compare, and every version kept.
- **Maps & 3D:** what is where in a room (13 indoor classes), depth in metres, surface directions, and the room in 3D;
  or a new picture with the same outlines or layout ("a red sports car").
- First-visit examples, a Help panel (`?`), tips while you type, light and dark themes, works on phone-size screens.
- **GPU / CPU** and the model file are switched in the header.

## Needs

- **macOS on Apple Silicon** (Metal). Windows and Linux are prepared but untested (see Windows and Limits).
- **Node 26 or newer**: the engine uses Node's built-in, still experimental `node:ffi`.
- **cmake, git and a C++ compiler** (Xcode command line tools) to build the native libraries.
- About 8 GB of free memory for the 8-bit file.

## Run

```bash
npm install
```
```bash
npm run build-native
```
```bash
npm start
```

Then open http://127.0.0.1:7860.

`npm run build-native` (`bin/build-native.js`; `sh native/build.sh` still works and calls it) clones PrismML's
llama.cpp fork at a pinned commit into `vendor/`, applies three small patches from `native/patches`, and builds the
libraries plus a small forwarding shim (`native/CMakeLists.txt`) into `native/lib`. Options: `-- --cuda`, `-- --vulkan`,
`-- --cpu` (macOS without Metal), or any `-DGGML_...=...` for cmake.

As a command (from `npm pack`, or `npm install -g jeveration-node` once it is published): `jeveration --models DIR`
(`--cpu`, `PORT`, `HOST` as above; default models folder: `./models` in the current folder). The package carries no
model files: put them in that folder. Without a prebuilt
`jeveration-node-<platform>-<arch>` package, build the libraries once with `jeveration build-native`.

## Windows

Untested on real Windows: prepared and checked on a Mac only. Needs:

- **Windows 10/11, x64**, about 8 GB of free memory.
- **Node 26 or newer**, **Git**, **CMake** (3.14+), and **Visual Studio 2022 Build Tools** with the
  "Desktop development with C++" workload.

In a normal Command Prompt or PowerShell (git, cmake and node on PATH), in this folder:

```bat
npm install
npm run build-native
npm start
```

`npm run build-native -- --cuda` (needs the CUDA Toolkit) or `npm run build-native -- --vulkan` (needs the Vulkan SDK)
builds a GPU backend; the default is CPU only, which works but draws much more slowly than a GPU. The DLLs
(`ggml-base.dll`, `ggml.dll`, `llama.dll`, `mtmd.dll`, `jnshim.dll`, ...) land in `native\lib`. Put the model files in
`models\` as on macOS; to be safe, keep their path plain ASCII. With CUDA, the CUDA runtime DLLs must be on PATH (the toolkit's
installer does that).

## How it works

```
Node (src/*.js)  ──node:ffi──►  libllama + libggml + libmtmd  (PrismML fork)  ──►  GPU (Metal) / CPU
                 └─────────►   libjnshim (≈130 lines of C++, forwarding only)
```

The engine is a JavaScript port of Teveration 2's runtime. The shim exists only because `node:ffi` can't pass a C
struct by value. The guide-map networks (`src/annotators.js`) run in plain JavaScript with Apple Accelerate, about
1 s each; on Windows and Linux their matrix products go to ggml on the CPU instead (on a Mac: about 1.2 s for HED,
1.7 s for depth; `JEVERATION_NO_ACCELERATE=1` forces it).

- **Correction rounds:** after the single pass, the least confident half of the 128 picture codes is redrawn twice, at
  temperature 0.6. This fixes most broken bodies, hands and faces, for about 0.35 s.
- **Best of:** makes several pictures and keeps the one the model's own judge rates highest. Optional CLIP scoring:
  put OpenAI's `open_clip_model.safetensors` (ViT-L/14-336) in `models/`.
- **Edits:** the vision part describes the picture, the chat part rewrites that with the change first, and the picture
  is redrawn over its own HED edges, so the layout stays. Colours, materials, light, time of day and styles work well;
  adding or removing objects mostly doesn't (the model has no edit training).

## Speed

Measured on 2026-12-08 through the server and the page's own API calls (time until the result is back), on a MacBook
with an **Apple M5 Pro** (18 CPU cores, 20-core GPU, 64 GB), Node 26.12, after one warm-up picture. CPU = the same Mac
with the GPU switched off (`--cpu` or the page's GPU / CPU switch; 9 threads).

| Task | 8-bit, GPU | 4-bit, GPU | 8-bit, CPU | 4-bit, CPU |
|---|---|---|---|---|
| Load the model | 0.8 s | 0.8 s | 1.8 s | 1.5 s |
| 1 picture, 512 | 0.9 s | 0.8 s | 4.7 s | 5.2 s |
| 4 pictures, 512 | 3.4 s | 3.4 s | 18.9 s | 20.4 s |
| 1 picture, Sharp 1024 (9 tiles) | 14.1 s | 14.6 s | 249 s | 255 s |
| Chat: short answer | 0.3 s | 0.3 s | 1.2 s | 1.3 s |
| Question about a picture | 6.9 s | 5.2 s | 27.0 s | 26.4 s |
| Edit ("make it night") | 4.8 s | 4.2 s | 50.9 s | 51.4 s |
| Style (watercolor) | 1.5 s | 1.4 s | 27.6 s | 28.6 s |
| Room maps (objects, depth, surfaces) | 2.2 s | 2.3 s | 45.3 s | 46.6 s |
| New picture with the same outlines | 2.5 s | 2.4 s | 28.2 s | 28.5 s |

- The 4-bit file is about as fast as the 8-bit one; it saves 1.2 GB of disk and memory, not time.
- On the CPU, drawing stays usable (about 5 s a picture). Everything that reads a picture first (questions, edits,
  styles, maps) takes 25–50 s, and Sharp 1024 about 4 minutes.
- Other computers will differ: a slower CPU, or Windows/Linux builds (untested), may be several times slower.

## Tested and not kept

Measured on 16 prompts × 2 seeds, scored by CLIP and by a yes/no checklist the vision part answers:

- **Rewriting the prompt into a detailed scene first:** slightly worse (CLIP 0.2995 against 0.3036).
- **Draw, check what's missing, redraw:** fixes a real miss now and then, but not reliably.
- **Classifier-free guidance (1.5–4):** small, noisy gains (27 → 29–31 of 32 fully correct), crisper but harsher
  pictures, no missing objects added. Left off.

## Limits

- **`node:ffi` is experimental** in Node 26; its API may change.
- **macOS only, as tested.** Windows: see above. On Linux, `npm run build-native` builds `.so` files (CPU; add
  `-- --cuda` or `-- --vulkan` for a GPU), also untested. Both use ggml on the CPU for the guide maps instead of
  Accelerate.
- **Pictures are 512 px squares.** Wide, tall and 1024 are made from them.
- The server answers one request at a time. It listens on 127.0.0.1; set `HOST=0.0.0.0` to serve other machines.

## Files

| Path | What |
|---|---|
| `bin/server.js`, `public/` | the server and the page (`public/room3d.js`: 3D room view) |
| `bin/start.js` | the `jeveration` command: starts the server with `--experimental-ffi` (or `build-native`) |
| `bin/build-native.js` | builds the native libraries (macOS, Linux, Windows) |
| `src/jeveration.js` | sampling, correction rounds, best of, chat, edits |
| `src/backbone.js`, `src/imagenet.js` | the language model and the image parts (ggml graphs built from JS) |
| `src/annotators.js` | HED and Depth Anything V2 Small in plain JS |
| `src/ffi.js` | the native functions, through `node:ffi` |
| `src/clip_score.js`, `src/clip_bpe.js` | optional CLIP scoring and the CLIP tokenizer |
| `src/upscale.js`, `src/dense_view.js`, `src/image.js`, `src/rng.js` | 1024 tiles, map colours, PNG, random numbers |
| `native/` | CMake project, patches, shim (`native/lib`: the built libraries) |
| `.github/workflows/native.yml` | prebuilt libraries per platform (macOS arm64, Linux x64, Windows x64) |

## Credit and licence

- **Jeveration:** The Jeveration Authors, [linlinlinlinsdada/Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration), Apache 2.0.
- **Built on:** Qwen3.5-4B (Alibaba Cloud), TA-TiTok (Bytedance) and CLIP (OpenAI).
- **Runtime:** ported from [Teveration 2](https://github.com/DmitrofNETDev/Teveration-2) by DmitrofNET (Apache 2.0).
- **Libraries:** [PrismML's llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp) (MIT).
- **Annotators:**
  - HED: ControlNet's HED annotator, [lllyasviel/Annotators](https://huggingface.co/lllyasviel/Annotators).
  - Depth: [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) (Apache 2.0).

See NOTICE.
