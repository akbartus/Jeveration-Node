<p align="center"><img src="public/img/logo-wordmark.svg" alt="Jeveration Node" width="420"></p>

# Jeveration Node

Run the [Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration) image model on your Mac. Jeveration Node is
a small **Node.js wrapper** around llama.cpp with a simple web page. It runs fully on your computer (Apple Silicon, GPU
or CPU), with no cloud and no Python.

What you can do: draw pictures from text, edit them ("make it night"), map and view a room in 3D, and chat.

Download one model file from [Hugging Face](https://huggingface.co/Akbartus/Jeveration-Node-GGUF) and put it in
`models/`:

| File | Size | Precision |
|---|---|---|
| [`Jeveration-8bit.gguf`](https://huggingface.co/Akbartus/Jeveration-Node-GGUF/resolve/main/Jeveration-8bit.gguf) | 7.2 GB | 8-bit: original quality (default) |
| [`Jeveration-4bit-mix.gguf`](https://huggingface.co/Akbartus/Jeveration-Node-GGUF/resolve/main/Jeveration-4bit-mix.gguf) | 6.0 GB | mostly 4-bit: smaller, a little less exact |

Both files hold the same parts:

- **Language model:** Qwen3.5-4B with Jeveration's LoRA (on for drawing, off for chat).
- **Picture part:** writes the picture codes and turns them into an image (TA-TiTok decoder, CLIP text encoder), plus
  the room-map heads (objects, depth, surfaces).
- **Vision part:** reads pictures, for questions and edits.
- **Guide maps:** HED edges and Depth Anything V2 Small (79 MB).

You need only one file: everything is inside it.

## Screenshots

<table>
<tr>
<td width="50%"><img src="docs/screenshots/create.jpg" alt="Create: four pictures from one description"><br><b>Create</b>: four pictures from one sentence, in about 4 s.</td>
<td width="50%"><img src="docs/screenshots/edit.jpg" alt="Edit: before and after"><br><b>Edit</b>: "make it a snowy winter night", with a before/after slider.</td>
</tr>
<tr>
<td width="50%"><img src="docs/screenshots/maps.jpg" alt="Room maps: objects"><br><b>Room maps</b>: what is where (sofa, table, wall, floor...).</td>
<td width="50%"><img src="docs/screenshots/maps-3d.jpg" alt="3D view of the room"><br><b>3D</b>: the same room as a 3D view you can turn around.</td>
</tr>
</table>

## What it does

- **Create:** type what you want to see and get one or more pictures.
- **Edit:** change a picture with words ("make it night"), undo any step, and compare before and after.
- **Maps & 3D:** see what is where in a room, how far away it is, and turn the room around in 3D.
- **Chat:** ask the model anything, or ask about a picture.

Switch between **GPU** and **CPU**, and between the two model files, at the top of the page.

## Needs

- **macOS on Apple Silicon** (Metal).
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

What the commands do:

- `npm install` gets the one library the page needs (three.js, for the 3D view).
- `npm run build-native` downloads llama.cpp, applies three small patches and builds it for your Mac (a few minutes,
  once). Add `-- --cpu` to build without GPU support.
- `npm start` starts the app. Use `PORT=7861 npm start` for another port, or `npm start -- --cpu` to start on the CPU.

## How it works

```
web page  ──►  Node.js (src/*.js)  ──node:ffi──►  llama.cpp + ggml  ──►  GPU (Metal) or CPU
```

- The **web page** talks to a small **Node.js server** on your Mac.
- The server is a **Node.js wrapper**: it calls llama.cpp directly through Node's built-in `node:ffi`, with no Python
  and no separate C++ program. A tiny C++ helper (about 130 lines) only passes along a few calls `node:ffi` can't make
  itself.
- **Pictures:** the model writes 128 picture codes, then redraws the least sure half twice; this fixes most broken
  hands and faces.
- **Edits:** the model describes the picture, rewrites the description with your change, and redraws it over the
  picture's own outlines, so the layout stays. Colours, light, season and style work well; adding or removing things
  often doesn't.
- **Maps:** edges and depth come from two small networks inside the model file, run in JavaScript.

## Speed

Measured on a MacBook with an Apple M5 Pro (64 GB). "CPU" means the same Mac with the GPU switched off.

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
- Other Macs will differ: one with fewer cores or less memory may be several times slower.

## Limits

- **`node:ffi` is experimental** in Node 26; its API may change.
- **Tested on macOS** (Apple Silicon).
- **Pictures are 512 px squares.** Wide, tall and 1024 are made from them.
- The server answers one request at a time. It listens on 127.0.0.1; set `HOST=0.0.0.0` to serve other
  machines, but only on a network you trust: there is no password.

## Files

| Path | What |
|---|---|
| `bin/server.js`, `public/` | the server and the page (`public/room3d.js`: 3D room view) |
| `bin/start.js` | the `jeveration` command: starts the server with `--experimental-ffi` (or `build-native`) |
| `bin/build-native.js` | builds the native libraries |
| `src/jeveration.js` | sampling, correction rounds, best of, chat, edits |
| `src/backbone.js`, `src/imagenet.js` | the language model and the image parts (ggml graphs built from JS) |
| `src/annotators.js` | HED and Depth Anything V2 Small in plain JS |
| `src/ffi.js` | the native functions, through `node:ffi` |
| `src/clip_score.js`, `src/clip_bpe.js` | optional CLIP scoring and the CLIP tokenizer |
| `src/upscale.js`, `src/dense_view.js`, `src/image.js`, `src/rng.js` | 1024 tiles, map colours, PNG, random numbers |
| `native/` | CMake project, patches, shim (`native/lib`: the built libraries) |
| `.github/workflows/native.yml` | prebuilt libraries for macOS on Apple Silicon |

## Credit and licence

- **Jeveration:** The Jeveration Authors, [linlinlinlinsdada/Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration), Apache 2.0.
- **Built on:** Qwen3.5-4B (Alibaba Cloud), TA-TiTok (Bytedance) and CLIP (OpenAI).
- **Runtime:** ported from [Teveration 2](https://github.com/DmitrofNETDev/Teveration-2) by DmitrofNET (Apache 2.0).
- **Libraries:** [PrismML's llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp) (MIT).
- **Annotators:**
  - HED: ControlNet's HED annotator, [lllyasviel/Annotators](https://huggingface.co/lllyasviel/Annotators) (Apache 2.0, as
    [stated by its author](https://github.com/lllyasviel/ControlNet-v1-1-nightly/blob/main/annotator/hed/__init__.py)).
  - Depth: [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) (Apache 2.0).
