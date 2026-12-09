// Jeveration-Node shim: forwarding only, no model logic.
//
// Node's built-in FFI (node:ffi) passes numbers and pointers, but not C structs by value. A few llama.cpp / ggml / clip
// calls take or return a struct by value, and the vision tower is only reachable through clip.h's C++ image type.
// Each function here fills that struct from plain arguments and calls the library. Everything else is called from JS.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "clip.h"
#include "clip-impl.h"
#include "mtmd.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#define JN extern "C" __declspec(dllexport)
#else
#define JN extern "C" __attribute__((visibility("default")))
#endif

static void jn_quiet(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

JN void jn_quiet_logs() {
    llama_log_set(jn_quiet, nullptr);
    mtmd_log_set(jn_quiet, nullptr);
}

// ---- llama ------------------------------------------------------------------------------------------------------------------
JN llama_model * jn_model_load(const char * path, int n_gpu_layers) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    mp.progress_callback = [](float, void *) { return true; };     // no progress dots
    return llama_model_load_from_file(path, mp);
}

JN llama_context * jn_context_new(llama_model * model, int n_ctx, int n_batch, int n_ubatch, int n_outputs_max,
                                  int n_threads, int flash_attn) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_batch;
    cp.n_ubatch = n_ubatch;
    cp.n_outputs_max = n_outputs_max;
    cp.n_seq_max = 1;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.no_perf = true;
    cp.flash_attn_type = flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return llama_init_from_model(model, cp);
}

// one batch, all in sequence 0: either tokens or embeddings; pos as llama.cpp wants it (n, or 4 n section-major for M-RoPE)
JN int jn_decode(llama_context * ctx, int n, const llama_token * tokens, const float * embd, const llama_pos * pos, int outputs) {
    std::vector<int32_t> n_seq(n, 1);
    llama_seq_id seq0 = 0;
    std::vector<llama_seq_id *> seq(n, &seq0);
    std::vector<int8_t> out(n, outputs ? 1 : 0);
    llama_batch b = {};
    b.n_tokens = n;
    b.token = const_cast<llama_token *>(tokens);
    b.embd = const_cast<float *>(embd);
    b.pos = const_cast<llama_pos *>(pos);
    b.n_seq_id = n_seq.data();
    b.seq_id = seq.data();
    b.logits = out.data();
    return llama_decode(ctx, b);
}

// ---- ggml / gguf ------------------------------------------------------------------------------------------------------------
JN ggml_context * jn_ggml_init(size_t mem_size, void * mem_buffer, int no_alloc) {
    ggml_init_params ip = {mem_size, mem_buffer, no_alloc != 0};
    return ggml_init(ip);
}

JN gguf_context * jn_gguf_init(const char * path, int no_alloc, ggml_context ** ctx_out) {
    gguf_init_params gp = {no_alloc != 0, ctx_out};
    return gguf_init_from_file(path, gp);
}

// any stored type to float32 (the type's own row converter)
JN int jn_to_float(int type, const void * src, float * dst, int64_t n) {
    const ggml_type_traits * tt = ggml_get_type_traits((ggml_type) type);
    if (!tt || !tt->to_float) return 0;
    tt->to_float(src, dst, n);
    return 1;
}

// ---- vision tower (clip.h) --------------------------------------------------------------------------------------------------
JN clip_ctx * jn_clip_init(const char * path, int use_gpu, int image_max_tokens, int flash_attn) {
    clip_context_params cp = {};
    cp.use_gpu = use_gpu != 0;
    cp.flash_attn_type = flash_attn ? CLIP_FLASH_ATTN_TYPE_AUTO : CLIP_FLASH_ATTN_TYPE_DISABLED;
    cp.warmup = false;
    cp.image_max_tokens = image_max_tokens;
    return clip_init(path, cp).ctx_v;
}

JN void jn_clip_free(clip_ctx * c) { clip_free(c); }
JN int jn_clip_n_embd(clip_ctx * c) { return clip_n_mmproj_embd(c); }

static void jn_fill(clip_image_f32 & img, const float * rgb, int w, int h) {
    img.set_size({w, h}, false, false);
    std::vector<float> buf(rgb, rgb + (size_t) w * h * 3);
    img.cpy_buf(buf);
}

// grid of output tokens for a w x h picture: out[0] = gw, out[1] = gh, out[2] = total
JN void jn_clip_grid(clip_ctx * c, int w, int h, int * out) {
    clip_image_f32 img;
    std::vector<float> z((size_t) w * h * 3, 0.0f);
    jn_fill(img, z.data(), w, h);
    out[0] = clip_n_output_tokens_x(c, &img);
    out[1] = clip_n_output_tokens_y(c, &img);
    out[2] = clip_n_output_tokens(c, &img);
}

// rgb: interleaved, already normalised to [-1, 1]; out: total * n_embd floats
JN int jn_clip_encode(clip_ctx * c, int n_threads, const float * rgb, int w, int h, float * out, int64_t out_n) {
    clip_image_f32 img;
    jn_fill(img, rgb, w, h);
    std::vector<float> res((size_t) out_n);
    if (!clip_image_encode(c, n_threads, &img, res)) return 0;
    memcpy(out, res.data(), (size_t) out_n * sizeof(float));
    return 1;
}

// quantize a backbone GGUF (llama.cpp's own quantizer) to ftype, e.g. 7 = Q8_0, 15 = Q4_K_M; 0 = success
JN uint32_t jn_quantize(const char * in, const char * out, int ftype, int n_threads) {
    llama_model_quantize_params p = llama_model_quantize_default_params();
    p.ftype = (llama_ftype) ftype;
    p.nthread = n_threads;
    return llama_model_quantize(in, out, &p);
}

// the same with an importance matrix and per-tensor types:
//   imatrix: a file of records [u32 name length][name][u32 n][n floats] (mean squared input per column), or NULL
//   overrides: "regex=ggml_type;regex=ggml_type" (first match wins), or NULL / ""
JN uint32_t jn_quantize_ex(const char * in, const char * out, int ftype, int n_threads, const char * imatrix, const char * overrides) {
    llama_model_quantize_params p = llama_model_quantize_default_params();
    p.ftype = (llama_ftype) ftype;
    p.nthread = n_threads;
    std::vector<std::string> names; std::vector<std::vector<float>> values; std::vector<llama_model_imatrix_data> im;
    if (imatrix && *imatrix) {
        FILE * f = fopen(imatrix, "rb");
        if (!f) return 101;
        uint32_t len;
        while (fread(&len, 4, 1, f) == 1) {
            std::string nm(len, '\0'); uint32_t n;
            if (fread(&nm[0], 1, len, f) != len || fread(&n, 4, 1, f) != 1) { fclose(f); return 102; }
            std::vector<float> v(n);
            if (fread(v.data(), 4, n, f) != n) { fclose(f); return 103; }
            names.push_back(nm); values.push_back(std::move(v));
        }
        fclose(f);
        for (size_t i = 0; i < names.size(); i++) im.push_back({ names[i].c_str(), values[i].data(), values[i].size() });
        im.push_back({ nullptr, nullptr, 0 });
        p.imatrix = im.data();
    }
    std::vector<std::string> pats; std::vector<llama_model_tensor_override> ov;
    if (overrides && *overrides) {
        std::string s(overrides); size_t a = 0;
        while (a < s.size()) {
            size_t b = s.find(';', a); if (b == std::string::npos) b = s.size();
            std::string item = s.substr(a, b - a); size_t eq = item.rfind('=');
            if (eq != std::string::npos) pats.push_back(item.substr(0, eq) + "\x01" + item.substr(eq + 1));
            a = b + 1;
        }
        for (auto & it : pats) { size_t k = it.find('\x01'); ov.push_back({ nullptr, (ggml_type) std::stoi(it.substr(k + 1)) }); it.resize(k); }
        for (size_t i = 0; i < pats.size(); i++) ov[i].pattern = pats[i].c_str();
        ov.push_back({ nullptr, GGML_TYPE_COUNT });
        p.tt_overrides = ov.data();
    }
    return llama_model_quantize(in, out, &p);
}

// ---- activation capture (research: lining up two backbones layer by layer) ------------------------------------------------------
// A context made with jn_context_new_capture copies every graph tensor whose name is in the capture list (e.g.
// "attn_norm-3") to host memory after it is computed. jn_capture_get reads one back: [ne0 x ne1] floats, ne0 fastest.
#include <map>
#include <set>
#include <string>
static std::set<std::string> g_cap_names;
static std::map<std::string, std::vector<float>> g_cap_data;
static std::map<std::string, std::pair<int64_t, int64_t>> g_cap_shape;
static bool g_cap_accum = false;
static std::map<std::string, std::vector<double>> g_cap_sum;
static std::map<std::string, int64_t> g_cap_count;

static bool jn_capture_cb(ggml_tensor * t, bool ask, void *) {
    const bool want = g_cap_names.count(t->name) > 0;
    if (ask) return want;
    if (!want) return true;
    const int64_t n = ggml_nelements(t);
    auto & v = g_cap_data[t->name];
    v.resize(n);
    if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) ggml_backend_tensor_get(t, v.data(), 0, n * sizeof(float));
    else if (t->type == GGML_TYPE_F16 && ggml_is_contiguous(t)) {
        std::vector<ggml_fp16_t> h(n);
        ggml_backend_tensor_get(t, h.data(), 0, n * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(h.data(), v.data(), n);
    } else { v.clear(); fprintf(stderr, "capture: %s is not a contiguous f32/f16 tensor\n", t->name); return true; }
    if (g_cap_accum) {                         // importance matrix: sum of squares per column, over all rows of all passes
        const int64_t d = t->ne[0], rows = n / d;
        auto & acc = g_cap_sum[t->name];
        if (acc.size() != (size_t) d) acc.assign(d, 0.0);
        for (int64_t r = 0; r < rows; r++) for (int64_t c = 0; c < d; c++) { const double x = v[r * d + c]; acc[c] += x * x; }
        g_cap_count[t->name] += rows;
    }
    g_cap_shape[t->name] = { t->ne[0], n / t->ne[0] };
    return true;
}

// accumulate mode: keep sums of squares per column (jn_capture_sum) instead of only the last pass
JN void jn_capture_accumulate(int on) { g_cap_accum = on != 0; g_cap_sum.clear(); g_cap_count.clear(); }
// mean square per column of one tensor into out (at most max); returns the column count (0: none), rows seen in *rows
JN int64_t jn_capture_sum(const char * name, float * out, int64_t max, int64_t * rows) {
    auto it = g_cap_sum.find(name);
    if (it == g_cap_sum.end()) return 0;
    const int64_t d = std::min<int64_t>(max, (int64_t) it->second.size()), cnt = g_cap_count[name];
    for (int64_t c = 0; c < d; c++) out[c] = (float) (it->second[c] / std::max<int64_t>(1, cnt));
    *rows = cnt;
    return (int64_t) it->second.size();
}

JN llama_context * jn_context_new_capture(llama_model * model, int n_ctx, int n_batch, int n_ubatch, int n_outputs_max, int n_threads) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_batch; cp.n_ubatch = n_ubatch; cp.n_outputs_max = n_outputs_max; cp.n_seq_max = 1;
    cp.n_threads = n_threads; cp.n_threads_batch = n_threads;
    cp.embeddings = true; cp.pooling_type = LLAMA_POOLING_TYPE_NONE; cp.no_perf = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = jn_capture_cb; cp.cb_eval_user_data = nullptr;
    return llama_init_from_model(model, cp);
}

// names: separated by commas; replaces the list and drops what was captured
JN void jn_capture_set(const char * names) {
    g_cap_names.clear(); g_cap_data.clear(); g_cap_shape.clear();
    std::string s(names), cur;
    for (char c : s) { if (c == ',') { if (!cur.empty()) g_cap_names.insert(cur); cur.clear(); } else cur += c; }
    if (!cur.empty()) g_cap_names.insert(cur);
}

// copies at most max floats of one captured tensor to out; returns its row length ne0 (0: not captured), rows in *rows
JN int64_t jn_capture_get(const char * name, float * out, int64_t max, int64_t * rows) {
    auto it = g_cap_data.find(name);
    if (it == g_cap_data.end() || it->second.empty()) return 0;
    const int64_t n = std::min<int64_t>(max, (int64_t) it->second.size());
    memcpy(out, it->second.data(), n * sizeof(float));
    *rows = g_cap_shape[name].second;
    return g_cap_shape[name].first;
}
