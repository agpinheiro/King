// golden.exe - reference-data tool for King (phase F1).
// Links against the public llama.cpp C API only. See README.md.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ---------------------------------------------------------------- npy writer
static bool write_npy(const fs::path & path, const char * descr, const std::vector<int64_t> & shape, const void * data, size_t nbytes) {
    std::string sh = "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        sh += std::to_string(shape[i]);
        if (shape.size() == 1 || i + 1 < shape.size()) sh += ",";
        if (i + 1 < shape.size()) sh += " ";
    }
    sh += ")";
    std::string hdr = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': " + sh + ", }";
    // total = 10 + hdr + pad + '\n' must be a multiple of 64
    size_t total = 10 + hdr.size() + 1;
    hdr.append((64 - total % 64) % 64, ' ');
    hdr += '\n';
    FILE * f = fopen(path.string().c_str(), "wb");
    if (!f) return false;
    const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    uint16_t hl = (uint16_t) hdr.size();
    fwrite(magic, 1, 8, f);
    fwrite(&hl, 2, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    fwrite(data, 1, nbytes, f);
    fclose(f);
    return true;
}

// ---------------------------------------------------------------- dump state
struct dump_state {
    bool active = false;
    fs::path dir;
    std::map<std::string, int> seen;   // name -> count (duplicates get "#n")
    std::vector<std::string> skipped;  // unsupported dtype
    size_t n_written = 0;
    size_t bytes = 0;
};
static dump_state g_dump;
static std::vector<std::string> g_only;   // --only: dump just these names (exact, before the "#n" suffix)

static std::string sanitize(const char * s) {
    std::string r(s);
    for (char & c : r) {
        if (!(isalnum((unsigned char) c) || c == '-' || c == '_' || c == '.')) c = '_';
    }
    return r;
}

static bool eval_cb(struct ggml_tensor * t, bool ask, void *) {
    if (!g_dump.active) return false;              // outside dump steps: normal scheduling, no splits
    if (t->name[0] == 0) return false;             // anonymous op, not interesting
    if (!g_only.empty() && std::find(g_only.begin(), g_only.end(), sanitize(t->name)) == g_only.end()) return false;
    if (ask) return true;

    const char * descr = nullptr;
    size_t esz = 0;
    bool bf16 = false;
    switch (t->type) {
        case GGML_TYPE_F32:  descr = "<f4"; esz = 4; break;
        case GGML_TYPE_F16:  descr = "<f2"; esz = 2; break;
        case GGML_TYPE_I32:  descr = "<i4"; esz = 4; break;
        case GGML_TYPE_I64:  descr = "<i8"; esz = 8; break;
        case GGML_TYPE_BF16: descr = "<f4"; esz = 2; bf16 = true; break;
        default: break;
    }
    std::string name = sanitize(t->name);
    int n = ++g_dump.seen[name];
    if (n > 1) name += "#" + std::to_string(n);
    if (!descr) { g_dump.skipped.push_back(name + " (" + ggml_type_name(t->type) + ")"); return true; }

    const int64_t ne0 = t->ne[0], ne1 = t->ne[1], ne2 = t->ne[2], ne3 = t->ne[3];
    std::vector<uint8_t> buf((size_t) (ne0 * ne1 * ne2 * ne3) * esz);
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    } else if (t->nb[0] == esz) {
        size_t o = 0;
        for (int64_t i3 = 0; i3 < ne3; ++i3)
            for (int64_t i2 = 0; i2 < ne2; ++i2)
                for (int64_t i1 = 0; i1 < ne1; ++i1) {
                    ggml_backend_tensor_get(t, buf.data() + o, i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1], ne0 * esz);
                    o += ne0 * esz;
                }
    } else {
        g_dump.skipped.push_back(name + " (nb0 != elem size)");
        return true;
    }
    std::vector<float> f32;
    const void * out = buf.data();
    size_t out_bytes = buf.size();
    if (bf16) {   // widen to f32: numpy has no bfloat16
        const uint16_t * s = (const uint16_t *) buf.data();
        f32.resize(buf.size() / 2);
        for (size_t i = 0; i < f32.size(); ++i) { uint32_t u = (uint32_t) s[i] << 16; memcpy(&f32[i], &u, 4); }
        out = f32.data(); out_bytes = f32.size() * 4;
    }
    // numpy shape = reversed ne, leading 1s stripped (keep >= 1 dim)
    std::vector<int64_t> shape = {ne3, ne2, ne1, ne0};
    while (shape.size() > 1 && shape.front() == 1) shape.erase(shape.begin());
    if (write_npy(g_dump.dir / (name + ".npy"), descr, shape, out, out_bytes)) {
        g_dump.n_written++;
        g_dump.bytes += out_bytes;
    } else {
        fprintf(stderr, "golden: cannot write %s\n", name.c_str());
    }
    return true;
}

// ---------------------------------------------------------------- helpers
struct top_entry { int id; float logit; };

static std::vector<top_entry> top_k(const float * logits, int n_vocab, int k) {
    std::vector<int> idx(n_vocab);
    for (int i = 0; i < n_vocab; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);   // ties: lowest id
    });
    std::vector<top_entry> r;
    for (int i = 0; i < k; ++i) r.push_back({idx[i], logits[idx[i]]});
    return r;
}

static std::string top_json(const std::vector<top_entry> & t) {
    std::string s = "[";
    char b[64];
    for (size_t i = 0; i < t.size(); ++i) {
        snprintf(b, sizeof b, "%s[%d, %.9g]", i ? ", " : "", t[i].id, t[i].logit);
        s += b;
    }
    return s + "]";
}

static std::string ids_json(const std::vector<llama_token> & v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
    return s + "]";
}

static void usage(const char * a0) {
    printf(
        "usage: %s <dump|greedy> [options]\n"
        "  -m, --model PATH      GGUF, first shard (default: $KING_MODEL)\n"
        "  -f, --prompt FILE     prompt text file (raw bytes, parse_special = true)\n"
        "  -o, --out DIR         output directory (created)\n"
        "  -c, --ctx N           n_ctx (default 4096)\n"
        "  -n, --n-gen N         generated tokens (default 16 for dump, 1000 for greedy)\n"
        "  --dump-steps LIST     dump mode: comma list, 'prompt' and/or decode step indexes (default prompt,0,1)\n"
        "  --kv TYPE             KV cache type: f16 (default), q8_0, q4_0\n"
        "  --ubatch N            n_batch = n_ubatch (default 2048); prompt must fit in one batch\n"
        "  --threads N           CPU threads (default 8)\n"
        "  --only LIST           dump mode: comma list of tensor names to dump (e.g. l_out-31,result_output); default all\n"
        "  --stop-eog            stop at an end-of-generation token (default: keep going)\n"
        "  -h, --help\n"
        "Decode step k feeds generated token k (g_k) and produces g_(k+1). Prompt step = the prompt batch.\n"
        "Always n_gpu_layers=99, no fitting, flash attention on, 1 sequence, greedy argmax.\n", a0);
}

int main(int argc, char ** argv) {
    std::string mode, model = getenv("KING_MODEL") ? getenv("KING_MODEL") : "", prompt_file, out_dir, kv = "f16";
    std::string dump_list = "prompt,0,1";
    int n_ctx = 4096, n_gen = -1, ubatch = 2048, threads = 8; bool tokenwise = false;
    bool stop_eog = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "golden: missing value for %s\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else if (a == "dump" || a == "greedy") mode = a;
        else if (a == "-m" || a == "--model") model = next();
        else if (a == "-f" || a == "--prompt") prompt_file = next();
        else if (a == "-o" || a == "--out") out_dir = next();
        else if (a == "-c" || a == "--ctx") n_ctx = atoi(next());
        else if (a == "-n" || a == "--n-gen") n_gen = atoi(next());
        else if (a == "--dump-steps") dump_list = next();
        else if (a == "--kv") kv = next();
        else if (a == "--ubatch") ubatch = atoi(next());
        else if (a == "--tokenwise") tokenwise = true;
        else if (a == "--threads") threads = atoi(next());
        else if (a == "--only") {
            std::string l = next();
            for (size_t i = 0; i <= l.size();) { size_t j = l.find(',', i); if (j == std::string::npos) j = l.size(); if (j > i) g_only.push_back(l.substr(i, j - i)); i = j + 1; }
        }
        else if (a == "--stop-eog") stop_eog = true;
        else { fprintf(stderr, "golden: unknown argument %s\n", a.c_str()); usage(argv[0]); return 2; }
    }
    if (mode.empty() || prompt_file.empty() || out_dir.empty()) { usage(argv[0]); return 2; }
    if (n_gen < 0) n_gen = mode == "dump" ? 16 : 1000;
    ggml_type kv_type;
    if (kv == "f16") kv_type = GGML_TYPE_F16;
    else if (kv == "q8_0") kv_type = GGML_TYPE_Q8_0;
    else if (kv == "q4_0") kv_type = GGML_TYPE_Q4_0;
    else { fprintf(stderr, "golden: unsupported --kv %s\n", kv.c_str()); return 2; }

    // dump steps: -1 = prompt, k >= 0 = decode step k
    std::set<int> dump_steps;
    if (mode == "dump") {
        size_t p = 0;
        while (p <= dump_list.size()) {
            size_t q = dump_list.find(',', p);
            if (q == std::string::npos) q = dump_list.size();
            std::string tok = dump_list.substr(p, q - p);
            if (tok == "prompt") dump_steps.insert(-1);
            else if (!tok.empty()) dump_steps.insert(atoi(tok.c_str()));
            p = q + 1;
        }
    }

    // prompt file
    std::string prompt;
    {
        FILE * f = fopen(prompt_file.c_str(), "rb");
        if (!f) { fprintf(stderr, "golden: cannot open prompt file %s\n", prompt_file.c_str()); return 1; }
        char b[65536]; size_t n;
        while ((n = fread(b, 1, sizeof b, f)) > 0) prompt.append(b, n);
        fclose(f);
    }
    if (!fs::exists(model)) { fprintf(stderr, "golden: model not found: %s\n", model.c_str()); return 1; }
    fs::create_directories(out_dir);

    llama_backend_init();

    // No fitting exists in the C API (it lives in common/fit.cpp, only reached through the CLI tools),
    // so n_gpu_layers = 99 is already the "-ngl 99 -fit off" behaviour: whatever does not fit makes the load fail.
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * m = llama_model_load_from_file(model.c_str(), mp);
    if (!m) { fprintf(stderr, "golden: failed to load model %s\n", model.c_str()); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(m);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = ubatch;
    cp.n_ubatch = ubatch;
    cp.n_seq_max = 1;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = kv_type;
    cp.type_v = kv_type;
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = nullptr;
    llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) { fprintf(stderr, "golden: failed to create context\n"); llama_model_free(m); return 1; }

    // tokenize
    std::vector<llama_token> ids(prompt.size() + 16);
    int n = llama_tokenize(vocab, prompt.data(), (int32_t) prompt.size(), ids.data(), (int32_t) ids.size(), true, true);
    if (n < 0) { ids.resize(-n); n = llama_tokenize(vocab, prompt.data(), (int32_t) prompt.size(), ids.data(), (int32_t) ids.size(), true, true); }
    if (n <= 0) { fprintf(stderr, "golden: tokenization failed\n"); return 1; }
    ids.resize(n);
    if ((!tokenwise && n > ubatch) || n + n_gen > n_ctx) {
        fprintf(stderr, "golden: prompt %d tokens + %d gen does not fit ubatch %d / ctx %d\n", n, n_gen, ubatch, n_ctx);
        return 1;
    }
    fprintf(stderr, "golden: %d prompt tokens, vocab %d, mode %s\n", n, n_vocab, mode.c_str());

    std::vector<llama_token> gen;
    std::vector<std::string> step_json;   // one JSON object per step
    std::string dump_names;

    auto run_step = [&](int step, llama_token * toks, int nt) -> bool {
        const bool dumping = dump_steps.count(step) > 0;
        if (dumping) {
            g_dump = dump_state();
            g_dump.active = true;
            g_dump.dir = fs::path(out_dir) / (step < 0 ? "step_prompt" : "step_" + std::to_string(step));
            fs::create_directories(g_dump.dir);
        }
        llama_batch b = llama_batch_get_one(toks, nt);
        int rc = llama_decode(ctx, b);
        g_dump.active = false;
        if (rc != 0) { fprintf(stderr, "golden: llama_decode failed (%d) at step %d\n", rc, step); return false; }
        const float * lg = llama_get_logits_ith(ctx, -1);
        if (!lg) { fprintf(stderr, "golden: no logits\n"); return false; }
        auto top = top_k(lg, n_vocab, mode == "dump" ? 20 : 5);
        gen.push_back(top[0].id);
        char h[128];
        snprintf(h, sizeof h, "{\"step\": %s, \"n_tokens\": %d, \"top\": ", step < 0 ? "\"prompt\"" : std::to_string(step).c_str(), nt);
        step_json.push_back(std::string(h) + top_json(top) + "}");
        if (dumping) {
            std::string nm = (step < 0 ? "step_prompt" : "step_" + std::to_string(step));
            write_npy(g_dump.dir / "_logits.npy", "<f4", {n_vocab}, lg, (size_t) n_vocab * 4);
            fprintf(stderr, "golden: %s: %zu tensors, %.1f MiB, %zu skipped (non-float dtype)\n", nm.c_str(), g_dump.n_written,
                    g_dump.bytes / 1048576.0, g_dump.skipped.size());
            dump_names += (dump_names.empty() ? "" : ", ") + std::string("\"") + nm + "\"";
        }
        return true;
    };

    bool ok = true;
    if (tokenwise) {   // prompt one token at a time (decode path); step id 1000+i dumps to step_<1000+i>
        for (int i = 0; ok && i < n; ++i) ok = run_step(1000 + i, &ids[i], 1);
    } else ok = run_step(-1, ids.data(), n);
    for (int k = 0; ok && k + 1 < n_gen; ++k) {
        if (stop_eog && llama_vocab_is_eog(vocab, gen.back())) break;
        llama_token t = gen.back();
        ok = run_step(k, &t, 1);
    }

    // output json
    std::string js = "{\n";
    js += "  \"mode\": \"" + mode + "\",\n  \"model\": \"" + sanitize(fs::path(model).filename().string().c_str()) + "\",\n";
    js += "  \"kv\": \"" + kv + "\", \"n_ctx\": " + std::to_string(n_ctx) + ",\n";
    js += "  \"prompt_ids\": " + ids_json(ids) + ",\n  \"generated_ids\": " + ids_json(gen) + ",\n";
    js += "  \"dumped_steps\": [" + dump_names + "],\n  \"steps\": [\n";
    for (size_t i = 0; i < step_json.size(); ++i) js += "    " + step_json[i] + (i + 1 < step_json.size() ? ",\n" : "\n");
    js += "  ]\n}\n";
    fs::path jp = fs::path(out_dir) / (mode == "dump" ? "meta.json" : "greedy.json");
    FILE * f = fopen(jp.string().c_str(), "wb");
    if (f) { fwrite(js.data(), 1, js.size(), f); fclose(f); }
    fprintf(stderr, "golden: wrote %s (%zu generated ids)%s\n", jp.string().c_str(), gen.size(), ok ? "" : " [FAILED MID-RUN]");

    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    return ok ? 0 : 1;
}
