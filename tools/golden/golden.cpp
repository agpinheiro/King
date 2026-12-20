// golden.exe - reference-data tool for King (phase F1).
// Links against the public llama.cpp C API only. See README.md.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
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
static bool g_skip_auto = false;          // dflash mode: skip ggml auto names ("x (reshaped)", "node_N") and the KV cache views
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
    if (g_skip_auto && (strstr(t->name, " (") || !strncmp(t->name, "cache_", 6) || !strncmp(t->name, "node_", 5))) return false;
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


// ---------------------------------------------------------------- dflash mode (DFlash2 drafter, server-equivalent loop)
// Mirrors tools/server + common/speculative.cpp (draft_dflash / draft_dflash2) through the public C API only:
// target decode -> process(features) on ctx_dft -> draft (noise block, selector lattice walk) -> verify batch ->
// process(features of every verified row) -> seq_rm of the rejected positions on both contexts.
static int argmax_lowest(const float * lg, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i) if (lg[i] > lg[b]) b = i;   // strict >: ties keep the lowest id
    return b;
}

static int run_dflash(llama_model * m, llama_context * ctx, const std::string & draft_path, const std::string & out_dir,
                      const std::vector<llama_token> & ids, int n_gen, int n_max, int n_ctx, int threads, bool stop_eog) {
    g_skip_auto = true;
    const llama_vocab * vocab = llama_model_get_vocab(m);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_embd_tgt = llama_model_n_embd(m);
    if (draft_path.empty() || !fs::exists(draft_path)) { fprintf(stderr, "golden: draft model not found: '%s' (--draft / $KING_DRAFT)\n", draft_path.c_str()); return 1; }

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * md = llama_model_load_from_file(draft_path.c_str(), mp);
    if (!md) { fprintf(stderr, "golden: failed to load draft %s\n", draft_path.c_str()); return 1; }
    if (llama_model_dflash_variant(md) != LLAMA_DFLASH_VARIANT_DFLASH2) { fprintf(stderr, "golden: draft is not DFlash2\n"); return 1; }

    llama_context_params dp = llama_context_default_params();   // as common_speculative_init_result: target n_ctx, ctx_other, n_rs_seq 0
    dp.n_ctx = n_ctx; dp.n_batch = 2048; dp.n_ubatch = 512; dp.n_seq_max = 1; dp.n_rs_seq = 0;
    dp.n_threads = threads; dp.n_threads_batch = threads;
    dp.ctx_other = ctx;
    dp.cb_eval = eval_cb; dp.cb_eval_user_data = nullptr;
    llama_context * cd = llama_init_from_model(md, dp);
    if (!cd) { fprintf(stderr, "golden: failed to create draft context\n"); return 1; }

    const int32_t * lids = llama_model_target_layer_ids(md);
    const int n_lids = (int) llama_model_target_layer_ids_n(md);
    const int top_k = llama_model_dflash_selector_top_k(md);
    const int n_embd_dec = llama_model_n_embd(md);
    const int n_embd_enc = n_lids * n_embd_tgt;
    const llama_token mask_id = llama_vocab_mask(llama_model_get_vocab(md));
    std::string layers_js = "[";
    for (int k = 0; k < n_lids; ++k) layers_js += (k ? ", " : "") + std::to_string(lids[k]);
    layers_js += "]";
    int block_size = 16;
    { char b[32] = {}; if (llama_model_meta_val_str(md, "dflash.block_size", b, sizeof b) >= 0) block_size = atoi(b); }
    if (n_max > block_size - 1) n_max = block_size - 1;
    fprintf(stderr, "golden: dflash2 draft: n_embd %d, top_k %d, block %d, mask %d, layers %s, n_max %d\n", n_embd_dec, top_k, block_size, mask_id, layers_js.c_str(), n_max);

    llama_memory_t mt = llama_get_memory(ctx), mdr = llama_get_memory(cd);
    const int n = (int) ids.size();
    fs::create_directories(out_dir);

    // target decode of rows [tok, pos], logits on the rows flagged by all_out (else last row only)
    auto tgt_decode = [&](const llama_token * t, llama_pos p0, int nt, bool all_out) -> bool {
        llama_batch_ext * b = llama_batch_ext_init(ctx);
        for (int i = 0; i < nt; ++i) {
            int idx = llama_batch_ext_add_token(b, 0, t[i]);
            llama_pos pp[4] = { p0 + i, 0, 0, 0 };
            llama_batch_ext_set_pos(b, idx, pp);
            if (all_out || i == nt - 1) llama_batch_ext_set_output_logits(b, idx, true);
        }
        int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
        llama_batch_ext_free(b);
        if (rc != 0) fprintf(stderr, "golden: target decode failed (%d)\n", rc);
        return rc == 0;
    };
    auto row_argmax = [&](int row) { return argmax_lowest(llama_get_logits_ith(ctx, row), n_vocab); };
    auto run_cd = [&](llama_batch_ext * b, const fs::path & dump_dir) -> bool {
        if (!dump_dir.empty()) { g_dump = dump_state(); g_dump.active = true; g_dump.dir = dump_dir; fs::create_directories(dump_dir); }
        int rc = llama_process(cd, LLAMA_PROCESS_TYPE_DECODE, b);
        if (!dump_dir.empty()) {
            g_dump.active = false;
            fprintf(stderr, "golden: %s: %zu tensors, %.1f MiB, %zu skipped\n", dump_dir.string().c_str(), g_dump.n_written, g_dump.bytes / 1048576.0, g_dump.skipped.size());
        }
        if (rc != 0) fprintf(stderr, "golden: draft process failed (%d)\n", rc);
        return rc == 0;
    };

    // ---- plain greedy baseline (no layer-input extraction, one token per decode)
    std::vector<llama_token> greedy;
    {
        if (!tgt_decode(ids.data(), 0, n, false)) return 1;
        greedy.push_back(row_argmax(n - 1));
        for (int k = 1; k < n_gen && !(stop_eog && llama_vocab_is_eog(vocab, greedy.back())); ++k) {
            llama_token t = greedy.back();
            if (!tgt_decode(&t, n + k - 1, 1, false)) return 1;
            greedy.push_back(row_argmax(0));
        }
        llama_memory_clear(mt, true);
    }

    for (int k = 0; k < n_lids; ++k) llama_set_embeddings_layer_inp(ctx, (uint32_t) lids[k], true);
    llama_set_embeddings_nextn(cd, true, false);   // nextn_masked = false for DFlash2
    llama_set_causal_attn(cd, false);              // dflash.attention.causal = false

    // features of the n rows of the last target batch -> [n][n_lids][n_embd_tgt]
    auto gather = [&](int nrows) {
        std::vector<float> f((size_t) nrows * n_embd_enc);
        for (int k = 0; k < n_lids; ++k) {
            const float * src = llama_get_embeddings_layer_inp(ctx, (uint32_t) lids[k]);
            if (!src) { fprintf(stderr, "golden: layer %d input not extracted\n", lids[k]); exit(1); }
            for (int i = 0; i < nrows; ++i) memcpy(&f[(size_t) i * n_embd_enc + (size_t) k * n_embd_tgt], src + (size_t) i * n_embd_tgt, (size_t) n_embd_tgt * 4);
        }
        return f;
    };
    // process(): inject features of rows at positions p0.. into ctx_dft KV, in ubatch chunks like the driver (dump only if dump_dir)
    llama_batch_ext * bi = llama_batch_ext_init(cd);
    auto inject = [&](const std::vector<float> & f, int nrows, llama_pos p0, const fs::path & dump_dir) -> bool {
        const int ub = (int) llama_n_ubatch(cd);
        if (!dump_dir.empty() && nrows > ub) { fprintf(stderr, "golden: dumped injection must fit one ubatch (%d)\n", ub); return false; }
        for (int off = 0; off < nrows; off += ub) {
            int nc = std::min(ub, nrows - off);
            llama_batch_ext_clear(bi);
            for (int i = 0; i < nc; ++i) {
                llama_embd e = { f.data() + (size_t) (off + i) * n_embd_enc, 1, (size_t) n_embd_enc };
                int idx = llama_batch_ext_add_embd(bi, 0, e);
                llama_pos pp[4] = { p0 + off + i, p0 + off + i, p0 + off + i, 0 };
                llama_batch_ext_set_pos(bi, idx, pp);
            }
            if (!run_cd(bi, dump_dir)) return false;
        }
        return true;
    };

    struct round_t { int pos0, id_last, n_acc; std::vector<int> draft, pred; std::vector<float> p; std::vector<llama_token> emitted; };
    std::vector<round_t> rounds;
    std::vector<llama_token> gen;
    llama_batch_ext * bn = llama_batch_ext_init(cd);

    // ---- prefill: target, then injection of the prompt features
    if (!tgt_decode(ids.data(), 0, n, false)) return 1;
    gen.push_back(row_argmax(n - 1));
    {
        std::vector<float> f = gather(n);
        fs::create_directories(fs::path(out_dir) / "round_0");
        write_npy(fs::path(out_dir) / "round_0" / "feats.npy", "<f4", {n, n_lids, n_embd_tgt}, f.data(), f.size() * 4);
        if (!inject(f, n, 0, fs::path(out_dir) / "round_0" / "inject")) return 1;
    }

    bool ok = true;
    while ((int) gen.size() < n_gen && !(stop_eog && llama_vocab_is_eog(vocab, gen.back()))) {
        const int r = (int) rounds.size();
        round_t rd; rd.pos0 = n + (int) gen.size() - 1; rd.id_last = gen.back();
        // ---- draft: noise block [id_last, MASK x n_max], no logits requested, lattice from h_nextn
        llama_batch_ext_clear(bn);
        for (int i = 0; i <= n_max; ++i) {
            int idx = llama_batch_ext_add_token(bn, 0, i == 0 ? rd.id_last : mask_id);
            llama_pos pp[4] = { rd.pos0 + i, 0, 0, 0 };
            llama_batch_ext_set_pos(bn, idx, pp);
        }
        if (!run_cd(bn, r < 2 ? fs::path(out_dir) / ("round_" + std::to_string(r)) / "block" : fs::path())) { ok = false; break; }
        const float * lattice = llama_get_embeddings_nextn(cd);
        if (!lattice) { fprintf(stderr, "golden: no lattice\n"); ok = false; break; }
        int predecessor = 0;
        for (int i = 1; i <= n_max; ++i) {   // walk exactly as draft_dflash2 (greedy, p computed at temp 1)
            const float * row = lattice + (size_t) i * n_embd_dec;
            const float * sc = row + top_k + (size_t) predecessor * top_k;
            predecessor = (int) (std::max_element(sc, sc + top_k) - sc);
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) sum += std::exp(sc[k] - sc[predecessor]);
            rd.p.push_back(1.0f / sum);
            rd.pred.push_back(predecessor);
            rd.draft.push_back((llama_token) row[predecessor]);
        }
        if (!llama_memory_seq_rm(mdr, 0, rd.pos0, -1)) { fprintf(stderr, "golden: draft seq_rm failed\n"); ok = false; break; }

        // ---- verify on the target: [id_last, draft...] all rows with logits
        std::vector<llama_token> vb = { (llama_token) rd.id_last };
        vb.insert(vb.end(), rd.draft.begin(), rd.draft.end());
        if (!tgt_decode(vb.data(), rd.pos0, (int) vb.size(), true)) { ok = false; break; }
        for (int i = 0; i < (int) vb.size(); ++i) {
            llama_token t = row_argmax(i);
            rd.emitted.push_back(t);
            if (i == (int) rd.draft.size() || t != rd.draft[i]) break;
        }
        rd.n_acc = (int) rd.emitted.size() - 1;
        // ---- process(): features of every verified row (accepted or not) go into the draft KV; r+1's inject dumps here
        if (!inject(gather((int) vb.size()), (int) vb.size(), rd.pos0, r < 1 ? fs::path(out_dir) / ("round_" + std::to_string(r + 1)) / "inject" : fs::path())) { ok = false; break; }
        // ---- rollback of the rejected rows on both contexts
        const int pos_next = rd.pos0 + (int) rd.emitted.size();
        llama_memory_seq_rm(mt, 0, pos_next, -1);
        llama_memory_seq_rm(mdr, 0, pos_next, -1);
        for (llama_token t : rd.emitted) { gen.push_back(t); if (stop_eog && llama_vocab_is_eog(vocab, t)) break; }
        fprintf(stderr, "golden: round %d pos0 %d accepted %d/%d\n", r, rd.pos0, rd.n_acc, n_max);
        rounds.push_back(rd);
    }

    // ---- meta.json
    const int ncmp = std::min<int>(n_gen, (int) std::min(gen.size(), greedy.size()));
    int mismatch = -1;
    for (int i = 0; i < ncmp; ++i) if (gen[i] != greedy[i]) { mismatch = i; break; }
    std::string js = "{\n  \"mode\": \"dflash\", \"draft\": \"" + sanitize(fs::path(draft_path).filename().string().c_str()) + "\",\n";
    js += "  \"prompt_ids\": " + ids_json(ids) + ", \"n_prompt\": " + std::to_string(n) + ",\n";
    js += "  \"mask_token_id\": " + std::to_string(mask_id) + ", \"block_size\": " + std::to_string(block_size) + ", \"n_max\": " + std::to_string(n_max) +
          ", \"p_min\": 0, \"top_k\": " + std::to_string(top_k) + ", \"target_layers\": " + layers_js + ",\n";
    js += "  \"features\": \"feats.npy [n_prompt][n_layers][n_embd_tgt] = target layer-input t_layer_inp[lid] = l_out-(lid-1) of the target\",\n";
    js += "  \"rounds\": [\n";
    for (size_t i = 0; i < rounds.size(); ++i) {
        const round_t & r = rounds[i];
        char b[64];
        js += "    {\"round\": " + std::to_string(i) + ", \"pos0\": " + std::to_string(r.pos0) + ", \"id_last\": " + std::to_string(r.id_last) + ", \"draft\": [";
        for (size_t k = 0; k < r.draft.size(); ++k) js += (k ? ", " : "") + std::to_string(r.draft[k]);
        js += "], \"p\": [";
        for (size_t k = 0; k < r.p.size(); ++k) { snprintf(b, sizeof b, "%s%.9g", k ? ", " : "", r.p[k]); js += b; }
        js += "], \"pred_idx\": [";
        for (size_t k = 0; k < r.pred.size(); ++k) js += (k ? ", " : "") + std::to_string(r.pred[k]);
        js += "], \"n_accepted\": " + std::to_string(r.n_acc) + ", \"emitted\": " + ids_json(r.emitted) + "}" + (i + 1 < rounds.size() ? ",\n" : "\n");
    }
    js += "  ],\n  \"generated_spec\": " + ids_json(gen) + ",\n  \"generated_greedy\": " + ids_json(greedy) + ",\n";
    js += "  \"n_compared\": " + std::to_string(ncmp) + ", \"spec_equals_greedy\": " + (mismatch < 0 ? "true" : "false") + ", \"first_mismatch\": " + std::to_string(mismatch) + "\n}\n";
    FILE * f = fopen((fs::path(out_dir) / "meta.json").string().c_str(), "wb");
    if (f) { fwrite(js.data(), 1, js.size(), f); fclose(f); }
    fprintf(stderr, "golden: %zu rounds, %zu spec ids, spec==greedy over %d ids: %s%s\n", rounds.size(), gen.size(), ncmp, mismatch < 0 ? "yes" : "NO", ok ? "" : " [FAILED MID-RUN]");

    llama_batch_ext_free(bi); llama_batch_ext_free(bn);
    llama_free(cd); llama_model_free(md);
    return ok ? 0 : 1;
}

static void usage(const char * a0) {
    printf(
        "usage: %s <dump|greedy|dflash> [options]\n"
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
        "  --draft PATH          dflash mode: DFlash2 drafter GGUF (default: $KING_DRAFT)\n"
        "  --n-max N             dflash mode: draft length per round (default 15, p_min 0)\n"
        "  --stop-eog            stop at an end-of-generation token (default: keep going)\n"
        "  -h, --help\n"
        "Decode step k feeds generated token k (g_k) and produces g_(k+1). Prompt step = the prompt batch.\n"
        "Always n_gpu_layers=99, no fitting, flash attention on, 1 sequence, greedy argmax.\n", a0);
}

int main(int argc, char ** argv) {
    std::string mode, model = getenv("KING_MODEL") ? getenv("KING_MODEL") : "", prompt_file, out_dir, kv = "f16";
    std::string dump_list = "prompt,0,1", draft_path = getenv("KING_DRAFT") ? getenv("KING_DRAFT") : "";
    int n_max = 15;
    int n_ctx = 4096, n_gen = -1, ubatch = 2048, threads = 8; bool tokenwise = false;
    bool stop_eog = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "golden: missing value for %s\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else if (a == "dump" || a == "greedy" || a == "dflash") mode = a;
        else if (a == "--draft") draft_path = next();
        else if (a == "--n-max") n_max = atoi(next());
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
    if (n_gen < 0) n_gen = mode == "dump" ? 16 : mode == "dflash" ? 64 : 1000;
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

    if (mode == "dflash") {
        int rc = run_dflash(m, ctx, draft_path, out_dir, ids, n_gen, n_max, n_ctx, threads, stop_eog);
        llama_free(ctx); llama_model_free(m); llama_backend_free();
        return rc;
    }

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
