// Checks king-quant's quantizers and dequantizers against ggml itself (ggml-base.dll of the
// llama.cpp build), bit for bit.
//
//   quantgold synth [dumpdir]
//       Prints FNV-1a hashes of ggml_quantize_chunk / to_float on synthetic data; the same data
//       and hashes are in crates/king-quant/tests/quantize_gold.rs. With dumpdir, also writes
//       each output there (<case>_<type>_<imatrix>.bin, deq_<type>.bin) to find a mismatch.
//   quantgold model OUT.gguf IN.gguf [IN2.gguf ...]
//       For every tensor of OUT (one shard of a king-convert output): if IN has it in another
//       type, dequantizes IN's bytes with ggml and quantizes them with ggml_quantize_chunk (no
//       imatrix) and compares with OUT's bytes; otherwise compares the bytes directly.
//
// The synthetic generator (splitmix64, floats from + - * / only) is mirrored in the Rust test.
#include "ggml.h"
#include "gguf.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

static uint64_t g_state;
static uint64_t next_u64() {
    uint64_t z = (g_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static float u01() { return (float)(next_u64() >> 40) * (1.0f / 16777216.0f); }

static uint64_t fnv(const void * p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const uint8_t * b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}

enum { ROWS = 4, N = 1024, NCASE = 9 };

static void gen_case(int c, std::vector<float> & x) {
    g_state = 1000 + c;
    x.resize(ROWS * N);
    float k = 0;
    for (int i = 0; i < ROWS * N; i++) {
        float v;
        switch (c) {
            case 0: v = (u01() * 2.0f - 1.0f) * 0.05f; break;
            case 1: {
                float a = u01(), b = u01(), cc = u01(), d = u01();
                v = (a + b + cc + d - 2.0f) * 0.02f;
                if (next_u64() % 100 == 0) v *= 30.0f;
                break;
            }
            case 2: v = u01() * 0.3f; break;
            case 3: v = next_u64() % 10 != 0 ? 0.0f : (u01() * 2.0f - 1.0f) * 0.1f; break;
            case 4: {
                static const float sc[4] = { 1e-20f, 1e-14f, 1e-8f, 1.0f };
                v = (u01() * 2.0f - 1.0f) * sc[i / N];
                break;
            }
            case 5:
                if (i % 32 == 0) k = u01() * 2.0f - 1.0f;
                v = i / N == 3 ? 0.0f : k;
                break;
            case 6: v = (u01() * 2.0f - 1.0f) * 1000.0f; break;
            case 7: v = -u01() * 0.5f; break;
            default: {
                float a = u01(), b = u01(), cc = u01(), d = u01();
                v = (a + b + cc + d - 2.0f) * 0.01f + 0.03f;
                break;
            }
        }
        x[i] = v;
    }
}

static void gen_imatrix(std::vector<float> & w) {
    g_state = 7;
    w.resize(N);
    for (int i = 0; i < N; i++) {
        float v = u01() * 2.0f;
        if (i % 17 == 0) v = 0.0f;
        if (i % 97 == 0) v = 50.0f;
        w[i] = v;
    }
}

struct QT { ggml_type t; const char * name; };
static const QT QTYPES[] = {
    { GGML_TYPE_Q8_0, "Q8_0" }, { GGML_TYPE_Q4_K, "Q4_K" }, { GGML_TYPE_Q5_K, "Q5_K" }, { GGML_TYPE_Q6_K, "Q6_K" },
    { GGML_TYPE_IQ4_XS, "IQ4_XS" }, { GGML_TYPE_IQ4_NL, "IQ4_NL" }, { GGML_TYPE_F16, "F16" }, { GGML_TYPE_BF16, "BF16" },
};
// (type, offsets of the f16 fields in a block)
struct DT { ggml_type t; const char * name; std::vector<int> halfs; };
static const DT DTYPES[] = {
    { GGML_TYPE_Q4_0, "Q4_0", { 0 } }, { GGML_TYPE_Q4_1, "Q4_1", { 0, 2 } }, { GGML_TYPE_Q5_0, "Q5_0", { 0 } },
    { GGML_TYPE_Q5_1, "Q5_1", { 0, 2 } }, { GGML_TYPE_Q8_0, "Q8_0", { 0 } }, { GGML_TYPE_Q2_K, "Q2_K", { 80, 82 } },
    { GGML_TYPE_Q3_K, "Q3_K", { 108 } }, { GGML_TYPE_Q4_K, "Q4_K", { 0, 2 } }, { GGML_TYPE_Q5_K, "Q5_K", { 0, 2 } },
    { GGML_TYPE_Q6_K, "Q6_K", { 208 } }, { GGML_TYPE_IQ4_NL, "IQ4_NL", { 0 } }, { GGML_TYPE_IQ4_XS, "IQ4_XS", { 0 } },
    { GGML_TYPE_F16, "F16", {} }, { GGML_TYPE_BF16, "BF16", {} },
    { GGML_TYPE_IQ2_XXS, "IQ2_XXS", { 0 } }, { GGML_TYPE_IQ2_XS, "IQ2_XS", { 0 } }, { GGML_TYPE_IQ2_S, "IQ2_S", { 0 } },
    { GGML_TYPE_IQ3_XXS, "IQ3_XXS", { 0 } }, { GGML_TYPE_IQ3_S, "IQ3_S", { 0 } }, { GGML_TYPE_IQ1_S, "IQ1_S", { 0 } },
    { GGML_TYPE_IQ1_M, "IQ1_M", {} }, // its f16 scale is the top nibbles of the four u16 at 48 (see synth)
};

static uint16_t sane_half() {
    uint16_t s = (uint16_t)(next_u64() & 1), e = (uint16_t)(5 + next_u64() % 16), m = (uint16_t)(next_u64() & 0x3ff);
    return (uint16_t)(s << 15 | e << 10 | m);
}

static void dump(const char * dir, const std::string & name, const void * p, size_t n) {
    if (!dir) return;
    std::string path = std::string(dir) + "/" + name;
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
    fwrite(p, 1, n, f);
    fclose(f);
}

static int synth(const char * dir) {
    std::vector<float> x, w;
    gen_imatrix(w);
    for (int c = 0; c < NCASE; c++) {
        gen_case(c, x);
        for (const QT & q : QTYPES) {
            for (int im = 0; im < 2; im++) {
                std::vector<uint8_t> out(ggml_row_size(q.t, N) * ROWS);
                ggml_quantize_chunk(q.t, x.data(), out.data(), 0, ROWS, N, im ? w.data() : nullptr);
                printf("Q %d %s %d %016llx\n", c, q.name, im, (unsigned long long)fnv(out.data(), out.size()));
                dump(dir, std::to_string(c) + "_" + q.name + "_" + std::to_string(im) + ".bin", out.data(), out.size());
            }
        }
    }
    for (const DT & d : DTYPES) {
        g_state = 5000 + (uint64_t)d.t;
        const int64_t blk = ggml_blck_size(d.t), ts = (int64_t)ggml_type_size(d.t);
        const int64_t nblocks = blk == 1 ? 4096 : 64;
        std::vector<uint8_t> src(nblocks * ts);
        for (int64_t b = 0; b < nblocks; b++) {
            uint8_t * p = src.data() + b * ts;
            if (d.t == GGML_TYPE_F16) {
                uint16_t h = sane_half();
                memcpy(p, &h, 2);
                continue;
            }
            for (int64_t i = 0; i < ts; i++) p[i] = (uint8_t)(next_u64() & 0xff);
            for (int o : d.halfs) { uint16_t h = sane_half(); memcpy(p + o, &h, 2); }
            if (d.t == GGML_TYPE_IQ1_M) {
                uint16_t h = sane_half();
                for (int k = 0; k < 4; k++) {
                    uint16_t sc;
                    memcpy(&sc, p + 48 + 2 * k, 2);
                    sc = (uint16_t)((sc & 0x0fff) | (((h >> (4 * k)) & 0xf) << 12));
                    memcpy(p + 48 + 2 * k, &sc, 2);
                }
            }
        }
        std::vector<float> y(nblocks * blk);
        ggml_get_type_traits(d.t)->to_float(src.data(), y.data(), nblocks * blk);
        printf("D %s %016llx\n", d.name, (unsigned long long)fnv(y.data(), y.size() * 4));
        dump(dir, std::string("deq_") + d.name + ".bin", y.data(), y.size() * 4);
    }
    return 0;
}

struct TInfo { std::string file; size_t off; size_t size; ggml_type type; int64_t ne[4]; };

static bool index_file(const char * path, std::map<std::string, TInfo> & out) {
    ggml_context * ctx = nullptr;
    gguf_init_params p = { true, &ctx };
    gguf_context * g = gguf_init_from_file(path, p);
    if (!g) { fprintf(stderr, "cannot read %s\n", path); return false; }
    const size_t base = gguf_get_data_offset(g);
    for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
        const char * name = gguf_get_tensor_name(g, i);
        ggml_tensor * t = ggml_get_tensor(ctx, name);
        TInfo ti{ path, base + gguf_get_tensor_offset(g, i), gguf_get_tensor_size(g, i), gguf_get_tensor_type(g, i), {} };
        for (int k = 0; k < 4; k++) ti.ne[k] = t->ne[k];
        out[name] = ti;
    }
    gguf_free(g);
    ggml_free(ctx);
    return true;
}

static std::vector<uint8_t> read_at(const TInfo & t) {
    std::vector<uint8_t> b(t.size);
    FILE * f = fopen(t.file.c_str(), "rb");
    if (!f || _fseeki64(f, (long long)t.off, SEEK_SET) != 0 || fread(b.data(), 1, b.size(), f) != b.size()) {
        fprintf(stderr, "read failed: %s @%zu\n", t.file.c_str(), t.off);
        exit(1);
    }
    fclose(f);
    return b;
}

static int model(int argc, char ** argv) {
    std::map<std::string, TInfo> out, in;
    if (!index_file(argv[2], out)) return 1;
    for (int i = 3; i < argc; i++) if (!index_file(argv[i], in)) return 1;
    const unsigned nth = std::max(1u, std::thread::hardware_concurrency());
    size_t n_same = 0, n_requant = 0, n_bad = 0;
    for (const auto & [name, o] : out) {
        auto it = in.find(name);
        if (it == in.end()) { printf("MISSING in input: %s\n", name.c_str()); n_bad++; continue; }
        const TInfo & s = it->second;
        std::vector<uint8_t> ob = read_at(o), sb = read_at(s);
        if (s.type == o.type) {
            bool eq = ob == sb;
            n_same++;
            if (!eq) { printf("DIFF (copy) %s\n", name.c_str()); n_bad++; }
            continue;
        }
        const int64_t n_per_row = o.ne[0];
        const int64_t nrows = o.ne[1] * o.ne[2] * o.ne[3];
        const size_t rs_src = ggml_row_size(s.type, n_per_row), rs_dst = ggml_row_size(o.type, n_per_row);
        ggml_quantize_init(o.type);
        std::atomic<int64_t> first_bad{ -1 };
        std::vector<std::thread> th;
        for (unsigned t = 0; t < nth; t++) {
            th.emplace_back([&, t] {
                std::vector<float> f(n_per_row);
                std::vector<uint8_t> q(rs_dst);
                for (int64_t r = t; r < nrows; r += nth) {
                    ggml_get_type_traits(s.type)->to_float(sb.data() + r * rs_src, f.data(), n_per_row);
                    ggml_quantize_chunk(o.type, f.data(), q.data(), 0, 1, n_per_row, nullptr);
                    if (memcmp(q.data(), ob.data() + r * rs_dst, rs_dst) != 0) {
                        int64_t e = -1;
                        first_bad.compare_exchange_strong(e, r);
                    }
                }
            });
        }
        for (auto & x : th) x.join();
        n_requant++;
        if (first_bad >= 0) {
            printf("DIFF (requant %s -> %s) %s first bad row %lld\n", ggml_type_name(s.type), ggml_type_name(o.type), name.c_str(),
                   (long long)first_bad.load());
            n_bad++;
        } else {
            printf("ok %s %s -> %s\n", name.c_str(), ggml_type_name(s.type), ggml_type_name(o.type));
        }
        fflush(stdout);
    }
    printf("tensors %zu: %zu byte copies, %zu requantized, %zu bad\n", out.size(), n_same, n_requant, n_bad);
    return n_bad ? 1 : 0;
}

int main(int argc, char ** argv) {
    if (argc >= 2 && !strcmp(argv[1], "synth")) return synth(argc > 2 ? argv[2] : nullptr);
    if (argc >= 4 && !strcmp(argv[1], "model")) return model(argc, argv);
    fprintf(stderr, "usage: quantgold synth [dumpdir] | quantgold model OUT.gguf IN.gguf [IN2.gguf ...]\n");
    return 2;
}
