// Reference activations from llama.cpp for Ferrum's per-layer comparisons
// (`examples/hybrid_layer_check.rs`).
//
// Runs one prompt through llama.cpp as a single batch and writes every graph
// tensor whose name matches a filter as raw little-endian F32, plus an
// `index.tsv` (file, name, ne0..ne3) and the prompt's token ids (`ids.txt`).
// A name seen twice in one graph (the attention and FFN hyper-connection
// mixes of a layer, say) gets `#1`, `#2`, ... in order of evaluation.
//
//   dump MODEL.gguf OUT_DIR (--prompt TEXT | --ids FILE) [--filter REGEX]
//        [--ngl N] [--cpu REGEX] [--shard PATH]
//
// --shard loads the model from MODEL.gguf and PATH as its splits (llama.cpp's
// `--ple`), e.g. a qwen4exp n-gram table from Unsloth's `engram/` folder in
// place of the model's own second shard.
//
// --cpu keeps the tensors whose names match REGEX in host memory (as
// llama.cpp's `-ot REGEX=CPU`), e.g. `per_layer_token_embd` for qwen4exp,
// so the rest of the model fits on the GPU.
//
// Build: tools/llama_dump/build.sh LLAMA_CPP_DIR (needs a CMake build of
// llama.cpp in LLAMA_CPP_DIR/build).
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <string>
#include <vector>

struct Dump {
    std::string dir;
    std::regex filter;
    std::map<std::string, int> seen;
    std::ofstream index;
    std::vector<uint8_t> raw;
    std::vector<float> f32;
};

static bool wanted(const Dump & d, const ggml_tensor * t) {
    return t->name[0] != 0 && std::regex_search(t->name, d.filter) &&
           (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_I32);
}

static bool callback(ggml_tensor * t, bool ask, void * user) {
    auto & d = *static_cast<Dump *>(user);
    if (ask) {
        return wanted(d, t);
    }
    if (!wanted(d, t)) {
        return true;
    }
    const int64_t n = ggml_nelements(t);
    d.raw.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, d.raw.data(), 0, d.raw.size());
    // Strides may be non-contiguous (views): walk the logical elements.
    d.f32.resize(n);
    int64_t i = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                    const size_t off = i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                    if (off >= d.raw.size()) {
                        d.f32[i++] = 0.0f;
                        continue;
                    }
                    const uint8_t * p = d.raw.data() + off;
                    switch (t->type) {
                        case GGML_TYPE_F32: d.f32[i++] = *reinterpret_cast<const float *>(p); break;
                        case GGML_TYPE_F16: d.f32[i++] = ggml_fp16_to_fp32(*reinterpret_cast<const ggml_fp16_t *>(p)); break;
                        case GGML_TYPE_I32: d.f32[i++] = (float) *reinterpret_cast<const int32_t *>(p); break;
                        default: d.f32[i++] = 0.0f;
                    }
                }
            }
        }
    }
    std::string name = t->name;
    const int k = d.seen[name]++;
    if (k > 0) {
        name += "#" + std::to_string(k);
    }
    std::string file = name;
    for (char & c : file) {
        if (c == '/' || c == '#' || c == ' ') {
            c = '_';
        }
    }
    file += ".f32";
    FILE * f = std::fopen((d.dir + "/" + file).c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", file.c_str());
        std::exit(1);
    }
    std::fwrite(d.f32.data(), sizeof(float), d.f32.size(), f);
    std::fclose(f);
    d.index << file << '\t' << name << '\t' << t->ne[0] << '\t' << t->ne[1] << '\t' << t->ne[2] << '\t'
            << t->ne[3] << '\n';
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        std::fprintf(stderr,
                     "usage: %s MODEL OUT_DIR (--prompt TEXT | --ids FILE) [--filter REGEX] [--ngl N] [--cpu REGEX] [--shard PATH]\n",
                     argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    Dump d;
    d.dir = argv[2];
    std::string prompt, ids_file, filter = ".*", cpu, shard;
    int ngl = 999;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        if (k == "--prompt") prompt = argv[i + 1];
        else if (k == "--ids") ids_file = argv[i + 1];
        else if (k == "--filter") filter = argv[i + 1];
        else if (k == "--ngl") ngl = std::atoi(argv[i + 1]);
        else if (k == "--cpu") cpu = argv[i + 1];
        else if (k == "--shard") shard = argv[i + 1];
        else { std::fprintf(stderr, "unknown flag %s\n", k.c_str()); return 2; }
    }
    d.filter = std::regex(filter);

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    std::vector<llama_model_tensor_buft_override> overrides;
    if (!cpu.empty()) {
        overrides.push_back({cpu.c_str(), ggml_backend_cpu_buffer_type()});
        overrides.push_back({nullptr, nullptr});
        mp.tensor_buft_overrides = overrides.data();
    }
    llama_model * model = nullptr;
    if (shard.empty()) {
        model = llama_model_load_from_file(model_path.c_str(), mp);
    } else {
        const char * paths[] = {model_path.c_str(), shard.c_str()};
        model = llama_model_load_from_splits(paths, 2, mp);
    }
    if (!model) {
        std::fprintf(stderr, "cannot load %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> ids;
    if (!ids_file.empty()) {
        std::ifstream in(ids_file);
        for (long v; in >> v;) ids.push_back((llama_token) v);
    } else {
        ids.resize(prompt.size() + 16);
        const int n = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), ids.data(), (int) ids.size(), false, true);
        if (n < 0) {
            std::fprintf(stderr, "tokenize failed\n");
            return 1;
        }
        ids.resize(n);
    }
    {
        std::ofstream out(d.dir + "/ids.txt");
        for (auto t : ids) out << t << '\n';
    }
    d.index.open(d.dir + "/index.tsv");

    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) std::max<size_t>(ids.size() + 64, 512);
    cp.n_batch = (uint32_t) ids.size();
    cp.n_ubatch = (uint32_t) ids.size();
    cp.cb_eval = callback;
    cp.cb_eval_user_data = &d;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "cannot create context\n");
        return 1;
    }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    // Every position is an output, so the last layer and the head are not
    // cropped to the final token.
    llama_batch batch = llama_batch_init((int32_t) ids.size(), 0, 1);
    for (size_t i = 0; i < ids.size(); i++) {
        batch.token[i] = ids[i];
        batch.pos[i] = (llama_pos) i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    batch.n_tokens = (int32_t) ids.size();
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
#pragma clang diagnostic pop
    if (rc != 0) {
        std::fprintf(stderr, "decode failed\n");
        return 1;
    }
    d.index.close();
    std::fprintf(stderr, "dumped %zu names for %zu tokens to %s\n", d.seen.size(), ids.size(), d.dir.c_str());
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
