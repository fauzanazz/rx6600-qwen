#include "llama.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: llama_tok <model.gguf> <in.txt> <out.bin>\n");
        return 1;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "model load failed\n");
        return 1;
    }
    std::ifstream f(argv[2], std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string text = ss.str();
    const llama_vocab* vocab = llama_model_get_vocab(model);
    int32_t n = llama_tokenize(vocab, text.data(), (int32_t)text.size(), nullptr, 0, false, true);
    if (n >= 0) {
        fprintf(stderr, "size query failed\n");
        return 1;
    }
    std::vector<int32_t> tokens((size_t)-n);
    int32_t got = llama_tokenize(vocab, text.data(), (int32_t)text.size(), tokens.data(), (int32_t)tokens.size(), false, true);
    if (got != (int32_t)tokens.size()) {
        fprintf(stderr, "tokenize failed %d != %zu\n", got, tokens.size());
        return 1;
    }
    std::ofstream o(argv[3], std::ios::binary);
    o.write((const char*)tokens.data(), (std::streamsize)(tokens.size() * 4));
    printf("ok %zu tokens\n", tokens.size());
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
