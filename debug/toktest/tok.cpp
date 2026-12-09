#include "gguf.hpp"
#include <fstream>
#include <sstream>
// usage: tok.exe model.gguf in1.txt out1.bin [in2.txt out2.bin ...]
int main(int argc, char** argv) {
    q35::GgufFile g; g.open(argv[1]);
    printf("special tokens: %zu\n", g.special_tokens.size());
    for (int a = 2; a + 1 < argc; a += 2) {
        std::ifstream f(argv[a], std::ios::binary); std::stringstream ss; ss << f.rdbuf();
        auto ids = g.encode(ss.str());
        std::ofstream o(argv[a + 1], std::ios::binary); o.write((const char*)ids.data(), ids.size() * 4);
    }
}
