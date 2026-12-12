#include "http_server.hpp"
#include <fstream>
#include <sstream>

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: baseline_render.exe <model.gguf> <request.json> <out_prefix>\n");
        return 1;
    }
    q35::GgufFile g;
    g.open(argv[1]);
    std::ifstream f(argv[2], std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    q35::MiniJson parser{ss.str()};
    q35::ChatRequest req = parser.parse_chat_request();
    std::string prefix = argv[3];
    auto ids = q35::build_qwen35_chat_tokens(g, req.messages, req.tools_json, nullptr);
    std::string text;
    for (int32_t id : ids) text += g.decode_token(id);
    std::ofstream to(prefix + ".txt", std::ios::binary);
    to << text;
    std::ofstream bo(prefix + ".bin", std::ios::binary);
    bo.write((const char*)ids.data(), (std::streamsize)(ids.size() * 4));
    printf("ok %zu tokens %zu bytes\n", ids.size(), text.size());
    return 0;
}
