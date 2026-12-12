#include "http_server.hpp"
#include <fstream>
#include <sstream>

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: render.exe <model.gguf> <request.json> <out_prefix>\n");
        return 1;
    }
    q35::GgufFile g;
    g.open(argv[1]);
    std::ifstream f(argv[2], std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string body = ss.str();
    q35::MiniJson parser{body};
    q35::ChatRequest req = parser.parse_chat_request();
    std::string prefix = argv[3];

    std::vector<int32_t> ids;
    std::string text;
    std::string err;
    if (g.cfg.is_qwen4()) {
        q35::Q4Prompt rp = q35::render_qwen4_prompt(req);
        if (!rp.error.empty()) {
            std::ofstream eo(prefix + ".error");
            eo << rp.error;
            printf("ERROR %s\n", rp.error.c_str());
            return 3;
        }
        text = rp.text;
        ids = g.encode(text);
    } else {
        ids = q35::build_qwen35_chat_tokens(g, req.messages, req.tools_json, nullptr);
        for (int32_t id : ids) text += g.decode_token(id);
    }
    std::ofstream to(prefix + ".txt", std::ios::binary);
    to << text;
    std::ofstream bo(prefix + ".bin", std::ios::binary);
    bo.write((const char*)ids.data(), (std::streamsize)(ids.size() * 4));
    printf("ok %zu tokens %zu bytes\n", ids.size(), text.size());
    return 0;
}
