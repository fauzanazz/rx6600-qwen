#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

#include "qwen35_engine.hpp"

namespace q35 {

struct ToolCall {
    std::string name;
    std::string arguments; // JSON object string (or empty)
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::vector<ToolCall> tool_calls;
};

struct ChatRequest {
    std::string model = "qwen3.5-35b-a3b";
    std::vector<ChatMessage> messages;
    std::vector<std::string> tools_json; // raw JSON per tool definition
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 0.95f;
    float repeat_penalty = 1.0f; // llama.cpp default: off (a fixed 1.12 broke grammar on common words)
    bool stream = false;
};

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

// Minimal recursive-descent JSON parser for OpenAI /v1/chat/completions payloads
struct MiniJson {
    const std::string& s;
    size_t i = 0;
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i; }
    bool consume(char c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }

    std::string parse_string() {
        ws();
        if (i >= s.size() || s[i] != '"') return "";
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                char c = s[i++];
                switch (c) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (i + 4 <= s.size()) {
                            unsigned cp = (unsigned)std::strtoul(s.substr(i, 4).c_str(), nullptr, 16);
                            i += 4;
                            if (cp < 0x80) out.push_back((char)cp);
                            else if (cp < 0x800) {
                                out.push_back((char)(0xC0 | (cp >> 6)));
                                out.push_back((char)(0x80 | (cp & 0x3F)));
                            } else {
                                out.push_back((char)(0xE0 | (cp >> 12)));
                                out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                                out.push_back((char)(0x80 | (cp & 0x3F)));
                            }
                        }
                        break;
                    }
                    default: out.push_back(c); break;
                }
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i < s.size() && s[i] == '"') ++i;
        return out;
    }

    double parse_number() {
        ws();
        size_t start = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '+' || s[i] == '-')) ++i;
        return std::strtod(s.substr(start, i - start).c_str(), nullptr);
    }

    bool parse_bool() {
        ws();
        if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; return false; }
        skip_value();
        return false;
    }

    void skip_value() {
        ws();
        if (i >= s.size()) return;
        char c = s[i];
        if (c == '"') { parse_string(); }
        else if (c == '{') {
            ++i;
            while (i < s.size()) {
                ws();
                if (consume('}')) break;
                parse_string();
                consume(':');
                skip_value();
                consume(',');
            }
        } else if (c == '[') {
            ++i;
            while (i < s.size()) {
                ws();
                if (consume(']')) break;
                skip_value();
                consume(',');
            }
        } else {
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r' && s[i] != '\t') ++i;
        }
    }

    std::string parse_raw() {
        ws();
        size_t start = i;
        skip_value();
        return s.substr(start, i - start);
    }

    std::string parse_content_field() {
        ws();
        if (i >= s.size()) return "";
        if (s[i] == '"') return parse_string();
        if (s[i] == '[') {
            ++i;
            std::string joined;
            while (i < s.size()) {
                ws();
                if (consume(']')) break;
                if (consume('{')) {
                    std::string text;
                    while (i < s.size()) {
                        ws();
                        if (consume('}')) break;
                        std::string k = parse_string();
                        consume(':');
                        if (k == "text") text = parse_string();
                        else skip_value();
                        consume(',');
                    }
                    if (!text.empty()) {
                        if (!joined.empty()) joined += "\n";
                        joined += text;
                    }
                } else {
                    skip_value();
                }
                consume(',');
            }
            return joined;
        }
        skip_value();
        return "";
    }

    ChatRequest parse_chat_request() {
        ChatRequest req;
        if (!consume('{')) return req;
        while (i < s.size()) {
            ws();
            if (consume('}')) break;
            std::string key = parse_string();
            consume(':');
            if (key == "model") req.model = parse_string();
            else if (key == "max_tokens" || key == "max_completion_tokens") req.max_tokens = std::max(1, (int)parse_number());
            else if (key == "temperature") req.temperature = (float)parse_number();
            else if (key == "top_p") req.top_p = (float)parse_number();
            else if (key == "repeat_penalty" || key == "repetition_penalty") req.repeat_penalty = (float)parse_number();
            else if (key == "stream") req.stream = parse_bool();
            else if (key == "messages") {
                if (consume('[')) {
                    while (i < s.size()) {
                        ws();
                        if (consume(']')) break;
                        if (consume('{')) {
                            ChatMessage m;
                            while (i < s.size()) {
                                ws();
                                if (consume('}')) break;
                                std::string mk = parse_string();
                                consume(':');
                                if (mk == "role") m.role = parse_string();
                                else if (mk == "content") m.content = parse_content_field();
                                else if (mk == "tool_calls") {
                                    ws();
                                    if (consume('[')) {
                                        while (i < s.size()) {
                                            ws();
                                            if (consume(']')) break;
                                            if (consume('{')) {
                                                ToolCall tc;
                                                while (i < s.size()) {
                                                    ws();
                                                    if (consume('}')) break;
                                                    std::string tk = parse_string();
                                                    consume(':');
                                                    if (tk == "function") {
                                                        ws();
                                                        if (consume('{')) {
                                                            while (i < s.size()) {
                                                                ws();
                                                                if (consume('}')) break;
                                                                std::string fk = parse_string();
                                                                consume(':');
                                                                if (fk == "name") tc.name = parse_string();
                                                                else if (fk == "arguments") {
                                                                    ws();
                                                                    if (i < s.size() && s[i] == '"') tc.arguments = parse_string();
                                                                    else tc.arguments = parse_raw();
                                                                }
                                                                else skip_value();
                                                                consume(',');
                                                            }
                                                        }
                                                    }
                                                    else skip_value();
                                                    consume(',');
                                                }
                                                if (!tc.name.empty()) m.tool_calls.push_back(std::move(tc));
                                            } else skip_value();
                                            consume(',');
                                        }
                                    } else skip_value();
                                }
                                else skip_value();
                                consume(',');
                            }
                            req.messages.push_back(std::move(m));
                        } else skip_value();
                        consume(',');
                    }
                }
            } else if (key == "tools") {
                ws();
                if (consume('[')) {
                    while (i < s.size()) {
                        ws();
                        if (consume(']')) break;
                        std::string raw = parse_raw();
                        if (!raw.empty()) req.tools_json.push_back(raw);
                        consume(',');
                    }
                } else skip_value();
            } else {
                skip_value();
            }
            consume(',');
        }
        return req;
    }
};

inline int32_t sample_token(const std::vector<float>& logits, float temperature, float top_p, std::mt19937& rng) {
    if (temperature <= 1e-4f) {
        int32_t best = 0;
        for (size_t i = 1; i < logits.size(); ++i)
            if (logits[i] > logits[best]) best = (int32_t)i;
        return best;
    }
    // Top-k=64 + top-p sampling
    constexpr size_t K = 64;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(logits.size());
    float max_l = -1e30f;
    for (float v : logits) if (v > max_l) max_l = v;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (logits[i] > max_l - 20.0f) cand.push_back({logits[i], (int32_t)i});
    }
    size_t keep = std::min(K, cand.size());
    std::partial_sort(cand.begin(), cand.begin() + keep, cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(keep);

    float sum = 0.0f;
    for (auto& p : cand) {
        p.first = std::exp((p.first - cand[0].first) / temperature);
        sum += p.first;
    }
    float cum = 0.0f;
    size_t cut = cand.size();
    for (size_t i = 0; i < cand.size(); ++i) {
        cand[i].first /= sum;
        cum += cand[i].first;
        if (cum >= top_p) { cut = i + 1; break; }
    }
    float r = std::uniform_real_distribution<float>(0.0f, cum)(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < cut; ++i) {
        acc += cand[i].first;
        if (acc >= r) return cand[i].second;
    }
    return cand[0].second;
}

// Parse a JSON object string into ordered key/value fields (values keep raw JSON for non-strings)
struct ArgField { std::string key, raw, str; bool is_string = false; };
inline std::vector<ArgField> parse_args_object(const std::string& js) {
    std::vector<ArgField> out;
    if (js.empty()) return out;
    MiniJson p{js};
    if (!p.consume('{')) return out;
    while (p.i < js.size()) {
        p.ws();
        if (p.consume('}')) break;
        std::string k = p.parse_string();
        p.consume(':');
        p.ws();
        ArgField f; f.key = k;
        if (p.i < js.size() && js[p.i] == '"') { f.is_string = true; f.str = p.parse_string(); }
        else f.raw = p.parse_raw();
        out.push_back(std::move(f));
        p.consume(',');
    }
    return out;
}

inline std::string trim_copy(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\n\r");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\n\r");
    return s.substr(a, b - a + 1);
}

// Re-serialize client JSON like the chat template's `tojson` (Python json.dumps, ensure_ascii=False):
// ", " / ": " separators, literal UTF-8 instead of \uXXXX, key order and number text kept.
inline std::string tojson_normalize(const std::string& raw) {
    std::string o;
    o.reserve(raw.size() + raw.size() / 8);
    auto put_utf8 = [&](uint32_t cp) {
        if (cp < 0x80) o.push_back((char)cp);
        else if (cp < 0x800) { o.push_back((char)(0xC0 | (cp >> 6))); o.push_back((char)(0x80 | (cp & 0x3F))); }
        else if (cp < 0x10000) { o.push_back((char)(0xE0 | (cp >> 12))); o.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); o.push_back((char)(0x80 | (cp & 0x3F))); }
        else { o.push_back((char)(0xF0 | (cp >> 18))); o.push_back((char)(0x80 | ((cp >> 12) & 0x3F))); o.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); o.push_back((char)(0x80 | (cp & 0x3F))); }
    };
    auto hex4 = [&](size_t at) { return (uint32_t)std::strtoul(raw.substr(at, 4).c_str(), nullptr, 16); };
    bool in_str = false;
    for (size_t i = 0; i < raw.size(); ++i) {
        char c = raw[i];
        if (!in_str) {
            if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
            o.push_back(c);
            if (c == '"') in_str = true;
            else if (c == ',' || c == ':') o.push_back(' ');
            continue;
        }
        if (c == '"') { o.push_back(c); in_str = false; continue; }
        if (c != '\\' || i + 1 >= raw.size()) { o.push_back(c); continue; }
        char e = raw[++i];
        if (e == '/') { o.push_back('/'); continue; }
        if (e != 'u' || i + 4 >= raw.size()) { o.push_back('\\'); o.push_back(e); continue; }
        uint32_t cp = hex4(i + 1);
        size_t used = 4;
        if (cp >= 0xD800 && cp < 0xDC00 && i + 10 < raw.size() && raw[i + 5] == '\\' && raw[i + 6] == 'u') {
            uint32_t lo = hex4(i + 7);
            if (lo >= 0xDC00 && lo < 0xE000) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); used = 10; }
        }
        i += used;
        switch (cp) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (cp < 0x20 || (cp >= 0xD800 && cp < 0xE000)) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", cp); o += b; }
                else put_utf8(cp);
        }
    }
    return o;
}

// Renders assistant tool_calls history back to Qwen3.5 XML format (per tokenizer.chat_template)
inline std::string render_tool_calls_xml(const std::vector<ToolCall>& calls, bool has_content) {
    std::string x;
    for (size_t k = 0; k < calls.size(); ++k) {
        if (k == 0) x += has_content ? "\n\n<tool_call>\n" : "<tool_call>\n";
        else x += "\n<tool_call>\n";
        x += "<function=" + calls[k].name + ">\n";
        for (const auto& f : parse_args_object(calls[k].arguments)) {
            x += "<parameter=" + f.key + ">\n";
            // template: mappings/sequences -> tojson, scalars -> Python str()
            if (f.is_string) x += f.str;
            else if (f.raw == "true") x += "True";
            else if (f.raw == "false") x += "False";
            else if (f.raw == "null") x += "None";
            else x += tojson_normalize(f.raw);
            x += "\n</parameter>\n";
        }
        x += "</function>\n</tool_call>";
    }
    return x;
}

inline std::vector<int32_t> build_qwen35_chat_tokens(const GgufFile& gguf, const std::vector<ChatMessage>& msgs,
                                                     const std::vector<std::string>& tools_json = {},
                                                     size_t* sys_end_pos = nullptr) {
    constexpr int32_t IM_START = 248045;
    constexpr int32_t IM_END   = 248046;
    std::vector<int32_t> out;
    if (sys_end_pos) *sys_end_pos = 0;
    auto append_text = [&](const std::string& t) {
        auto ids = gguf.encode(t);
        out.insert(out.end(), ids.begin(), ids.end());
    };
    const bool has_tools = !tools_json.empty();
    const bool has_sysmsg = !msgs.empty() && msgs[0].role == "system";
    size_t start_idx = 0;
    if (has_tools || has_sysmsg) {
        out.push_back(IM_START);
        std::string sys = "system\n";
        if (has_tools) {
            sys += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for (const auto& t : tools_json) { sys += "\n"; sys += tojson_normalize(t); }
            sys += "\n</tools>";
            sys += "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                   "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                   "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
                   "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
                   "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
                   "- Required parameters MUST be specified\n"
                   "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                   "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                   "</IMPORTANT>";
        }
        if (has_sysmsg) {
            std::string c = trim_copy(msgs[0].content);
            if (has_tools) { if (!c.empty()) { sys += "\n\n"; sys += c; } }
            else sys += c;
        }
        append_text(sys);
        out.push_back(IM_END);
        append_text("\n");
        if (sys_end_pos) *sys_end_pos = out.size();
        if (has_sysmsg) start_idx = 1;
    }
    // last real user query (not a wrapped tool response): reasoning is kept only for assistant turns after it
    size_t last_query = SIZE_MAX;
    for (size_t mi = msgs.size(); mi-- > 0;) {
        if (msgs[mi].role != "user") continue;
        std::string c = trim_copy(msgs[mi].content);
        bool wrapped = c.rfind("<tool_response>", 0) == 0 && c.size() >= 16 && c.compare(c.size() - 16, 16, "</tool_response>") == 0;
        if (!wrapped) { last_query = mi; break; }
    }
    for (size_t mi = start_idx; mi < msgs.size(); ++mi) {
        const auto& m = msgs[mi];
        if (m.role == "system") continue;
        if (m.role == "tool") {
            // consecutive tool results merge into one user block (per chat_template)
            out.push_back(IM_START);
            std::string blk = "user";
            size_t j = mi;
            for (; j < msgs.size() && msgs[j].role == "tool"; ++j) {
                blk += "\n<tool_response>\n";
                blk += trim_copy(msgs[j].content);
                blk += "\n</tool_response>";
            }
            append_text(blk);
            out.push_back(IM_END);
            append_text("\n");
            mi = j - 1;
            continue;
        }
        out.push_back(IM_START);
        std::string content = trim_copy(m.content);
        std::string txt;
        if (m.role == "assistant") {
            // split "<think>reasoning</think>content" like the template does
            std::string reasoning;
            size_t te = content.find("</think>");
            if (te != std::string::npos) {
                std::string r = content.substr(0, te);
                size_t ts = r.rfind("<think>");
                if (ts != std::string::npos) r = r.substr(ts + 7);
                reasoning = trim_copy(r);
                content = content.substr(content.rfind("</think>") + 8);
                content.erase(0, std::min(content.size(), content.find_first_not_of('\n')));
            }
            txt = (last_query != SIZE_MAX && mi > last_query)
                ? "assistant\n<think>\n" + reasoning + "\n</think>\n\n" + content
                : "assistant\n" + content;
            if (!m.tool_calls.empty()) txt += render_tool_calls_xml(m.tool_calls, !trim_copy(content).empty());
        } else {
            txt = m.role + "\n" + content;
        }
        append_text(txt);
        out.push_back(IM_END);
        append_text("\n");
    }
    out.push_back(IM_START);
    append_text("assistant\n<think>\n"); // generation prompt, thinking enabled (template default)
    return out;
}

// Parse <tool_call><function=name><parameter=k>v</parameter>...</function></tool_call> blocks from generated text
struct ParsedCall { std::string name, args; };
inline std::vector<ParsedCall> parse_tool_calls_xml(const std::string& text, size_t* first_pos = nullptr) {
    std::vector<ParsedCall> out;
    size_t pos = 0, first = std::string::npos;
    while (true) {
        size_t tc = text.find("<tool_call>", pos);
        if (tc == std::string::npos) break;
        if (first == std::string::npos) first = tc;
        size_t fn = text.find("<function=", tc);
        if (fn == std::string::npos || fn > tc + 64) break;
        size_t name_end = text.find('>', fn);
        if (name_end == std::string::npos) break;
        ParsedCall pc;
        pc.name = text.substr(fn + 10, name_end - (fn + 10));
        std::string args = "{";
        bool firstarg = true;
        // scan the function body for parameters in both formats the model emits:
        //   <parameter=key>\nvalue\n</parameter>   (trained format)
        //   <key>value</key>                       (bare-tag variant)
        size_t fend = text.find("</function>", name_end);
        size_t iscan_end = (fend == std::string::npos) ? text.size() : fend;
        size_t p = name_end + 1;
        auto emit_arg = [&](const std::string& key, const std::string& valraw) {
            std::string val = valraw;
            while (!val.empty() && val.back() == '\n') val.pop_back();
            // typed values (object/array/number/bool/null) are emitted as raw JSON, strings get quoted
            std::string t2 = trim_copy(val);
            bool raw_json = false;
            if (!t2.empty() && t2[0] != '"') {
                char c0 = t2[0];
                if (c0 == '{' || c0 == '[' || c0 == '-' || (c0 >= '0' && c0 <= '9') ||
                    t2.compare(0, 4, "true") == 0 || t2.compare(0, 5, "false") == 0 || t2.compare(0, 4, "null") == 0) {
                    MiniJson vp{t2};
                    vp.skip_value();
                    vp.ws();
                    if (vp.i >= t2.size()) raw_json = true;
                }
            }
            if (!firstarg) args += ",";
            firstarg = false;
            args += "\"" + json_escape(key) + "\":" + (raw_json ? t2 : ("\"" + json_escape(val) + "\""));
        };
        while (p < iscan_end) {
            size_t lt = text.find('<', p);
            if (lt == std::string::npos || lt >= iscan_end) break;
            size_t gt = text.find('>', lt);
            if (gt == std::string::npos || gt >= iscan_end) break;
            std::string tag = text.substr(lt + 1, gt - lt - 1);
            std::string key, close;
            if (tag.compare(0, 10, "parameter=") == 0) { key = tag.substr(10); close = "</parameter>"; }
            else if (!tag.empty() && tag[0] != '/' &&
                     tag.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") == std::string::npos) {
                key = tag; close = "</" + tag + ">";
            } else { p = gt + 1; continue; }
            size_t vstart = gt + 1;
            if (vstart < text.size() && text[vstart] == '\n') ++vstart;
            size_t vend = text.find(close, vstart);
            if (vend == std::string::npos || vend > iscan_end) break;
            emit_arg(key, text.substr(vstart, vend - vstart));
            p = vend + close.size();
        }
        pc.args = args;
        if (!pc.name.empty()) out.push_back(std::move(pc));
        size_t end = text.find("</tool_call>", tc);
        if (end == std::string::npos) break;
        pos = end + 12;
    }
    if (first_pos) *first_pos = first;
    return out;
}
inline void send_all(SOCKET sock, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        int n = send(sock, data.data() + sent, (int)(data.size() - sent), 0);
        if (n <= 0) break;
        sent += (size_t)n;
    }
}
struct PrefixCache {
    struct Ckpt { uint32_t pos = 0; std::vector<uint8_t> state; };
    std::vector<int32_t> cached_tokens;
    std::vector<Ckpt> ckpts;
    static constexpr size_t MAX_CKPTS = 8;
    static constexpr size_t STRIDE    = 2048;

    void save_ckpt(Qwen35Engine& eng, uint32_t pos) {
        if (!eng.has_prefix_cache_support() || pos == 0) return;
        if (!ckpts.empty() && ckpts.back().pos == pos) return;
        if (ckpts.size() >= MAX_CKPTS) ckpts.erase(ckpts.begin() + 1); // keep ckpts[0] (system prompt) + recent
        Ckpt c; c.pos = pos;
        eng.save_recurrent_state(c.state);
        ckpts.push_back(std::move(c));
    }

    uint32_t prefill(Qwen35Engine& eng, const std::vector<int32_t>& prompt_tokens,
                     std::vector<float>& logits, size_t sys_end_pos = 0) {
        if (!eng.has_prefix_cache_support()) {
            eng.reset_state();
            eng.forward_prefill(prompt_tokens, 0, &logits);
            return 0;
        }
        size_t max_reuse = (prompt_tokens.size() > 1) ? (prompt_tokens.size() - 1) : 0;
        size_t lcp = 0;
        while (lcp < max_reuse && lcp < cached_tokens.size() && prompt_tokens[lcp] == cached_tokens[lcp]) ++lcp;

        int best = -1;
        for (int i = (int)ckpts.size() - 1; i >= 0; --i) {
            if (ckpts[i].pos <= lcp) { best = i; break; }
        }

        uint32_t hit_pos = 0;
        if (best >= 0 && ckpts[best].pos > 0) {
            hit_pos = ckpts[best].pos;
            eng.restore_recurrent_state(ckpts[best].state);
            ckpts.resize((size_t)best + 1);
            cached_tokens.resize(hit_pos);
        } else {
            eng.reset_state();
            ckpts.clear();
            cached_tokens.clear();
        }

        size_t cur = hit_pos;
        while (cur < prompt_tokens.size()) {
            size_t next_end = std::min(prompt_tokens.size(), ((cur / STRIDE) + 1u) * STRIDE);
            if (sys_end_pos >= 64 && cur < sys_end_pos && sys_end_pos < next_end) next_end = sys_end_pos;
            bool is_final = (next_end == prompt_tokens.size());
            std::vector<int32_t> seg(prompt_tokens.begin() + cur, prompt_tokens.begin() + next_end);
            eng.forward_prefill(seg, (uint32_t)cur, is_final ? &logits : nullptr);
            cached_tokens.insert(cached_tokens.end(), seg.begin(), seg.end());
            cur = next_end;
            if (cur >= 64) save_ckpt(eng, (uint32_t)cur);
        }
        return hit_pos;
    }
};

inline void run_openai_server(Qwen35Engine& eng, const std::string& host, int port) {
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) throw std::runtime_error("WSAStartup failed");

    SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv == INVALID_SOCKET) throw std::runtime_error("socket() failed");

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (host == "0.0.0.0" || host.empty()) addr.sin_addr.s_addr = INADDR_ANY;
    else inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
        closesocket(srv);
        throw std::runtime_error("bind() failed on " + host + ":" + std::to_string(port));
    }
    if (listen(srv, 16) == SOCKET_ERROR) {
        closesocket(srv);
        throw std::runtime_error("listen() failed");
    }

    printf("\n[SERVER] OpenAI-compatible API listening on http://%s:%d/v1\n", host.c_str(), port);
    printf("[SERVER] Endpoints: GET /v1/models, GET /health, POST /v1/chat/completions (stream & non-stream)\n");
    fflush(stdout);

    std::mt19937 rng((uint32_t)std::time(nullptr));
    uint64_t req_counter = 0;
    PrefixCache pcache;

    while (true) {
        SOCKET cli = accept(srv, nullptr, nullptr);
        if (cli == INVALID_SOCKET) continue;
        DWORD rcv_to = 5000, snd_to = 30000;
        setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, (const char*)&rcv_to, sizeof(rcv_to));
        setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, (const char*)&snd_to, sizeof(snd_to));
        // Read HTTP headers + Content-Length body
        std::string raw;
        char buf[8192];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        while (true) {
            int n = recv(cli, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, n);
            if (header_end == std::string::npos) {
                header_end = raw.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    std::string hdrs = raw.substr(0, header_end);
                    // Case-insensitive search for content-length
                    std::string low = hdrs;
                    for (auto& c : low) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
                    size_t clp = low.find("content-length:");
                    if (clp != std::string::npos) {
                        content_len = (size_t)std::strtoull(low.c_str() + clp + 15, nullptr, 10);
                    }
                }
            }
            if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_len) break;
        }
        if (header_end == std::string::npos) { closesocket(cli); continue; }

        std::string req_line = raw.substr(0, raw.find("\r\n"));
        std::string method, path;
        {
            std::istringstream iss(req_line);
            iss >> method >> path;
        }
        std::string body = raw.substr(header_end + 4, content_len);
        long long now_ts = (long long)std::time(nullptr);

        auto send_json = [&](int code, const char* status, const std::string& json) {
            std::ostringstream oss;
            oss << "HTTP/1.1 " << code << " " << status << "\r\n"
                << "Content-Type: application/json\r\n"
                << "Access-Control-Allow-Origin: *\r\n"
                << "Access-Control-Allow-Headers: *\r\n"
                << "Content-Length: " << json.size() << "\r\n"
                << "Connection: close\r\n\r\n"
                << json;
            send_all(cli, oss.str());
        };

        if (method == "OPTIONS") {
            send_all(cli, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
            closesocket(cli);
            continue;
        }
        if (path == "/health") {
            send_json(200, "OK", "{\"status\":\"ok\",\"engine\":\"qwen35vk\"}");
            closesocket(cli);
            continue;
        }
        if (path == "/v1/models" || path == "/models") {
            std::string j = "{\"object\":\"list\",\"data\":[{\"id\":\"qwen3.5-35b-a3b\",\"object\":\"model\",\"created\":" +
                            std::to_string(now_ts) + ",\"owned_by\":\"qwen35vk-rx6600\"}]}";
            send_json(200, "OK", j);
            closesocket(cli);
            continue;
        }
        if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
            MiniJson parser{body};
            ChatRequest req = parser.parse_chat_request();
            std::string cid = "chatcmpl-q35vk-" + std::to_string(++req_counter);

            auto t_tok0 = std::chrono::steady_clock::now();
            size_t sys_end_pos = 0;
            auto prompt_tokens = build_qwen35_chat_tokens(eng.gguf, req.messages, req.tools_json, &sys_end_pos);
            double tok_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_tok0).count();
            if (const char* dp = getenv("QWENVK_DUMP_PROMPT")) { // debug: compare prompt ids with a reference tokenizer
                if (FILE* f = fopen(dp, "wb")) { fwrite(prompt_tokens.data(), sizeof(int32_t), prompt_tokens.size(), f); fclose(f); }
            }
            if (prompt_tokens.size() >= eng.max_ctx) {
                prompt_tokens.erase(prompt_tokens.begin(), prompt_tokens.begin() + (prompt_tokens.size() - eng.max_ctx + 64));
                sys_end_pos = 0;
            }
            printf("[REQ %llu] start: body=%zuB -> %zu toks (tok=%.3fs, stream=%d)\n",
                   (unsigned long long)req_counter, body.size(), prompt_tokens.size(), tok_s, req.stream ? 1 : 0);
            fflush(stdout);

            std::vector<float> logits;
            auto t0 = std::chrono::steady_clock::now();
            uint32_t cached_toks = pcache.prefill(eng, prompt_tokens, logits, sys_end_pos);
            double prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (const char* dp = getenv("QWENVK_DUMP_LOGITS")) { // debug: compare prefill logits between paths
                if (FILE* f = fopen(dp, "wb")) { fwrite(logits.data(), sizeof(float), logits.size(), f); fclose(f); }
            }
            if (req.stream) {
                send_all(cli,
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n");
                // Initial role delta; the "<think>\n" opener lives in the prompt, so echo it to keep the client text whole
                std::string init_chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(now_ts) + ",\"model\":\"" + json_escape(req.model) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"<think>\\n\"},\"finish_reason\":null}]}\n\n";
                send_all(cli, init_chunk);
            }

            auto td0 = std::chrono::steady_clock::now();
            std::string full_text = "<think>\n";
            const bool has_tools = !req.tools_json.empty();
            size_t flushed = req.stream ? full_text.size() : 0;
            std::string finish_reason = "length";
            uint32_t completion_tokens = 0;
            uint32_t pos = (uint32_t)prompt_tokens.size();
            int max_gen = std::min<int>(req.max_tokens, (int)eng.max_ctx - (int)pos - 1);
            if (max_gen < 1) max_gen = 1;
            std::vector<int32_t> recent_toks;
            for (int step = 0; step < max_gen; ++step) {
                for (size_t ri = (recent_toks.size() > 64 ? recent_toks.size() - 64 : 0); ri < recent_toks.size(); ++ri) {
                    float& lv = logits[recent_toks[ri]];
                    lv = (lv > 0.0f) ? (lv / req.repeat_penalty) : (lv * req.repeat_penalty);
                }
                int32_t next_tok = sample_token(logits, req.temperature, req.top_p, rng);
                if (next_tok == eng.cfg.eos_token_id || next_tok == 248046 || next_tok == 248044) {
                    finish_reason = "stop";
                    break;
                }
                recent_toks.push_back(next_tok);
                std::string piece = eng.gguf.decode_token(next_tok);
                completion_tokens++;
                if (req.stream && !has_tools) {
                    std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                        std::to_string(now_ts) + ",\"model\":\"" + json_escape(req.model) +
                        "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(piece) +
                        "\"},\"finish_reason\":null}]}\n\n";
                    send_all(cli, chunk);
                } else {
                    full_text += piece;
                    if (req.stream) {
                        // hold back any suffix that could still become "<tool_call>" so raw XML never leaks
                        static const std::string TAG = "<tool_call>";
                        size_t safe = full_text.size();
                        for (size_t p = flushed; p < full_text.size(); ++p) {
                            if (full_text[p] == '<') {
                                size_t len = full_text.size() - p;
                                size_t cmplen = len < TAG.size() ? len : TAG.size();
                                if (TAG.compare(0, cmplen, full_text, p, cmplen) == 0) { safe = p; break; }
                            }
                        }
                        if (safe > flushed) {
                            std::string out_piece = full_text.substr(flushed, safe - flushed);
                            std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                std::to_string(now_ts) + ",\"model\":\"" + json_escape(req.model) +
                                "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(out_piece) +
                                "\"},\"finish_reason\":null}]}\n\n";
                            send_all(cli, chunk);
                            flushed = safe;
                        }
                    }
                }
                if (step + 1 < max_gen) {
                    eng.forward_token(next_tok, pos++, &logits);
                    pcache.cached_tokens.push_back(next_tok);
                }
            }
            double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
            if (pcache.cached_tokens.size() > prompt_tokens.size()) {
                pcache.save_ckpt(eng, (uint32_t)pcache.cached_tokens.size());
            }
            // Parse Qwen3.5 <tool_call> XML into OpenAI tool_calls (content = text before the first call)
            size_t first_tc = std::string::npos;
            std::vector<ParsedCall> calls;
            if (!full_text.empty()) calls = parse_tool_calls_xml(full_text, &first_tc);
            size_t content_end = (first_tc == std::string::npos) ? full_text.size() : first_tc;
            if (!calls.empty()) finish_reason = "tool_calls";
            auto tool_calls_json = [&]() {
                std::string j = "[";
                for (size_t k = 0; k < calls.size(); ++k) {
                    if (k) j += ",";
                    j += "{\"index\":" + std::to_string(k) + ",\"id\":\"call_" + cid + "_" + std::to_string(k) +
                         "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(calls[k].name) +
                         "\",\"arguments\":\"" + json_escape(calls[k].args) + "\"}}";
                }
                return j + "]";
            };
            size_t new_toks = prompt_tokens.size() - cached_toks;
            printf("[REQ %llu] prompt=%zu (cached=%u, new=%zu, %.2fs, eff=%.1f tok/s) | gen=%u (%.2f tok/s) | stream=%d | finish=%s\n",
                   (unsigned long long)req_counter, prompt_tokens.size(), cached_toks, new_toks, prefill_s,
                   prompt_tokens.size() / std::max(prefill_s, 1e-6),
                   completion_tokens, completion_tokens / std::max(dec_s, 1e-6),
                   req.stream ? 1 : 0, finish_reason.c_str());
            fflush(stdout);
            if (req.stream) {
                if (has_tools) {
                    // flush any held-back content that precedes the first tool call, then emit structured tool_calls
                    if (content_end > flushed) {
                        std::string out_piece = full_text.substr(flushed, content_end - flushed);
                        if (!out_piece.empty()) {
                            std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                std::to_string(now_ts) + ",\"model\":\"" + json_escape(req.model) +
                                "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(out_piece) +
                                "\"},\"finish_reason\":null}]}\n\n";
                            send_all(cli, chunk);
                        }
                        flushed = content_end;
                    }
                    if (!calls.empty()) {
                        std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(now_ts) + ",\"model\":\"" + json_escape(req.model) +
                            "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":" + tool_calls_json() +
                            "},\"finish_reason\":null}]}\n\n";
                        send_all(cli, chunk);
                    }
                }
                std::string end_chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(now_ts) + ",\"model\":\"" + json_escape(req.model) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason +
                    "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens.size()) +
                    ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_toks) +
                    "},\"completion_tokens\":" + std::to_string(completion_tokens) +
                    ",\"total_tokens\":" + std::to_string(prompt_tokens.size() + completion_tokens) + "}}\n\ndata: [DONE]\n\n";
                send_all(cli, end_chunk);
            } else {
                std::string msg_content = full_text.substr(0, content_end);
                std::string resp = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion\",\"created\":" +
                    std::to_string(now_ts) + ",\"model\":\"" + json_escape(req.model) +
                    "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" +
                    (msg_content.empty() && !calls.empty() ? std::string("null") : "\"" + json_escape(msg_content) + "\"") +
                    (calls.empty() ? std::string() : ",\"tool_calls\":" + tool_calls_json()) +
                    "},\"finish_reason\":\"" + finish_reason +
                    "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens.size()) +
                    ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_toks) +
                    "},\"completion_tokens\":" + std::to_string(completion_tokens) +
                    ",\"total_tokens\":" + std::to_string(prompt_tokens.size() + completion_tokens) + "}}";
                send_json(200, "OK", resp);
            }
            closesocket(cli);
            continue;
        }

        send_json(404, "Not Found", "{\"error\":\"not_found\"}");
        closesocket(cli);
    }
#endif
}

} // namespace q35
