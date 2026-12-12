#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <algorithm>
#include "unicode_cats.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace q35 {

enum class GgmlType : uint32_t {
    F32   = 0,
    F16   = 1,
    Q4_0  = 2,
    Q8_0  = 8,
    Q4_K  = 12,
    Q5_K  = 13,
    Q6_K  = 14,
    IQ3_XXS = 18,
    IQ4_NL  = 20,
    IQ3_S = 21,
    IQ4_XS  = 23,
    BF16  = 30,
};

inline size_t ggml_type_block_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:   return 1;
        case GgmlType::F16:   return 1;
        case GgmlType::BF16:  return 1;
        case GgmlType::Q8_0:  return 32;
        case GgmlType::Q4_K:  return 256;
        case GgmlType::Q5_K:  return 256;
        case GgmlType::Q6_K:  return 256;
        case GgmlType::IQ3_XXS: return 256;
        case GgmlType::IQ4_NL: return 32;
        case GgmlType::IQ4_XS: return 256;
        case GgmlType::IQ3_S: return 256;
        default: return 1;
    }
}

inline size_t ggml_type_byte_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:   return 4;
        case GgmlType::F16:   return 2;
        case GgmlType::BF16:  return 2;
        case GgmlType::Q8_0:  return 34;
        case GgmlType::Q4_K:  return 144;
        case GgmlType::Q5_K:  return 176;
        case GgmlType::Q6_K:  return 210;
        case GgmlType::IQ3_XXS: return 98;
        case GgmlType::IQ4_NL: return 18;
        case GgmlType::IQ4_XS: return 136;
        case GgmlType::IQ3_S: return 110;
        default: throw std::runtime_error("Unsupported GGML type: " + std::to_string((uint32_t)t));
    }
}

inline const char* ggml_type_name(GgmlType t) {
    switch (t) {
        case GgmlType::F32:   return "F32";
        case GgmlType::F16:   return "F16";
        case GgmlType::BF16:  return "BF16";
        case GgmlType::Q8_0:  return "Q8_0";
        case GgmlType::Q4_K:  return "Q4_K";
        case GgmlType::Q5_K:  return "Q5_K";
        case GgmlType::Q6_K:  return "Q6_K";
        case GgmlType::IQ3_XXS: return "IQ3_XXS";
        case GgmlType::IQ4_NL: return "IQ4_NL";
        case GgmlType::IQ4_XS: return "IQ4_XS";
        case GgmlType::IQ3_S: return "IQ3_S";
        default: return "UNKNOWN";
    }
}

struct TensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    GgmlType type = GgmlType::F32;
    uint64_t offset = 0;
    const uint8_t* data = nullptr;

    size_t row_bytes() const {
        size_t bs = ggml_type_block_size(type);
        size_t nb = dims[0] / bs;
        return nb * ggml_type_byte_size(type);
    }
    size_t total_bytes() const {
        return row_bytes() * dims[1] * dims[2] * dims[3];
    }
};

struct ModelConfig {
    uint32_t n_layers = 40;
    uint32_t hidden_size = 2048;
    uint32_t n_heads = 16;
    uint32_t n_kv_heads = 2;
    uint32_t head_dim = 256;
    uint32_t rope_dim = 64;
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;
    uint32_t n_experts = 256;
    uint32_t n_experts_used = 8;
    uint32_t moe_inter = 512;
    uint32_t shared_inter = 512;
    uint32_t full_attn_interval = 4;
    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_state_size = 128;
    uint32_t ssm_group_count = 16;
    uint32_t ssm_time_step_rank = 32;
    uint32_t ssm_inner_size = 4096;
    uint32_t vocab_size = 248320;
    int32_t eos_token_id = 248046;
    int32_t bos_token_id = -1;

    std::string arch = "qwen35moe";
    bool is_qwen4() const { return arch == "qwen4exp"; }
    uint32_t hc_count = 4;
    uint32_t hc_low_rank = 256;
    uint32_t indexer_n_head = 4;
    uint32_t indexer_head_dim = 128;
    uint32_t indexer_top_k = 2048;
    std::vector<uint32_t> compress_ratios;
    std::vector<uint8_t> recurrent_layers;
    int32_t ple_layer = -1;
    uint32_t ple_ngram_size = 3;
    uint32_t ple_heads_per_ngram = 8;
    uint32_t ple_conv_kernel = 4;
    int32_t ple_eos_token_id = 248044;
    int32_t ple_image_token_id = 0;
    uint32_t embd_per_layer = 128;
    uint64_t ple_multipliers[8] = {};
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;
    uint32_t ple_n_heads() const { return (ple_ngram_size - 1u) * ple_heads_per_ngram; }
};

struct GgufShard {
    const uint8_t* base = nullptr;
    size_t file_size = 0;
#ifdef _WIN32
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap  = nullptr;
#else
    int fd = -1;
#endif
    void close() {
#ifdef _WIN32
        if (base) { UnmapViewOfFile(base); base = nullptr; }
        if (hMap) { CloseHandle(hMap); hMap = nullptr; }
        if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
#else
        if (base && file_size) { munmap((void*)base, file_size); base = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
    }
    void mmap_file(const std::string& path) {
#ifdef _WIN32
        hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) throw std::runtime_error("Failed to open GGUF: " + path);
        LARGE_INTEGER li;
        if (!GetFileSizeEx(hFile, &li)) throw std::runtime_error("GetFileSizeEx failed");
        file_size = (size_t)li.QuadPart;
        hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) throw std::runtime_error("CreateFileMappingA failed");
        base = (const uint8_t*)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        if (!base) throw std::runtime_error("MapViewOfFile failed");
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open GGUF: " + path);
        struct stat st;
        fstat(fd, &st);
        file_size = (size_t)st.st_size;
        base = (const uint8_t*)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { base = nullptr; throw std::runtime_error("mmap failed"); }
#endif
    }
    ~GgufShard() { close(); }
};

struct GgufFile {
    GgufShard shard0;
    std::vector<std::unique_ptr<GgufShard>> shards;
    const uint8_t* base = nullptr;
    size_t file_size = 0;
    uint64_t data_offset = 0;
    uint32_t split_count = 1;
    ModelConfig cfg;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, uint32_t> bpe_ranks;
    std::vector<int32_t> token_types;
    std::vector<std::pair<std::string, int32_t>> special_tokens;

    void open(const std::string& path) {
        shard0.mmap_file(path);
        base = shard0.base;
        file_size = shard0.file_size;
        parse();
        if (split_count > 1) {
            for (uint32_t n = 2; n <= split_count; ++n) {
                std::string sp = shard_path(path, n, split_count);
                auto sh = std::make_unique<GgufShard>();
                sh->mmap_file(sp);
                base = sh->base;
                file_size = sh->file_size;
                parse_tensors_only();
                shards.push_back(std::move(sh));
            }
            base = shard0.base;
            file_size = shard0.file_size;
            printf("[GGUF] split GGUF: %u shards merged, %zu tensors total\n", split_count, tensors.size());
        }
    }

    static std::string shard_path(const std::string& path, uint32_t no, uint32_t count) {
        (void)count;
        size_t pos = path.rfind("-of-");
        if (pos == std::string::npos || pos < 6) throw std::runtime_error("cannot derive shard name from " + path);
        std::string out = path;
        char digits[8];
        snprintf(digits, sizeof(digits), "%05u", no);
        out.replace(pos - 5, 5, digits);
        return out;
    }

    const TensorInfo& req(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    static uint8_t uc_flags(uint32_t cp) {
        size_t lo = 0, hi = sizeof(kUcRuns) / sizeof(kUcRuns[0]);
        while (hi - lo > 1) { size_t mid = (lo + hi) / 2; if (kUcRuns[mid].start <= cp) lo = mid; else hi = mid; }
        return kUcRuns[lo].flags;
    }

    std::vector<int32_t> encode(const std::string& text) const {
        std::vector<int32_t> ids;
        ids.reserve(text.size() / 3 + 16);
        size_t seg = 0;
        for (size_t p = 0; p < text.size();) {
            const std::pair<std::string, int32_t>* hit = nullptr;
            for (const auto& st : special_tokens)
                if (st.first[0] == text[p] && text.compare(p, st.first.size(), st.first) == 0) { hit = &st; break; }
            if (!hit) { ++p; continue; }
            encode_plain(text, seg, p, ids);
            ids.push_back(hit->second);
            p += hit->first.size();
            seg = p;
        }
        encode_plain(text, seg, text.size(), ids);
        return ids;
    }

    void encode_plain(const std::string& text, size_t b0, size_t b1, std::vector<int32_t>& ids) const {
        static std::string byte_enc[256];
        static bool init = false;
        if (!init) {
            bool is_direct[256] = {};
            for (int c = 33; c <= 126; ++c) is_direct[c] = true;
            for (int c = 161; c <= 172; ++c) is_direct[c] = true;
            for (int c = 174; c <= 255; ++c) is_direct[c] = true;
            int n = 0;
            auto cp_to_utf8 = [](int cp) -> std::string {
                std::string s;
                if (cp < 0x80) s.push_back((char)cp);
                else {
                    s.push_back((char)(0xC0 | (cp >> 6)));
                    s.push_back((char)(0x80 | (cp & 0x3F)));
                }
                return s;
            };
            for (int b = 0; b < 256; ++b) byte_enc[b] = is_direct[b] ? cp_to_utf8(b) : cp_to_utf8(256 + n++);
            init = true;
        }
        if (b0 >= b1) return;

        std::vector<uint32_t> cps;
        std::vector<uint32_t> off;
        std::vector<uint8_t> fl;
        for (size_t i = b0; i < b1;) {
            unsigned char c = (unsigned char)text[i];
            size_t len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
            bool ok = len > 0 && i + len <= b1;
            for (size_t k = 1; ok && k < len; ++k) ok = ((unsigned char)text[i + k] & 0xC0) == 0x80;
            uint32_t cp = c;
            if (ok && len > 1) {
                cp = c & (0xFF >> (len + 1));
                for (size_t k = 1; k < len; ++k) cp = (cp << 6) | ((unsigned char)text[i + k] & 0x3F);
            }
            if (!ok) len = 1;
            cps.push_back(cp);
            off.push_back((uint32_t)i);
            fl.push_back(ok ? uc_flags(cp) : 0);
            i += len;
        }
        const size_t n = cps.size();
        off.push_back((uint32_t)b1);
        constexpr uint8_t L = 1, M = 2, N = 4, S = 8;
        auto nl = [&](size_t k) { return cps[k] == '\r' || cps[k] == '\n'; };
        auto punct = [&](size_t k) { return (fl[k] & (L | M | N | S)) == 0; };
        auto lower = [&](size_t k) { uint32_t x = cps[k]; return (x >= 'A' && x <= 'Z') ? x + 32 : x; };

        std::vector<std::string> word;
        std::string pair;
        for (size_t i = 0; i < n;) {
            size_t j = i + 1;
            if (cps[i] == '\'' && i + 1 < n &&
                (lower(i + 1) == 's' || lower(i + 1) == 't' || lower(i + 1) == 'm' || lower(i + 1) == 'd')) {
                j = i + 2;
            } else if (cps[i] == '\'' && i + 2 < n &&
                       ((lower(i + 1) == 'r' && lower(i + 2) == 'e') || (lower(i + 1) == 'v' && lower(i + 2) == 'e') ||
                        (lower(i + 1) == 'l' && lower(i + 2) == 'l'))) {
                j = i + 3;
            } else if ((fl[i] & (L | M)) || (!nl(i) && !(fl[i] & (L | N)) && i + 1 < n && (fl[i + 1] & (L | M)))) {
                j = i + 1;
                while (j < n && (fl[j] & (L | M))) ++j;
            } else if (fl[i] & N) {
                j = i + 1;
            } else if (punct(i) || (cps[i] == ' ' && i + 1 < n && punct(i + 1))) {
                j = i + 1;
                while (j < n && punct(j)) ++j;
                while (j < n && nl(j)) ++j;
            } else {
                size_t r = i;
                while (r < n && (fl[r] & S)) ++r;
                size_t last_nl = SIZE_MAX;
                for (size_t k = i; k < r; ++k) if (nl(k)) last_nl = k;
                if (last_nl != SIZE_MAX) j = last_nl + 1;
                else if (r == n || r - i == 1) j = r;
                else j = r - 1;
            }

            word.clear();
            for (size_t k = off[i]; k < off[j]; ++k) word.push_back(byte_enc[(unsigned char)text[k]]);
            i = j;

            while (word.size() > 1) {
                uint32_t best_rank = UINT32_MAX;
                size_t best_idx = SIZE_MAX;
                for (size_t k = 0; k + 1 < word.size(); ++k) {
                    pair.clear();
                    pair.append(word[k]);
                    pair.push_back(' ');
                    pair.append(word[k + 1]);
                    auto it = bpe_ranks.find(pair);
                    if (it != bpe_ranks.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx = k;
                    }
                }
                if (best_idx == SIZE_MAX) break;
                word[best_idx] += word[best_idx + 1];
                word.erase(word.begin() + best_idx + 1);
            }

            for (const auto& tok : word) {
                auto it = token_to_id.find(tok);
                if (it != token_to_id.end()) {
                    ids.push_back(it->second);
                } else {
                    for (unsigned char bc : tok) {
                        auto it2 = token_to_id.find(byte_enc[bc]);
                        if (it2 != token_to_id.end()) ids.push_back(it2->second);
                    }
                }
            }
        }
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || (size_t)id >= vocab.size()) return "";
        static std::unordered_map<uint32_t, uint8_t> cp_to_byte;
        static bool init = false;
        if (!init) {
            bool is_direct[256] = {};
            for (int c = 33; c <= 126; ++c) is_direct[c] = true;
            for (int c = 161; c <= 172; ++c) is_direct[c] = true;
            for (int c = 174; c <= 255; ++c) is_direct[c] = true;
            int n = 0;
            for (int b = 0; b < 256; ++b) {
                uint32_t cp = is_direct[b] ? (uint32_t)b : (uint32_t)(256 + n++);
                cp_to_byte[cp] = (uint8_t)b;
            }
            init = true;
        }
        const std::string& s = vocab[id];
        std::string out;
        for (size_t i = 0; i < s.size();) {
            uint32_t cp = 0;
            unsigned char c = (unsigned char)s[i];
            if (c < 0x80) { cp = c; i += 1; }
            else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
                cp = ((c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
                i += 2;
            } else {
                out.push_back((char)c);
                i += 1;
                continue;
            }
            auto it = cp_to_byte.find(cp);
            if (it != cp_to_byte.end()) out.push_back((char)it->second);
            else out.push_back((char)c);
        }
        return out;
    }

private:
    size_t pos = 0;
    template <typename T>
    T rd() {
        T v;
        std::memcpy(&v, base + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    std::string rd_str() {
        uint64_t n = rd<uint64_t>();
        std::string s((const char*)(base + pos), (size_t)n);
        pos += (size_t)n;
        return s;
    }
    void skip_val(uint32_t vt) {
        switch (vt) {
            case 0: case 1: case 7: pos += 1; break;
            case 2: case 3: pos += 2; break;
            case 4: case 5: case 6: pos += 4; break;
            case 10: case 11: case 12: pos += 8; break;
            case 8: { uint64_t n = rd<uint64_t>(); pos += (size_t)n; break; }
            case 9: {
                uint32_t et = rd<uint32_t>();
                uint64_t cnt = rd<uint64_t>();
                for (uint64_t i = 0; i < cnt; ++i) skip_val(et);
                break;
            }
            default: throw std::runtime_error("Unknown GGUF value type: " + std::to_string(vt));
        }
    }

    static std::string strip_arch(const std::string& k) {
        for (const char* pfx : {"qwen35moe.", "qwen4exp."}) {
            size_t n = strlen(pfx);
            if (k.compare(0, n, pfx) == 0) return k.substr(n);
        }
        return k;
    }

    std::vector<uint64_t> rd_arr_u64() {
        uint32_t et = rd<uint32_t>();
        uint64_t cnt = rd<uint64_t>();
        std::vector<uint64_t> out((size_t)cnt);
        for (uint64_t j = 0; j < cnt; ++j) {
            switch (et) {
                case 0: out[(size_t)j] = rd<uint8_t>(); break;
                case 1: out[(size_t)j] = (uint64_t)(int64_t)rd<int8_t>(); break;
                case 2: out[(size_t)j] = rd<uint16_t>(); break;
                case 3: out[(size_t)j] = (uint64_t)(int64_t)rd<int16_t>(); break;
                case 4: out[(size_t)j] = rd<uint32_t>(); break;
                case 5: out[(size_t)j] = (uint64_t)(int64_t)rd<int32_t>(); break;
                case 7: out[(size_t)j] = rd<uint8_t>(); break;
                case 10: out[(size_t)j] = rd<uint64_t>(); break;
                case 11: out[(size_t)j] = (uint64_t)rd<int64_t>(); break;
                default: throw std::runtime_error("unsupported GGUF array element type " + std::to_string(et));
            }
        }
        return out;
    }

    void parse() { parse_impl(true); }
    void parse_tensors_only() { parse_impl(false); }

    void parse_impl(bool primary) {
        pos = 0;
        if (std::memcmp(base, "GGUF", 4) != 0) throw std::runtime_error("Not a GGUF file");
        pos = 4;
        uint32_t ver = rd<uint32_t>();
        if (ver < 2 || ver > 3) throw std::runtime_error("Unsupported GGUF version");
        uint64_t n_tensors = rd<uint64_t>();
        uint64_t n_kv = rd<uint64_t>();
        uint64_t alignment = 32;
        uint32_t block_count = 40;
        uint32_t nextn_layers = 0;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = rd_str();
            uint32_t vt = rd<uint32_t>();
            if (!primary) { skip_val(vt); continue; }
            std::string ak = strip_arch(k);
            if (k == "general.alignment" && vt == 4) alignment = rd<uint32_t>();
            else if (k == "general.architecture" && vt == 8) cfg.arch = rd_str();
            else if (k == "split.count" && vt == 4) split_count = rd<uint32_t>();
            else if (k == "split.count" && vt == 2) split_count = rd<uint16_t>();
            else if (ak == "block_count" && vt == 4) block_count = rd<uint32_t>();
            else if (ak == "nextn_predict_layers" && vt == 4) nextn_layers = rd<uint32_t>();
            else if (ak == "embedding_length" && vt == 4) cfg.hidden_size = rd<uint32_t>();
            else if (ak == "attention.head_count" && vt == 4) cfg.n_heads = rd<uint32_t>();
            else if (ak == "attention.head_count_kv" && vt == 4) cfg.n_kv_heads = rd<uint32_t>();
            else if (ak == "attention.key_length" && vt == 4) cfg.head_dim = rd<uint32_t>();
            else if (ak == "rope.dimension_count" && vt == 4) cfg.rope_dim = rd<uint32_t>();
            else if (ak == "rope.freq_base" && vt == 6) cfg.rope_theta = rd<float>();
            else if (ak == "attention.layer_norm_rms_epsilon" && vt == 6) cfg.rms_eps = rd<float>();
            else if (ak == "expert_count" && vt == 4) cfg.n_experts = rd<uint32_t>();
            else if (ak == "expert_used_count" && vt == 4) cfg.n_experts_used = rd<uint32_t>();
            else if (ak == "expert_feed_forward_length" && vt == 4) cfg.moe_inter = rd<uint32_t>();
            else if (ak == "expert_shared_feed_forward_length" && vt == 4) cfg.shared_inter = rd<uint32_t>();
            else if (ak == "full_attention_interval" && vt == 4) cfg.full_attn_interval = rd<uint32_t>();
            else if (ak == "ssm.conv_kernel" && vt == 4) cfg.ssm_conv_kernel = rd<uint32_t>();
            else if (ak == "ssm.state_size" && vt == 4) cfg.ssm_state_size = rd<uint32_t>();
            else if (ak == "ssm.group_count" && vt == 4) cfg.ssm_group_count = rd<uint32_t>();
            else if (ak == "ssm.time_step_rank" && vt == 4) cfg.ssm_time_step_rank = rd<uint32_t>();
            else if (ak == "ssm.inner_size" && vt == 4) cfg.ssm_inner_size = rd<uint32_t>();
            else if (ak == "hyper_connection.count" && vt == 4) cfg.hc_count = rd<uint32_t>();
            else if (ak == "hyper_connection.low_rank" && vt == 4) cfg.hc_low_rank = rd<uint32_t>();
            else if (ak == "attention.indexer.head_count" && vt == 4) cfg.indexer_n_head = rd<uint32_t>();
            else if (ak == "attention.indexer.key_length" && vt == 4) cfg.indexer_head_dim = rd<uint32_t>();
            else if (ak == "attention.indexer.top_k" && vt == 4) cfg.indexer_top_k = rd<uint32_t>();
            else if (ak == "embedding_length_per_layer_input" && vt == 4) cfg.embd_per_layer = rd<uint32_t>();
            else if (ak == "ple.ngram_size" && vt == 4) cfg.ple_ngram_size = rd<uint32_t>();
            else if (ak == "ple.heads_per_ngram" && vt == 4) cfg.ple_heads_per_ngram = rd<uint32_t>();
            else if (ak == "ple.conv_kernel" && vt == 4) cfg.ple_conv_kernel = rd<uint32_t>();
            else if (ak == "ple.eos_token_id" && vt == 4) cfg.ple_eos_token_id = (int32_t)rd<uint32_t>();
            else if (ak == "ple.image_token_id" && vt == 4) cfg.ple_image_token_id = (int32_t)rd<uint32_t>();
            else if (ak == "attention.compress_ratios" && vt == 9) {
                auto arr = rd_arr_u64();
                cfg.compress_ratios.assign(arr.begin(), arr.end());
            }
            else if (ak == "attention.recurrent_layers" && vt == 9) {
                auto arr = rd_arr_u64();
                cfg.recurrent_layers.assign(arr.begin(), arr.end());
            }
            else if (ak == "ple.layers" && vt == 9) {
                auto arr = rd_arr_u64();
                if (!arr.empty()) cfg.ple_layer = (int32_t)arr[0];
            }
            else if (ak == "ple.layer_multipliers" && vt == 9) {
                auto arr = rd_arr_u64();
                for (size_t j = 0; j < arr.size() && j < 8; ++j) cfg.ple_multipliers[j] = arr[j];
            }
            else if (ak == "ple.head_offsets" && vt == 9) {
                auto arr = rd_arr_u64();
                cfg.ple_head_offsets.assign(arr.begin(), arr.end());
            }
            else if (ak == "ple.head_vocab_sizes" && vt == 9) {
                auto arr = rd_arr_u64();
                cfg.ple_head_vocab_sizes.assign(arr.begin(), arr.end());
            }
            else if (k == "tokenizer.ggml.eos_token_id" && vt == 4) cfg.eos_token_id = (int32_t)rd<uint32_t>();
            else if (k == "tokenizer.ggml.bos_token_id" && vt == 4) cfg.bos_token_id = (int32_t)rd<uint32_t>();
            else if (k == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t et = rd<uint32_t>();
                uint64_t cnt = rd<uint64_t>();
                if (et != 8) throw std::runtime_error("Expected string tokens");
                vocab.resize((size_t)cnt);
                token_to_id.reserve((size_t)cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    vocab[(size_t)j] = rd_str();
                    token_to_id[vocab[(size_t)j]] = (int32_t)j;
                }
                cfg.vocab_size = (uint32_t)cnt;
            } else if (k == "tokenizer.ggml.merges" && vt == 9) {
                uint32_t et = rd<uint32_t>();
                uint64_t cnt = rd<uint64_t>();
                if (et != 8) throw std::runtime_error("Expected string merges");
                bpe_ranks.reserve((size_t)cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    bpe_ranks[rd_str()] = (uint32_t)j;
                }
            } else if (k == "tokenizer.ggml.token_type" && vt == 9) {
                uint32_t et = rd<uint32_t>();
                uint64_t cnt = rd<uint64_t>();
                if (et != 5) throw std::runtime_error("Expected int32 token types");
                token_types.resize((size_t)cnt);
                for (uint64_t j = 0; j < cnt; ++j) token_types[(size_t)j] = rd<int32_t>();
            } else {
                skip_val(vt);
            }
        }
        if (primary) {
            for (size_t t = 0; t < token_types.size() && t < vocab.size(); ++t)
                if ((token_types[t] == 3 || token_types[t] == 4) && !vocab[t].empty()) special_tokens.emplace_back(vocab[t], (int32_t)t);
            std::sort(special_tokens.begin(), special_tokens.end(),
                      [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
            cfg.n_layers = block_count - nextn_layers;
        }

        std::vector<TensorInfo> list;
        list.reserve((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = rd_str();
            ti.n_dims = rd<uint32_t>();
            for (uint32_t d = 0; d < ti.n_dims; ++d) ti.dims[d] = rd<uint64_t>();
            ti.type = (GgmlType)rd<uint32_t>();
            ti.offset = rd<uint64_t>();
            list.push_back(std::move(ti));
        }

        data_offset = (pos + alignment - 1) & ~(alignment - 1);
        for (auto& ti : list) {
            ti.data = base + data_offset + ti.offset;
            tensors[ti.name] = ti;
        }
    }
};

}
