#pragma once
#include "qwen35_engine.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppl_eval {

struct KldAccum {
    double sum_nll = 0.0, sum_nll2 = 0.0;
    double sum_nll_base = 0.0, sum_nll_base2 = 0.0, sum_nll_nll_base = 0.0;
    double sum_kld = 0.0, sum_kld2 = 0.0;
    double sum_p_diff = 0.0, sum_p_diff2 = 0.0, sum_p_diff4 = 0.0;
    float max_p_diff = 0.0f;
    size_t n_same_top = 0, count = 0;
};

struct BaseFile {
    uint32_t n_ctx = 0;
    int n_vocab = 0;
    int n_chunk = 0;
    std::vector<int32_t> tokens;
    FILE* f = nullptr;
    int nv = 0;
    ~BaseFile() { if (f) fclose(f); }
    BaseFile() = default;
    BaseFile(BaseFile&& o) noexcept : n_ctx(o.n_ctx), n_vocab(o.n_vocab), n_chunk(o.n_chunk),
        tokens(std::move(o.tokens)), f(o.f), nv(o.nv) { o.f = nullptr; }
    BaseFile& operator=(BaseFile&& o) noexcept {
        if (f) fclose(f);
        n_ctx = o.n_ctx; n_vocab = o.n_vocab; n_chunk = o.n_chunk;
        tokens = std::move(o.tokens); f = o.f; nv = o.nv; o.f = nullptr;
        return *this;
    }
};

inline void read_exact(FILE* f, void* dst, size_t bytes, const char* what) {
    char* p = (char*)dst;
    size_t left = bytes;
    while (left > 0) {
        const size_t piece = std::min(left, (size_t)1 << 20);
        if (fread(p, 1, piece, f) != piece) throw std::runtime_error(std::string("failed reading ") + what);
        p += piece;
        left -= piece;
    }
}

inline BaseFile open_base(const std::string& path) {
    BaseFile bf;
    bf.f = fopen(path.c_str(), "rb");
    if (!bf.f) throw std::runtime_error("failed to open kld base file " + path);
    char magic[8];
    read_exact(bf.f, magic, 8, "magic");
    if (strncmp("_logits_", magic, 8) != 0)
        throw std::runtime_error(path + " does not look like a llama.cpp log-probability file");
    read_exact(bf.f, &bf.n_ctx, sizeof(bf.n_ctx), "n_ctx");
    read_exact(bf.f, &bf.n_vocab, sizeof(bf.n_vocab), "n_vocab");
    read_exact(bf.f, &bf.n_chunk, sizeof(bf.n_chunk), "n_chunk");
    bf.tokens.resize((size_t)bf.n_ctx * bf.n_chunk);
    read_exact(bf.f, bf.tokens.data(), bf.tokens.size() * sizeof(int32_t), "tokens");
    bf.nv = 2 * ((bf.n_vocab + 1) / 2) + 4;
    return bf;
}

inline void read_base_rows(BaseFile& bf, int rows_per_chunk, std::vector<uint16_t>& out) {
    out.resize((size_t)rows_per_chunk * bf.nv);
    read_exact(bf.f, out.data(), out.size() * sizeof(uint16_t), "log-prob rows");
}


inline double row_log_softmax_nll(const float* logits, int n_vocab, int tok, float* max_out, float* lse_out) {
    float max_logit = logits[0];
    for (int i = 1; i < n_vocab; ++i) max_logit = std::max(max_logit, logits[i]);
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum_exp += expf(logits[i] - max_logit);
    float lse = (float)std::log(sum_exp);
    if (max_out) *max_out = max_logit;
    if (lse_out) *lse_out = lse;
    return (double)(max_logit + lse - logits[tok]);
}

inline void row_kld(const float* logits, int n_vocab, const uint16_t* base_row, int tok, KldAccum& kld,
                    float& kld_out, float& p_diff_out) {
    float max_logit = logits[0];
    int imax = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_logit) { max_logit = logits[i]; imax = i; }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum_exp += expf(logits[i] - max_logit);
    const float log_sum_exp = (float)std::log(sum_exp);

    float hdr[2];
    memcpy(hdr, base_row, 8);
    const float scale = hdr[0];
    const float min_log_prob = hdr[1];
    const uint16_t* q = base_row + 4;

    const float nll = max_logit + log_sum_exp - logits[tok];
    kld.sum_nll += nll;
    kld.sum_nll2 += nll * nll;

    const float nll_base = -(scale * q[tok] + min_log_prob);
    kld.sum_nll_base += nll_base;
    kld.sum_nll_base2 += nll_base * nll_base;
    kld.sum_nll_nll_base += nll * nll_base;

    const float shift = max_logit + log_sum_exp;
    double sum = 0;
    int imax_base = -1;
    float p_log_base_max = 0;
    for (int i = 0; i < n_vocab; ++i) {
        const float p_log_base = scale * q[i] + min_log_prob;
        if (i == 0 || p_log_base > p_log_base_max) { p_log_base_max = p_log_base; imax_base = i; }
        if (p_log_base > -16.f) {
            const float p_base = expf(p_log_base);
            sum += p_base * (p_log_base - logits[i] + shift);
        }
    }
    kld.sum_kld += sum;
    kld.sum_kld2 += sum * sum;
    ++kld.count;
    if (imax == imax_base) ++kld.n_same_top;

    const float p_base = expf(-nll_base);
    const float p = expf(-nll);
    const float p_diff = p - p_base;
    kld.sum_p_diff += p_diff;
    const double d2 = (double)p_diff * p_diff;
    kld.sum_p_diff2 += d2;
    kld.sum_p_diff4 += d2 * d2;
    kld.max_p_diff = std::max(kld.max_p_diff, std::fabs(p_diff));

    kld_out = (float)sum;
    p_diff_out = p_diff;
}

inline std::pair<double, double> mean_and_unc(double sum, double sum2, size_t count) {
    if (count < 1) return {0.0, 0.0};
    double f = sum / count;
    double df = sum2 / count - f * f;
    df = df > 0 && count > 10 ? std::sqrt(df / (count - 1)) : 0.0;
    return {f, df};
}

inline double covariance(double sa, double sb, double sab, size_t count) {
    if (count < 10) return 0.0;
    double var = sab / count - (sa / count) * (sb / count);
    return var / (count - 1);
}

inline float percentile_of(const std::vector<float>& values, float fraction) {
    if (fraction <= 0) return values.front();
    if (fraction >= 1) return values.back();
    float p = fraction * (values.size() - 1);
    size_t ip = (size_t)p;
    p -= ip;
    return (1 - p) * values[ip] + p * values[std::min(ip + 1, values.size() - 1)];
}

struct Result {
    double ppl = 0.0;
    double ppl_unc = 0.0;
    double mean_kld = -1.0;
    double same_top_pct = -1.0;
    double wall_s = 0.0;
    size_t scored = 0;
};

inline Result run(q35::Qwen35Engine& eng, const std::string& corpus_path, int n_ctx, int n_chunks_req,
                  const std::string& kld_base_path) {
    Result res;
    const bool kld_mode = !kld_base_path.empty();
    const int n_vocab = (int)eng.cfg.vocab_size;

    std::vector<int32_t> tokens;
    BaseFile bf;
    if (kld_mode) {
        bf = open_base(kld_base_path);
        if (bf.n_vocab != n_vocab)
            throw std::runtime_error("base file vocab " + std::to_string(bf.n_vocab) +
                                     " != engine vocab " + std::to_string(n_vocab));
        n_ctx = (int)bf.n_ctx;
        tokens = bf.tokens;
        int n_chunk_use = bf.n_chunk;
        if (n_chunks_req >= 0) n_chunk_use = std::min(n_chunk_use, n_chunks_req);
        tokens.resize((size_t)n_ctx * n_chunk_use);

        if (!corpus_path.empty()) {
            std::ifstream cf(corpus_path);
            std::string text((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
            std::vector<int32_t> ids;
            eng.gguf.encode_plain(text, 0, text.size(), ids);
            size_t ncmp = std::min(ids.size(), (size_t)n_ctx * n_chunk_use);
            size_t bad = ncmp;
            for (size_t i = 0; i < ncmp; ++i) {
                if (ids[i] != tokens[i]) { bad = i; break; }
            }
            if (bad == ncmp) {
                printf("[PPL] token-id check vs base file: MATCH (%zu tokens)\n", ncmp);
            } else {
                printf("[PPL] token-id check vs base file: MISMATCH at %zu (ours %d vs llama %d)\n",
                       bad, ids[bad], tokens[bad]);
            }
        }
    } else {
        if (corpus_path.empty()) throw std::runtime_error("--ppl requires a corpus file");
        std::ifstream cf(corpus_path);
        if (!cf) throw std::runtime_error("failed to open corpus " + corpus_path);
        std::string text((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
        eng.gguf.encode_plain(text, 0, text.size(), tokens);
        if ((int)tokens.size() < 2 * n_ctx)
            throw std::runtime_error("corpus tokenizes to " + std::to_string(tokens.size()) +
                                     " tokens, need at least " + std::to_string(2 * n_ctx));
    }

    const int n_chunk_max = (int)tokens.size() / n_ctx;
    const int n_chunk = n_chunks_req < 0 || kld_mode ? n_chunk_max : std::min(n_chunks_req, n_chunk_max);
    if (n_chunk < 1) throw std::runtime_error("not enough tokens for one chunk");

    const int first = n_ctx / 2;
    const int rows_per_chunk = n_ctx - 1 - first;

    printf("[PPL] computing over %d chunks, n_ctx=%d, scored/chunk=%d, mode=%s\n",
           n_chunk, n_ctx, rows_per_chunk, kld_mode ? "kld" : "ppl");

    double nll = 0.0, nll2 = 0.0;
    size_t count = 0;
    KldAccum kld;
    std::vector<float> kld_values, p_diff_values;
    if (kld_mode) {
        kld_values.reserve((size_t)rows_per_chunk * n_chunk);
        p_diff_values.reserve((size_t)rows_per_chunk * n_chunk);
    }

    std::vector<float> lg;
    std::vector<uint16_t> base_rows;
    auto t_run0 = std::chrono::steady_clock::now();

    if (kld_mode) {
        printf("chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              dp RMS            Same top p\n");
    }

    for (int ci = 0; ci < n_chunk; ++ci) {
        const int start = ci * n_ctx;
        if (kld_mode) read_base_rows(bf, rows_per_chunk, base_rows);

        eng.reset_state();

        std::vector<int32_t> prefill(tokens.begin() + start, tokens.begin() + start + first);
        eng.forward_prefill(prefill, 0, nullptr);

        for (int pos = first; pos < n_ctx - 1; ++pos) {
            eng.forward_token(tokens[start + pos], (uint32_t)pos, &lg);
            const int row = pos - first;
            const int target = tokens[start + pos + 1];

            float mx, lse;
            const double v = row_log_softmax_nll(lg.data(), n_vocab, target, &mx, &lse);
            nll += v;
            nll2 += v * v;
            ++count;

            if (kld_mode) {
                const uint16_t* base_row = base_rows.data() + (size_t)row * bf.nv;
                float kv, pv;
                row_kld(lg.data(), n_vocab, base_row, target, kld, kv, pv);
                kld_values.push_back(kv);
                p_diff_values.push_back(pv);
            }
        }

        if (kld_mode) {
            printf("%4d", ci + 1);
            auto lp = mean_and_unc(kld.sum_nll, kld.sum_nll2, kld.count);
            printf("    %9.4lf ± %9.4lf", exp(lp.first), exp(lp.first) * lp.second);
            auto lpb = mean_and_unc(kld.sum_nll_base, kld.sum_nll_base2, kld.count);
            double cov = covariance(kld.sum_nll, kld.sum_nll_base, kld.sum_nll_nll_base, kld.count);
            double lr = lp.first - lpb.first;
            double lru = std::sqrt(std::max(0.0, lp.second * lp.second + lpb.second * lpb.second - 2.0 * cov));
            printf("    %10.5lf ± %10.5lf", lr, lru);
            auto kd = mean_and_unc(kld.sum_kld, kld.sum_kld2, kld.count);
            printf("    %10.5lf ± %10.5lf", kd.first, kd.second);
            auto pm = mean_and_unc(kld.sum_p_diff2, kld.sum_p_diff4, kld.count);
            double rms = std::sqrt(pm.first);
            printf("    %6.3lf ± %6.3lf %%", 100.0 * rms, 100.0 * 0.5 / std::max(rms, 1e-12) * pm.second);
            double pt = (double)kld.n_same_top / kld.count;
            printf("    %6.3lf ± %6.3lf %%\n", 100.0 * pt, 100.0 * std::sqrt(pt * (1 - pt) / (kld.count - 1)));
        } else {
            printf("[%d]%.4lf,", ci + 1, std::exp(nll / count));
            if ((ci + 1) % 8 == 0) printf("\n");
            fflush(stdout);
        }
    }
    printf("\n");

    res.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run0).count();
    res.scored = count;

    if (!kld_mode) {
        nll2 /= count;
        nll /= count;
        const double ppl = std::exp(nll);
        double var = nll2 - nll * nll;
        double unc = 0.0;
        if (var > 0) unc = std::sqrt(var / (count - 1)) * ppl;
        printf("Final estimate: PPL = %.4lf +/- %.5lf\n", ppl, unc);
        printf("[PPL-RESULT] ctx=%d chunks=%d scored=%zu ppl=%.4lf +/- %.5lf wall=%.1fs (%.1f tok/s)\n",
               n_ctx, n_chunk, count, ppl, unc, res.wall_s,
               (double)n_chunk * n_ctx / res.wall_s);
        res.ppl = ppl;
        res.ppl_unc = unc;
        return res;
    }

    if (kld.count >= 100) {
        auto lp0 = mean_and_unc(kld.sum_nll, kld.sum_nll2, kld.count);
        auto lpb0 = mean_and_unc(kld.sum_nll_base, kld.sum_nll_base2, kld.count);
        auto kd0 = mean_and_unc(kld.sum_kld, kld.sum_kld2, kld.count);
        double st0 = (double)kld.n_same_top / kld.count;
        printf("[KLD-RESULT] ctx=%d chunks=%d scored=%zu ppl=%.4lf ppl_base=%.4lf mean_kld=%.6lf same_top=%.3lf%% wall=%.1fs (%.1f tok/s)\n",
               n_ctx, n_chunk, kld.count, exp(lp0.first), exp(lpb0.first), kd0.first, 100.0 * st0, res.wall_s,
               (double)n_chunk * n_ctx / res.wall_s);
        fflush(stdout);
        std::sort(kld_values.begin(), kld_values.end());
        std::sort(p_diff_values.begin(), p_diff_values.end());

        printf("====== Perplexity statistics ======\n");
        auto lp = mean_and_unc(kld.sum_nll, kld.sum_nll2, kld.count);
        const double ppl_val = exp(lp.first);
        const double ppl_unc = ppl_val * lp.second;
        printf("Mean PPL(Q)                   : %10.6lf ± %10.6lf\n", ppl_val, ppl_unc);
        auto lpb = mean_and_unc(kld.sum_nll_base, kld.sum_nll_base2, kld.count);
        const double ppl_base_val = exp(lpb.first);
        printf("Mean PPL(base)                : %10.6lf ± %10.6lf\n", ppl_base_val, ppl_base_val * lpb.second);
        const double cov = covariance(kld.sum_nll, kld.sum_nll_base, kld.sum_nll_nll_base, kld.count);
        printf("Cor(ln(PPL(Q)), ln(PPL(base))): %6.2lf%%\n", 100.0 * cov / (lp.second * lpb.second));
        const double lr = lp.first - lpb.first;
        const double lru = std::sqrt(std::max(0.0, lp.second * lp.second + lpb.second * lpb.second - 2.0 * cov));
        printf("Mean ln(PPL(Q)/PPL(base))     : %10.6lf ± %10.6lf\n", lr, lru);
        printf("Mean PPL(Q)/PPL(base)         : %10.6lf ± %10.6lf\n", exp(lr), exp(lr) * lru);
        const double ppl_cov = ppl_val * ppl_base_val * cov;
        printf("Mean PPL(Q)-PPL(base)         : %10.6lf ± %10.6lf\n", ppl_val - ppl_base_val,
               std::sqrt(std::max(0.0, ppl_unc * ppl_unc + ppl_base_val * lpb.second * ppl_base_val * lpb.second - 2.0 * ppl_cov)));

        printf("\n====== KL divergence statistics ======\n");
        auto kd = mean_and_unc(kld.sum_kld, kld.sum_kld2, kld.count);
        printf("Mean    KLD: %10.6lf ± %10.6lf\n", kd.first, kd.second);
        auto med = kld_values.size() % 2 == 0
            ? 0.5f * (kld_values[kld_values.size() / 2] + kld_values[kld_values.size() / 2 - 1])
            : kld_values[kld_values.size() / 2];
        printf("Maximum KLD: %10.6f\n", kld_values.back());
        printf("99.9%%   KLD: %10.6f\n", percentile_of(kld_values, 0.999f));
        printf("99.0%%   KLD: %10.6f\n", percentile_of(kld_values, 0.990f));
        printf("95.0%%   KLD: %10.6f\n", percentile_of(kld_values, 0.950f));
        printf("90.0%%   KLD: %10.6f\n", percentile_of(kld_values, 0.900f));
        printf("Median  KLD: %10.6f\n", med);
        printf("10.0%%   KLD: %10.6f\n", percentile_of(kld_values, 0.100f));
        printf(" 5.0%%   KLD: %10.6f\n", percentile_of(kld_values, 0.050f));
        printf(" 1.0%%   KLD: %10.6f\n", percentile_of(kld_values, 0.010f));
        printf(" 0.1%%   KLD: %10.6f\n", percentile_of(kld_values, 0.001f));
        printf("Minimum KLD: %10.6f\n", kld_values.front());

        printf("\n====== Token probability statistics ======\n");
        auto pd = mean_and_unc(kld.sum_p_diff, kld.sum_p_diff2, kld.count);
        printf("Mean    Δp: %6.3lf ± %5.3lf %%\n", 100.0 * pd.first, 100.0 * pd.second);
        auto pdm = p_diff_values.size() % 2 == 0
            ? 0.5f * (p_diff_values[p_diff_values.size() / 2] + p_diff_values[p_diff_values.size() / 2 - 1])
            : p_diff_values[p_diff_values.size() / 2];
        printf("Maximum Δp: %6.3lf%%\n", 100.0 * p_diff_values.back());
        printf("99.9%%   Δp: %6.3lf%%\n", 100.0 * percentile_of(p_diff_values, 0.999f));
        printf("99.0%%   Δp: %6.3lf%%\n", 100.0 * percentile_of(p_diff_values, 0.990f));
        printf("95.0%%   Δp: %6.3lf%%\n", 100.0 * percentile_of(p_diff_values, 0.950f));
        printf("90.0%%   Δp: %6.3lf%%\n", 100.0 * percentile_of(p_diff_values, 0.900f));
        printf("75.0%%   Δp: %6.3lf%%\n", 100.0 * percentile_of(p_diff_values, 0.750f));
        printf("Median  Δp: %6.3lf%%\n", 100.0 * pdm);
        printf("25.0%%   Δp: %6.3lf%%\n", 100.0 * percentile_of(p_diff_values, 0.250f));
        printf("10.0%%   Δp: %6.3lf%%\n", 100.0 * percentile_of(p_diff_values, 0.100f));
        printf(" 5.0%%   Δp: %6.3lf%%\n", 100.0 * percentile_of(p_diff_values, 0.050f));
        printf(" 1.0%%   Δp: %6.3lf%%\n", 100.0 * percentile_of(p_diff_values, 0.010f));
        printf(" 0.1%%   Δp: %6.3lf%%\n", 100.0 * percentile_of(p_diff_values, 0.001f));
        printf("Minimum Δp: %6.3lf%%\n", 100.0 * p_diff_values.front());
        auto pm = mean_and_unc(kld.sum_p_diff2, kld.sum_p_diff4, kld.count);
        const double rms = std::sqrt(pm.first);
        printf("RMS Δp    : %6.3lf ± %5.3lf %%\n", 100.0 * rms, 100.0 * 0.5 / std::max(rms, 1e-12) * pm.second);
        const double st = (double)kld.n_same_top / kld.count;
        printf("Same top p: %6.3lf ± %5.3lf %%\n", 100.0 * st, 100.0 * std::sqrt(st * (1.0 - st) / (kld.count - 1)));

        res.ppl = ppl_val;
        res.mean_kld = kd.first;
        res.same_top_pct = 100.0 * st;

    }
    return res;
}

}
