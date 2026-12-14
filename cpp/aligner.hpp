// Streaming free-start CTC Viterbi + Forward aligner, 12-feature competitor-margin tiny-MLP 0-100% probability
// calibrator, multi-pronunciation matcher, and echo-safe trigger in pure C++17 (zero heap allocation during push).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "kana.hpp"
#include "weights_conv_int8.h"

namespace tiny_ja_ww {

struct DetectionEvent {
  float probability;
  int start_frame;
  int end_frame;
  float end_seconds;
  int call;
};

class WakeWordAligner {
 public:
  static constexpr int kMaxVariants = 3;
  static constexpr int kMaxTokens = 32;
  static constexpr int kMaxStates = 2 * kMaxTokens - 1;  // 63
  static constexpr int kMaxHistory = 112;                // 4.48s bounded window

  bool enroll(const std::vector<int>& tokens, float threshold = 0.50f, bool auto_variants = true) {
    if (tokens.empty() || static_cast<int>(tokens.size()) > kMaxTokens) return false;
    auto vars = auto_variants ? expand_token_variants(tokens, kMaxVariants)
                              : std::vector<std::vector<int>>{tokens};
    return enroll_variants(vars, threshold);
  }

  bool enroll_variants(const std::vector<std::vector<int>>& variants, float threshold = 0.50f) {
    if (variants.empty()) return false;
    n_variants_ = 0;
    for (const auto& toks : variants) {
      if (toks.empty() || static_cast<int>(toks.size()) > kMaxTokens) continue;
      if (n_variants_ >= kMaxVariants) break;
      VariantState& vs = vars_[n_variants_++];
      vs.n_tokens = static_cast<int>(toks.size());
      vs.n_states = 2 * vs.n_tokens - 1;
      vs.history = std::min(kMaxHistory, std::max(2 * vs.n_tokens, weights::kStretch * vs.n_tokens));
      for (int k = 0; k < vs.n_tokens; ++k) vs.tokens[k] = toks[k];
      for (int s = 0; s < vs.n_states; ++s) {
        vs.labels[s] = (s % 2 == 0) ? toks[s / 2] : 0;
      }
      vs.log_len = std::log(static_cast<float>(vs.n_tokens));
      vs.inv_len = 1.0f / static_cast<float>(vs.n_tokens);
    }
    if (n_variants_ == 0) return false;
    threshold_ = threshold;
    reset();
    return true;
  }

  void reset() {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < n_variants_; ++v) {
      for (int s = 0; s < vars_[v].n_states; ++s) {
        vars_[v].vit_prev[s] = neg_inf;
        vars_[v].fwd_prev[s] = neg_inf;
        vars_[v].starts[s] = 0;
      }
      std::memset(vars_[v].parents, 0, sizeof(vars_[v].parents));
    }
    std::memset(logp_ring_q_, 0, sizeof(logp_ring_q_));
    std::memset(top1_id_, 0, sizeof(top1_id_));
    std::memset(top1_lp_, 0, sizeof(top1_lp_));
    std::memset(top2_lp_, 0, sizeof(top2_lp_));
    std::memset(blank_prob_, 0, sizeof(blank_prob_));
    index_ = 0;
    call_ = 0;
    last_pass_ = -100000;
    sent_ = false;
    consumed_until_ = -1;
  }

  // Push one 40ms CTC log-probability vector[44]. Returns true if wake-word fired at this frame.
  bool push(const float logp[44], DetectionEvent* out_event, float* out_prob = nullptr) {
    const int t = index_++;
    const int ring_slot = t % kMaxHistory;

    // 1. Store quantized frame log-probs (0.001 nat precision) + top-2 non-blank phoneme stats once
    for (int tok = 0; tok < 44; ++tok) {
      float clamped = std::max(-32.0f, std::min(0.0f, logp[tok]));
      logp_ring_q_[ring_slot][tok] = static_cast<int16_t>(std::lround(clamped * 1000.0f));
    }
    blank_prob_[ring_slot] = std::exp(std::max(-30.0f, logp[0]));

    int best1_id = 2;
    float best1_lp = -1e30f, best2_lp = -1e30f;
    for (int tok = 2; tok < 44; ++tok) {
      float v = logp[tok];
      if (v >= best1_lp) {
        best2_lp = best1_lp;
        best1_lp = v;
        best1_id = tok;
      } else if (v > best2_lp) {
        best2_lp = v;
      }
    }
    top1_id_[ring_slot] = static_cast<uint8_t>(best1_id);
    top1_lp_[ring_slot] = best1_lp;
    top2_lp_[ring_slot] = best2_lp;

    // 2. Advance each pronunciation variant and pick the strongest candidate above kCalInternalGate
    bool has_cand = false;
    float best_fwd_per_phone = -1e30f;
    float best_prob = 0.0f;
    int best_start_f = t;
    int best_end_f = t + 1;

    for (int vi = 0; vi < n_variants_; ++vi) {
      float cand_fwd_pp = -1e30f;
      float cand_prob = 0.0f;
      int cand_start = t;
      if (step_variant(vars_[vi], t, logp, &cand_fwd_pp, &cand_prob, &cand_start)) {
        if (!has_cand || cand_fwd_pp > best_fwd_per_phone) {
          has_cand = true;
          best_fwd_per_phone = cand_fwd_pp;
          best_prob = cand_prob;
          best_start_f = cand_start;
          best_end_f = t + 1;
        }
      }
    }

    if (out_prob) *out_prob = best_prob;

    bool overlap = (best_start_f < consumed_until_);
    if (!overlap && best_prob >= threshold_) {
      if (best_end_f - last_pass_ > weights::kRearmFrames) {
        call_++;
        sent_ = false;
      }
      last_pass_ = best_end_f;
      if (!sent_) {
        sent_ = true;
        consumed_until_ = best_end_f;
        if (out_event) {
          out_event->probability = best_prob;
          out_event->start_frame = best_start_f;
          out_event->end_frame = best_end_f;
          out_event->end_seconds = best_end_f * 0.04f;
          out_event->call = call_;
        }
        return true;
      }
    }
    return false;
  }

 private:
  struct VariantState {
    int n_tokens = 0;
    int n_states = 0;
    int history = 0;
    float log_len = 0.0f;
    float inv_len = 1.0f;
    int tokens[kMaxTokens];
    int labels[kMaxStates];
    float vit_prev[kMaxStates];
    float fwd_prev[kMaxStates];
    int starts[kMaxStates];
    int8_t parents[kMaxHistory][kMaxStates];
  };

  int n_variants_ = 0;
  VariantState vars_[kMaxVariants];

  // Shared 112-frame ring buffer (~11 KB total)
  int16_t logp_ring_q_[kMaxHistory][44];
  uint8_t top1_id_[kMaxHistory];
  float top1_lp_[kMaxHistory];
  float top2_lp_[kMaxHistory];
  float blank_prob_[kMaxHistory];

  float threshold_ = 0.50f;
  int index_ = 0;
  int call_ = 0;
  int last_pass_ = -100000;
  bool sent_ = false;
  int consumed_until_ = -1;

  static float logsumexp3(float a, float b, float c) {
    float m = std::max(a, std::max(b, c));
    if (!std::isfinite(m)) return -std::numeric_limits<float>::infinity();
    float sum = 0.0f;
    if (std::isfinite(a)) sum += std::exp(a - m);
    if (std::isfinite(b)) sum += std::exp(b - m);
    if (std::isfinite(c)) sum += std::exp(c - m);
    return m + std::log(sum);
  }

  static float score_mlp(const float feats[12]) {
    float h[weights::kCalHiddenDim];
    for (int i = 0; i < weights::kCalHiddenDim; ++i) {
      const float* w1 = weights::kMlpW1 + i * weights::kCalFeatDim;
      float acc = weights::kMlpB1[i];
      for (int j = 0; j < weights::kCalFeatDim; ++j) {
        float xn = (feats[j] - weights::kMlpMean[j]) * weights::kMlpInvStd[j];
        acc += w1[j] * xn;
      }
      // SiLU(acc) = acc / (1 + exp(-acc))
      float c = std::max(-40.0f, std::min(40.0f, acc));
      h[i] = acc / (1.0f + std::exp(-c));
    }
    float z = weights::kMlpB2;
    for (int i = 0; i < weights::kCalHiddenDim; ++i) z += weights::kMlpW2[i] * h[i];
    z = std::max(-40.0f, std::min(40.0f, z));
    return 1.0f / (1.0f + std::exp(-z));
  }

  bool step_variant(
      VariantState& vs,
      int t,
      const float logp[44],
      float* out_fwd_pp,
      float* out_prob,
      int* out_start) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int slot = t % kMaxHistory;

    float next_vit[kMaxStates];
    float next_fwd[kMaxStates];
    int next_starts[kMaxStates];

    for (int s = 0; s < vs.n_states; ++s) {
      bool ok0 = (t - vs.starts[s] < vs.history);
      float v0 = ok0 ? vs.vit_prev[s] : neg_inf;
      float f0 = ok0 ? vs.fwd_prev[s] : neg_inf;

      float v1 = neg_inf, f1 = neg_inf;
      if (s == 0) {
        v1 = 0.0f;
        f1 = 0.0f;
      } else if (t - vs.starts[s - 1] < vs.history) {
        v1 = vs.vit_prev[s - 1];
        f1 = vs.fwd_prev[s - 1];
      }

      float v2 = neg_inf, f2 = neg_inf;
      if (s >= 2 && vs.labels[s] != 0 && vs.labels[s] != vs.labels[s - 2] &&
          (t - vs.starts[s - 2] < vs.history)) {
        v2 = vs.vit_prev[s - 2];
        f2 = vs.fwd_prev[s - 2];
      }

      float best = v0;
      int best_step = 0;
      if (v1 > best) { best = v1; best_step = 1; }
      if (v2 > best) { best = v2; best_step = 2; }

      float emit = logp[vs.labels[s]];
      next_vit[s] = best + emit;
      next_fwd[s] = logsumexp3(f0, f1, f2) + emit;
      vs.parents[slot][s] = static_cast<int8_t>(best_step);

      if (s == 0 && best_step == 1) {
        next_starts[s] = t;
      } else {
        next_starts[s] = vs.starts[s - best_step];
      }
    }

    for (int s = 0; s < vs.n_states; ++s) {
      vs.vit_prev[s] = next_vit[s];
      vs.fwd_prev[s] = next_fwd[s];
      vs.starts[s] = next_starts[s];
    }

    float vit_cost = vs.vit_prev[vs.n_states - 1];
    if (!std::isfinite(vit_cost)) return false;
    float s_phone = vit_cost * vs.inv_len;
    if (s_phone < weights::kCalInternalGate) return false;

    int start_f = vs.starts[vs.n_states - 1];
    int end_f = t + 1;
    int dur = end_f - start_f;
    if (dur <= 0 || dur > vs.history || dur > kMaxHistory) return false;

    float fwd_cost = vs.fwd_prev[vs.n_states - 1];
    if (!std::isfinite(fwd_cost)) fwd_cost = vit_cost;
    float fwd_pp = fwd_cost * vs.inv_len;

    // Traceback per-phoneme competitor margins (< 0.5% of frames reach here)
    float best_phone_lp[kMaxTokens];
    float best_phone_margin[kMaxTokens];
    for (int k = 0; k < vs.n_tokens; ++k) {
      best_phone_lp[k] = -30.0f;
      best_phone_margin[k] = -30.0f;
    }

    int state = vs.n_states - 1;
    float nb_sum = 0.0f;
    for (int ft = end_f - 1; ft >= start_f; --ft) {
      int rsl = ft % kMaxHistory;
      nb_sum += 1.0f - blank_prob_[rsl];
      if ((state & 1) == 0) {
        int k = state >> 1;
        int tok = vs.tokens[k];
        float lp_k = static_cast<float>(logp_ring_q_[rsl][tok]) * 0.001f;
        float rival_lp = (top1_id_[rsl] == static_cast<uint8_t>(tok)) ? top2_lp_[rsl] : top1_lp_[rsl];
        float margin_k = lp_k - rival_lp;
        if (lp_k > best_phone_lp[k]) best_phone_lp[k] = lp_k;
        if (margin_k > best_phone_margin[k]) best_phone_margin[k] = margin_k;
      }
      state -= static_cast<int>(vs.parents[rsl][state]);
      if (state < 0) break;
    }

    float min1_m = 1e30f, min2_m = 1e30f, sum_m = 0.0f, min_lp = 1e30f;
    int matched = 0;
    for (int k = 0; k < vs.n_tokens; ++k) {
      float m = best_phone_margin[k];
      sum_m += m;
      if (m > 0.0f) matched++;
      if (m <= min1_m) {
        min2_m = min1_m;
        min1_m = m;
      } else if (m < min2_m) {
        min2_m = m;
      }
      if (best_phone_lp[k] < min_lp) min_lp = best_phone_lp[k];
    }
    if (vs.n_tokens < 2) min2_m = min1_m;

    float dur_f = static_cast<float>(dur);
    float feats[12] = {
        s_phone,
        fwd_pp,
        vit_cost / dur_f,
        vs.log_len,
        vs.inv_len,
        dur_f * vs.inv_len,
        sum_m * vs.inv_len,
        min1_m,
        min2_m,
        min_lp,
        static_cast<float>(matched) * vs.inv_len,
        nb_sum / dur_f,
    };

    *out_fwd_pp = fwd_pp;
    *out_prob = score_mlp(feats);
    *out_start = start_f;
    return true;
  }
};

}  // namespace tiny_ja_ww
