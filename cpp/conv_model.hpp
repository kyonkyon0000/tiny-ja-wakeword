// Zero-allocation pure C++17 streaming INT8 engine for conv-se-v2 (CausalConv2DDSConvSE, C=208, SE=24).
// ~525 KB Flash (.rodata), ~65 KB model SRAM, 40 ms streaming step, zero external libraries.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "weights_conv_int8.h"

namespace tiny_ja_ww {

inline float relu(float x) { return x > 0.0f ? x : 0.0f; }

inline float sigmoid_fast(float x) {
  if (x < -40.0f) return 0.0f;
  if (x > 40.0f) return 1.0f;
  return 1.0f / (1.0f + std::exp(-x));
}

// 16-element-aligned INT8 x INT8 -> INT32 inner product (n is always 208 or 320, both multiples of 16).
// On ESP32-S3 with -DTINY_JA_WW_ESP32S3_PIE=1, uses 128-bit Xtensa LX7 PIE SIMD (16 MACs/cycle into 40-bit ACCX).
inline int32_t dot_i8(const int8_t* a, const int8_t* b, int n) {
#if defined(TINY_JA_WW_ESP32S3_PIE) && defined(__XTENSA__)
  int32_t acc = 0;
  int blocks = n >> 4;
  if (blocks > 0) {
    const int8_t* pa = a;
    const int8_t* pb = b;
    __asm__ __volatile__(
        "ee.zero.accx\n"
        "loopnez %[cnt], 1f\n"
        "  ee.vld.128.ip q0, %[pa], 16\n"
        "  ee.vld.128.ip q1, %[pb], 16\n"
        "  ee.vmulas.s8.accx q0, q1\n"
        "1:\n"
        "rur.accx_0 %[out]\n"
        : [pa] "+r"(pa), [pb] "+r"(pb), [out] "=r"(acc)
        : [cnt] "r"(blocks)
        : "memory");
    for (int i = (blocks << 4); i < n; ++i) {
      acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return acc;
  }
#endif
  int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
  int i = 0;
  for (; i + 3 < n; i += 4) {
    acc0 += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    acc1 += static_cast<int32_t>(a[i + 1]) * static_cast<int32_t>(b[i + 1]);
    acc2 += static_cast<int32_t>(a[i + 2]) * static_cast<int32_t>(b[i + 2]);
    acc3 += static_cast<int32_t>(a[i + 3]) * static_cast<int32_t>(b[i + 3]);
  }
  int32_t acc = (acc0 + acc1) + (acc2 + acc3);
  for (; i < n; ++i) acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
  return acc;
}

inline float quantize_act_sym(const float* x, int8_t* xq, int n) {
  float max_abs = 0.0f;
  for (int i = 0; i < n; ++i) {
    float v = std::fabs(x[i]);
    if (v > max_abs) max_abs = v;
  }
  if (max_abs < 1e-8f) {
    std::memset(xq, 0, n);
    return 0.0f;
  }
  float scale = max_abs / 127.0f;
  float inv = 127.0f / max_abs;
  for (int i = 0; i < n; ++i) {
    int v = static_cast<int>(std::lround(x[i] * inv));
    if (v > 127) v = 127;
    if (v < -127) v = -127;
    xq[i] = static_cast<int8_t>(v);
  }
  return scale;
}

class StreamingConvInt8Model {
 public:
  static constexpr int C = weights::kChannels;   // 208 (13 * 16)
  static constexpr int S = weights::kSeDim;      // 24
  static constexpr int B = weights::kNumBlocks;  // 8
  static constexpr int V = weights::kNumTokens;  // 44

  StreamingConvInt8Model() { reset(); }

  void reset() {
    std::memset(c1_buf_, 0, sizeof(c1_buf_));
    std::memset(c2_buf_, 0, sizeof(c2_buf_));
    std::memset(c3_buf_, 0, sizeof(c3_buf_));
    std::memset(ds_ring_, 0, sizeof(ds_ring_));
    std::memset(ds_pos_, 0, sizeof(ds_pos_));
    fb_count_ = 0;
  }

  // Feed 1 FBANK frame (10 ms). Returns true every 4 frames (40 ms) and writes 44 log-probabilities to `out_logp`.
  bool push_fbank(const float fb[80], float out_logp[V]) {
    for (int f = 0; f < 80; ++f) {
      fb_chunk_[fb_count_][f] = (fb[f] - weights::kFbMean[f]) * weights::kFbInvStd[f];
    }
    fb_count_++;
    if (fb_count_ < 4) return false;
    fb_count_ = 0;
    step_4frames(out_logp);
    return true;
  }

 private:
  float fb_chunk_[4][80];
  float c1_buf_[2][80];
  float c2_buf_[16][2][40];
  float c3_buf_[32][2][20];

  static constexpr int kPads[B] = {4, 8, 16, 4, 8, 16, 4, 8};
  static constexpr int kOffsets[B] = {0, 4, 12, 28, 32, 40, 56, 60};
  static constexpr int kTotalPad = 68;
  float ds_ring_[kTotalPad][C];
  int ds_pos_[B];
  int fb_count_ = 0;

  void step_4frames(float out_logp[V]) {
    // --- Conv1: (1, 6, 80) -> (16, 2, 40) ---
    float x1[6][80];
    std::memcpy(x1[0], c1_buf_[0], sizeof(float) * 80);
    std::memcpy(x1[1], c1_buf_[1], sizeof(float) * 80);
    std::memcpy(x1[2], fb_chunk_[0], sizeof(float) * 80 * 4);
    std::memcpy(c1_buf_[0], fb_chunk_[2], sizeof(float) * 80 * 2);

    float h1[16][2][40];
    for (int oc = 0; oc < 16; ++oc) {
      const int8_t* wq = weights::conv1_q + oc * 9;
      float sc = weights::conv1_s[oc];
      float bias = weights::conv1_b[oc];
      for (int to = 0; to < 2; ++to) {
        int ti0 = to * 2;
        for (int fo = 0; fo < 40; ++fo) {
          int fi0 = fo * 2 - 1;
          float acc = 0.0f;
          for (int kt = 0; kt < 3; ++kt) {
            const float* row = x1[ti0 + kt];
            for (int kf = 0; kf < 3; ++kf) {
              int fi = fi0 + kf;
              if (fi >= 0 && fi < 80) acc += row[fi] * static_cast<float>(wq[kt * 3 + kf]);
            }
          }
          h1[oc][to][fo] = relu(acc * sc + bias);
        }
      }
    }

    // --- Conv2: (16, 4, 40) -> (32, 1, 20) ---
    float x2[16][4][40];
    for (int c = 0; c < 16; ++c) {
      std::memcpy(x2[c][0], c2_buf_[c][0], sizeof(float) * 40 * 2);
      std::memcpy(x2[c][2], h1[c][0], sizeof(float) * 40 * 2);
      std::memcpy(c2_buf_[c][0], h1[c][0], sizeof(float) * 40 * 2);
    }

    float h2[32][20];
    for (int oc = 0; oc < 32; ++oc) {
      const int8_t* wq = weights::conv2_q + oc * (16 * 9);
      float sc = weights::conv2_s[oc];
      float bias = weights::conv2_b[oc];
      for (int fo = 0; fo < 20; ++fo) {
        int fi0 = fo * 2 - 1;
        float acc = 0.0f;
        for (int ic = 0; ic < 16; ++ic) {
          const int8_t* w_ic = wq + ic * 9;
          for (int kt = 0; kt < 3; ++kt) {
            const float* row = x2[ic][kt];
            for (int kf = 0; kf < 3; ++kf) {
              int fi = fi0 + kf;
              if (fi >= 0 && fi < 40) acc += row[fi] * static_cast<float>(w_ic[kt * 3 + kf]);
            }
          }
        }
        h2[oc][fo] = relu(acc * sc + bias);
      }
    }

    // --- Conv3: (32, 3, 20) -> (32, 1, 10) ---
    float x3[32][3][20];
    for (int c = 0; c < 32; ++c) {
      std::memcpy(x3[c][0], c3_buf_[c][0], sizeof(float) * 20 * 2);
      std::memcpy(x3[c][2], h2[c], sizeof(float) * 20);
      std::memcpy(c3_buf_[c][0], c3_buf_[c][1], sizeof(float) * 20);
      std::memcpy(c3_buf_[c][1], h2[c], sizeof(float) * 20);
    }

    float flat[320];
    for (int oc = 0; oc < 32; ++oc) {
      const int8_t* wq = weights::conv3_q + oc * (32 * 9);
      float sc = weights::conv3_s[oc];
      float bias = weights::conv3_b[oc];
      for (int fo = 0; fo < 10; ++fo) {
        int fi0 = fo * 2 - 1;
        float acc = 0.0f;
        for (int ic = 0; ic < 32; ++ic) {
          const int8_t* w_ic = wq + ic * 9;
          for (int kt = 0; kt < 3; ++kt) {
            const float* row = x3[ic][kt];
            for (int kf = 0; kf < 3; ++kf) {
              int fi = fi0 + kf;
              if (fi >= 0 && fi < 20) acc += row[fi] * static_cast<float>(w_ic[kt * 3 + kf]);
            }
          }
        }
        flat[oc * 10 + fo] = relu(acc * sc + bias);
      }
    }

    // --- Projection 1x1: 320 -> 208 (INT8 x INT8) ---
    int8_t q320[320];
    float s320 = quantize_act_sym(flat, q320, 320);
    float x[C];
    for (int oc = 0; oc < C; ++oc) {
      int32_t acc = dot_i8(q320, weights::proj_q + oc * 320, 320);
      x[oc] = relu(static_cast<float>(acc) * (s320 * weights::proj_s[oc]) + weights::proj_b[oc]);
    }

    // --- 8 Causal Depthwise-Separable + 5-Tap Causal Squeeze-and-Excitation Blocks ---
    float h_dw[C];
    float ctx[C];
    int8_t q_c[C];
    float se_h[S];
    float gate[C];
    float x_next[C];

    for (int bi = 0; bi < B; ++bi) {
      const int d = weights::kDilations[bi];
      const int pad = kPads[bi];
      const int base = kOffsets[bi];
      const int pos = ds_pos_[bi];

      int idx0 = (pos + pad - 4 * d) % pad;
      int idx1 = (pos + pad - 3 * d) % pad;
      int idx2 = (pos + pad - 2 * d) % pad;
      int idx3 = (pos + pad - 1 * d) % pad;
      const float* r0 = ds_ring_[base + idx0];
      const float* r1 = ds_ring_[base + idx1];
      const float* r2 = ds_ring_[base + idx2];
      const float* r3 = ds_ring_[base + idx3];

      const int8_t* dw_q = weights::kBlkDwQ[bi];
      const float* dw_s = weights::kBlkDwS[bi];
      const float* dw_b = weights::kBlkDwB[bi];

      for (int c = 0; c < C; ++c) {
        ctx[c] = (r0[c] + r1[c] + r2[c] + r3[c] + x[c]) * 0.2f;
        const int8_t* w = dw_q + c * 5;
        float acc = r0[c] * static_cast<float>(w[0]) +
                    r1[c] * static_cast<float>(w[1]) +
                    r2[c] * static_cast<float>(w[2]) +
                    r3[c] * static_cast<float>(w[3]) +
                    x[c]  * static_cast<float>(w[4]);
        h_dw[c] = relu(acc * dw_s[c] + dw_b[c]);
      }

      // 5-tap Causal SE gate: C (208) -> S (24, ReLU) -> C (208, Sigmoid)
      float s_ctx = quantize_act_sym(ctx, q_c, C);
      const int8_t* se1_q = weights::kBlkSe1Q[bi];
      const float* se1_s = weights::kBlkSe1S[bi];
      const float* se1_b = weights::kBlkSe1B[bi];
      for (int j = 0; j < S; ++j) {
        int32_t acc = dot_i8(q_c, se1_q + j * C, C);
        se_h[j] = relu(static_cast<float>(acc) * (s_ctx * se1_s[j]) + se1_b[j]);
      }

      const int8_t* se2_q = weights::kBlkSe2Q[bi];
      const float* se2_s = weights::kBlkSe2S[bi];
      const float* se2_b = weights::kBlkSe2B[bi];
      for (int oc = 0; oc < C; ++oc) {
        const int8_t* w2 = se2_q + oc * S;
        float acc2 = 0.0f;
        for (int j = 0; j < S; ++j) acc2 += se_h[j] * static_cast<float>(w2[j]);
        gate[oc] = sigmoid_fast(acc2 * se2_s[oc] + se2_b[oc]);
      }

      // Push current x into ring buffer before updating x
      std::memcpy(ds_ring_[base + pos], x, sizeof(float) * C);
      ds_pos_[bi] = (pos + 1) % pad;

      // Pointwise 1x1: 208 -> 208 (INT8 x INT8) * SE gate + Residual + ReLU
      float s_dw = quantize_act_sym(h_dw, q_c, C);
      const int8_t* pw_q = weights::kBlkPwQ[bi];
      const float* pw_s = weights::kBlkPwS[bi];
      const float* pw_b = weights::kBlkPwB[bi];
      for (int oc = 0; oc < C; ++oc) {
        int32_t acc = dot_i8(q_c, pw_q + oc * C, C);
        float pw = static_cast<float>(acc) * (s_dw * pw_s[oc]) + pw_b[oc];
        x_next[oc] = relu(x[oc] + pw * gate[oc]);
      }
      std::memcpy(x, x_next, sizeof(float) * C);
    }

    // --- Output head 1x1: 208 -> 44 + LogSoftmax ---
    float s_out = quantize_act_sym(x, q_c, C);
    float logits[V];
    float max_l = -1e30f;
    for (int v = 0; v < V; ++v) {
      int32_t acc = dot_i8(q_c, weights::out_q + v * C, C);
      logits[v] = static_cast<float>(acc) * (s_out * weights::out_s[v]) + weights::out_b[v];
      if (logits[v] > max_l) max_l = logits[v];
    }
    float sum_exp = 0.0f;
    for (int v = 0; v < V; ++v) sum_exp += std::exp(logits[v] - max_l);
    float log_sum = max_l + std::log(sum_exp);
    for (int v = 0; v < V; ++v) out_logp[v] = logits[v] - log_sum;
  }
};

}  // namespace tiny_ja_ww
