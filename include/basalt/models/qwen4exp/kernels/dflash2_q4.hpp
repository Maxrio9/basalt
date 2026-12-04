// include/basalt/models/qwen4exp/kernels/dflash2_q4.hpp - Qwen4-35B-A3B DFlash 2 block-diffusion drafter kernels.
//
// Width H = 2048, 5 target taps (10240), 5 layers of 16Q / 2KV heads of dim 128, block = 8 (1 anchor + 7 proposals),
// 2-tap group-16 dynamic causal convolutions (128 groups -> dyn = 512), rank-256 bilinear top-16 candidate selector.
#pragma once

#include "basalt/kernels/window_segs.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::qwen4exp {

constexpr int kQ4Df2Width = 2048;
constexpr int kQ4Df2Targets = 5;
constexpr int kQ4Df2MaxLayers = 8;
constexpr int kQ4Df2Heads = 16;
constexpr int kQ4Df2KvHeads = 2;
constexpr int kQ4Df2HeadDim = 128;
constexpr int kQ4Df2Q = kQ4Df2Heads * kQ4Df2HeadDim;         // 2048
constexpr int kQ4Df2KV = kQ4Df2KvHeads * kQ4Df2HeadDim;      // 256
constexpr int kQ4Df2Block = 8;
constexpr int kQ4Df2Drafts = kQ4Df2Block - 1;                // 7
constexpr int kQ4Df2ConvGroup = 16;
constexpr int kQ4Df2ConvGroups = kQ4Df2Width / kQ4Df2ConvGroup;   // 128
constexpr int kQ4Df2Dyn = 4 * kQ4Df2ConvGroups;              // 512
constexpr int kQ4Df2Rank = 256;
constexpr int kQ4Df2TopK = 16;
constexpr int kQ4Df2Rescore = 64;
constexpr int kQ4Df2TopChunk = 4096;

struct Q4Df2CommitSegs {
    uint16_t* k[basalt::kernels::kWindowSegsMax] = {};
    uint16_t* v[basalt::kernels::kWindowSegsMax] = {};
};

struct Q4Df2BatchKv {
    uint16_t* k[basalt::kernels::kWindowSegsMax] = {};
    uint16_t* v[basalt::kernels::kWindowSegsMax] = {};
};

/// Gathers `rows` rows from 5 slot-major target feature taps (tap + slot * tap_stride + src_r * 2048) into
/// BF16 [rows][10240] activations for Tensor Core wgemm. When `row_idx_opt` is non-null, reads row `row_idx_opt[r]`.
void q4df2_pack_tap_bf16(const float* tap, int64_t tap_stride, const int32_t* row_idx_opt, int rows, void* act_bf16,
                         void* stream);

/// Copies one tap slot `[rows][2048]` BF16 from Prefill `m.mixed_bf` into `[rows][10240]` BF16 at column offset
/// `tap_slot * 2048`.
void q4df2_copy_tap_bf16(const uint16_t* mixed_bf, int rows, int tap_slot, uint16_t* dst_bf16, void* stream);

/// Per-head K RMSNorm + NeoX RoPE (2 KV heads, dim 128) + FP16 ring write at `pos_d[r] % cap`.
/// When `seg_of_row_opt` is non-null, writes into `segs.k[seg_of_row_opt[r]]`, else `segs.k[0]`.
void q4df2_kv_commit_batch(const float* kb, const float* vb, const float* k_norm, float eps, double rope_base,
                           const int32_t* pos_d, const int32_t* seg_of_row_opt, int rows, const Q4Df2CommitSegs& segs,
                           int64_t cap, void* stream);

/// Fills `count` blocks of `block` rows with raw target embeddings (no embed_norm):
/// row 0 = `anchor_emb[s * 2048]`, rows 1..block-1 = `mask_emb`.
void q4df2_block_inputs_batch(const float* anchor_emb, const float* mask_emb, int block, int count, float* x,
                              void* stream);

/// Pre-attention / pre-MLP dynamic 2-tap group-16 causal convolution over `count` blocks of `block` rows, packed to BF16.
void q4df2_conv2_pack(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block, int count,
                      void* act_bf16, float* y_opt, void* stream);

/// Post-attention / post-MLP dynamic 2-tap group-16 causal convolution added into `x`.
void q4df2_conv2_add(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block, int count,
                     float* x, void* stream);

/// Fused post-conv residual add (`x += conv_post(z)`) + next sublayer RMSNorm + BF16 activation pack.
void q4df2_conv2_add_norm_pack(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block,
                               int count, float* x, const float* norm_w, float eps, void* act_bf16, float* xn_out,
                               void* stream);

/// Per-head QK RMSNorm + NeoX RoPE (16Q, 2KV, dim 128) + ring K/V write at `(meta[2*s+1] + t) % cap`.
void q4df2_block_qk_prep_batch(const float* q, const float* kb, const float* vb, const float* q_norm, const float* k_norm,
                               float eps, double rope_base, const int32_t* meta, int block, int count, float* q_out,
                               const Q4Df2BatchKv& kv, int64_t cap, void* stream);

/// RMSNorm of draft rows t = 1..n_drafts (skipping anchor row 0) -> BF16 `act_bf16`, Q8_1 `hq_q8_1`, optional FP32 `hd_opt`.
void q4df2_norm_draft_pack(const float* x, const float* norm_w, float eps, int block, int count, int n_drafts,
                           void* act_bf16, void* hq_q8_1, float* hd_opt, void* stream);

size_t q4df2_top16_scratch_bytes(int max_rows, int n_vocab);

/// Sorted Top-16 (token id, raw logit) per row rescored on exact Q8 target head + softcapped tail LSE.
void q4df2_top16(const float* logits, const void* head_q8, bool head_planes, const void* hq, int rows, int n_vocab,
                 int64_t ld, float cap, void* scratch, int32_t* cand_out, float* tail_lse_out, void* stream);

/// 16-warp rank-256 bilinear candidate selector across `n_drafts` steps for `count` slots.
void q4df2_select(const int32_t* meta, int meta_stride, const int32_t* cand, const float* tail_lse, const float* g,
                  const uint16_t* pred, const uint16_t* succ, int count, int n_drafts, float cap, int32_t* ids_out,
                  int ids_stride, float* conf_out, int conf_stride, void* stream);

}  // namespace basalt::models::qwen4exp
