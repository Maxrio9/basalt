// src/models/qwen4exp/kernels/dflash2_q4.cu - Qwen4-35B-A3B DFlash 2 block-diffusion drafter kernels.
#include "basalt/models/qwen4exp/kernels/dflash2_q4.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "q80p.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::qwen4exp {
namespace {

using basalt::kernels::launch_pdl;
using basalt::kernels::pdl_launch_dependents;
using basalt::kernels::pdl_wait;
using basalt::kernels::q8_1_ds;
using basalt::kernels::q8_1_finite;
using basalt::kernels::q8_1_quant;

constexpr int kThreads = 256;
constexpr int kPer = kQ4Df2Width / kThreads;   // 8
constexpr int kQ8Block = 34;
constexpr int kHeadNb = kQ4Df2Width / 32;      // 64
constexpr int kQ8Row = kHeadNb * kQ8Block;     // 2176
constexpr int kTopChunk = kQ4Df2TopChunk;

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "ggml block_q8_1");

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("qwen4exp dflash2 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float bf16f(uint16_t u) { return __uint_as_float((uint32_t) u << 16); }
__device__ __forceinline__ uint16_t f2bf16(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float softcap_val(float v, float cap) {
    return cap > 0.f ? cap * fast_tanh(v / cap) : v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float block_sum128(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[w] = v;
    __syncthreads();
    return red[0] + red[1] + red[2] + red[3];
}

// Same 16-warp reduction order as wgemm::norm_pack (512 threads = 16 warps).
__device__ __forceinline__ float block_sum512(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) s += red[j];
    return s;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__device__ __forceinline__ bool better_cand(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}

__device__ __forceinline__ bool strict_better(float a, int ia, int ja, float b, int ib, int jb) {
    return a > b || (a == b && (ia < ib || (ia == ib && ja < jb)));
}

// ---- context tap packing & KV commit ----------------------------------------------------------------------------------

// Grid (rows, 40): 256 threads/CTA (40 * 256 == 10240 == 5 * 2048; 8 CTAs per tap slot).
__global__ void __launch_bounds__(256) pack_tap_bf16_kernel(const float* __restrict__ tap, int64_t tap_stride,
                                                            const int32_t* __restrict__ row_idx_opt,
                                                            uint16_t* __restrict__ out) {
    pdl_launch_dependents();
    pdl_wait();
    const int r = (int) blockIdx.x;
    const int src_r = row_idx_opt ? row_idx_opt[r] : r;
    const int by = (int) blockIdx.y;
    const int slot = by >> 3;
    const int col = (by & 7) * 256 + (int) threadIdx.x;
    out[(int64_t) r * (kQ4Df2Targets * kQ4Df2Width) + by * 256 + (int) threadIdx.x] =
        f2bf16(tap[(int64_t) slot * tap_stride + (int64_t) src_r * kQ4Df2Width + col]);
}

// Grid (rows), 256 threads: each thread copies 8 BF16 elements (`uint4`) from [rows, 2048] into tap slot of [rows, 10240].
__global__ void __launch_bounds__(256) copy_tap_bf16_kernel(const uint16_t* __restrict__ mixed_bf, int tap_slot,
                                                            uint16_t* __restrict__ dst_bf16) {
    const int r = (int) blockIdx.x;
    const int col = (int) threadIdx.x * 8;
    const uint4 v = *reinterpret_cast<const uint4*>(mixed_bf + (int64_t) r * kQ4Df2Width + col);
    *reinterpret_cast<uint4*>(dst_bf16 + (int64_t) r * (kQ4Df2Targets * kQ4Df2Width) +
                              (int64_t) tap_slot * kQ4Df2Width + col) = v;
}

struct Q4Df2RopeFreq {
    double inv[kQ4Df2HeadDim / 2];
};

Q4Df2RopeFreq make_rope(double rope_base) {
    Q4Df2RopeFreq r{};
    for (int i = 0; i < kQ4Df2HeadDim / 2; ++i)
        r.inv[i] = std::pow(rope_base, -2.0 * (double) i / (double) kQ4Df2HeadDim);
    return r;
}

__global__ void __launch_bounds__(kQ4Df2HeadDim) kv_commit_batch_kernel(
    const float* __restrict__ kb, const float* __restrict__ vb, const float* __restrict__ k_norm, float eps,
    const __grid_constant__ Q4Df2RopeFreq rope, const int32_t* __restrict__ pos_d,
    const int32_t* __restrict__ seg_of_row_opt, const __grid_constant__ Q4Df2CommitSegs segs, int64_t cap) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float red[4];
    __shared__ float xs[kQ4Df2HeadDim];
    const int r = (int) blockIdx.x, head = (int) blockIdx.y, d = (int) threadIdx.x;
    const float x = kb[((int64_t) r * kQ4Df2KvHeads + head) * kQ4Df2HeadDim + d];
    const float inv = rsqrtf(block_sum128(x * x, red) / (float) kQ4Df2HeadDim + eps);
    float y = x * inv * k_norm[d];
    xs[d] = y;
    __syncthreads();
    const int pair = d & 63;
    const int32_t p = pos_d[r];
    float sn = 0.f, cs = 1.f;
    __sincosf((float) ((double) p * rope.inv[pair]), &sn, &cs);
    y = (d < 64) ? (xs[pair] * cs - xs[pair + 64] * sn) : (xs[pair] * sn + xs[pair + 64] * cs);
    const int sk = seg_of_row_opt ? seg_of_row_opt[r] : 0;
    const int64_t cell = (int64_t) p % cap;
    const int64_t off = (cell * kQ4Df2KvHeads + head) * kQ4Df2HeadDim + d;
    segs.k[sk][off] = __half_as_ushort(__float2half_rn(y));
    segs.v[sk][off] = __half_as_ushort(__float2half_rn(vb[((int64_t) r * kQ4Df2KvHeads + head) * kQ4Df2HeadDim + d]));
}

// ---- block inputs & dynamic 2-tap group-16 causal convolutions -------------------------------------------------------

__global__ void __launch_bounds__(kThreads) block_inputs_batch_kernel(const float* __restrict__ anchor_emb,
                                                                      const float* __restrict__ mask_emb, int block,
                                                                      float* __restrict__ x) {
    pdl_launch_dependents();
    pdl_wait();
    const int t = (int) blockIdx.x, s = (int) blockIdx.y;
    const float* src = t == 0 ? (anchor_emb + (int64_t) s * kQ4Df2Width) : mask_emb;
    float* dst = x + ((int64_t) s * block + t) * kQ4Df2Width;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * kThreads;
        dst[c] = src[c];
    }
}

__global__ void __launch_bounds__(kThreads) conv2_pack_kernel(const float* __restrict__ z, const float* __restrict__ dyn,
                                                              int64_t ld_dyn, const float* __restrict__ base, int block,
                                                              uint16_t* __restrict__ act_bf16, float* __restrict__ y_opt) {
    pdl_launch_dependents();
    pdl_wait();
    const int r = (int) blockIdx.x;
    const int t = r % block;
    const float* dr = dyn + (int64_t) r * ld_dyn;
    const float* zr = z + (int64_t) r * kQ4Df2Width;
    const float* zp = zr - kQ4Df2Width;
    uint16_t* ar = act_bf16 + (int64_t) r * kQ4Df2Width;
    float* yr = y_opt ? y_opt + (int64_t) r * kQ4Df2Width : nullptr;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * kThreads;
        const int g = c / kQ4Df2ConvGroup;
        float acc = (base[c] + dr[g]) * zr[c];
        if (t > 0) acc += (base[kQ4Df2Width + c] + dr[kQ4Df2ConvGroups + g]) * zp[c];
        ar[c] = f2bf16(acc);
        if (yr) yr[c] = acc;
    }
}

__global__ void __launch_bounds__(kThreads) conv2_add_kernel(const float* __restrict__ z, const float* __restrict__ dyn,
                                                             int64_t ld_dyn, const float* __restrict__ base, int block,
                                                             float* __restrict__ x) {
    pdl_launch_dependents();
    pdl_wait();
    const int r = (int) blockIdx.x;
    const int t = r % block;
    const float* dr = dyn + (int64_t) r * ld_dyn + 2 * kQ4Df2ConvGroups;
    const float* b2 = base + 2 * kQ4Df2Width;
    const float* zr = z + (int64_t) r * kQ4Df2Width;
    const float* zp = zr - kQ4Df2Width;
    float* xr = x + (int64_t) r * kQ4Df2Width;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * kThreads;
        const int g = c / kQ4Df2ConvGroup;
        float acc = (b2[c] + dr[g]) * zr[c];
        if (t > 0) acc += (b2[kQ4Df2Width + c] + dr[kQ4Df2ConvGroups + g]) * zp[c];
        xr[c] += acc;
    }
}

__global__ void __launch_bounds__(512) conv2_add_norm_pack_kernel(const float* __restrict__ z,
                                                                  const float* __restrict__ dyn, int64_t ld_dyn,
                                                                  const float* __restrict__ base, int block,
                                                                  float* __restrict__ x, const float* __restrict__ norm_w,
                                                                  float eps, uint16_t* __restrict__ act_bf16,
                                                                  float* __restrict__ xn_out) {
    __shared__ float red[16];
    pdl_launch_dependents();
    const int tid = (int) threadIdx.x;
    const float* b2 = base + 2 * kQ4Df2Width;
    float wv[4], b0v[4], b1v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = tid + j * 512;
        wv[j] = norm_w[c];
        b0v[j] = b2[c];
        b1v[j] = b2[kQ4Df2Width + c];
    }
    pdl_wait();
    const int r = (int) blockIdx.x;
    const int t = r % block;
    const float* dr = dyn + (int64_t) r * ld_dyn + 2 * kQ4Df2ConvGroups;
    const float* zr = z + (int64_t) r * kQ4Df2Width;
    const float* zp = zr - kQ4Df2Width;
    float* xr = x + (int64_t) r * kQ4Df2Width;
    float xv[4];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = tid + j * 512;
        const int g = c / kQ4Df2ConvGroup;
        float acc = (b0v[j] + dr[g]) * zr[c];
        if (t > 0) acc += (b1v[j] + dr[kQ4Df2ConvGroups + g]) * zp[c];
        xv[j] = xr[c] + acc;
        xr[c] = xv[j];
        ss = fmaf(xv[j], xv[j], ss);
    }
    const float inv = rsqrtf(block_sum512(ss, red) / (float) kQ4Df2Width + eps);
    uint16_t* ar = act_bf16 + (int64_t) r * kQ4Df2Width;
    float* yr = xn_out ? xn_out + (int64_t) r * kQ4Df2Width : nullptr;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = tid + j * 512;
        const float v = xv[j] * inv * wv[j];
        if (yr) yr[c] = v;
        ar[c] = f2bf16(v);
    }
}

// ---- block QK RMSNorm + NeoX RoPE + ring KV write (16 Q heads, 2 KV heads, dim 128) ---------------------------------

__global__ void __launch_bounds__(kQ4Df2HeadDim) block_qk_prep_batch_kernel(
    const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm, float eps,
    const __grid_constant__ Q4Df2RopeFreq rope, const int32_t* __restrict__ meta, int block, float* __restrict__ q_out,
    const __grid_constant__ Q4Df2BatchKv kv, int64_t cap) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float red[4];
    __shared__ float y_sh[kQ4Df2HeadDim];
    const int r = (int) blockIdx.x;
    const int s = r / block;
    const int t = r - s * block;
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const bool is_q = h < kQ4Df2Heads;
    const int head = is_q ? h : h - kQ4Df2Heads;
    const float xv = is_q ? q[((int64_t) r * kQ4Df2Heads + head) * kQ4Df2HeadDim + d]
                          : kb[((int64_t) r * kQ4Df2KvHeads + head) * kQ4Df2HeadDim + d];
    const float inv = rsqrtf(block_sum128(xv * xv, red) / (float) kQ4Df2HeadDim + eps);
    y_sh[d] = xv * inv * (is_q ? q_norm[d] : k_norm[d]);
    __syncthreads();
    const int pair = d & 63;
    const int32_t p = meta[2 * s + 1] + t;
    float sn = 0.f, cs = 1.f;
    __sincosf((float) ((double) p * rope.inv[pair]), &sn, &cs);
    const float rot = (d < 64) ? (y_sh[pair] * cs - y_sh[pair + 64] * sn) : (y_sh[pair] * sn + y_sh[pair + 64] * cs);
    if (is_q) {
        q_out[((int64_t) r * kQ4Df2Heads + head) * kQ4Df2HeadDim + d] = rot;
        return;
    }
    const int64_t cell = (int64_t) p % cap;
    const int64_t dst_off = (cell * kQ4Df2KvHeads + head) * kQ4Df2HeadDim + d;
    kv.k[s][dst_off] = __half_as_ushort(__float2half_rn(rot));
    kv.v[s][dst_off] = __half_as_ushort(__float2half_rn(vb[((int64_t) r * kQ4Df2KvHeads + head) * kQ4Df2HeadDim + d]));
}

// ---- fused draft-row RMSNorm + BF16 & Q8_1 packing -------------------------------------------------------------------

__global__ void __launch_bounds__(512) norm_draft_pack_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                              float eps, int block, int n_drafts,
                                                              uint16_t* __restrict__ act_bf16, Q81* __restrict__ hq,
                                                              float* __restrict__ hd_opt) {
    pdl_launch_dependents();
    __shared__ float red[16];
    __shared__ float row_sh[kQ4Df2Width];
    const int tid = (int) threadIdx.x;
    float wv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wv[j] = w[tid + j * 512];
    pdl_wait();
    const int out_r = (int) blockIdx.x;
    const int s = out_r / n_drafts;
    const int d = out_r - s * n_drafts;
    const float* xr = x + ((int64_t) s * block + 1 + d) * kQ4Df2Width;
    float xv[4];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = tid + j * 512;
        xv[j] = xr[c];
        ss = fmaf(xv[j], xv[j], ss);
    }
    const float inv = rsqrtf(block_sum512(ss, red) / (float) kQ4Df2Width + eps);
    uint16_t* ar = act_bf16 + (int64_t) out_r * kQ4Df2Width;
    float* hr = hd_opt ? hd_opt + (int64_t) out_r * kQ4Df2Width : nullptr;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = tid + j * 512;
        const float v = xv[j] * inv * wv[j];
        ar[c] = f2bf16(v);
        row_sh[c] = v;
        if (hr) hr[c] = v;
    }
    __syncthreads();
    if (hq) {
        const int warp = tid >> 5, lane = tid & 31;
        Q81* qr = hq + (int64_t) out_r * kHeadNb;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = warp + j * 16;
            const float xi = row_sh[b * 32 + lane];
            const float amax = warp_max(fabsf(xi));
            const float sum = warp_sum(xi);
            const float sc = q8_1_finite(amax / 127.0f);
            qr[b].qs[lane] = q8_1_quant(xi, sc, amax);
            if (lane == 0) qr[b].ds = q8_1_ds(sc, sum);
        }
    }
}

// ---- barrier-minimal exact Q8-rescored Top-16 + full-vocab tail LSE extraction ---------------------------------------

__device__ __forceinline__ int q80_word(const uint8_t* qs, int i32) {
    const auto* x = reinterpret_cast<const uint16_t*>(qs);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

__device__ __forceinline__ float q80_lane_dot(const uint8_t* __restrict__ w, const Q81* x, int nb, int lane) {
    const int k = 2 * (lane & 3);
    float s = 0.f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const uint8_t* blk = w + (size_t) b * kQ8Block;
        const int* xq = reinterpret_cast<const int*>(x[b].qs);
        int sumi = __dp4a(q80_word(blk + 2, k), xq[k], 0);
        sumi = __dp4a(q80_word(blk + 2, k + 1), xq[k + 1], sumi);
        s += __half2float(*reinterpret_cast<const __half*>(blk)) * __low2float(x[b].ds) * (float) sumi;
    }
    return s;
}

__device__ __forceinline__ float q8p_lane_dot(const void* __restrict__ planes, int64_t /*n_vocab*/, int64_t v, const Q81* x,
                                              int /*nb*/, int lane) {
    using P = basalt::kernels::q80p::Layout<kHeadNb>;
    const uint8_t* row = static_cast<const uint8_t*>(planes) + (size_t) v * P::kRowBytes;
    const int p = lane & 3;
    const int k = 2 * p;
    float s = 0.f;
    for (int b = lane >> 2; b < kHeadNb; b += 8) {
        const typename P::Quarter q = P::template load_quarter<false>(row, b, p);
        int v0, v1;
        P::codes(q, p, v0, v1);
        const int* xq = reinterpret_cast<const int*>(x[b].qs);
        int sumi = __dp4a(v0, xq[k], 0);
        sumi = __dp4a(v1, xq[k + 1], sumi);
        s += q.d * __low2float(x[b].ds) * (float) sumi;
    }
    return s;
}

__global__ void __launch_bounds__(256) top16_part_kernel(const float* logits, int n_vocab, int64_t ld, float cap,
                                                         float2* part, float2* part_lse) {
    __shared__ float w_val[8 * kQ4Df2TopK];
    __shared__ int w_id[8 * kQ4Df2TopK];
    __shared__ float lse_sh[8];

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = (int) blockIdx.x, chunk = (int) blockIdx.y;
    const int c0 = chunk * kTopChunk;
    const float* row = logits + (int64_t) r * ld;

    pdl_wait();
    float vals[16];
    uint32_t alive = 0u;
    float tm = -INFINITY;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int col = c0 + j * 256 + tid;
        if (col < n_vocab) {
            const float v = row[col];
            vals[j] = v;
            alive |= (1u << j);
            if (part_lse) tm = fmaxf(tm, softcap_val(v, cap));
        } else {
            vals[j] = -INFINITY;
        }
    }

    for (int k = 0; k < kQ4Df2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bj = -1;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (alive & (1u << j)) {
                const int col = c0 + j * 256 + tid;
                if (better_cand(vals[j], col, bv, bi)) {
                    bv = vals[j];
                    bi = col;
                    bj = j;
                }
            }
        }
        int wl = lane, wj = bj;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const int ol = __shfl_xor_sync(0xffffffffu, wl, o);
            const int oj = __shfl_xor_sync(0xffffffffu, wj, o);
            if (better_cand(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                wl = ol;
                wj = oj;
            }
        }
        if (lane == wl && wj >= 0 && wj < 16) alive &= ~(1u << wj);
        if (lane == 0) {
            w_val[warp * kQ4Df2TopK + k] = bv;
            w_id[warp * kQ4Df2TopK + k] = bi;
        }
    }
    if (part_lse) {
        const float wm = warp_max(tm);
        if (lane == 0) lse_sh[warp] = wm;
    }
    __syncthreads();
    pdl_launch_dependents();

    float2* dst = part + ((int64_t) r * gridDim.y + chunk) * kQ4Df2TopK;
    if (tid < 8 * kQ4Df2TopK) {
        const float mv = w_val[tid];
        const int mi = w_id[tid];
        int rk = 0;
        for (int j = 0; j < 8 * kQ4Df2TopK; ++j)
            if (strict_better(w_val[j], w_id[j], j, mv, mi, tid)) ++rk;
        if (rk < kQ4Df2TopK) dst[rk] = make_float2(mv, __int_as_float(mi));
    }

    if (part_lse) {
        float cm = lse_sh[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) cm = fmaxf(cm, lse_sh[w]);
        float tl = 0.f;
        if (isfinite(cm)) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int col = c0 + j * 256 + tid;
                if (col < n_vocab) tl += __expf(softcap_val(vals[j], cap) - cm);
            }
        }
        const float wl = warp_sum(tl);
        __syncthreads();
        if (lane == 0) lse_sh[warp] = wl;
        __syncthreads();
        if (tid == 0) {
            float sl = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sl += lse_sh[w];
            part_lse[(int64_t) r * gridDim.y + chunk] = make_float2(cm, sl);
        }
    }
}

__global__ void __launch_bounds__(512) top16_rescore_kernel(const float2* part, const float2* part_lse, int chunks,
                                                            const void* __restrict__ head_q8, bool head_planes,
                                                            const Q81* hq, int n_vocab, float cap, int32_t* cand_out,
                                                            float* tail_lse_out) {
    constexpr int kSlots = 64 * kQ4Df2TopK;   // 1024
    __shared__ float all_v[kSlots];
    __shared__ int all_id[kSlots];
    __shared__ int cand64_id[kQ4Df2Rescore];
    __shared__ float cand64_v[kQ4Df2Rescore];
    __shared__ float cand64_unary[kQ4Df2Rescore];
    __shared__ float win16_unary[kQ4Df2TopK];
    __shared__ float m_all_sh;
    __shared__ float l_all_sh;
    __shared__ Q81 xh_sh[kHeadNb];

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = (int) blockIdx.x;
    const int n_cand = chunks * kQ4Df2TopK;
    const int n_rescore = head_q8 ? kQ4Df2Rescore : kQ4Df2TopK;
    const float2* src = part + (int64_t) r * n_cand;

    pdl_wait();
    for (int idx = tid; idx < kSlots; idx += 512) {
        float vo = -INFINITY;
        int io = 0x7fffffff;
        if (idx < n_cand) {
            const float2 p = src[idx];
            const int id = __float_as_int(p.y);
            if (id >= 0 && id < n_vocab) {
                vo = p.x;
                io = id;
            }
        }
        all_v[idx] = vo;
        all_id[idx] = io;
    }

    if (head_q8) {
        const Q81* xh_g = hq + (int64_t) r * kHeadNb;
        for (int k = tid; k < kHeadNb * 9; k += 512)
            reinterpret_cast<int*>(xh_sh)[k] = reinterpret_cast<const int*>(xh_g)[k];
    }

    if (tail_lse_out && part_lse && warp == 15) {
        const float2* lr = part_lse + (int64_t) r * chunks;
        const int c0 = lane, c1 = lane + 32;
        const float2 p0 = c0 < chunks ? lr[c0] : make_float2(-INFINITY, 0.f);
        const float2 p1 = c1 < chunks ? lr[c1] : make_float2(-INFINITY, 0.f);
        const float m_all = warp_max(fmaxf(p0.x, p1.x));
        float l_loc = 0.f;
        if (isfinite(m_all)) {
            if (c0 < chunks && isfinite(p0.x)) l_loc += p0.y * __expf(p0.x - m_all);
            if (c1 < chunks && isfinite(p1.x)) l_loc += p1.y * __expf(p1.x - m_all);
        }
        const float l_all = warp_sum(l_loc);
        if (lane == 0) {
            m_all_sh = m_all;
            l_all_sh = l_all;
        }
    }
    __syncthreads();

    for (int k = 2; k <= kSlots; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int i = 2 * tid - (tid & (j - 1)), o = i + j;
            const float vi = all_v[i], vo = all_v[o];
            const int ii = all_id[i], io = all_id[o];
            if (((i & k) == 0) == better_cand(vo, io, vi, ii)) {
                all_v[i] = vo;
                all_id[i] = io;
                all_v[o] = vi;
                all_id[o] = ii;
            }
            __syncthreads();
        }
    if (tid < kQ4Df2Rescore) {
        const bool in = tid < n_rescore;
        cand64_id[tid] = in ? all_id[tid] : 0x7fffffff;
        cand64_v[tid] = in ? all_v[tid] : -INFINITY;
        cand64_unary[tid] = in ? all_v[tid] : -INFINITY;
    }
    __syncthreads();

    int32_t* out = cand_out + (int64_t) r * 2 * kQ4Df2TopK;
    if (!head_q8) {
        pdl_launch_dependents();
        if (tid < kQ4Df2TopK) {
            out[tid] = cand64_id[tid];
            out[kQ4Df2TopK + tid] = __float_as_int(cand64_v[tid]);
        }
        if (tail_lse_out && warp == 0) {
            const float m_all = m_all_sh;
            const float u = (lane < kQ4Df2TopK && cand64_id[lane] < n_vocab) ? cand64_unary[lane] : -INFINITY;
            const float term = (isfinite(u) && isfinite(m_all)) ? __expf(softcap_val(u, cap) - m_all) : 0.f;
            const float s16 = warp_sum(term);
            if (lane == 0) {
                tail_lse_out[2 * r] = m_all;
                tail_lse_out[2 * r + 1] = fmaxf(0.f, l_all_sh - s16);
            }
        }
        return;
    }

    {
        constexpr int kPerCand = kQ4Df2Rescore / 16;
        float part_dot[kPerCand];
#pragma unroll
        for (int u = 0; u < kPerCand; ++u) {
            const int id = cand64_id[warp + 16 * u];
            const int v = id >= 0 && id < n_vocab ? id : 0;
            part_dot[u] = head_planes
                              ? q8p_lane_dot(head_q8, n_vocab, v, xh_sh, kHeadNb, lane)
                              : q80_lane_dot(static_cast<const uint8_t*>(head_q8) + (size_t) v * kQ8Row, xh_sh, kHeadNb, lane);
        }
#pragma unroll
        for (int u = 0; u < kPerCand; ++u) {
            const int c = warp + 16 * u;
            const int id = cand64_id[c];
            const float ex = warp_sum(part_dot[u]);
            if (lane == 0) cand64_v[c] = id >= 0 && id < n_vocab ? ex : -INFINITY;
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    if (tid < kQ4Df2Rescore) {
        const float mv = cand64_v[tid];
        const int mi = cand64_id[tid] < n_vocab ? cand64_id[tid] : 0x7fffffff;
        int rk = 0;
        for (int j = 0; j < kQ4Df2Rescore; ++j) {
            const int ji = cand64_id[j] < n_vocab ? cand64_id[j] : 0x7fffffff;
            if (strict_better(cand64_v[j], ji, j, mv, mi, tid)) ++rk;
        }
        if (rk < kQ4Df2TopK) {
            out[rk] = mi;
            out[kQ4Df2TopK + rk] = __float_as_int(mv);
            win16_unary[rk] = mi < n_vocab ? cand64_unary[tid] : -INFINITY;
        }
    }
    if (tail_lse_out) {
        __syncthreads();
        if (warp == 0) {
            const float m_all = m_all_sh;
            const float u = lane < kQ4Df2TopK ? win16_unary[lane] : -INFINITY;
            const float term = (isfinite(u) && isfinite(m_all)) ? __expf(softcap_val(u, cap) - m_all) : 0.f;
            const float s16 = warp_sum(term);
            if (lane == 0) {
                tail_lse_out[2 * r] = m_all;
                tail_lse_out[2 * r + 1] = fmaxf(0.f, l_all_sh - s16);
            }
        }
    }
}

__device__ __forceinline__ bool token_id(int32_t id) { return id >= 0 && id != 0x7fffffff; }

__global__ void __launch_bounds__(512) select_kernel(const int32_t* meta, int meta_stride, const int32_t* cand,
                                                     const float* tail_lse, const float* g,
                                                     const uint16_t* __restrict__ pred,
                                                     const uint16_t* __restrict__ succ, int n_drafts, float cap,
                                                     int32_t* ids_out, int ids_stride, float* conf_out, int conf_stride) {
    __shared__ __align__(16) float pg[kQ4Df2Rank];
    __shared__ float sc_sh[kQ4Df2TopK];
    __shared__ int32_t prev_s;

    const int s = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    pdl_wait();

    for (int d = 0; d < n_drafts; ++d) {
        const int r = s * n_drafts + d;
        const int32_t prev = d == 0 ? meta[s * meta_stride] : prev_s;
        if (tid < kQ4Df2Rank)
            pg[tid] = token_id(prev) ? bf16f(__ldg(pred + (int64_t) prev * kQ4Df2Rank + tid)) * g[(int64_t) r * kQ4Df2Rank + tid]
                                     : 0.f;
        __syncthreads();

        const int32_t id = cand[r * 2 * kQ4Df2TopK + warp];
        float dot = 0.f;
        if (token_id(id)) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(succ + (int64_t) id * kQ4Df2Rank) + lane);
            const float4 p0 = reinterpret_cast<const float4*>(pg)[2 * lane];
            const float4 p1 = reinterpret_cast<const float4*>(pg)[2 * lane + 1];
            dot += p0.x * bf16f((uint16_t) (sv.x & 0xffffu));
            dot += p0.y * bf16f((uint16_t) (sv.x >> 16));
            dot += p0.z * bf16f((uint16_t) (sv.y & 0xffffu));
            dot += p0.w * bf16f((uint16_t) (sv.y >> 16));
            dot += p1.x * bf16f((uint16_t) (sv.z & 0xffffu));
            dot += p1.y * bf16f((uint16_t) (sv.z >> 16));
            dot += p1.z * bf16f((uint16_t) (sv.w & 0xffffu));
            dot += p1.w * bf16f((uint16_t) (sv.w >> 16));
            dot = warp_sum(dot);
        }
        if (lane == 0) sc_sh[warp] = __int_as_float(cand[r * 2 * kQ4Df2TopK + kQ4Df2TopK + warp]) + dot;
        __syncthreads();

        if (warp == 0) {
            float bv = lane < kQ4Df2TopK ? sc_sh[lane] : -INFINITY;
            int32_t bi = lane < kQ4Df2TopK ? cand[r * 2 * kQ4Df2TopK + lane] : 0x7fffffff;
            const float my_sc = bv;
            const bool my_real = token_id(bi);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (better_cand(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const float top = softcap_val(bv, cap);
            float m_ref = top, tail_term = 0.f;
            if (tail_lse) {
                const float m_t = tail_lse[2 * r];
                const float l_t = tail_lse[2 * r + 1];
                if (isfinite(m_t) && l_t > 0.f) {
                    m_ref = fmaxf(top, m_t);
                    tail_term = l_t * __expf(m_t - m_ref);
                }
            }
            const float z16 = warp_sum(my_real ? __expf(softcap_val(my_sc, cap) - m_ref) : 0.f);
            if (lane == 0) {
                ids_out[s * ids_stride + d] = bi;
                conf_out[s * conf_stride + d] = token_id(bi) ? __expf(top - m_ref) / (z16 + tail_term) : 0.f;
                prev_s = bi;
            }
        }
        if (d + 1 < n_drafts) __syncthreads();
    }
    pdl_launch_dependents();
}

}  // namespace

void q4df2_pack_tap_bf16(const float* tap, int64_t tap_stride, const int32_t* row_idx_opt, int rows, void* act_bf16,
                         void* stream) {
    if (rows <= 0) return;
    launch_pdl(pack_tap_bf16_kernel, dim3((unsigned) rows, 40u), dim3(256), 0, (cudaStream_t) stream, tap, tap_stride,
               row_idx_opt, static_cast<uint16_t*>(act_bf16));
    if (!stream) cudaDeviceSynchronize();
    check("pack_tap_bf16");
}

void q4df2_copy_tap_bf16(const uint16_t* mixed_bf, int rows, int tap_slot, uint16_t* dst_bf16, void* stream) {
    if (rows <= 0) return;
    copy_tap_bf16_kernel<<<dim3((unsigned) rows), 256, 0, (cudaStream_t) stream>>>(mixed_bf, tap_slot, dst_bf16);
    if (!stream) cudaDeviceSynchronize();
    check("copy_tap_bf16");
}

void q4df2_kv_commit_batch(const float* kb, const float* vb, const float* k_norm, float eps, double rope_base,
                           const int32_t* pos_d, const int32_t* seg_of_row_opt, int rows, const Q4Df2CommitSegs& segs,
                           int64_t cap, void* stream) {
    if (rows <= 0) return;
    launch_pdl(kv_commit_batch_kernel, dim3((unsigned) rows, (unsigned) kQ4Df2KvHeads), dim3(kQ4Df2HeadDim), 0,
               (cudaStream_t) stream, kb, vb, k_norm, eps, make_rope(rope_base), pos_d, seg_of_row_opt, segs, cap);
    if (!stream) cudaDeviceSynchronize();
    check("kv_commit_batch");
}

void q4df2_block_inputs_batch(const float* anchor_emb, const float* mask_emb, int block, int count, float* x,
                              void* stream) {
    if (count <= 0 || block <= 0) return;
    launch_pdl(block_inputs_batch_kernel, dim3((unsigned) block, (unsigned) count), dim3(kThreads), 0,
               (cudaStream_t) stream, anchor_emb, mask_emb, block, x);
    if (!stream) cudaDeviceSynchronize();
    check("block_inputs_batch");
}

void q4df2_conv2_pack(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block, int count,
                      void* act_bf16, float* y_opt, void* stream) {
    const int rows = count * block;
    if (rows <= 0) return;
    launch_pdl(conv2_pack_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, z, dyn, ld_dyn,
               base, block, static_cast<uint16_t*>(act_bf16), y_opt);
    if (!stream) cudaDeviceSynchronize();
    check("conv2_pack");
}

void q4df2_conv2_add(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block, int count,
                     float* x, void* stream) {
    const int rows = count * block;
    if (rows <= 0) return;
    launch_pdl(conv2_add_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, z, dyn, ld_dyn,
               base, block, x);
    if (!stream) cudaDeviceSynchronize();
    check("conv2_add");
}

void q4df2_conv2_add_norm_pack(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block,
                               int count, float* x, const float* norm_w, float eps, void* act_bf16, float* xn_out,
                               void* stream) {
    const int rows = count * block;
    if (rows <= 0) return;
    launch_pdl(conv2_add_norm_pack_kernel, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, z, dyn, ld_dyn,
               base, block, x, norm_w, eps, static_cast<uint16_t*>(act_bf16), xn_out);
    if (!stream) cudaDeviceSynchronize();
    check("conv2_add_norm_pack");
}

void q4df2_block_qk_prep_batch(const float* q, const float* kb, const float* vb, const float* q_norm, const float* k_norm,
                               float eps, double rope_base, const int32_t* meta, int block, int count, float* q_out,
                               const Q4Df2BatchKv& kv, int64_t cap, void* stream) {
    const int rows = count * block;
    if (rows <= 0) return;
    launch_pdl(block_qk_prep_batch_kernel, dim3((unsigned) rows, (unsigned) (kQ4Df2Heads + kQ4Df2KvHeads)),
               dim3(kQ4Df2HeadDim), 0, (cudaStream_t) stream, q, kb, vb, q_norm, k_norm, eps, make_rope(rope_base),
               meta, block, q_out, kv, cap);
    if (!stream) cudaDeviceSynchronize();
    check("block_qk_prep_batch");
}

void q4df2_norm_draft_pack(const float* x, const float* norm_w, float eps, int block, int count, int n_drafts,
                           void* act_bf16, void* hq_q8_1, float* hd_opt, void* stream) {
    const int rows = count * n_drafts;
    if (rows <= 0) return;
    launch_pdl(norm_draft_pack_kernel, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, x, norm_w, eps,
               block, n_drafts, static_cast<uint16_t*>(act_bf16), static_cast<Q81*>(hq_q8_1), hd_opt);
    if (!stream) cudaDeviceSynchronize();
    check("norm_draft_pack");
}

size_t q4df2_top16_scratch_bytes(int max_rows, int n_vocab) {
    const int chunks = (n_vocab + kTopChunk - 1) / kTopChunk;
    return (size_t) max_rows * chunks * (kQ4Df2TopK + 1) * sizeof(float2);
}

void q4df2_top16(const float* logits, const void* head_q8, bool head_planes, const void* hq, int rows, int n_vocab,
                 int64_t ld, float cap, void* scratch, int32_t* cand_out, float* tail_lse_out, void* stream) {
    if (rows <= 0) return;
    const int chunks = (n_vocab + kTopChunk - 1) / kTopChunk;
    if (chunks > 64) throw std::runtime_error("qwen4exp dflash2 top16: vocabulary exceeds 64 * 4096");
    auto* part = static_cast<float2*>(scratch);
    float2* part_lse = tail_lse_out ? part + (size_t) rows * chunks * kQ4Df2TopK : nullptr;
    launch_pdl(top16_part_kernel, dim3((unsigned) rows, (unsigned) chunks), dim3(256), 0, (cudaStream_t) stream, logits,
               n_vocab, ld, cap, part, part_lse);
    launch_pdl(top16_rescore_kernel, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, part, part_lse, chunks,
               head_q8, head_planes, static_cast<const Q81*>(hq), n_vocab, cap, cand_out, tail_lse_out);
    if (!stream) cudaDeviceSynchronize();
    check("top16");
}

void q4df2_select(const int32_t* meta, int meta_stride, const int32_t* cand, const float* tail_lse, const float* g,
                  const uint16_t* pred, const uint16_t* succ, int count, int n_drafts, float cap, int32_t* ids_out,
                  int ids_stride, float* conf_out, int conf_stride, void* stream) {
    if (count <= 0 || n_drafts <= 0) return;
    launch_pdl(select_kernel, dim3((unsigned) count), dim3(512), 0, (cudaStream_t) stream, meta, meta_stride, cand,
               tail_lse, g, pred, succ, n_drafts, cap, ids_out, ids_stride, conf_out, conf_stride);
    if (!stream) cudaDeviceSynchronize();
    check("select");
}

}  // namespace basalt::models::qwen4exp
