// src/models/qwen4exp/kernels/q80p.cuh - the bit-plane layout of a Q8_0 head row (include/basalt/models/qwen4exp/kernels/q80_vhead.hpp).
//
// A row of 80 blocks (n_in 2560) keeps its 2720 bytes: the 80 fp16 scales, then per block 16 bytes of bits 2..5 of
// u = q + 128 (word p, quarter p of the block: byte j holds the nibbles of values 8p + j and 8p + 4 + j), 8 bytes of
// bits 6..7 and 8 bytes of bits 0..1 (word h, quarters 2h and 2h + 1: byte j holds the 2-bit fields of values
// 16h + j, 16h + 4 + j, 16h + 8 + j, 16h + 12 + j from its low bits up).
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace basalt::kernels::q80p {

template <int B>
struct Layout {
    static constexpr int kBlocks = B;
    static constexpr int kRowBytes = B * 34;
    static constexpr int kScales = 0;
    static constexpr int kNib = B * 2;
    static constexpr int kTop = B * 18;
    static constexpr int kLow = B * 26;
    static constexpr int kScreenBytes = kLow;

    struct Quarter {
        uint32_t nib, top, low;
        float d;
    };

    // The screen's codes of quarter p: u >> 2 for values 8p..8p+3 (h0) and 8p+4..8p+7 (h1), one per byte (0..63).
    static __device__ __forceinline__ void hi6(uint32_t nib, uint32_t top, int p, uint32_t& h0, uint32_t& h1) {
        const int s = 4 * (p & 1);
        h0 = (nib & 0x0F0F0F0Fu) | (((top >> s) & 0x03030303u) << 4);
        h1 = ((nib >> 4) & 0x0F0F0F0Fu) | (((top >> (s + 2)) & 0x03030303u) << 4);
    }

    // The Q8_0 words of quarter p (values 8p..8p+3 and 8p+4..8p+7), as the Q8_0 row holds them.
    static __device__ __forceinline__ void codes(uint32_t nib, uint32_t top, uint32_t low, int p, int& v0, int& v1) {
        uint32_t h0, h1;
        hi6(nib, top, p, h0, h1);
        const int s = 4 * (p & 1);
        v0 = (int) (((h0 << 2) | ((low >> s) & 0x03030303u)) ^ 0x80808080u);
        v1 = (int) (((h1 << 2) | ((low >> (s + 2)) & 0x03030303u)) ^ 0x80808080u);
    }
    static __device__ __forceinline__ void codes(const Quarter& q, int p, int& v0, int& v1) {
        codes(q.nib, q.top, q.low, p, v0, v1);
    }

    // The raw words of one (row, block, quarter) and the block's scale.
    template <bool Stream>
    static __device__ __forceinline__ Quarter load_quarter(const uint8_t* __restrict__ row, int kb, int p) {
        const uint32_t* n = reinterpret_cast<const uint32_t*>(row + kNib + kb * 16) + p;
        const uint32_t* t = reinterpret_cast<const uint32_t*>(row + kTop + kb * 8) + (p >> 1);
        const uint32_t* l = reinterpret_cast<const uint32_t*>(row + kLow + kb * 8) + (p >> 1);
        const half* d = reinterpret_cast<const half*>(row + kScales) + kb;
        Quarter q;
        if constexpr (Stream) {
            q.nib = __ldcs(n); q.top = __ldcs(t); q.low = __ldcs(l); q.d = __half2float(__ldcs(d));
        } else {
            q.nib = __ldg(n); q.top = __ldg(t); q.low = __ldg(l); q.d = __half2float(__ldg(d));
        }
        return q;
    }

    // The 32 codes of block b of a plane row, as int8.
    static __device__ __forceinline__ void block_codes(const uint8_t* __restrict__ row, int b, int8_t (&q)[32], float& d) {
        d = __half2float(reinterpret_cast<const half*>(row + kScales)[b]);
        for (int p = 0; p < 4; ++p) {
            const Quarter qtr = load_quarter<false>(row, b, p);
            int v0, v1;
            codes(qtr, p, v0, v1);
            for (int j = 0; j < 4; ++j) {
                q[8 * p + j] = (int8_t) (v0 >> (8 * j));
                q[8 * p + 4 + j] = (int8_t) (v1 >> (8 * j));
            }
        }
    }
};

// Specialization for kA3b (B = 64, N = 2048): 4+4 bit planes.
// Scales (128 B), hi4 nibbles (u >> 4, 1024 B: screened), lo4 nibbles (u & 15, 1024 B) = 2176 B/row.
// Quarter p (0..3) packing matches kNib: byte 4*p + j holds values 8p+j (low nibble) and 8p+4+j (high nibble).
template <>
struct Layout<64> {
    static constexpr int kBlocks = 64;
    static constexpr int kRowBytes = 2176;
    static constexpr int kScales = 0;
    static constexpr int kHi4 = 128;
    static constexpr int kLo4 = 1152;
    static constexpr int kScreenBytes = kLo4;

    struct Quarter {
        uint32_t hi4, lo4;
        float d;
    };

    // Unpack quarter p (8 unsigned 4-bit codes 0..15) into byte-packed words h0 (values 8p..8p+3) and h1 (8p+4..8p+7).
    static __device__ __forceinline__ void hi4_bytes(uint32_t hi4_w, uint32_t& h0, uint32_t& h1) {
        h0 = hi4_w & 0x0F0F0F0Fu;
        h1 = (hi4_w >> 4) & 0x0F0F0F0Fu;
    }

    // Reconstruct exact Q8_0 int8 words v0 (8p..8p+3) and v1 (8p+4..8p+7).
    static __device__ __forceinline__ void codes(const Quarter& q, int /*p*/, int& v0, int& v1) {
        v0 = (int) ((((q.hi4 & 0x0F0F0F0Fu) << 4) | (q.lo4 & 0x0F0F0F0Fu)) ^ 0x80808080u);
        v1 = (int) (((q.hi4 & 0xF0F0F0F0u) | ((q.lo4 >> 4) & 0x0F0F0F0Fu)) ^ 0x80808080u);
    }

    template <bool Stream>
    static __device__ __forceinline__ Quarter load_quarter(const uint8_t* __restrict__ row, int kb, int p) {
        const uint32_t* h = reinterpret_cast<const uint32_t*>(row + kHi4 + kb * 16) + p;
        const uint32_t* l = reinterpret_cast<const uint32_t*>(row + kLo4 + kb * 16) + p;
        const half* d = reinterpret_cast<const half*>(row + kScales) + kb;
        Quarter q;
        if constexpr (Stream) {
            q.hi4 = __ldcs(h); q.lo4 = __ldcs(l); q.d = __half2float(__ldcs(d));
        } else {
            q.hi4 = __ldg(h); q.lo4 = __ldg(l); q.d = __half2float(__ldg(d));
        }
        return q;
    }

    static __device__ __forceinline__ void block_codes(const uint8_t* __restrict__ row, int b, int8_t (&q)[32], float& d) {
        d = __half2float(reinterpret_cast<const half*>(row + kScales)[b]);
        for (int p = 0; p < 4; ++p) {
            const Quarter qtr = load_quarter<false>(row, b, p);
            int v0, v1;
            codes(qtr, p, v0, v1);
            for (int j = 0; j < 4; ++j) {
                q[8 * p + j] = (int8_t) (v0 >> (8 * j));
                q[8 * p + 4 + j] = (int8_t) (v1 >> (8 * j));
            }
        }
    }
};

constexpr int kBlocks = Layout<80>::kBlocks;
constexpr int kRowBytes = Layout<80>::kRowBytes;
constexpr int kScales = Layout<80>::kScales;
constexpr int kNib = Layout<80>::kNib;
constexpr int kTop = Layout<80>::kTop;
constexpr int kLow = Layout<80>::kLow;
constexpr int kScreenBytes = Layout<80>::kScreenBytes;

using Quarter = Layout<80>::Quarter;

__device__ __forceinline__ void hi6(uint32_t nib, uint32_t top, int p, uint32_t& h0, uint32_t& h1) {
    Layout<80>::hi6(nib, top, p, h0, h1);
}
__device__ __forceinline__ void codes(uint32_t nib, uint32_t top, uint32_t low, int p, int& v0, int& v1) {
    Layout<80>::codes(nib, top, low, p, v0, v1);
}
template <bool Stream>
__device__ __forceinline__ Quarter load_quarter(const uint8_t* __restrict__ row, int kb, int p) {
    return Layout<80>::load_quarter<Stream>(row, kb, p);
}
__device__ __forceinline__ void block_codes(const uint8_t* __restrict__ row, int b, int8_t (&q)[32], float& d) {
    Layout<80>::block_codes(row, b, q, d);
}

}  // namespace basalt::kernels::q80p
