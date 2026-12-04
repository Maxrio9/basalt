// include/basalt/models/qwen4exp/decode/dflash2_nvfp4.hpp - Qwen4-35B-A3B DFlash 2 block-diffusion drafter on NVFP4 planes,
// loaded from a HuggingFace SafeTensors directory (`--dflash2 <dir>`) or a pack's dflash2 section (`--drafter dflash2-nvfp4`).
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/dflash2_q4.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
struct Dflash2Config;
struct FileRange;
}

namespace basalt::models::qwen4exp {

struct Dflash2Geo {
    int n_layers = 5;
    int block = kQ4Df2Block;       // 8
    int n_head = kQ4Df2Heads;      // 16
    int n_head_kv = kQ4Df2KvHeads; // 2
    int head_dim = kQ4Df2HeadDim;  // 128
    int n_embd = kQ4Df2Width;      // 2048
    int n_ff = 6144;
    int window = 2048;
    int conv_kernel = 2;
    int conv_group = kQ4Df2ConvGroup;   // 16
    int selector_rank = kQ4Df2Rank;     // 256
    int selector_top_k = kQ4Df2TopK;    // 16
    int32_t mask_id = 248077;
    double rope_base = 10000000.0;
    float rms_eps = 1e-6f;
    float logit_softcap = 0.0f;
    bool is_causal = true;
    bool causal = true;
    std::vector<int> raw_target_ids;
    std::vector<int> tap_layers;   // 5 target layer indices (e.g. 20, 24, 28, 32, 36)
    uint64_t tap_mask = 0;         // bitmask of tap_layers
};

struct Qwen4Dflash2Layer {
    void *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;   ///< NVFP4 planes
    void *gate = nullptr, *up = nullptr, *down = nullptr;               ///< NVFP4 planes
    float* fp4_scale = nullptr;                                         ///< [7]: q, k, v, o, gate, up, down
    uint16_t *conv_a = nullptr, *conv_f = nullptr;                      ///< BF16 [512][2048]
    float *base_a = nullptr, *base_f = nullptr;                         ///< F32 [2][2][2048]
    float *attn_norm = nullptr, *post_norm = nullptr;                   ///< F32 [2048]
    float *q_norm = nullptr, *k_norm = nullptr;                         ///< F32 [128]
};

class Qwen4Dflash2Hook;
class Qwen4Dflash2Batch;

class Qwen4Dflash2Weights {
public:
    ~Qwen4Dflash2Weights();
    /// An external drafter: `dir` holds config.json and model.safetensors (`--dflash2 <dir>`).
    bool load(const std::string& dir, int64_t n_vocab, int64_t n_embd, int64_t n_target_layers, std::string& err);
    /// A pack's own drafter (`--drafter dflash2-nvfp4`): the dflash2 section is the SafeTensors file stored whole and `c`
    /// its meta.dflash2 (basalt::core::Dflash2Config::from_meta); read in place, the pack is not converted again.
    bool load_pack(const basalt::core::FileRange& section, const basalt::core::Dflash2Config& c, int64_t n_vocab,
                   int64_t n_embd, int64_t n_target_layers, std::string& err);
    bool finish(const basalt::core::NativeHead& head, const basalt::core::NativeEmbed& embed, void* stream,
                std::string& err);

    const Dflash2Geo& geo() const { return geo_; }
    const std::vector<int>& tap_layers() const { return geo_.tap_layers; }
    uint64_t tap_mask() const { return geo_.tap_mask; }
    int64_t ring_cells() const { return (int64_t) geo_.window + kRingExtra; }
    uint64_t bytes() const { return bytes_; }
    static uint64_t finish_bytes_estimate(int64_t n_vocab, int max_slots);

private:
    friend class Qwen4Dflash2Hook;
    friend class Qwen4Dflash2Batch;

    static constexpr int kRingExtra = 64;
    static constexpr int kSoloCommitMax = 64;

    bool load_from(const std::string& cfg_txt, const std::string& st_path, uint64_t st_off, uint64_t st_bytes,
                   int64_t n_vocab, int64_t n_embd, int64_t n_target_layers, std::string& err);
    void* dev(size_t bytes, bool& ok);
    bool ensure_shared_scratch(std::string& err) const;

    Dflash2Geo geo_;
    int n_vocab_ = 0;
    std::vector<Qwen4Dflash2Layer> layer_;
    uint16_t* fc_ = nullptr;          ///< BF16 [2048][10240]
    float *hidden_norm_ = nullptr, *norm_ = nullptr, *mask_ = nullptr;
    uint16_t *sel_h_ = nullptr, *pred_ = nullptr, *succ_ = nullptr;
    void* head_fp4_ = nullptr;
    float* head_fp4_scale_ = nullptr;
    int64_t head_rows_ = 0;
    const void* head_q8_ = nullptr;   ///< Target NativeHead weights (raw Q8_0 or q80p bit-planes)
    bool head_planes_ = false;        ///< Whether `head_q8_` uses `q80p` bit-plane layout
    const basalt::core::NativeEmbed* embed_ = nullptr;

    struct SharedScratch {
        int64_t att_cells = 0;
        void* tap_bf16 = nullptr;
        float *c_raw = nullptr, *kb = nullptr, *vb = nullptr;
        float* anchor_emb = nullptr;
        float *x = nullptr, *xn = nullptr, *z = nullptr, *dyn = nullptr;
        float *q = nullptr, *qr = nullptr, *attn = nullptr, *att_scr = nullptr;
        void *act_a = nullptr, *act_q = nullptr, *act_h = nullptr;
        basalt::kernels::wgemm::Workspace ws;
        float *logits = nullptr, *g = nullptr, *tail_lse = nullptr;
        void *hq = nullptr, *top_scr = nullptr;
        int32_t* cand = nullptr;
        float *hd = nullptr, *head_gs = nullptr;
        void* head_act = nullptr;
    };
    mutable SharedScratch shared_scr_;
    std::vector<void*> allocs_;
    uint64_t bytes_ = 0;
    bool finished_ = false;
};

class Qwen4Dflash2Hook {
public:
    ~Qwen4Dflash2Hook();
    bool init(const Qwen4Dflash2Weights* w, std::string& err);
    bool on() const { return w_ != nullptr; }
    void reset();
    void note(int64_t pos0, int rows);

    bool commit_seq(const float* tap, int tap_rows, int64_t pos0, int rows, void* stream, std::string& err);
    bool commit_bf16_prompt(const uint16_t* tap_bf16, int64_t pos0, int rows, void* stream, std::string& err);

    basalt::model::Result commit_and_draft_begin(const float* tap, int tap_rows, int64_t commit_pos0, int commit_rows,
                                                 int32_t anchor, int64_t draft_pos, int n_draft, void* stream);
    basalt::model::Result draft_begin(int32_t anchor, int64_t pos, int n, void* stream);
    basalt::model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream);
    bool has_pending() const { return pending_ > 0; }

    static constexpr size_t kRunHeadBytes = 2 * sizeof(int64_t);
    size_t running_bytes() const;
    void running_state(int64_t pos, bool save, basalt::core::RunningState& st) const;
    bool running_restored(int64_t pos, const uint8_t* head);

private:
    friend class Qwen4Dflash2Batch;
    struct Cache {
        uint16_t *k = nullptr, *v = nullptr;
        int64_t cap = 0;
    };
    void* dev(size_t bytes, bool& ok);
    void stage(int k, int n, void* stream);
    void draft_body(int64_t pos, int n, void* stream);

    const Qwen4Dflash2Weights* w_ = nullptr;
    std::vector<void*> allocs_, pinned_;
    std::vector<Cache> cache_;

    int32_t *pos_h_ = nullptr, *pos_d_ = nullptr;
    int32_t *meta_h_ = nullptr, *meta_d_ = nullptr;
    int32_t *ids_h_ = nullptr, *ids_d_ = nullptr;
    float *conf_h_ = nullptr, *conf_d_ = nullptr;
    cudaGraphExec_t g_draft_[kQ4Df2Block] = {};
    struct CommitGraph {
        cudaGraphExec_t exec = nullptr;
        const float* tap = nullptr;
        int tap_rows = 0;
    };
    CommitGraph commit_graphs_[kQ4Df2Block + 1] = {};
    CommitGraph commit_draft_graphs_[kQ4Df2Block + 1][kQ4Df2Block] = {};
    bool graphs_ = true;

    int64_t lo_ = 0, hi_ = 0;
    int pending_ = 0;
    Qwen4Dflash2Batch* batch_owner_ = nullptr;
    int batch_slot_ = -1;
};

class Qwen4Dflash2Batch {
public:
    ~Qwen4Dflash2Batch();
    bool init(const Qwen4Dflash2Weights* w, int max_sessions, int max_rows, std::string& err);
    bool on() const { return w_ != nullptr; }

    bool commit_kept(Qwen4Dflash2Hook* const* hooks, int n_seg, const int32_t* seg_of_row_h, const int32_t* row_idx_h,
                     const int32_t* pos_h, int total_rows, const float* tap, int tap_rows, void* stream,
                     std::string& err);
    basalt::model::Result draft(Qwen4Dflash2Hook* const* hooks, const int32_t* anchors, const int64_t* pos, const int* n,
                                int count, void* stream);
    basalt::model::Result take(int slot, int pending, int32_t* ids, float* conf, int max_n, int& n);

private:
    void* dev(size_t bytes, bool& ok);
    const Qwen4Dflash2Weights* w_ = nullptr;
    std::vector<void*> allocs_, pinned_;
    int max_sessions_ = 0, max_rows_ = 0;
    int64_t att_cells_ = 0;

    // commit_kept scratch: c_meta packs [seg_of_row (total_rows), row_idx (total_rows), pos (total_rows)]
    int32_t *c_meta_d_ = nullptr, *c_meta_h_ = nullptr;
    void *c_tap_bf16_ = nullptr, *c_act_ = nullptr;
    float *c_raw_ = nullptr, *c_kb_ = nullptr, *c_vb_ = nullptr;

    // block scratch; head processes up to kHeadDrafts rows per slot per pass
    static constexpr int kHeadDrafts = 4;
    static constexpr int kGraphCache = 8;
    float* anchor_emb_ = nullptr;
    float *x_ = nullptr, *xn_ = nullptr, *z_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
    float *qr_ = nullptr, *attn_ = nullptr, *att_scr_ = nullptr;
    void *act_a_ = nullptr, *act_q_ = nullptr, *act_h_ = nullptr;
    basalt::kernels::wgemm::Workspace ws_;
    float *logits_ = nullptr, *g_ = nullptr, *tail_lse_ = nullptr;
    float *hd_ = nullptr, *head_gs_ = nullptr;
    void *hq_ = nullptr, *top_scr_ = nullptr, *head_act_ = nullptr;
    int32_t* cand_ = nullptr;
    // d_meta packs [meta(2*B), anchor(B), lo(B)]; out packs [ids(B*kQ4Df2Block), conf(B*kQ4Df2Block)]
    int32_t *d_meta_d_ = nullptr, *d_meta_h_ = nullptr;
    int32_t *out_d_ = nullptr, *out_h_ = nullptr;
    struct CommitGraph {
        cudaGraphExec_t exec = nullptr;
        const float* tap = nullptr;
        int tap_rows = 0, total_rows = 0, n_seg = 0;
        const Qwen4Dflash2Hook* hooks[basalt::kernels::kWindowSegsMax] = {};
    };
    struct DraftGraph {
        cudaGraphExec_t exec = nullptr;
        int B = 0, blk = 0, n_max = 0;
        const Qwen4Dflash2Hook* hooks[basalt::kernels::kWindowSegsMax] = {};
    };
    CommitGraph commit_graphs_[kGraphCache] = {};
    DraftGraph draft_graphs_[kGraphCache] = {};
    int commit_next_ = 0, draft_next_ = 0;
    bool graphs_ = true;
    int batch_B_ = 0;
    void* sync_stream_ = nullptr;
    bool synced_ = true;
};

}  // namespace basalt::models::qwen4exp
