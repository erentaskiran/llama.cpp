#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <optional>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "fattn-onednn.hpp"
#include "fattn-tile.hpp"
#include "convert.hpp"

// set minimum query length to treat as prefill (32)
#define GGML_SYCL_FA_ONEDNN_MIN_Q 32

// GGML_SYCL_FA_ONEDNN_IMPLICIT_CAUSAL (default 1): when the mask is proven to be exactly the
// bottom_right causal pattern, build oneDNN's GenIndex-based implicit causal SDPA graph instead of
// feeding the mask, so the causal prefill reads zero mask bytes. 0 forces the explicit-mask path
// (A/B benchmarking).
static bool ggml_sycl_fa_onednn_implicit_causal() {
    static const bool on = ggml_sycl_get_env("GGML_SYCL_FA_ONEDNN_IMPLICIT_CAUSAL", 1) != 0;
    return on;
}

// Default KV-length ceiling for a *quantized* KV cache (GGML_SYCL_FA_ONEDNN_MAX_KV_QUANT).
// A quantized cache has to be staged as a dense F16 copy of K and V for the graph. On B580 (12 GiB):
// - With implicit causal SDPA (default ON, zero mask reads), pq2_0m, q4_0+pq2_0m, and q4_0 all run
//   cleanly through 128K+8K (139264) at ~595-607 tok/s without tripping the xe watchdog.
// - With explicit mask (IMPLICIT_CAUSAL=0), q4_0/q8_0 hit xe watchdog past ~96K (98304).
// Past the cap oneDNN declines and prefill takes the bounded-chunk MKL-FA path (32 MiB scratch) instead.
// Explicit GGML_SYCL_FA_ONEDNN_MAX_KV_QUANT overrides both defaults (0 = unlimited, negative = disabled).
static int ggml_sycl_fa_onednn_max_kv_quant(bool is_pq2) {
    static const char * env = std::getenv("GGML_SYCL_FA_ONEDNN_MAX_KV_QUANT");
    if (env != nullptr) {
        return std::atoi(env);
    }
    return (is_pq2 || ggml_sycl_fa_onednn_implicit_causal()) ? 139264 : 98304;
}

static int ggml_sycl_fa_onednn_min_kv_quant() {
    static const int min_kv = ggml_sycl_get_env("GGML_SYCL_FA_ONEDNN_MIN_KV_QUANT", 128);
    return min_kv;
}

extern int g_ggml_sycl_enable_graph;

// Bumped at every graph_compute (ggml_sycl_fa_onednn_new_graph). The implicit-causal mask
// classification is cached per graph, so a verdict must never outlive the graph that produced it.
static std::atomic<int64_t> g_fa_onednn_graph_gen{0};

void ggml_sycl_fa_onednn_new_graph() {
    g_fa_onednn_graph_gen.fetch_add(1, std::memory_order_relaxed);
}

bool ggml_sycl_fattn_onednn_binds_kv(const ggml_tensor * K, const ggml_tensor * V) {
    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        return false;
    }
    auto bindable = [](const ggml_tensor * t) {
        return t->nb[0] == sizeof(sycl::half) && t->nb[1] % sizeof(sycl::half) == 0 &&
               t->nb[2] % sizeof(sycl::half) == 0 && t->nb[3] % sizeof(sycl::half) == 0;
    };
    return bindable(K) && bindable(V);
}

bool ggml_sycl_flash_attn_ext_onednn_supported(const ggml_tensor * dst, bool use_shape_limit) {
#if !GGML_SYCL_DNNL
    GGML_UNUSED(dst);
    GGML_UNUSED(use_shape_limit);
    return false;
#else
    if (!g_ggml_sycl_fa_onednn) {
        return false;
    }
    // without a fused SDPA kernel oneDNN falls back to the same matmul, so reuse the check
    if (!ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
        return false;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    // ARC-LAB: heads interleaved per token (llama.cpp's KV-cache view, nb[2] < nb[1]) must be packed: the SDPA / dequant
    // paths derive the token stride from the head count. A gap between tokens (test-backend-ops kv_view + permute) read
    // the wrong rows (ERR ~1.2); the real cache is always packed. See ggml-org#27769.
    for (const ggml_tensor * t : {K, V}) {
        if (t->nb[2] < t->nb[1] && t->nb[1] != t->nb[2] * t->ne[2]) {
            return false;
        }
    }

    // F16 KV: native SDPA at any KV length.
    // Non-F16: dequant to F16 then SDPA at prefill lengths. Only the
    // standard quantized KV cache types (Q4_0-Q8_0, plus the 2-bit PQ2_0M
    // cache type) and F32 are accepted because their to_fp16_sycl
    // conversion is verified. BF16 and IQ*
    // are excluded: BF16 needs a strided conversion kernel that does not
    // exist yet; IQ types are model-weight-only quants with no dequant
    // registration and are never used as KV caches.
    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        auto kt = K->type, vt = V->type;
        bool k_ok = kt == GGML_TYPE_F32 || kt == GGML_TYPE_Q4_0 || kt == GGML_TYPE_Q4_1 ||
                    kt == GGML_TYPE_Q5_0 || kt == GGML_TYPE_Q5_1 || kt == GGML_TYPE_Q8_0 ||
                    kt == GGML_TYPE_PQ2_0M;
        bool v_ok = vt == GGML_TYPE_F32 || vt == GGML_TYPE_Q4_0 || vt == GGML_TYPE_Q4_1 ||
                    vt == GGML_TYPE_Q5_0 || vt == GGML_TYPE_Q5_1 || vt == GGML_TYPE_Q8_0 ||
                    vt == GGML_TYPE_PQ2_0M;
        if (!k_ok || !v_ok) {
            return false;
        }
        // VRAM guard for the staged F16 copy of a quantized cache. Only when the user set no
        // explicit KV ceiling: an explicit GGML_SYCL_FA_ONEDNN_MAX_KV always wins.
        if (g_ggml_sycl_fa_onednn_max_kv == 0) {
            const bool is_pq2 = kt == GGML_TYPE_PQ2_0M && vt == GGML_TYPE_PQ2_0M;
            const int quant_cap = ggml_sycl_fa_onednn_max_kv_quant(is_pq2);
            if (quant_cap < 0 || (quant_cap > 0 && K->ne[1] > (int64_t) quant_cap)) {
                return false;
            }
        }
        if (use_shape_limit && (Q->ne[1] < 32 || K->ne[1] < ggml_sycl_fa_onednn_min_kv_quant())) {
            return false;
        }
        for (const ggml_tensor * t : {K, V}) {
            if (t->type == GGML_TYPE_F16 && t->nb[1] % (t->ne[0] * 2) != 0) {
                return false;
            }
        }
    }
    // This is the improved SPDA gate. Rather than gating Alchemist GPUs from all SPDA features, we instead target only the failing shapes.
    // If the GPU being assessed isn't in the grouping below, it has full access to all SPDA shapes. Otherwise, if it's an Alchemist GPU, we block only the shapes with head sizes that fail.
    // It is much easier to compare the device to a small list of failing cases than to define all the passing ones.
    const gpu_arch arch = ggml_sycl_info().devices[ggml_sycl_get_device()].hw_info.arch;
    bool support_spda = !(arch == gpu_arch::intel_gpu_dg2_g10 ||
                         arch == gpu_arch::intel_gpu_dg2_g11 ||
                         arch == gpu_arch::intel_gpu_dg2_g12);

    if (!support_spda && K->ne[0] == 64) {
        return false;
    }
    // Optional KV-length ceiling (GGML_SYCL_FA_ONEDNN_MAX_KV, 0 = unlimited). Escape hatch:
    // very long sequences make the fused SDPA slow enough to risk the xe driver watchdog on
    // some stacks; past the cap we fall back to the native FA kernel instead.
    if (g_ggml_sycl_fa_onednn_max_kv > 0 && K->ne[1] > g_ggml_sycl_fa_onednn_max_kv) {
        return false;
    }
    // gate for the following cases
    // 1. if the oneDNN graph Add node has no input --> skip
    // 2. types other than f16 need different logical_tensor declaration
    // 3. the mask must be shape [1, 1, q, seq]
    // 4. sinks: excludes attention sink (Xiao et al., 2024) that can't be modeled by oneDNN graph
    if (!mask || mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1 || sinks) {
        return false;
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    // K and V must share head_dim: the SDPA graph uses a single `d` for both.
    const int64_t d = K->ne[0];
    if (V->ne[0] != d || Q->ne[3] != 1) {
        return false;
    }
    // GQA must divide evenly.
    if (K->ne[2] == 0 || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    // Prefill only.
    if (use_shape_limit && Q->ne[1] < GGML_SYCL_FA_ONEDNN_MIN_Q) {
        return false;
    }
    return true;
#endif
}

#if GGML_SYCL_DNNL

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"
#include "oneapi/dnnl/dnnl_graph.hpp"   // graph API lives only under oneapi/dnnl/, not at the include root

using namespace dnnl;
using namespace dnnl::graph;

// Vectorized staging/permute path (GGML_SYCL_SDPA_VEC, default on; 0 disables). Both kernels move
// head_dim-sized rows, so 8 lanes per work-item cover 16 bytes of halves -- the GPU's natural access
// width -- and cut the number of work-items by 8. Anything that is not a multiple of 8 with
// 16-byte-aligned pointers and row strides stays on the scalar kernel below.
static bool ggml_sycl_sdpa_vec() {
    static const bool vec = ggml_sycl_get_env("GGML_SYCL_SDPA_VEC", 1) != 0;
    return vec;
}

static inline bool ggml_sycl_is_aligned16(const void * p) {
    return ((uintptr_t) p) % 16 == 0;
}

// strided src (f16 or f32) -> contiguous f16 [ne0,ne1,ne2,ne3] (ne0 innermost). nb* are BYTE strides.
template <typename src_t>
static void cont_to_f16_sycl(const char * src, sycl::half * dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        size_t nb1, size_t nb2, size_t nb3, dpct::queue_ptr stream) {
    const int64_t n = ne0 * ne1 * ne2 * ne3;
    if (ggml_sycl_sdpa_vec() && ne0 % 8 == 0 && ggml_sycl_is_aligned16(src) &&
        ggml_sycl_is_aligned16(dst) && nb1 % 16 == 0 && nb2 % 16 == 0 && nb3 % 16 == 0) {
        // 8 halves out is one 16-byte store; an f16 row is the same 16-byte load, an f32 row is two.
        stream->parallel_for(sycl::range<1>(n / 8), [=](sycl::id<1> ix) {
            const int64_t gid = ix[0] * 8;
            int64_t       i   = gid;
            const int64_t i0 = i % ne0; i /= ne0;
            const int64_t i1 = i % ne1; i /= ne1;
            const int64_t i2 = i % ne2; const int64_t i3 = i / ne2;
            const src_t * p = (const src_t *) (src + i1 * nb1 + i2 * nb2 + i3 * nb3) + i0;
            sycl::vec<sycl::half, 8> v;
            if constexpr (std::is_same_v<src_t, sycl::half>) {
                v = *(const sycl::vec<sycl::half, 8> *) p;
            } else {
                const sycl::float4 a = *(const sycl::float4 *) p;
                const sycl::float4 b = *(const sycl::float4 *) (p + 4);
                for (int k = 0; k < 4; ++k) {
                    v[k]     = (sycl::half) a[k];
                    v[k + 4] = (sycl::half) b[k];
                }
            }
            *(sycl::vec<sycl::half, 8> *) (dst + gid) = v;
        });
        return;
    }
    stream->parallel_for(sycl::range<1>(n), [=](sycl::id<1> ix) {
        const int64_t gid = ix[0];
        int64_t       i   = gid;
        const int64_t i0 = i % ne0; i /= ne0;
        const int64_t i1 = i % ne1; i /= ne1;
        const int64_t i2 = i % ne2; const int64_t i3 = i / ne2;
        const src_t * p = (const src_t *) (src + i1 * nb1 + i2 * nb2 + i3 * nb3) + i0;
        dst[gid] = (sycl::half) (*p);
    });
}

// oneDNN SDPA out (f16 contiguous [mb,H,q,d]) -> ggml dst (f32 [head_dim,H,n_tok,mb], contiguous).
static void permute_sdpa_out_sycl(const sycl::half * out, float * dst,
        int64_t mb, int64_t H, int64_t q, int64_t d, dpct::queue_ptr stream) {
    const int64_t n = mb * H * q * d;
    if (ggml_sycl_sdpa_vec() && d % 8 == 0 && ggml_sycl_is_aligned16(out) && ggml_sycl_is_aligned16(dst)) {
        stream->parallel_for(sycl::range<1>(n / 8), [=](sycl::id<1> ix) {
            const int64_t gid = ix[0] * 8;
            int64_t       i   = gid;
            const int64_t e = i % d; i /= d;
            const int64_t t = i % q; i /= q;
            const int64_t h = i % H; const int64_t b = i / H;
            const sycl::vec<sycl::half, 8> v = *(const sycl::vec<sycl::half, 8> *) (out + gid);
            float * o = dst + e + h * d + t * d * H + b * d * H * q;
            // one 16-byte f16 load, two 16-byte f32 stores
            *(sycl::float4 *) o       = sycl::float4((float) v[0], (float) v[1], (float) v[2], (float) v[3]);
            *(sycl::float4 *) (o + 4) = sycl::float4((float) v[4], (float) v[5], (float) v[6], (float) v[7]);
        });
        return;
    }
    stream->parallel_for(sycl::range<1>(n), [=](sycl::id<1> ix) {
        const int64_t gid = ix[0];
        int64_t       i   = gid;
        const int64_t e = i % d; i /= d;
        const int64_t t = i % q; i /= q;
        const int64_t h = i % H; const int64_t b = i / H;
        dst[e + h * d + t * d * H + b * d * H * q] = (float) out[gid];
    });
}

// OneDNN's `bottom_right` causal mask, expressed the way the implicit causal SDPA graph applies it:
// row r keeps columns c <= (valid_kv - q) + r and masks every other column with -inf.
struct fa_causal_mask {
    int64_t valid_kv = -1;   // effective (unmasked) sequence length == first -inf column of the last row
    bool    causal   = false;
};

// The mask tensor is shared by every layer of one forward pass, so one classification serves the
// rest of the graph; the key carries the generation so a new graph re-classifies.
static std::mutex                                      g_fa_mask_mu;
static std::unordered_map<std::string, fa_causal_mask> g_fa_mask_cache;

// Prove on the GPU that `mask` is exactly the bottom_right causal pattern for (q, seq). Every one of
// the q*seq entries is checked in one coalesced pass whose verdict is reduced per work-group, and the
// result is synced once. A verdict of causal therefore cannot be wrong: any bias, ALiBi slope, NaN,
// stray zero or missing -inf makes it decline, and the explicit-mask graph runs instead.
// The flags buffer is [0] = valid_kv, [1..256] = bad flags (one slot per group id modulo 256, so the
// atomics never pile onto a single address; a mask that passes raises none at all).
static constexpr int32_t FA_MASK_FLAG_SLOTS = 256;

static fa_causal_mask classify_causal_mask(ggml_backend_sycl_context & ctx, const ggml_tensor * mask,
                                           int64_t q, int64_t seq, dpct::queue_ptr stream) {
    fa_causal_mask res;
    ggml_sycl_pool_alloc<int32_t> flags(ctx.pool(), (size_t) FA_MASK_FLAG_SLOTS + 1);
    int32_t * dev = flags.get();
    const sycl::half * m = (const sycl::half *) mask->data;
    const size_t WG = 256;
    using aref = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                  sycl::access::address_space::global_space>;

    // step A: the first -inf column of the last row (r = q - 1) is the effective sequence length
    stream->memset(dev, 0, (FA_MASK_FLAG_SLOTS + 1) * sizeof(int32_t));
    stream->single_task([=]() { dev[0] = (int32_t) seq; });
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) GGML_PAD(seq, (int64_t) WG)),
                                          sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) {
            auto          grp = it.get_group();
            const int64_t c   = (int64_t) it.get_global_id(0);
            int32_t       v   = (int32_t) seq;
            if (c < seq) {
                const float f = (float) m[(q - 1) * seq + c];
                if (sycl::isinf(f) && f < 0.0f) {
                    v = (int32_t) c;
                }
            }
            const int32_t mn = sycl::reduce_over_group(grp, v, sycl::minimum<int32_t>());
            if (it.get_local_id(0) == 0 && mn < (int32_t) seq) {
                aref(dev[0]).fetch_min(mn);
            }
        });
    // step B: every entry must match the pattern the graph is about to apply
    const int64_t n = q * seq;
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) GGML_PAD(n, (int64_t) WG)),
                                          sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) {
            auto          grp = it.get_group();
            const int64_t i   = (int64_t) it.get_global_id(0);
            int32_t       bad = 0;
            if (i < n) {
                const int64_t r    = i / seq, c = i % seq;
                const float   v    = (float) m[i];
                const int64_t keep = (int64_t) dev[0] - q;      // kept region: c <= keep + r
                bad = (c <= keep + r ? (v == 0.0f) : (sycl::isinf(v) && v < 0.0f)) ? 0 : 1;
            }
            const int32_t any = sycl::reduce_over_group(grp, bad, sycl::plus<>());
            if (it.get_local_id(0) == 0 && any != 0) {
                aref(dev[1 + (int32_t) ((int64_t) it.get_group(0) & (FA_MASK_FLAG_SLOTS - 1))]).fetch_or(1);
            }
        });
    int32_t host[FA_MASK_FLAG_SLOTS + 1] = {};
    stream->memcpy(host, dev, (FA_MASK_FLAG_SLOTS + 1) * sizeof(int32_t)).wait_and_throw();
    int32_t bad = 0;
    for (int32_t s = 1; s <= FA_MASK_FLAG_SLOTS; ++s) {
        bad |= host[s];
    }
    res.valid_kv = (int64_t) host[0];
    res.causal   = bad == 0 && (int64_t) host[0] >= q;
    return res;
}

static fa_causal_mask fa_causal_mask_cached(ggml_backend_sycl_context & ctx, const ggml_tensor * mask,
                                            int64_t q, int64_t seq, dpct::queue_ptr stream) {
    char keyb[160];
    snprintf(keyb, sizeof(keyb), "%d:%lld:%lld:%lld:%p", ggml_sycl_get_device(),
             (long long) g_fa_onednn_graph_gen.load(std::memory_order_relaxed),
             (long long) q, (long long) seq, (void *) mask->data);
    {
        std::lock_guard<std::mutex> lock(g_fa_mask_mu);
        auto it = g_fa_mask_cache.find(keyb);
        if (it != g_fa_mask_cache.end()) {
            return it->second;
        }
    }
    const fa_causal_mask mc = classify_causal_mask(ctx, mask, q, seq, stream);
    {
        std::lock_guard<std::mutex> lock(g_fa_mask_mu);
        if (g_fa_mask_cache.size() > 256) {
            g_fa_mask_cache.clear();   // one entry per layer per graph; an old generation never returns
        }
        g_fa_mask_cache[keyb] = mc;
    }
    return mc;
}

struct sdpa_partition {
    compiled_partition          cp;
    std::vector<logical_tensor> ins;
    logical_tensor              out;
    size_t id_q = 0, id_k = 0, id_v = 0, id_scale = 0, id_mask = 0;
    size_t id_kv_len = 0, id_q_len = 0, id_neg_inf = 0;   // implicit causal graph only
    bool   ok = false;
};

// Build + compile the contiguous-input GQA SDPA graph (MatMul->Divide->Add->SoftMax->MatMul), f32 out.
// Mirrors the hardware-verified scratch/onednn_sdpa_probe.cpp build_gqa (partitions=1, sdp_primitive_kernel_t).
static sdpa_partition build_sdpa(const engine & eng, int H, int Hkv, int q, int seq, int d,
                                 const std::array<int64_t, 5> & k_str, const std::array<int64_t, 5> & v_str) try {
    using ltype = logical_tensor::layout_type;
    using dt    = logical_tensor::data_type;
    using ldims = logical_tensor::dims;
    const dt    fi = dt::f32, t = dt::f16;
    const int   rep = H / Hkv;
    const ldims q_sz = {1, Hkv, rep, q, d}, kv_sz = {1, Hkv, 1, seq, d}, s_sz = {1, Hkv, rep, q, seq},
                sc = {1, 1, 1, 1, 1}, msk = {1, 1, 1, q, seq}, o_sz = {1, Hkv, rep, q, d};
    const ldims k_st(k_str.begin(), k_str.end()), v_st(v_str.begin(), v_str.end());
    int64_t        id = 0;
    sdpa_partition E;

    auto query  = logical_tensor(id++, t,  q_sz, ltype::strided);
    auto key    = logical_tensor(id++, t,  kv_sz, k_st);
    auto score  = logical_tensor(id++, fi, s_sz, ltype::strided);
    auto bmm1   = op(id++, op::kind::MatMul, "bmm1");
    bmm1.set_attr<bool>(op::attr::transpose_b, true);          // key is [.., seq, d]
    bmm1.add_inputs({query, key}); bmm1.add_outputs({score});

    auto scale  = logical_tensor(id++, t,  sc,   ltype::strided);
    auto scaled = logical_tensor(id++, fi, s_sz, ltype::strided);
    auto sdiv   = op(id++, op::kind::Divide, "scale_div");     // score / (1/kq_scale) == score * kq_scale
    sdiv.add_inputs({score, scale}); sdiv.add_outputs({scaled});

    auto mask   = logical_tensor(id++, t,  msk,  ltype::strided);
    auto masked = logical_tensor(id++, fi, s_sz, ltype::strided);
    auto madd   = op(id++, op::kind::Add, "mask_add");
    madd.add_inputs({scaled, mask}); madd.add_outputs({masked});

    auto probs  = logical_tensor(id++, t,  s_sz, ltype::strided);
    auto smax   = op(id++, op::kind::SoftMax, "softmax");
    smax.set_attr<int64_t>(op::attr::axis, -1);
    smax.set_attr<std::string>(op::attr::mode, "inf_as_zero");
    smax.add_inputs({masked}); smax.add_outputs({probs});

    auto value  = logical_tensor(id++, t,  kv_sz, v_st);
    // f16 output is REQUIRED to hit sdp_primitive_kernel_t (the systolic micro-kernel); an f32 output
    // falls to larger_partition_kernel_t which materializes N^2 (confirmed: scratch/onednn_sdpa_kernel_probe.cpp).
    // converted to the f32 ggml dst in the permute below.
    auto output = logical_tensor(id++, t,  o_sz, ltype::strided);   // f16 contiguous [mb,Hkv,rep,q,d]
    auto bmm2   = op(id++, op::kind::MatMul, "bmm2");
    bmm2.add_inputs({probs, value}); bmm2.add_outputs({output});

    dnnl::graph::graph g(eng.get_kind());
    g.add_op(bmm1); g.add_op(sdiv); g.add_op(madd); g.add_op(smax); g.add_op(bmm2);
    g.finalize();

    auto parts = g.get_partitions();
    if (parts.size() != 1 || !parts[0].is_supported()) {
        GGML_LOG_WARN("%s: oneDNN did not fuse the SDPA graph; falling back to TILE kernel\n", __func__);
        return E;   // ok stays false -> caller falls back to TILE
    }
    E.ins      = parts[0].get_input_ports();
    E.out      = parts[0].get_output_ports()[0];
    E.cp       = parts[0].compile(E.ins, {E.out}, eng);
    E.out      = E.cp.query_logical_tensor(E.out.get_id());
    E.id_q     = query.get_id(); E.id_k = key.get_id(); E.id_v = value.get_id();
    E.id_scale = scale.get_id(); E.id_mask = mask.get_id();
    E.ok       = true;
    return E;
}
catch (const std::exception & e) {
    // compile() can reject a stride set the partitioner never inspects; memoise the failure so the
    // fallback costs one build rather than one per call.
    GGML_LOG_WARN("%s: oneDNN SDPA partition build failed (%s); falling back to TILE kernel\n", __func__, e.what());
    return {};
}

// Build + compile oneDNN 3.12's 5D GQA `bottom_right` implicit causal SDPA graph
// (MatMul(Q,K^T) -> Multiply(scale) -> GenIndex(-2) + seq_len_kv - seq_len_q,
//  GenIndex(-1) -> GreaterEqual -> Select(-inf) -> SoftMax -> MatMul(P,V)).
// Mirrors examples/graph/sdpa_bottom_right_causal_mask.cpp. The mask is not a graph input at all:
// the causal pattern is derived from seq_len_kv / seq_len_q, so a proven causal prefill reads zero
// mask bytes and the micro-kernel never evaluates the masked upper triangle.
static sdpa_partition build_sdpa_causal(const engine & eng, int H, int Hkv, int q, int seq, int d,
                                        const std::array<int64_t, 5> & k_str,
                                        const std::array<int64_t, 5> & v_str) try {
    using ltype = logical_tensor::layout_type;
    using dt    = logical_tensor::data_type;
    using ldims = logical_tensor::dims;
    using prop  = logical_tensor::property_type;
    const dt    fi = dt::f32, t = dt::f16, si = dt::s32, bl = dt::boolean;
    const int   rep = H / Hkv;
    const ldims q_sz = {1, Hkv, rep, q, d}, kv_sz = {1, Hkv, 1, seq, d}, s_sz = {1, Hkv, rep, q, seq},
                sc = {1, 1, 1, 1, 1}, o_sz = {1, Hkv, rep, q, d};
    const ldims k_st(k_str.begin(), k_str.end()), v_st(v_str.begin(), v_str.end());
    int64_t        id = 0;
    sdpa_partition E;

    auto query = logical_tensor(id++, t, q_sz, ltype::strided);
    auto key   = logical_tensor(id++, t, kv_sz, k_st);
    auto score = logical_tensor(id++, fi, s_sz, ltype::strided);
    auto bmm1  = op(id++, op::kind::MatMul, "bmm1");
    bmm1.set_attr<bool>(op::attr::transpose_b, true);          // key is [.., seq, d]
    bmm1.add_inputs({query, key}); bmm1.add_outputs({score});

    // score * kq_scale (Multiply, not Divide: the scale tensor holds kq_scale itself)
    auto scale  = logical_tensor(id++, fi, sc, ltype::strided);
    auto scaled = logical_tensor(id++, fi, s_sz, ltype::strided);
    auto smul   = op(id++, op::kind::Multiply, "scale_mul");
    smul.set_attr<std::string>(op::attr::auto_broadcast, "numpy");
    smul.add_inputs({score, scale}); smul.add_outputs({scaled});

    // row index, then row + seq_len_kv - seq_len_q == the last column each row may attend to
    auto row_idx = logical_tensor(id++, si, s_sz, ltype::strided);
    auto gen_row = op(id++, op::kind::GenIndex, "gen_index_row");
    gen_row.set_attr<int64_t>(op::attr::axis, -2);
    gen_row.add_inputs({scaled}); gen_row.add_outputs({row_idx});

    auto kv_len  = logical_tensor(id++, si, 0, ltype::strided, prop::host_scalar);
    auto row_add = logical_tensor(id++, si, s_sz, ltype::strided);
    auto madd    = op(id++, op::kind::Add, "mask_add");
    madd.set_attr<std::string>(op::attr::auto_broadcast, "numpy");
    madd.add_inputs({row_idx, kv_len}); madd.add_outputs({row_add});

    auto q_len    = logical_tensor(id++, si, 0, ltype::strided, prop::host_scalar);
    auto mask_sub_out = logical_tensor(id++, si, s_sz, ltype::strided);
    auto msub     = op(id++, op::kind::Subtract, "mask_sub");
    msub.set_attr<std::string>(op::attr::auto_broadcast, "numpy");
    msub.add_inputs({row_add, q_len}); msub.add_outputs({mask_sub_out});

    auto col_idx = logical_tensor(id++, si, s_sz, ltype::strided);
    auto gen_col = op(id++, op::kind::GenIndex, "gen_index_col");
    gen_col.set_attr<int64_t>(op::attr::axis, -1);
    gen_col.add_inputs({scaled}); gen_col.add_outputs({col_idx});

    auto mask_cond = logical_tensor(id++, bl, s_sz, ltype::strided);
    auto mge       = op(id++, op::kind::GreaterEqual, "mask_ge");
    mge.set_attr<std::string>(op::attr::auto_broadcast, "numpy");
    mge.add_inputs({mask_sub_out, col_idx}); mge.add_outputs({mask_cond});

    auto neg_inf   = logical_tensor(id++, fi, sc, ltype::strided);
    auto masked    = logical_tensor(id++, fi, s_sz, ltype::strided);
    auto mselect   = op(id++, op::kind::Select, "mask_select");
    mselect.set_attr<std::string>(op::attr::auto_broadcast, "numpy");
    mselect.add_inputs({mask_cond, scaled, neg_inf}); mselect.add_outputs({masked});

    auto probs  = logical_tensor(id++, t, s_sz, ltype::strided);
    auto smax   = op(id++, op::kind::SoftMax, "softmax");
    smax.set_attr<int64_t>(op::attr::axis, -1);
    smax.set_attr<std::string>(op::attr::mode, "inf_as_zero");
    smax.add_inputs({masked}); smax.add_outputs({probs});

    auto value  = logical_tensor(id++, t, kv_sz, v_st);
    // f16 output is REQUIRED to hit sdp_primitive_kernel_t; see build_sdpa above.
    auto output = logical_tensor(id++, t, o_sz, ltype::strided);
    auto bmm2   = op(id++, op::kind::MatMul, "bmm2");
    bmm2.add_inputs({probs, value}); bmm2.add_outputs({output});

    dnnl::graph::graph g(eng.get_kind());
    for (auto o : {bmm1, smul, gen_row, madd, msub, gen_col, mge, mselect, smax, bmm2}) {
        g.add_op(o);
    }
    g.finalize();

    auto parts = g.get_partitions();
    GGML_LOG_INFO("%s: implicit causal SDPA graph (Hkv=%d rep=%d q=%d seq=%d d=%d) -> %zu partition(s)\n",
                  __func__, Hkv, rep, q, seq, d, parts.size());
    if (parts.size() != 1 || !parts[0].is_supported()) {
        return E;   // ok stays false -> caller falls back to the explicit-mask graph
    }
    E.ins      = parts[0].get_input_ports();
    E.out      = parts[0].get_output_ports()[0];
    E.cp       = parts[0].compile(E.ins, {E.out}, eng);
    E.out      = E.cp.query_logical_tensor(E.out.get_id());
    E.id_q     = query.get_id(); E.id_k = key.get_id(); E.id_v = value.get_id();
    E.id_scale = scale.get_id();
    E.id_kv_len = kv_len.get_id(); E.id_q_len = q_len.get_id(); E.id_neg_inf = neg_inf.get_id();
    E.id_mask   = (size_t) -1;   // no mask input on this path
    E.ok       = true;
    return E;
}
catch (const std::exception & e) {
    GGML_LOG_WARN("%s: oneDNN implicit causal SDPA build failed (%s); using the explicit-mask graph\n",
                  __func__, e.what());
    return {};
}

void ggml_sycl_flash_attn_ext_onednn(ggml_backend_sycl_context & ctx, ggml_tensor * dst) try {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int64_t d   = K->ne[0];   // head_dim
    const int64_t seq = K->ne[1];   // n_kv
    const int64_t Hkv = K->ne[2];   // n_head_kv
    const int64_t H   = Q->ne[2];   // n_head
    const int64_t q   = Q->ne[1];   // n_tok
    const int64_t mb  = Q->ne[3];   // batch (== 1, gated)

    float kq_scale = 1.0f;
    memcpy(&kq_scale, (const float *) dst->op_params + 0, sizeof(float));

    dpct::queue_ptr stream = ctx.stream();
    dnnl::engine    eng    = ctx.engine_dnnl(stream);
    dnnl::stream    strm   = ctx.stream_dnnl(stream);

    const ggml_sycl_fattn_extra extra = ggml_sycl_fattn_get_extra(dst);

    // Q: always f32 -- copy to dense f16.
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Qf_pool;
    sycl::half * Qf_ptr = (sycl::half *) extra.Q_buffer_ptr;
    if (!Qf_ptr) {
        Qf_pool.emplace(ctx.pool(), (size_t) H * q * d);
        Qf_ptr = Qf_pool->get();
    }
    cont_to_f16_sycl<float>((const char *) Q->data, Qf_ptr, d, q, H, mb, Q->nb[1], Q->nb[2], Q->nb[3], stream);

    // Implicit causal: prove (once per graph, then cached for the remaining layers) that the mask is
    // exactly oneDNN's bottom_right causal pattern. `seq_eff` is the unmasked sequence length, so K/V
    // are sliced to it and the graph derives the mask from the row/column indices.
    int64_t seq_eff       = seq;
    bool    implicit_causal = false;
    if (ggml_sycl_fa_onednn_implicit_causal() && mask != nullptr && !g_ggml_sycl_enable_graph) {
        float max_bias = 0.0f, logit_softcap = 0.0f;
        memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
        memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
        const bool pre = mask->type == GGML_TYPE_F16 && ggml_is_contiguous(mask) &&
                         mask->ne[2] == 1 && mask->ne[3] == 1 &&
                         mask->ne[0] == seq && mask->ne[1] == q &&
                         max_bias == 0.0f && logit_softcap == 0.0f && dst->src[4] == nullptr &&
                         q >= 2 && seq >= q;
        if (pre) {
            const fa_causal_mask mc = fa_causal_mask_cached(ctx, mask, q, seq, stream);
            if (mc.causal) {
                seq_eff         = mc.valid_kv;
                implicit_causal = true;
            }
        }
    }

    // Which KV layout the graph will see, decided before the graph is built so a refused implicit
    // causal graph can still fall back to the explicit one with the full KV.
    auto elem_strides = [](const ggml_tensor * t) {
        const int64_t s1 = (int64_t) (t->nb[1] / t->nb[0]);
        const int64_t s2 = (int64_t) (t->nb[2] / t->nb[0]);
        const int64_t s3 = (int64_t) (t->nb[3] / t->nb[0]);
        // dims are {mb=1, Hkv, rep=1, seq, d}; the size-1 dims at 0 and 2 never advance an address.
        return std::array<int64_t, 5>{ s3, s2, s2, s1, 1 };
    };
    const bool kv_bind = ggml_sycl_fattn_onednn_binds_kv(K, V);

    // K/V: bind the f16 cache in place. llama.cpp permutes it to [token][head][dim], so its head
    // plane is strided rather than dense, which is what an explicit stride vector expresses.
    // Quantized and f32 KV still stage a dense copy -- the layout the k_str/v_str defaults describe.
    sycl::half * K_ptr = nullptr;
    sycl::half * V_ptr = nullptr;
    std::array<int64_t, 5> k_str, v_str;
    auto default_strides = [&](int64_t n_kv) {
        return std::array<int64_t, 5>{ Hkv * n_kv * d, n_kv * d, n_kv * d, d, 1 };
    };
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Kf_pool;
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Vf_pool;
    // Helper: hand out reserved space, or fall back to the pool.
    auto stage_k = [&](size_t n) { if (extra.K_buffer_ptr) { return (sycl::half *) extra.K_buffer_ptr; }
                                  Kf_pool.emplace(ctx.pool(), n); return Kf_pool->get(); };
    auto stage_v = [&](size_t n) { if (extra.V_buffer_ptr) { return (sycl::half *) extra.V_buffer_ptr; }
                                  Vf_pool.emplace(ctx.pool(), n); return Vf_pool->get(); };

    k_str = kv_bind ? elem_strides(K) : default_strides(seq_eff);
    v_str = kv_bind ? elem_strides(V) : default_strides(seq_eff);

    // compile once per (device, shape, KV strides), reuse across layers/calls. Stride 2 always
    // repeats stride 1 and stride 4 is always 1, so the key covers every entry that can differ.
    static std::unordered_map<std::string, sdpa_partition> cache;
    static std::unordered_map<std::string, sdpa_partition> causal_cache;
    char keyb[256];
    auto make_key = [&](int64_t n_kv) {
        snprintf(keyb, sizeof(keyb), "%d:%lld:%lld:%lld:%lld:%lld:%lld:%lld:%lld:%lld:%lld:%lld", ggml_sycl_get_device(),
                 (long long) H, (long long) Hkv, (long long) q, (long long) n_kv, (long long) d,
                 (long long) k_str[0], (long long) k_str[1], (long long) k_str[3],
                 (long long) v_str[0], (long long) v_str[1], (long long) v_str[3]);
    };
    sdpa_partition * Ep = nullptr;
    if (implicit_causal) {
        make_key(seq_eff);
        auto cit = causal_cache.find(keyb);
        if (cit == causal_cache.end()) {
            if (causal_cache.size() >= 64) {
                causal_cache.clear();
            }
            cit = causal_cache.emplace(keyb, build_sdpa_causal(eng, (int) H, (int) Hkv, (int) q,
                                                               (int) seq_eff, (int) d,
                                                               k_str, v_str)).first;
        }
        if (cit->second.ok) {
            Ep = &cit->second;
        } else {
            // oneDNN did not fuse the implicit causal graph: use the explicit-mask graph, which needs
            // the whole KV, so undo the slicing before anything is staged.
            implicit_causal = false;
            seq_eff         = seq;
            k_str = kv_bind ? elem_strides(K) : default_strides(seq_eff);
            v_str = kv_bind ? elem_strides(V) : default_strides(seq_eff);
        }
    }
    if (Ep == nullptr) {
        make_key(seq_eff);
        auto it = cache.find(keyb);
        if (it == cache.end()) {
            it = cache.emplace(keyb, build_sdpa(eng, (int) H, (int) Hkv, (int) q, (int) seq_eff, (int) d,
                                                k_str, v_str)).first;
        }
        Ep = &it->second;
    }

    if (kv_bind) {
        K_ptr = (sycl::half *) K->data;
        V_ptr = (sycl::half *) V->data;
    } else if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
        K_ptr = stage_k((size_t) Hkv * seq_eff * d);
        V_ptr = stage_v((size_t) Hkv * seq_eff * d);
        cont_to_f16_sycl<sycl::half>((const char *) K->data, K_ptr, d, seq_eff, Hkv, mb, K->nb[1], K->nb[2], K->nb[3], stream);
        cont_to_f16_sycl<sycl::half>((const char *) V->data, V_ptr, d, seq_eff, Hkv, mb, V->nb[1], V->nb[2], V->nb[3], stream);
    } else if (ggml_is_quantized(K->type)) {
        // Quantized K/V: dequant to dense F16 using pool, same lifetime as F16 path.
        // Only `seq_eff` rows are dequantized when the causal mask proves the tail is masked out.
        K_ptr = stage_k((size_t) Hkv * seq_eff * d);
        {
            const char * K_data = (const char *)K->data;
            const bool k_non_dense = ((int64_t)K->ne[1] * K->nb[1] != K->nb[2]) && K->ne[2] > 1;
            const bool k_gemma = k_non_dense &&
                ((int64_t)K->nb[2] < (int64_t)K->ne[1] * (int64_t)K->nb[1]);
            if (seq_eff == seq && ggml_is_contiguously_allocated(K) && !k_non_dense) {
                to_fp16_sycl_t to_fp16 = ggml_get_to_fp16_sycl(K->type, dst);
                to_fp16(K_data, K_ptr, ggml_nelements(K), stream);
            } else {
                const size_t bs = ggml_blck_size(K->type);
                const size_t ts = ggml_type_size(K->type);
                to_fp16_nc_sycl_t to_fp16 = ggml_get_to_fp16_nc_sycl(K->type);
                int64_t s01, s02, s03;
                if (k_gemma) {
                    const int64_t blk_per_row = (int64_t)K->ne[0] / bs;
                    s01 = (int64_t)Hkv * blk_per_row;
                    s02 = blk_per_row;
                    s03 = (int64_t)K->ne[1] * s01;
                } else {
                    s01 = (int64_t)K->nb[1] / ts;
                    s02 = (int64_t)K->nb[2] / ts;
                    s03 = (int64_t)K->nb[3] / ts;
                }
                to_fp16(K_data, K_ptr,
                        K->ne[0], seq_eff, K->ne[2], K->ne[3],
                        s01, s02, s03, stream);
            }
        }
        // Quantized V: always dequant separately. Even when K and V share
        // the same underlying allocation (V is a view of K with the same
        // data pointer), their logical values differ because the quantized
        // elements at different positions/offsets represent different K/V
        // data. Master's F16 path also never aliases K and V.
        V_ptr = stage_v((size_t) Hkv * seq_eff * d);
        {
            const char * V_data = (const char *)V->data;
            const bool v_non_dense = ((int64_t)V->ne[1] * V->nb[1] != V->nb[2]) && V->ne[2] > 1;
            const bool v_gemma = v_non_dense &&
                ((int64_t)V->nb[2] < (int64_t)V->ne[1] * (int64_t)V->nb[1]);
            if (seq_eff == seq && ggml_is_contiguously_allocated(V) && !v_non_dense) {
                to_fp16_sycl_t to_fp16 = ggml_get_to_fp16_sycl(V->type, dst);
                to_fp16(V_data, V_ptr, ggml_nelements(V), stream);
            } else {
                const size_t bs = ggml_blck_size(V->type);
                const size_t ts = ggml_type_size(V->type);
                to_fp16_nc_sycl_t to_fp16 = ggml_get_to_fp16_nc_sycl(V->type);
                int64_t s01, s02, s03;
                if (v_gemma) {
                    const int64_t blk_per_row = (int64_t)V->ne[0] / bs;
                    s01 = (int64_t)V->ne[2] * blk_per_row;
                    s02 = blk_per_row;
                    s03 = (int64_t)V->ne[1] * s01;
                } else {
                    s01 = (int64_t)V->nb[1] / ts;
                    s02 = (int64_t)V->nb[2] / ts;
                    s03 = (int64_t)V->nb[3] / ts;
                }
                to_fp16(V_data, V_ptr,
                        V->ne[0], seq_eff, V->ne[2], V->ne[3],
                        s01, s02, s03, stream);
            }
        }
    } else {
        // F32: strided copy to dense F16 via cont_to_f16_sycl<float>.
        K_ptr = stage_k((size_t) Hkv * seq_eff * d);
        cont_to_f16_sycl<float>((const char *) K->data, K_ptr, K->ne[0], seq_eff, K->ne[2], K->ne[3],
                                K->nb[1], K->nb[2], K->nb[3], stream);
        V_ptr = stage_v((size_t) Hkv * seq_eff * d);
        cont_to_f16_sycl<float>((const char *) V->data, V_ptr, V->ne[0], seq_eff, V->ne[2], V->ne[3],
                                V->nb[1], V->nb[2], V->nb[3], stream);
    }

    // divide-by-(1/scale) reproduces ggml's score *= kq_scale on the proven probe graph.
    //
    // The scale must not be uploaded with an async memcpy from a stack local: on the in-order
    // queue that copy waits behind the K/V staging kernels, and once those take long enough
    // (n_kv >= ~26k on B70) the host frame is recycled before the copy runs, feeding the SDPA a
    // garbage scale (output collapses to a repeated token). Write the scalar from a kernel
    // instead -- the value is captured into the command, so no host memory has to outlive the
    // call, and the enqueue stays async.
    sycl::half * scale_dev = nullptr;
    std::optional<ggml_sycl_pool_alloc<sycl::half>> scbuf;
    // Implicit causal graph inputs: kq_scale (Multiply) and -inf (Select) as f32 device scalars, and
    // the two sequence lengths as oneDNN host scalars (read on the host inside execute()).
    std::optional<ggml_sycl_pool_alloc<float>> scf_pool;
    float * scf_dev = nullptr;
    int32_t kv_len_h = (int32_t) seq_eff, q_len_h = (int32_t) q;
    if (!implicit_causal) {
        const sycl::half scale_h = (sycl::half) (1.0f / kq_scale);
        scale_dev = (sycl::half *) extra.scale_buffer_ptr;
        if (!scale_dev) {
            scbuf.emplace(ctx.pool(), 1);
            scale_dev = scbuf->get();
        }
        stream->single_task([=]() { *scale_dev = scale_h; });
    } else {
        scf_pool.emplace(ctx.pool(), 2);
        scf_dev = scf_pool->get();
        const float kq = kq_scale, ninf = -std::numeric_limits<float>::infinity();
        stream->single_task([=]() { scf_dev[0] = kq; scf_dev[1] = ninf; });
    }

    // f16 contiguous SDPA out [mb,H,q,d]
    std::optional<ggml_sycl_pool_alloc<sycl::half>> outf_pool;
    sycl::half * outf_ptr = (sycl::half *) extra.out_buffer_ptr;
    if (!outf_ptr) {
        outf_pool.emplace(ctx.pool(), (size_t) H * q * d);
        outf_ptr = outf_pool->get();
    }

    sdpa_partition & E = *Ep;
    if (!E.ok) {
        // oneDNN can decline a shape or a stride set that _supported() never sees; the build warns per key.
        ggml_sycl_flash_attn_ext_tile(ctx, dst);
        return;
    }

    auto id2ptr = [&](size_t r) -> void * {
        if (r == E.id_q)       return Qf_ptr;
        if (r == E.id_k)       return K_ptr;
        if (r == E.id_v)       return V_ptr;
        if (r == E.id_scale)   return implicit_causal ? (void *) scf_dev : (void *) scale_dev;
        if (r == E.id_kv_len)  return (void *) &kv_len_h;
        if (r == E.id_q_len)   return (void *) &q_len_h;
        if (r == E.id_neg_inf) return (void *) (scf_dev + 1);
        if (r == E.id_mask)    return (void *) mask->data;
        return nullptr;
    };
    std::vector<tensor> ti;
    ti.reserve(E.ins.size());
    for (auto & lt : E.ins) {
        void * p = id2ptr(lt.get_id());
        if (implicit_causal && lt.get_property_type() == logical_tensor::property_type::host_scalar) {
            ti.emplace_back(tensor::make_scalar_tensor(lt, p));
        } else {
            ti.emplace_back(lt, eng, p);
        }
    }
    tensor to(E.out, eng, outf_ptr);
    E.cp.execute(strm, ti, {to});

    permute_sdpa_out_sycl(outf_ptr, (float *) dst->data, mb, H, q, d, stream);
    // Single device needs no sync: the dnnl stream wraps this same in-order queue, so the SDPA
    // serializes with the staging kernels before it and the permute/pool reuse after it. The
    // garbage output formerly blamed on the missing sync here was the scale use-after-return
    // fixed above. Keep the conservative wait for multi-GPU, where other devices' streams can
    // race the pool:
    if (ggml_sycl_info().device_count > 1) {
        stream->wait_and_throw();
    }
}
catch (const std::exception & e) {
    // any oneDNN/SYCL failure is non-fatal: fall back to the existing kernel (strictly additive).
    GGML_LOG_WARN("%s: oneDNN SDPA failed (%s); falling back to TILE kernel\n", __func__, e.what());
    ggml_sycl_flash_attn_ext_tile(ctx, dst);
}

#endif // GGML_SYCL_DNNL
