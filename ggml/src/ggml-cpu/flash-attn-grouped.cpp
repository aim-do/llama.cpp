#include "ops.h"
#include "common.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "simd-gemm.h"
#include "ggml.h"
#include "vec.h"

#include <algorithm>
#include <cmath>
#include <cstring>

extern "C" void ggml_compute_forward_flash_attn_ext_grouped_chunk(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const int64_t ik2,
        const int64_t ic_start,
        const int64_t ic_end,
        float * partials,
        const int64_t partial_stride) {

    const ggml_tensor * q         = dst->src[0];
    const ggml_tensor * k         = dst->src[1];
    const ggml_tensor * v         = dst->src[2];
    const ggml_tensor * mask      = dst->src[3];
    const ggml_tensor * sinks     = dst->src[4];
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];

    const int64_t DK   = k->ne[0];
    const int64_t DV   = v->ne[0];
    const int64_t N    = q->ne[1];
    const int64_t neq2 = q->ne[2];
    const int64_t nek2 = k->ne[2];
    const int64_t rk2  = neq2 / nek2;
    const ggml_type kv_type = k->type;

    const size_t nbq1 = q->nb[1];
    const size_t nbq2 = q->nb[2];
    const size_t nbk1 = k->nb[1];
    const size_t nbk2 = k->nb[2];
    const size_t nbv1 = v->nb[1];
    const size_t nbv2 = v->nb[2];

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = (uint32_t) neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));
    const float    m0          = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float    m1          = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);
    const int64_t  n_bins      = bias ? bias->ne[0] : 0;

    static constexpr int Q_TILE_SZ  = (int) ggml_fa_tile_config::Q;
    static constexpr int KV_TILE_SZ = (int) ggml_fa_tile_config::KV;

    const int     ith   = params->ith;
    float *       base  = (float *) params->wdata + (int64_t) ith * ggml_fa_grouped_per_thread_floats(DK, DV);
    float *       Q_f32 = base;
    float *       KQ    = Q_f32  + (int64_t) Q_TILE_SZ * DK;
    float *       mask32 = KQ    + (int64_t) Q_TILE_SZ * KV_TILE_SZ;
    float *       VKQ32 = mask32 + (int64_t) Q_TILE_SZ * KV_TILE_SZ;
    float *       V32   = VKQ32  + (int64_t) Q_TILE_SZ * DV;
    float *       K_f32 = V32    + (int64_t) KV_TILE_SZ * DV;
    float *       K_tmp = K_f32  + (int64_t) KV_TILE_SZ * DK;

    const int64_t n_grp = rk2 * N;
    const bool    simple_shared_mask = (mask != nullptr && bias == nullptr && max_bias == 0.0f && mask->ne[2] == 1);

    for (int64_t q0 = 0; q0 < n_grp; q0 += Q_TILE_SZ) {
        const int q_cnt = (int) std::min((int64_t) Q_TILE_SZ, n_grp - q0);

        float               M[Q_TILE_SZ];
        float               S[Q_TILE_SZ];
        float               slope[Q_TILE_SZ];
        int64_t             iq1_arr[Q_TILE_SZ];
        int64_t             iq2_arr[Q_TILE_SZ];
        const ggml_fp16_t * mp_arr[Q_TILE_SZ];
        const float       * bias_arr[Q_TILE_SZ];
        const int32_t     * bins_arr[Q_TILE_SZ];

        memset(VKQ32, 0, (size_t) q_cnt * (size_t) DV * sizeof(float));

        for (int qi = 0; qi < q_cnt; ++qi) {
            const int64_t  g_idx = q0 + qi;
            const int64_t  iq2   = ik2 * rk2 + g_idx / N;
            const int64_t  iq1   = g_idx % N;
            const uint32_t h     = (uint32_t) iq2;

            M[qi]        = -INFINITY;
            S[qi]        = 0.0f;
            iq1_arr[qi]  = iq1;
            iq2_arr[qi]  = iq2;
            slope[qi]    = (max_bias > 0.0f) ? (h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1)) : 1.0f;
            mp_arr[qi]   = mask      ? (const ggml_fp16_t *)((const char *) mask->data      + (size_t) iq1*mask->nb[1]      + (size_t) (iq2%mask->ne[2])*mask->nb[2]) : nullptr;
            bias_arr[qi] = bias      ? (const float       *)((const char *) bias->data      + (size_t) iq1*bias->nb[2]      + (size_t) iq2*bias->nb[1]) : nullptr;
            bins_arr[qi] = bias_idxs ? (const int32_t     *)((const char *) bias_idxs->data + (size_t) iq1*bias_idxs->nb[1]) : nullptr;

            const float * pq = (const float *)((const char *) q->data + (size_t) iq1*nbq1 + (size_t) iq2*nbq2);
            float *       qd = Q_f32 + (size_t) qi * (size_t) DK;
            for (int64_t d = 0; d < DK; ++d) {
                qd[d] = pq[d] * scale;
            }
        }

        for (int64_t ic = ic_start; ic < ic_end; ic += KV_TILE_SZ) {
            const int kv_tile = (int) std::min((int64_t) KV_TILE_SZ, ic_end - ic);

            bool has_neg_inf = (kv_tile < KV_TILE_SZ);

            if (mask || bias) {
                bool can_skip = true;
                if (simple_shared_mask && q0 == 0) {
                    const int n_unique = (int) std::min((int64_t) q_cnt, N);
                    for (int qi = 0; qi < n_unique; ++qi) {
                        float * mrow = mask32 + (size_t) qi * (size_t) KV_TILE_SZ;
                        ggml_cpu_fp16_to_fp32(mp_arr[qi] + ic, mrow, kv_tile);
                        for (int tk = 0; tk < kv_tile; ++tk) {
                            if (mrow[tk] == -INFINITY) {
                                has_neg_inf = true;
                            } else {
                                can_skip = false;
                            }
                        }
                        for (int tk = kv_tile; tk < KV_TILE_SZ; ++tk) {
                            mrow[tk] = -INFINITY;
                        }
                    }
                    if (can_skip) {
                        continue;
                    }
                    for (int qi = n_unique; qi < q_cnt; ++qi) {
                        memcpy(mask32 + (size_t) qi * (size_t) KV_TILE_SZ,
                               mask32 + (size_t) (qi % (int) N) * (size_t) KV_TILE_SZ,
                               (size_t) KV_TILE_SZ * sizeof(float));
                    }
                } else if (simple_shared_mask) {
                    for (int qi = 0; qi < q_cnt; ++qi) {
                        float * mrow = mask32 + (size_t) qi * (size_t) KV_TILE_SZ;
                        ggml_cpu_fp16_to_fp32(mp_arr[qi] + ic, mrow, kv_tile);
                        for (int tk = 0; tk < kv_tile; ++tk) {
                            if (mrow[tk] == -INFINITY) {
                                has_neg_inf = true;
                            } else {
                                can_skip = false;
                            }
                        }
                        for (int tk = kv_tile; tk < KV_TILE_SZ; ++tk) {
                            mrow[tk] = -INFINITY;
                        }
                    }
                    if (can_skip) {
                        continue;
                    }
                } else {
                    for (int qi = 0; qi < q_cnt; ++qi) {
                        float *             mrow = mask32 + (size_t) qi * (size_t) KV_TILE_SZ;
                        const ggml_fp16_t * mp   = mp_arr[qi];
                        const float       * brow = bias_arr[qi];
                        const int32_t     * bins = bins_arr[qi];
                        const float         sl   = slope[qi];
                        for (int tk = 0; tk < kv_tile; ++tk) {
                            float mv = mp ? GGML_CPU_FP16_TO_FP32(mp[ic + tk]) : 0.0f;
                            if (brow) {
                                GGML_ASSERT(bins[ic + tk] >= 0 && bins[ic + tk] < n_bins);
                                mv += brow[bins[ic + tk]];
                            }
                            mv *= sl;
                            mrow[tk] = mv;
                            if (mv == -INFINITY) {
                                has_neg_inf = true;
                            } else {
                                can_skip = false;
                            }
                        }
                        for (int tk = kv_tile; tk < KV_TILE_SZ; ++tk) {
                            mrow[tk] = -INFINITY;
                        }
                    }
                    if (can_skip) {
                        continue;
                    }
                }
            }

            // Convert K tile once (vectorized F16->F32 in 8-key blocks) and transpose into K_f32[DK][KV_TILE_SZ]
            for (int tk0 = 0; tk0 < kv_tile; tk0 += 8) {
                const int tb = std::min(8, kv_tile - tk0);
                for (int b = 0; b < tb; ++b) {
                    const char * k_data = (const char *) k->data + (size_t) (ic + tk0 + b)*nbk1 + (size_t) ik2*nbk2;
                    if (kv_type == GGML_TYPE_F16) {
                        ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) k_data, K_tmp + (size_t) b * (size_t) DK, (int64_t) DK);
                    } else {
                        memcpy(K_tmp + (size_t) b * (size_t) DK, k_data, (size_t) DK * sizeof(float));
                    }
                }
                for (int64_t dk = 0; dk < DK; ++dk) {
                    float * dst_k = K_f32 + dk * KV_TILE_SZ + tk0;
                    for (int b = 0; b < tb; ++b) {
                        dst_k[b] = K_tmp[(size_t) b * (size_t) DK + (size_t) dk];
                    }
                }
            }
            if (kv_tile < KV_TILE_SZ) {
                for (int64_t dk = 0; dk < DK; ++dk) {
                    memset(K_f32 + dk * KV_TILE_SZ + kv_tile, 0, (size_t) (KV_TILE_SZ - kv_tile) * sizeof(float));
                }
            }

            memset(KQ, 0, (size_t) q_cnt * (size_t) KV_TILE_SZ * sizeof(float));
            simd_gemm(KQ, Q_f32, K_f32, q_cnt, (int) DK, KV_TILE_SZ);

            if (logit_softcap != 0.0f) {
                ggml_vec_tanh_f32(q_cnt * KV_TILE_SZ, KQ, KQ);
                ggml_vec_scale_f32(q_cnt * KV_TILE_SZ, KQ, logit_softcap);
            }

            if (mask || bias) {
                const int n_kq = q_cnt * KV_TILE_SZ;
                if (has_neg_inf) {
                    for (int i = 0; i < n_kq; ++i) {
                        KQ[i] = (mask32[i] == -INFINITY) ? -INFINITY : KQ[i] + mask32[i];
                    }
                } else {
                    ggml_vec_add_f32(n_kq, KQ, KQ, mask32);
                }
            } else if (kv_tile < KV_TILE_SZ) {
                for (int qi = 0; qi < q_cnt; ++qi) {
                    for (int tk = kv_tile; tk < KV_TILE_SZ; ++tk) {
                        KQ[(size_t) qi * (size_t) KV_TILE_SZ + (size_t) tk] = -INFINITY;
                    }
                }
            }

            bool any_active = false;
            for (int qi = 0; qi < q_cnt; ++qi) {
                float * kq_row = KQ + (size_t) qi * (size_t) KV_TILE_SZ;
                float   tile_max;
                ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);
                if (tile_max == -INFINITY) {
                    memset(kq_row, 0, (size_t) KV_TILE_SZ * sizeof(float));
                    continue;
                }
                any_active = true;
                const float Mold = M[qi];
                const float Mnew = fmaxf(Mold, tile_max);
                if (Mnew > Mold) {
                    const float ms = expf(Mold - Mnew);
                    ggml_vec_scale_f32((int) DV, VKQ32 + (size_t) qi * (size_t) DV, ms);
                    S[qi] *= ms;
                }
                M[qi] = Mnew;
                S[qi] += (float) ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew);
            }
            if (!any_active) {
                continue;
            }

            for (int tk = 0; tk < kv_tile; ++tk) {
                const char * v_data = (const char *) v->data + (size_t) (ic + tk)*nbv1 + (size_t) ik2*nbv2;
                if (kv_type == GGML_TYPE_F16) {
                    ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) v_data, V32 + (size_t) tk * (size_t) DV, (int64_t) DV);
                } else {
                    memcpy(V32 + (size_t) tk * (size_t) DV, v_data, (size_t) DV * sizeof(float));
                }
            }
            if (kv_tile < KV_TILE_SZ) {
                memset(V32 + (size_t) kv_tile * (size_t) DV, 0, (size_t) (KV_TILE_SZ - kv_tile) * (size_t) DV * sizeof(float));
            }
            simd_gemm(VKQ32, KQ, V32, q_cnt, KV_TILE_SZ, (int) DV);
        }

        if (sinks && ic_start == 0) {
            const float * sink_data = (const float *) sinks->data;
            for (int qi = 0; qi < q_cnt; ++qi) {
                const float s  = sink_data[iq2_arr[qi]];
                float       ms = 1.0f;
                float       vs = 1.0f;
                if (s > M[qi]) {
                    ms = expf(M[qi] - s);
                    M[qi] = s;
                    ggml_vec_scale_f32((int) DV, VKQ32 + (size_t) qi * (size_t) DV, ms);
                } else {
                    vs = expf(s - M[qi]);
                }
                S[qi] = S[qi] * ms + vs;
            }
        }

        for (int qi = 0; qi < q_cnt; ++qi) {
            const int64_t ir      = iq2_arr[qi] * N + iq1_arr[qi];
            float *       partial = partials + ir * partial_stride;
            partial[0] = M[qi];
            partial[1] = S[qi];
            memcpy(partial + 2, VKQ32 + (size_t) qi * (size_t) DV, (size_t) DV * sizeof(float));
        }
    }
}
