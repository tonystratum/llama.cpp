#include "common.h"

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];
constant bool  FC_gated_delta_net_rep  [[function_constant(FC_GATED_DELTA_NET + 3)]];

#if 1
template<short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = tgpig.x*NSG + ty; // row within S_v

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    // input state layout [S_v, S_v, H, n_seqs] (s0 only): per-seq stride is H*D.
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_in_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;
    device const float * s_ptr = (device const float *) (s) + state_in_base;

    float ls[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K, only slots 0..n_tokens-1 are written; older slots are caller-owned.

    // output state base offset: after attention scores
    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    // output state per-slot size: S_v * S_v * H * n_seqs
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    // per-(seq,head) offset within a slot
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + attn_size;
    const uint slot_stride = fused ? (uint)args.nb_out : state_size_per_snap;

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];

        device const char * pk_ptr  = pk  + i23*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + i23*args.nb73 + i21*args.nb71;
        device const char * pgb_ptr = pgb + i23*args.nb83 + i21*args.nb81;

        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[i20];
            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);

            // same update as below, without the attention output
            float s_k = 0.0f;

            if (G == 1) {
                const float g_exp = exp(g_t[0]);

                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= g_exp;

                    s_k += ls[j]*k_t[is];
                }
            } else {
                // KDA
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= exp(g_t[is]);

                    s_k += ls[j]*k_t[is];
                }
            }

            s_k = simd_sum(s_k);

            const float d = (v_t - s_k)*beta_t;

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] += k_t[is]*d;
            }
        }

        if (args.keep) {
            device float * dst_state = (device float *)state_out + state_out_base;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                dst_state[is] = ls[j];
            }
        }
    }

    for (short t = 0; t < args.ne22; t++) {
        float s_k = 0.0f;

        if (G == 1) {
            const float g_exp = exp(g_ptr[0]);

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= g_exp;

                s_k += ls[j]*k_ptr[is];
            }
        } else {
            // KDA
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= exp(g_ptr[is]);

                s_k += ls[j]*k_ptr[is];
            }
        }

        s_k = simd_sum(s_k);

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        float y = 0.0f;

        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            ls[j] += k_ptr[is]*d;

            y += ls[j]*q_ptr[is];
        }

        y = simd_sum(y);

        if (tx == 0) {
            dst_attn[t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                device float * dst_state = (device float *)state_out + (uint)target_slot * slot_stride + state_out_base;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    dst_state[is] = ls[j];
                }
            }
        }
    }

    // replay with keep: the state output is the state after the replay
    if (K == 1 && !(FC_gated_delta_net_rep && args.keep)) {
        device float * dst_state = (device float *)state_out + state_out_base;
        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            dst_state[is] = ls[j];
        }
    }

#undef S_v
#undef G
#undef K
}

typedef decltype(kernel_gated_delta_net_impl<4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4>;

#else
// a simplified version of the above
// no performance improvement, so keep the above version for now

template<typename T, short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B
    const uint i21 = tgpig.y; // H
    const uint i20 = tgpig.x*NSG + ty;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    device const float * s_ptr = (device const float *) (s) + (i23*args.ne21 + i21)*S_v*S_v + i20;

    float lsf[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        lsf[j] = s_ptr[is*S_v];
    }

    thread T * ls = (thread T *) (lsf);

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr  = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr  = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    for (short t = 0; t < args.ne22; t++) {
        device const T * qt_ptr = (device const T *) (q_ptr);
        device const T * kt_ptr = (device const T *) (k_ptr);
        device const T * gt_ptr = (device const T *) (g_ptr);

        if (G == 1) {
            *ls *= exp(g_ptr[0]);
        } else {
            // KDA
            *ls *= exp(gt_ptr[tx]);
        }

        const float s_k = simd_sum(dot(*ls, kt_ptr[tx]));

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        *ls += kt_ptr[tx]*d;

        const float y = simd_sum(dot(*ls, qt_ptr[tx]));

        if (tx == 0) {
            *dst_attn = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        dst_attn += args.ne21*S_v;
    }

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + args.ne23*args.ne22*args.ne21*S_v;
    const uint slot_stride = fused ? (uint)args.nb_out : S_v*S_v;

    device float * dst_state  = (device float *)state_out + (i23*args.ne21 + i21)*slot_stride + i20;
    device T     * dstt_state = (device T     *) (dst_state);

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        dst_state[is*S_v] = lsf[j];
    }

#undef S_v
#undef G
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;
#endif

// long inputs: run 8 tokens at a time with matrix multiplications instead of one by one
//
// per head, with the state M (rows: value dims, columns: key dims), the decays g and the tokens t of a block:
//   s_t = g_t*M_t-1*k_t, d_t = b_t*(v_t - s_t), M_t = g_t*M_t-1 + d_t*k_t^T, y_t = scale*M_t*q_t
// with c_ut = g_u+1*...*g_t and G_t = g_0*...*g_t, unrolled from the state M at the start of the block:
//   d_t = b_t*(v_t - G_t*M*k_t - sum_u<t c_ut*(k_u.k_t)*d_u)  ->  D = (V - M*K^T*diag(G))*P
//   y_t = scale*(G_t*M*q_t + sum_u<=t c_ut*(k_u.q_t)*d_u)     ->  Y = M*Q^T*diag(scale*G) + D*W
//   M'  = G_7*M + D*diag(c_u7)*K
// P and W do not depend on the rows of the state, so the first kernel computes them once per head
// both kernels run one sequence

struct gdn_blk {
    float p [64]; // P
    float pg[64]; // -diag(G)*P
    float w [64]; // W (scaled)
    float gs[64]; // diag(scale*G)
    float e [64]; // diag(c_u7)
    float g [64]; // diag(G_7)
};

kernel void kernel_gated_delta_net_blk_coef(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const float * q,
        device const float * k,
        device const float * g,
        device const float * b,
        device     gdn_blk * coef,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        threadgroup  float * shmem[[threadgroup(0)]]) {
    const int ib  = tgpig.x; // block of 8 tokens
    const int i21 = tgpig.y; // head

    const int S_v = args.ne20;

    device const float * q_ptr = q + (i21%args.ne01)*(args.nb01/4) + ib*8*args.ns02;
    device const float * k_ptr = k + (i21%args.ne11)*(args.nb11/4) + ib*8*args.ns12;

    const int i0 = ib*8*args.ne21 + i21;

    simdgroup_float8x8 mkk = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 mkq = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (short i = 0; i < S_v; i += 8) {
        simdgroup_float8x8 mk, mkt, mqt;

        simdgroup_load(mk,  k_ptr + i, args.ns12);
        simdgroup_load(mkt, k_ptr + i, args.ns12, 0, true);
        simdgroup_load(mqt, q_ptr + i, args.ns02, 0, true);

        simdgroup_multiply_accumulate(mkk, mk, mkt, mkk);
        simdgroup_multiply_accumulate(mkq, mk, mqt, mkq);
    }

    threadgroup float * kk = shmem;      // kk[8*u + t] = k_u.k_t
    threadgroup float * kq = shmem + 64;

    simdgroup_store(mkk, kk, 8);
    simdgroup_store(mkq, kq, 8);

    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg >= 8) {
        return;
    }

    // each thread computes one row u of all matrices
    const short u = tiisg;

    const float scale = 1.0f/sqrt((float) S_v);

    float ge[8]; // decays
    float be[8];

    for (short t = 0; t < 8; ++t) {
        ge[t] = exp(g[i0 + t*args.ne21]);
        be[t] =     b[i0 + t*args.ne21];
    }

    float G = 1.0f; // G_u
    for (short t = 0; t <= u; ++t) {
        G *= ge[t];
    }

    float c7 = 1.0f; // c_u7
    for (short t = u + 1; t < 8; ++t) {
        c7 *= ge[t];
    }

    device gdn_blk & r = coef[i21*(args.ne22/8) + ib];

    // row u of X = (I + N)^-1, where N_st = c_st*(k_s.k_t)*b_t for s < t
    float x[8];

    float c = 1.0f; // c_ut
    for (short t = 0; t < 8; ++t) {
        x[t] = t == u ? 1.0f : 0.0f;

        if (t > u) {
            c *= ge[t];

            float sum = 0.0f;
            float cs  = 1.0f; // c_st
            for (short s = t - 1; s >= u; --s) {
                cs  *= ge[s + 1];
                sum += x[s]*cs*kk[8*s + t];
            }
            x[t] = -sum*be[t];
        }

        const float p = be[u]*x[t];

        r.p [8*u + t] = p;
        r.pg[8*u + t] = -G*p;
        r.w [8*u + t] = t >= u ? scale*c*kq[8*u + t] : 0.0f;
        r.gs[8*u + t] = t == u ? scale*G : 0.0f;
        r.e [8*u + t] = t == u ? c7      : 0.0f;
        r.g [8*u + t] = t == u ? G*c7    : 0.0f;
    }
}

template<short S_v>
kernel void kernel_gated_delta_net_blk_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const float   * q,
        device const float   * k,
        device const float   * v,
        device const gdn_blk * coef,
        device const float   * s,
        device       float   * dst,
        device       float   * dst_state,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NM  = S_v/8;
    constexpr short NSG = 4; // simdgroups per threadgroup !! sync with the dispatch !!

    const int i20 = (tgpig.x*NSG + sgitg)*8; // first of 8 rows of the state
    const int i21 = tgpig.y;   // head

    const int is = (i21*S_v + i20)*S_v;

    const int n_blk = args.ne22/8;

    device const float * q_ptr = q + (i21%args.ne01)*(args.nb01/4);
    device const float * k_ptr = k + (i21%args.ne11)*(args.nb11/4);
    device const float * v_ptr = v + i21*(args.nb21/4) + i20;

    device float * y_ptr = dst + i21*S_v + i20;

    coef += i21*n_blk;

    // K and Q of a block, reading them from device memory for every multiplication is slow
    threadgroup float4 sk4[2*S_v];
    threadgroup float4 sq4[2*S_v];

    threadgroup float * sk = (threadgroup float *) sk4;
    threadgroup float * sq = (threadgroup float *) sq4;

    simdgroup_float8x8 ms[NM]; // the state is gs*ms, scaling the matrices in every block is slow
    float gs = 1.0f;

    FOR_UNROLL (short j = 0; j < NM; ++j) {
        simdgroup_load(ms[j], s + is + 8*j, S_v);
    }

    for (int ib = 0; ib < n_blk; ++ib) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg < S_v/4) {
            FOR_UNROLL (short t = sgitg; t < 8; t += NSG) {
                sk4[t*(S_v/4) + tiisg] = ((device const float4 *) (k_ptr + t*args.ns12))[tiisg];
                sq4[t*(S_v/4) + tiisg] = ((device const float4 *) (q_ptr + t*args.ns02))[tiisg];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 mx, my;

        simdgroup_float8x8 ma = make_filled_simdgroup_matrix<float, 8>(0.0f); // M*K^T
        simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8>(0.0f); // M*Q^T

        FOR_UNROLL (short j = 0; j < NM; ++j) {
            simdgroup_load(mx, sk + 8*j, S_v, 0, true);
            simdgroup_load(my, sq + 8*j, S_v, 0, true);

            simdgroup_multiply_accumulate(ma, ms[j], mx, ma);
            simdgroup_multiply_accumulate(mc, ms[j], my, mc);
        }

        simdgroup_float8x8 md;

        simdgroup_multiply(ma, ma, simdgroup_float8x8(gs));
        simdgroup_multiply(mc, mc, simdgroup_float8x8(gs));

        simdgroup_load(mx, v_ptr, args.ns22, 0, true);
        simdgroup_load(my, coef->p, 8);
        simdgroup_multiply(md, mx, my);

        simdgroup_load(my, coef->pg, 8);
        simdgroup_multiply_accumulate(md, ma, my, md);

        simdgroup_load(my, coef->gs, 8);
        simdgroup_multiply(mx, mc, my);

        simdgroup_load(my, coef->w, 8);
        simdgroup_multiply_accumulate(mx, md, my, mx);

        simdgroup_store(mx, y_ptr, args.ne21*S_v, 0, true);

        simdgroup_load(my, coef->e, 8);
        simdgroup_multiply(md, md, my);

        gs *= coef->g[0];

        // fold a small scale into the matrices, 1/gs must stay finite
        if (gs < 1e-10f) {
            FOR_UNROLL (short j = 0; j < NM; ++j) {
                simdgroup_multiply(ms[j], ms[j], simdgroup_float8x8(gs));
            }
            gs = 1.0f;
        }

        simdgroup_multiply(md, md, simdgroup_float8x8(1.0f/gs));

        FOR_UNROLL (short j = 0; j < NM; ++j) {
            simdgroup_load(mx, sk + 8*j, S_v);

            simdgroup_multiply_accumulate(ms[j], md, mx, ms[j]);
        }

        q_ptr += 8*args.ns02;
        k_ptr += 8*args.ns12;
        v_ptr += 8*args.ns22;
        y_ptr += 8*args.ne21*S_v;

        coef++;
    }

    FOR_UNROLL (short j = 0; j < NM; ++j) {
        simdgroup_multiply(ms[j], ms[j], simdgroup_float8x8(gs));
        simdgroup_store(ms[j], dst_state + is + 8*j, S_v);
    }
}

typedef decltype(kernel_gated_delta_net_blk_impl<128>) kernel_gated_delta_net_blk_t;

template [[host_name("kernel_gated_delta_net_blk_64")]]  kernel kernel_gated_delta_net_blk_t kernel_gated_delta_net_blk_impl<64>;
template [[host_name("kernel_gated_delta_net_blk_128")]] kernel kernel_gated_delta_net_blk_t kernel_gated_delta_net_blk_impl<128>;
