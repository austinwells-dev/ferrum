// ---------------------------------------------------------------- QSA (qwen4exp sparse attention)
//
// The full-attention layers of qwen4exp attend, past 2,051 positions, only to
// the blocks of `block` consecutive cells that an indexer picks, plus the
// incomplete block the query sits in (llama.cpp's `build_qsa_sel`):
//
//   raw key   k_i = index_k_proj(x_i), kept per cell (no norm, no RoPE)
//   block key K_b = rope(rmsnorm(mean of k_4b..k_4b+3) * k_norm, 4b)
//   query     q_t = rope(rmsnorm(index_q_proj(x_t)) * q_norm, t), per head
//   score     s_tb = sum over heads of relu(q_th . K_b) / sqrt(key_dim)
//
// Query t (cache position t) sees the (t+1)/block complete blocks and the
// (t+1)%block cells of its own; it attends to the `top` best-scoring blocks
// of those (all of them while there are at most `top`) and to its own cells.

struct QsaArgs {
    uint tokens;      // query rows of the forward (pool: blocks to pool)
    uint position;    // cache position of query row 0
    uint heads;       // indexer heads
    uint key_dim;     // indexer head width (128)
    uint block;       // cells per block (4)
    uint top;         // blocks a query attends to at most (512)
    uint rope_dims;
    float theta;
    int rope_delta;   // rotary position = cache position + rope_delta
    float eps;
    uint kv_rows;     // rows of the raw-key cache (locates Q8 scales)
    uint first_block; // pool: first block to pool
    uint stride;      // score/select: floats per row of the score buffer
    uint row0;        // score/select: query row of score row 0
};

template <bool Q8>
inline float kv_load1(device const half * cache, uint kv_rows, uint stride, ulong e) {
    if (Q8) {
        return float(((device const char *)cache)[e]) * float(kv_scales(cache, kv_rows, stride)[e / 32]);
    }
    return float(cache[e]);
}

// Partial NEOX RoPE of one head held in `normed` (threadgroup), element d.
inline float qsa_rope(constant QsaArgs & p, threadgroup const float * normed, uint d, float pos) {
    const float nv = normed[d];
    if (d >= p.rope_dims) return nv;
    const uint half_rot = p.rope_dims / 2;
    const uint pair = d % half_rot;
    const float angle = pos * pow(p.theta, -2.f * float(pair) / float(p.rope_dims));
    const float c = cos(angle), s = sin(angle);
    return d < half_rot ? nv * c - normed[d + half_rot] * s : normed[d - half_rot] * s + nv * c;
}

// Block keys of blocks first_block.. from the raw-key cache into `pooled`.
// grid (blocks); threads key_dim.
template <bool Q8>
void qsa_pool_impl(constant QsaArgs & p, device const half * raw, device const float * k_norm,
                   device float * pooled, uint g, ushort d, threadgroup float * scratch,
                   threadgroup float * normed) {
    const uint b = p.first_block + g;
    float x = 0.f;
    for (uint i = 0; i < p.block; i++) {
        x += kv_load1<Q8>(raw, p.kv_rows, p.key_dim, (ulong)(b * p.block + i) * p.key_dim + d);
    }
    x /= float(p.block);
    const float ss = block_sum(x * x, scratch, d, p.key_dim);
    normed[d] = x * rsqrt(ss / float(p.key_dim) + p.eps) * k_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pooled[(ulong)b * p.key_dim + d] = qsa_rope(p, normed, d, float(int(b * p.block) + p.rope_delta));
}
kernel void h_qsa_pool(constant QsaArgs & p [[buffer(3)]], device const half * raw [[buffer(0)]],
                       device const float * k_norm [[buffer(1)]], device float * pooled [[buffer(2)]],
                       uint g [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    threadgroup float normed[256];
    qsa_pool_impl<false>(p, raw, k_norm, pooled, g, d, scratch, normed);
}
kernel void h_qsa_pool_q8(constant QsaArgs & p [[buffer(3)]], device const half * raw [[buffer(0)]],
                          device const float * k_norm [[buffer(1)]], device float * pooled [[buffer(2)]],
                          uint g [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    threadgroup float normed[256];
    qsa_pool_impl<true>(p, raw, k_norm, pooled, g, d, scratch, normed);
}

// Indexer queries in place: per row and head, rmsnorm * q_norm, then RoPE at
// the row's position. grid (heads, tokens); threads key_dim.
kernel void h_qsa_query(constant QsaArgs & p [[buffer(2)]], device const float * q_norm [[buffer(0)]],
                        device float * q [[buffer(1)]], uint2 g [[threadgroup_position_in_grid]],
                        ushort d [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    threadgroup float normed[256];
    const ulong e = ((ulong)g.y * p.heads + g.x) * p.key_dim + d;
    const float x = q[e];
    const float ss = block_sum(x * x, scratch, d, p.key_dim);
    normed[d] = x * rsqrt(ss / float(p.key_dim) + p.eps) * q_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q[e] = qsa_rope(p, normed, d, float(int(p.position + g.y) + p.rope_delta));
}

// Block scores of query rows row0.. into scores[r * stride + b], for the
// blocks each row sees. Needs key_dim 128 (four values per lane) and at most
// 8 heads. grid (ceil(blocks / 64), rows); threads 256: each SIMD group
// scores 8 blocks.
kernel void h_qsa_score(constant QsaArgs & p [[buffer(3)]], device const float * q [[buffer(0)]],
                        device const float * pooled [[buffer(1)]], device float * scores [[buffer(2)]],
                        uint2 g [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = p.row0 + g.y;
    const uint visible = (p.position + t + 1) / p.block;
    const uint b0 = g.x * 64 + sg * 8;
    if (b0 >= visible) return;
    float4 qh[8];
    for (uint h = 0; h < p.heads; h++) {
        qh[h] = ((device const float4 *)(q + ((ulong)t * p.heads + h) * p.key_dim))[lane];
    }
    const float scale = rsqrt(float(p.key_dim));
    for (uint b = b0; b < min(b0 + 8, visible); b++) {
        const float4 k = ((device const float4 *)(pooled + (ulong)b * p.key_dim))[lane];
        float s = 0.f;
        for (uint h = 0; h < p.heads; h++) s += max(simd_sum(dot(qh[h], k)), 0.f);
        if (lane == 0) scores[(ulong)g.y * p.stride + b] = s * scale;
    }
}

// Threadgroup-wide exclusive prefix sum of one value per thread (1024
// threads); `total` gets the sum.
inline uint qsa_scan(uint v, threadgroup uint * sums, ushort tid, thread uint & total) {
    const ushort sg = tid / 32, lane = tid % 32;
    const uint inside = simd_prefix_exclusive_sum(v);
    if (lane == 31) sums[sg] = inside + v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint s = sums[lane];
        const uint before = simd_prefix_exclusive_sum(s);
        sums[32 + lane] = before;
        if (lane == 31) sums[64] = before + s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = sums[32 + sg] + inside;
    total = sums[64];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// Order-preserving key of a non-negative score.
inline uint qsa_key(float s) {
    return as_type<uint>(max(s, 0.f)) & 0x7fffffffu;
}

// The blocks query row row0 + r attends to: all it sees while that is at
// most `top`, else the `top` highest scores (ties to the lower block), in
// block order, into sel[t * top ..] and their count into count[t].
// grid (rows); threads 1024.
kernel void h_qsa_select(constant QsaArgs & p [[buffer(3)]], device const float * scores [[buffer(0)]],
                         device uint * sel [[buffer(1)]], device uint * count [[buffer(2)]],
                         uint r [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint pick[2];
    threadgroup uint sums[65];
    const uint t = p.row0 + r;
    const uint visible = (p.position + t + 1) / p.block;
    device uint * out = sel + (ulong)t * p.top;
    if (visible <= p.top) {
        for (uint i = tid; i < visible; i += 1024) out[i] = i;
        if (tid == 0) count[t] = visible;
        return;
    }
    device const float * row = scores + (ulong)r * p.stride;
    // Radix select of the top-th largest key, eight bits at a time.
    uint prefix = 0, mask = 0, need = p.top;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = tid; i < 256; i += 1024) atomic_store_explicit(&hist[i], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < visible; i += 1024) {
            const uint k = qsa_key(row[i]);
            if ((k & mask) == prefix) {
                atomic_fetch_add_explicit(&hist[(k >> shift) & 255], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint above = 0;
            uint digit = 0;
            for (int dg = 255; dg >= 0; dg--) {
                const uint n = atomic_load_explicit(&hist[dg], memory_order_relaxed);
                if (above + n >= need) {
                    digit = uint(dg);
                    break;
                }
                above += n;
            }
            pick[0] = digit;
            pick[1] = need - above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= pick[0] << shift;
        mask |= 255u << shift;
        need = pick[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Keep every key above the threshold and the first `need` equal to it.
    uint written = 0, ties = 0;
    for (uint base = 0; base < visible; base += 1024) {
        const uint i = base + tid;
        const uint k = i < visible ? qsa_key(row[i]) : 0;
        const bool tie = i < visible && k == prefix;
        uint n_ties;
        const uint tie_rank = ties + qsa_scan(tie ? 1 : 0, sums, tid, n_ties);
        const bool take = i < visible && (k > prefix || (tie && tie_rank < need));
        uint n_take;
        const uint at = written + qsa_scan(take ? 1 : 0, sums, tid, n_take);
        if (take) out[at] = i;
        written += n_take;
        ties += n_ties;
    }
    if (tid == 0) count[t] = p.top;
}

struct QsaAttnArgs {
    uint tokens;
    uint heads;
    uint kv_heads;
    uint group;          // heads / kv_heads
    uint position;       // cache position of query row 0
    uint cache_stride;   // halfs between cached positions
    uint kv_rows;
    uint block;
    uint top;            // stride of `sel`
    uint slots_per_split;
    uint splits;
    uint gated;
};

// Key of slot j of query row t: the selected blocks' cells, then the row's
// own incomplete block.
inline uint qsa_slot_key(constant QsaAttnArgs & p, device const uint * sel, uint t, uint n_sel, uint j) {
    if (j < n_sel * p.block) return sel[(ulong)t * p.top + j / p.block] * p.block + j % p.block;
    return (p.position + t + 1) / p.block * p.block + (j - n_sel * p.block);
}

// Attention of one query row's heads of one KV head to the keys of its slots.
// Q arrives in F16, pre-scaled. K and V tiles of 32 keys are gathered through
// threadgroup memory. With one split the result is normalized, gated and
// written to `out`; otherwise partials go to `po`/`pml` for `h_flash_reduce`.
// A threadgroup takes up to 8 of a KV head's query heads (Qwen3.8 has 12).
// grid (tokens, kv_heads * ceil(group / 8), splits); threads 32; 256-wide heads.
template <bool Q8>
void qsa_attn_impl(constant QsaAttnArgs & p, device const half * q, device const half * kc,
                   device const half * vc, device const float * qg, device const uint * sel,
                   device const uint * count, device float * out, device float * po, device float * pml,
                   threadgroup half * shared, uint3 tgpig, ushort lane) {
    constexpr int D = 256, DT = D / 8, C = 32;
    threadgroup half  * Qs  = shared;
    threadgroup half  * KVs = shared + 8 * D;
    threadgroup float * Ss  = (threadgroup float *)(KVs + C * D);
    threadgroup half  * Ps  = (threadgroup half *)(Ss + 8 * C);
    threadgroup float * Ds  = (threadgroup float *)(Ps + 8 * C);

    const uint subs = (p.group + 7) / 8;
    const uint t = tgpig.x, kvh = tgpig.y / subs, split = tgpig.z;
    const uint g0 = tgpig.y % subs * 8, n_g = min(8u, p.group - g0);
    const uint h0 = kvh * p.group + g0;
    const uint n_sel = count[t];
    const uint slots = n_sel * p.block + (p.position + t + 1) % p.block;
    const uint begin = split * p.slots_per_split;
    const uint end = min(begin + p.slots_per_split, slots);
    for (uint i = lane; i < 8 * D; i += 32) {
        const uint g = i / D;
        Qs[i] = g < n_g ? q[((ulong)t * p.heads + h0 + g) * D + i % D] : 0.h;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 O[DT];
    for (short i = 0; i < DT; i++) O[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    const uint my_row = lane / 4;
    const bool row_valid = my_row < n_g;
    float m = -INFINITY, l = 0.f;
    const ulong head_off = (ulong)kvh * D;
    device const half * k_scales = kv_scales(kc, p.kv_rows, p.cache_stride);
    device const half * v_scales = kv_scales(vc, p.kv_rows, p.cache_stride);

    // Gather 32 keys' rows of `cache` (this KV head) into KVs; zero past `end`.
    auto stage = [&](device const half * cache, device const half * scales, uint j0) {
        for (uint i = lane; i < C * D / 8; i += 32) {
            const uint c = i / (D / 8), d0 = (i % (D / 8)) * 8;
            const uint j = j0 + c;
            float4 a = 0.f, b = 0.f;
            if (j < end) {
                const ulong e = (ulong)qsa_slot_key(p, sel, t, n_sel, j) * p.cache_stride + head_off + d0;
                kv_load8<Q8>(cache, e, a, b);
                const float s = kv_scale<Q8>(scales, e);
                a *= s;
                b *= s;
            }
            threadgroup half4 * dst = (threadgroup half4 *)(KVs + c * D + d0);
            dst[0] = half4(a);
            dst[1] = half4(b);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    };

    for (uint j0 = begin; j0 < end; j0 += C) {
        stage(kc, k_scales, j0);
        simdgroup_float8x8 S[C / 8];
        for (short kt = 0; kt < C / 8; kt++) S[kt] = make_filled_simdgroup_matrix<float, 8>(0.f);
        for (short dt = 0; dt < DT; dt++) {
            simdgroup_half8x8 qa;
            simdgroup_load(qa, Qs + dt * 8, D);
            for (short kt = 0; kt < C / 8; kt++) {
                simdgroup_half8x8 kb;
                simdgroup_load(kb, KVs + kt * 8 * D + dt * 8, D, ulong2(0), true);
                simdgroup_multiply_accumulate(S[kt], qa, kb, S[kt]);
            }
        }
        for (short kt = 0; kt < C / 8; kt++) simdgroup_store(S[kt], Ss + kt * 8, C);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint c0 = (lane % 4) * 8;
        float s[8];
        float mx = -INFINITY;
        for (short c = 0; c < 8; c++) {
            const bool ok = row_valid && j0 + c0 + c < end;
            s[c] = ok ? Ss[my_row * C + c0 + c] : -INFINITY;
            mx = max(mx, s[c]);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        const float m_new = max(m, mx);
        const float corr = m_new == -INFINITY ? 1.f : exp(m - m_new);
        float sum = 0.f;
        for (short c = 0; c < 8; c++) {
            const float e = m_new == -INFINITY ? 0.f : exp(s[c] - m_new);
            sum += e;
            Ps[my_row * C + c0 + c] = half(e);
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        l = l * corr + sum;
        m = m_new;
        for (uint i = lane; i < 64; i += 32) Ds[i] = 0.f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane % 4 == 0) Ds[my_row * 9] = corr;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 diag;
        simdgroup_load(diag, Ds, 8);
        for (short dt = 0; dt < DT; dt++) simdgroup_multiply(O[dt], diag, O[dt]);
        stage(vc, v_scales, j0);
        simdgroup_half8x8 pa[C / 8];
        for (short kt = 0; kt < C / 8; kt++) simdgroup_load(pa[kt], Ps + kt * 8, C);
        for (short dt = 0; dt < DT; dt++) {
            for (short kt = 0; kt < C / 8; kt++) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, KVs + kt * 8 * D + dt * 8, D);
                simdgroup_multiply_accumulate(O[dt], pa[kt], vb, O[dt]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * Os = Ss;
    if (p.splits == 1) {
        for (uint i = lane; i < 64; i += 32) Ds[i] = 0.f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane % 4 == 0) Ds[my_row * 9] = l > 0.f ? 1.f / l : 0.f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 diag;
        simdgroup_load(diag, Ds, 8);
        for (short dt = 0; dt < DT; dt++) {
            simdgroup_multiply(O[dt], diag, O[dt]);
            simdgroup_store(O[dt], Os, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lane; i < 64; i += 32) {
                const uint g = i / 8;
                if (g < n_g) {
                    const uint h = h0 + g, d = dt * 8 + i % 8;
                    float v = Os[i];
                    if (p.gated) v /= 1.f + exp(-qg[((ulong)t * p.heads + h) * 2 * D + D + d]);
                    out[((ulong)t * p.heads + h) * D + d] = v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (short dt = 0; dt < DT; dt++) {
            simdgroup_store(O[dt], Os, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lane; i < 64; i += 32) {
                const uint g = i / 8;
                if (g < n_g) {
                    const ulong grow = (ulong)split * p.tokens * p.heads + (ulong)t * p.heads + h0 + g;
                    po[grow * D + dt * 8 + i % 8] = Os[i];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane % 4 == 0 && row_valid) {
            const ulong grow = (ulong)split * p.tokens * p.heads + (ulong)t * p.heads + h0 + my_row;
            pml[grow * 2] = m;
            pml[grow * 2 + 1] = l;
        }
    }
}

#define QSA_ATTN(name, q8)                                                                          \
kernel void name(constant QsaAttnArgs & p [[buffer(9)]],                                            \
                 device const half * q [[buffer(0)]], device const half * kc [[buffer(1)]],         \
                 device const half * vc [[buffer(2)]], device const float * qg [[buffer(3)]],       \
                 device const uint * sel [[buffer(4)]], device const uint * count [[buffer(5)]],    \
                 device float * out [[buffer(6)]], device float * po [[buffer(7)]],                 \
                 device float * pml [[buffer(8)]], threadgroup half * shared [[threadgroup(0)]],    \
                 uint3 tgpig [[threadgroup_position_in_grid]],                                      \
                 ushort lane [[thread_index_in_simdgroup]]) {                                       \
    qsa_attn_impl<q8>(p, q, kc, vc, qg, sel, count, out, po, pml, shared, tgpig, lane);            \
}
QSA_ATTN(h_qsa_attn, false)
QSA_ATTN(h_qsa_attn_q8, true)
