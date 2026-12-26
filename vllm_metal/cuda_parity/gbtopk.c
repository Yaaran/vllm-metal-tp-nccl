/* CPU replay of vLLM 0.35.0's Triton top-k/top-p kernel (_topk_topp_kernel in
 * vllm/v1/sample/ops/topk_topp_triton.py) as it executes on an NVIDIA GB10 with Triton 3.8.0.
 *
 * Goal: the same bits as the CUDA ranks produce, so every rank of a mixed tensor-parallel group keeps the same
 * candidate set. The port follows the kernel statement by statement (line numbers in comments refer to that file)
 * and uses the GPU's arithmetic as read from the compiled PTX/SASS:
 *   - '/' is div.full.f32 (x * MUFU.RCP(y)), tl.exp is MUFU.EX2(x * log2e), tl.sqrt is MUFU.SQRT (gbmath.c tables);
 *   - tl.log is libdevice's __nv_logf;
 *   - a*b+c is contracted to fma only where the PTX shows it;
 *   - tl.sum adds in Triton's order for an 8-warp program (tsum below).
 * Build: clang -O2 -ffp-contract=off (contraction must stay off: every fma here is explicit).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

float gb_exp(float), gb_log(float), gb_div(float, float), gb_msqrt(float);

#define BS 8192 /* BLOCK_SIZE */
#define BT 4096 /* BLOCK_SIZE_TRUNC */
static const float EPS = 1e-9f;
#define NINF (-INFINITY)

/* ---- tl.sum of one tile of B floats (B = 8192 or 4096), num_warps = 8 -------------------------------------
 * Thread t (0..255) holds elements v[c*1024 + 4t + j], c < B/1024, j < 4.  Inside a thread LLVM adds 2-vectors:
 * A_c = (e0 + e2, e1 + e3) per chunk, then a balanced tree over the chunks, then lane 0 + lane 1.  Threads of a
 * warp are combined with butterfly shuffles (16, 8, 4, 2, 1), warps through shared memory with (4, 2, 1).
 * sq != 0: sum of squares as compiled at lines 170/650. The PTX shows plain multiplies and one fma, but ptxas fuses
 * further: in the SASS every pair is FFMA(e0, e0, e2*e2), FFMA(e1, e1, e3*e3) (checked against a GPU mirror kernel). */
static float tsum_impl(const float *v, int B, int sq) {
    int nch = B / 1024;
    float lane[256];
    for (int t = 0; t < 256; t++) {
        float A[8][2];
        for (int c = 0; c < nch; c++) {
            const float *e = v + c * 1024 + 4 * t;
            if (!sq) {
                A[c][0] = e[0] + e[2];
                A[c][1] = e[1] + e[3];
            } else { /* the assembler fuses the first product of every pair (SASS: FFMA Ra, Ra, Rb) */
                A[c][0] = fmaf(e[0], e[0], e[2] * e[2]);
                A[c][1] = fmaf(e[1], e[1], e[3] * e[3]);
            }
        }
        for (int m = nch; m > 1; m /= 2)
            for (int i = 0; i < m / 2; i++) {
                A[i][0] = A[2 * i][0] + A[2 * i + 1][0];
                A[i][1] = A[2 * i][1] + A[2 * i + 1][1];
            }
        lane[t] = A[0][0] + A[0][1];
    }
    float w[8], tmp[32];
    for (int wi = 0; wi < 8; wi++) {
        float *l = lane + 32 * wi;
        for (int s = 16; s >= 1; s >>= 1) {
            for (int i = 0; i < 32; i++) tmp[i] = l[i] + l[i ^ s];
            memcpy(l, tmp, sizeof tmp);
        }
        w[wi] = l[0];
    }
    for (int s = 4; s >= 1; s >>= 1) {
        for (int i = 0; i < 8; i++) tmp[i] = w[i] + w[i ^ s];
        memcpy(w, tmp, 8 * sizeof(float));
    }
    return w[0];
}
static float tsum(const float *v, int B) { return tsum_impl(v, B, 0); }
float gb_tsum(const float *v, int B, int sq) { return tsum_impl(v, B, sq); }

/* PTX cvt.rzi.u32.f32 / cvt.rzi.s32.f32 (saturating, NaN -> 0) */
static uint32_t f2u(float x) { return !(x > 0.0f) ? 0u : (x >= 4294967296.0f ? 0xffffffffu : (uint32_t)x); }
static int32_t f2i(float x) { return x != x ? 0 : (x >= 2147483648.0f ? INT32_MAX : (x <= -2147483648.0f ? INT32_MIN : (int32_t)x)); }

/* tl.load(src + i*B + arange(B), mask = offs < n, other) into t[B] */
static void load_tile(float *t, const float *src, long n, long i, int B, float other) {
    long start = i * B, have = n - start;
    if (have > B) have = B;
    if (have < 0) have = 0;
    memcpy(t, src + start, (size_t)have * sizeof(float));
    for (long j = have; j < B; j++) t[j] = other;
}

/* _update_min_larger_stats (lines 84-103) for one tile; above[] is the mask */
static void min_larger_stats(const float *d, const uint8_t *above, int B, float *min_larger, uint32_t *num, float sentinel) {
    float tile_min = INFINITY;
    for (int j = 0; j < B; j++) {
        float x = above[j] ? d[j] : sentinel;
        if (x < tile_min) tile_min = x;
    }
    uint32_t cnt = 0;
    for (int j = 0; j < B; j++) cnt += above[j] && (fabsf(d[j] - tile_min) < EPS);
    int is_new = tile_min < *min_larger;
    int is_same = fabsf(tile_min - *min_larger) < EPS;
    *num = is_new ? cnt : *num + cnt * (uint32_t)is_same;
    *min_larger = fminf(*min_larger, tile_min);
}

typedef struct {
    float *tile, *tile2; /* BS floats each */
    uint8_t *m0, *m1;    /* BS masks */
} scratch_t;

/* One pass of the fifth/third-pass p search over `n` probabilities in `src`, tile size B (lines 564-584 etc.) */
static void p_pass(const float *src, long n, int B, float pivot, scratch_t *s, float *sum, float *min_larger, uint32_t *num) {
    long tiles = (n + B - 1) / B;
    for (long i = 0; i < tiles; i++) {
        load_tile(s->tile, src, n, i, B, 0.0f);
        for (int j = 0; j < B; j++) {
            s->m0[j] = s->tile[j] > pivot;
            s->tile2[j] = s->tile[j] * (float)s->m0[j];
        }
        *sum += tsum(s->tile2, B);
        min_larger_stats(s->tile, s->m0, B, min_larger, num, 1.0f);
    }
}

/* Shared tail of every p search (lines 586-608 / 761-784 / 827-850). Returns found. */
#define P_SEARCH(SRC, N, B)                                                                         \
    for (int found = 0; !found;) {                                                                  \
        float p_pivot_0 = fmaf(max_range - min_range, 0.5f, min_range);                            \
        float p_pivots_sum_0 = 0.0f, min_larger_0 = 1.0f;                                           \
        uint32_t num_min_larger_0 = 0;                                                              \
        p_pass(SRC, N, B, p_pivot_0, s, &p_pivots_sum_0, &min_larger_0, &num_min_larger_0);         \
        if (p_pivots_sum_0 >= p && fmaf(-min_larger_0, (float)num_min_larger_0, p_pivots_sum_0) < p) { \
            p_pivot = p_pivot_0; min_larger_prob = min_larger_0; num_min_larger = num_min_larger_0; \
            p_pivots_sum = p_pivots_sum_0; found = 1;                                               \
        }                                                                                           \
        if (p_pivots_sum_0 > p) min_range = p_pivot_0;                                              \
        else if (p_pivots_sum_0 < p) max_range = p_pivot_0;                                         \
        num_iters += 1;                                                                             \
        if ((max_range - min_range) < EPS || num_iters >= 18) {                                     \
            p_pivot = ((max_range + min_range) * 0.5f);                                          \
            min_larger_prob = min_larger_0; num_min_larger = num_min_larger_0;                      \
            p_pivots_sum = p_pivots_sum_0; found = 1;                                               \
        }                                                                                           \
    }

/* zeroth pass (lines 155-175 / 635-655): avg and std of the finite values of the first tile */
static void sample_stats(const float *row, long V, scratch_t *s, float *avg, float *std) {
    load_tile(s->tile, row, V, 0, BS, NINF);
    uint32_t num_finite = 0;
    for (int j = 0; j < BS; j++) {
        int fin = (s->tile[j] > NINF) && (j < V);
        num_finite += fin;
        s->tile2[j] = fin ? s->tile[j] : 0.0f;
    }
    float avg_logit = num_finite > 0 ? gb_div(tsum_impl(s->tile2, BS, 0), (float)num_finite) : 0.0f;
    float sq_avg = num_finite > 0 ? gb_div(tsum_impl(s->tile2, BS, 1), (float)num_finite) : 0.0f;
    *avg = avg_logit;
    *std = gb_msqrt(fmaxf(fmaf(-avg_logit, avg_logit, sq_avg), 0.0f));
}

float gb_fdbg[16];   /* intermediates of the last row (debugging aid) */
static void row_kernel(float *row, long V, int topk_en, int topp_en, int split_covers_ponly, int32_t k_in, float p_in,
                       float mask_value, float *buffer, const float *pct_tab, const float *cdf_tab, scratch_t *s,
                       int32_t *dbg) {
    const long NUM_TILES = (V + BS - 1) / BS;
    float final_pivot = NINF, duplicate_logit = INFINITY;
    uint32_t num_duplicate_logit = 0, num_keep = 0, num_kept = 0;
    float max_logit = NINF, min_logit = INFINITY;
    int path = 0;

    if (topk_en) {
        int32_t k = k_in;
        if (k < V) {
            float avg_logit, std_logit;
            sample_stats(row, V, s, &avg_logit, &std_logit);
            /* 178: ptxas folds the division by the constant vocab size into a multiply by fl(1/V) */
            uint32_t percentile = f2u((float)k * (float)(1.0 / (double)V) * 200.0f);
            if (percentile > 199) percentile = 199;
            float sigma = pct_tab[percentile];
            sigma = fmaf(fabsf(sigma), -0.15f, sigma);          /* 181 */
            float outlier_pivot = fmaf(std_logit, sigma, avg_logit); /* 182 */
            uint32_t num_outliers = 0, num_finite_total = 0;

            for (long i = 0; i < NUM_TILES; i++) { /* first pass, 187-208 */
                load_tile(s->tile, row, V, i, BS, NINF);
                long valid = V - i * BS; if (valid > BS) valid = BS;
                for (int j = 0; j < BS; j++) {
                    float x = s->tile[j];
                    if (x > max_logit) max_logit = x;
                    if (x > NINF) { if (x < min_logit) min_logit = x; if (j < valid) num_finite_total++; }
                    if (x > outlier_pivot && j < valid) buffer[num_outliers++] = x;
                }
            }
            min_logit = fminf(min_logit, max_logit); /* 212 */

            int num_iters = 0;
            float k_pivot = INFINITY, min_larger = INFINITY;
            uint32_t k_pivots_num = 0, num_min_larger = 0;
            if (num_finite_total <= (uint32_t)k) {
                k_pivot = NINF;
            } else {
                const float *src; long n; int B; float max_range = max_logit, min_range;
                if (num_outliers > (uint32_t)k) { src = buffer; n = num_outliers; B = BT; min_range = outlier_pivot; path |= 1; }
                else { src = row; n = V; B = BS; min_range = min_logit; }
                long tiles = (n + B - 1) / B;
                for (int found = 0; !found;) {
                    float d = max_range - min_range;
                    /* 233/238/319/324: '/ 3.0 + min' is FFMA(d, fl(1/3), min) in the SASS */
                    float k_pivot_0 = fmaf(d, 0x1.555556p-2f, min_range);
                    float k_pivot_1 = fmaf(d + d, 0x1.555556p-2f, min_range);
                    uint32_t n0 = 0, n1 = 0, nml0 = 0, nml1 = 0;
                    float ml0 = INFINITY, ml1 = INFINITY;
                    for (long i = 0; i < tiles; i++) {
                        load_tile(s->tile, src, n, i, B, NINF);
                        for (int j = 0; j < B; j++) {
                            s->m0[j] = s->tile[j] > k_pivot_0; s->m1[j] = s->tile[j] > k_pivot_1;
                            n0 += s->m0[j]; n1 += s->m1[j];
                        }
                        min_larger_stats(s->tile, s->m0, B, &ml0, &nml0, INFINITY);
                        min_larger_stats(s->tile, s->m1, B, &ml1, &nml1, INFINITY);
                    }
                    if (n0 >= (uint32_t)k && n0 - nml0 < (uint32_t)k) { k_pivot = k_pivot_0; k_pivots_num = n0; min_larger = ml0; num_min_larger = nml0; found = 1; }
                    if (n1 >= (uint32_t)k && n1 - nml1 < (uint32_t)k) { k_pivot = k_pivot_1; k_pivots_num = n1; min_larger = ml1; num_min_larger = nml1; found = 1; }
                    if (n1 > (uint32_t)k) min_range = k_pivot_1;
                    else if (n0 > (uint32_t)k) min_range = k_pivot_0;
                    if (n0 < (uint32_t)k) max_range = k_pivot_0;
                    else if (n1 < (uint32_t)k) max_range = k_pivot_1;
                    num_iters += 1;
                    if (num_iters >= 18 || fabsf(min_range - max_range) < EPS) {
                        k_pivot = ((max_range + min_range) * 0.5f);
                        min_larger = ml0; num_min_larger = nml0; found = 1; path |= 16;
                    }
                }
            }
            duplicate_logit = min_larger;                               /* 396 */
            num_duplicate_logit = num_min_larger;
            num_keep = num_duplicate_logit - (k_pivots_num - (uint32_t)k);
            num_kept = 0;
            final_pivot = num_finite_total > (uint32_t)k ? k_pivot : NINF;

            if (topp_en && num_finite_total > (uint32_t)k) { /* 405 */
                float p = p_in;
                if (p < 1.0f) {
                    min_logit = k_pivot;
                    float sum_exp_logits = 0.0f;
                    uint32_t num_outliers_2 = 0;
                    long search_range = (int32_t)num_outliers;
                    if (num_outliers > (uint32_t)k) { /* third + fourth pass over the buffer, 419-476 */
                        long tiles = (search_range + BT - 1) / BT;
                        for (long i = 0; i < tiles; i++) {
                            load_tile(s->tile, buffer, search_range, i, BT, NINF);
                            long valid = search_range - i * BT; if (valid > BT) valid = BT;
                            uint32_t cum = 0, kept_here = 0;
                            for (int j = 0; j < BT; j++) {
                                float x = s->tile[j];
                                int om = (x > min_logit) && (j < valid);
                                if (num_keep < num_duplicate_logit) {
                                    int dm = fabsf(x - duplicate_logit) < EPS;
                                    cum += dm;
                                    int keep = ((cum + num_kept) <= num_keep) && dm;
                                    if (dm && !keep) om = 0;
                                    kept_here += keep;
                                }
                                s->tile2[j] = gb_exp((om ? x : NINF) - max_logit);
                            }
                            num_kept += kept_here;
                            sum_exp_logits += tsum(s->tile2, BT);
                        }
                        for (long j = 0; j < search_range; j++)
                            buffer[j] = gb_div(gb_exp(buffer[j] - max_logit), sum_exp_logits);
                    } else { /* 477-541 */
                        path |= 2;
                        for (long i = 0; i < NUM_TILES; i++) {
                            load_tile(s->tile, row, V, i, BS, NINF);
                            long valid = V - i * BS; if (valid > BS) valid = BS;
                            uint32_t cum = 0, kept_here = 0;
                            for (int j = 0; j < BS; j++) {
                                float x = s->tile[j];
                                int om = (x > min_logit) && (j < valid);
                                int dm = fabsf(x - duplicate_logit) < EPS;
                                cum += dm;
                                int keep = ((cum + num_kept) <= num_keep) && dm;
                                if (dm && !keep) om = 0;
                                kept_here += keep;
                                s->tile2[j] = gb_exp((om ? x : NINF) - max_logit);
                                s->m0[j] = (uint8_t)om;
                            }
                            num_kept += kept_here;
                            sum_exp_logits += tsum(s->tile2, BS);
                            for (int j = 0; j < BS; j++)
                                if (s->m0[j]) buffer[num_outliers_2++] = s->tile2[j];
                        }
                        search_range = (int32_t)num_outliers_2;
                        for (long j = 0; j < search_range; j++) buffer[j] = gb_div(buffer[j], sum_exp_logits);
                    }
                    float max_range = gb_div(gb_exp(max_logit - max_logit), sum_exp_logits); /* 543 */
                    float min_range = gb_div(gb_exp(min_logit - max_logit), sum_exp_logits);
                    float p_pivot = 1.0f, min_larger_prob = 1.0f, p_pivots_sum = 0.0f;
                    num_iters = 0;
                    num_min_larger = 0;
                    P_SEARCH(buffer, search_range, BT)
                    if (num_iters >= 18) path |= 32;
                    duplicate_logit = gb_log(min_larger_prob * sum_exp_logits) + max_logit; /* 610 */
                    num_duplicate_logit = num_min_larger;
                    num_keep = num_duplicate_logit - f2u(gb_div(p_pivots_sum - p, min_larger_prob));
                    num_kept = 0;
                    final_pivot = gb_log(p_pivot * sum_exp_logits) + max_logit; /* 620 */
                }
            }
        }
    }

    if (topp_en && final_pivot == NINF) { /* standalone top-p, 622-860 */
        int run_standalone = 1;
        if (split_covers_ponly && topk_en) run_standalone = k_in < V;
        float p = p_in;
        if (run_standalone && p < 1.0f) {
            path |= 4;
            float avg_logit, std_logit;
            sample_stats(row, V, s, &avg_logit, &std_logit);
            float max_sample = fmaf(std_logit, 10.0f, avg_logit); /* 656 */
            gb_fdbg[0] = avg_logit; gb_fdbg[1] = std_logit; gb_fdbg[2] = max_sample;
            float sum_exp_logits = 0.0f;
            for (long i = 0; i < NUM_TILES; i++) { /* 660-676 */
                load_tile(s->tile, row, V, i, BS, NINF);
                long valid = V - i * BS; if (valid > BS) valid = BS;
                for (int j = 0; j < BS; j++) {
                    float x = s->tile[j];
                    if (x > max_logit) max_logit = x;
                    if (x > NINF && x < min_logit) min_logit = x;
                    s->tile2[j] = j < valid ? gb_exp(x - max_sample) : 0.0f;
                }
                sum_exp_logits += tsum(s->tile2, BS);
            }
            min_logit = fminf(min_logit, max_logit);
            int32_t idx = f2i(p * 200.0f); /* 682 */
            if (idx > 199) idx = 199;
            if (idx < 0) idx = 0;
            float sigma = cdf_tab[idx];
            sigma = fmaf(fabsf(sigma), -0.25f, sigma);
            float outlier_pivot = fmaf(std_logit, sigma, avg_logit);
            float outlier_prob = gb_div(gb_exp(outlier_pivot - max_sample), sum_exp_logits); /* 688 */
            float sum_outlier_probs = 0.0f;
            uint32_t num_outliers = 0;
            gb_fdbg[3] = sum_exp_logits; gb_fdbg[4] = outlier_prob; gb_fdbg[5] = max_logit; gb_fdbg[6] = min_logit;
            for (long i = 0; i < NUM_TILES; i++) { /* second pass, 693-710 */
                load_tile(s->tile, row, V, i, BS, NINF);
                long valid = V - i * BS; if (valid > BS) valid = BS;
                for (int j = 0; j < BS; j++) {
                    float pr = gb_div(gb_exp(s->tile[j] - max_sample), sum_exp_logits);
                    int om = (pr > outlier_prob) && (j < valid);
                    s->tile2[j] = (float)om * pr;
                    if (om) buffer[num_outliers++] = pr;
                }
                sum_outlier_probs += tsum(s->tile2, BS);
            }
            float max_range = gb_div(gb_exp(max_logit - max_sample), sum_exp_logits); /* 712 */
            float min_range = gb_div(gb_exp(min_logit - max_sample), sum_exp_logits);
            float p_pivot = 1.0f, min_larger_prob = 1.0f, p_pivots_sum = 0.0f;
            int num_iters = 0;
            uint32_t num_min_larger = 0;
            if (sum_outlier_probs > p) {
                min_range = outlier_prob;
                long search_range = (int32_t)num_outliers;
                P_SEARCH(buffer, search_range, BT)
            } else {
                path |= 8;
                for (long j = 0; j < V; j++) buffer[j] = gb_div(gb_exp(row[j] - max_sample), sum_exp_logits); /* 787-796 */
                P_SEARCH(buffer, V, BS)
            }
            if (num_iters >= 18) path |= 32;
            gb_fdbg[7] = sum_outlier_probs; gb_fdbg[8] = (float)num_outliers; gb_fdbg[9] = p_pivot; gb_fdbg[10] = min_larger_prob;
            gb_fdbg[11] = p_pivots_sum; gb_fdbg[12] = (float)num_min_larger; gb_fdbg[13] = (float)num_iters;
            duplicate_logit = gb_log(min_larger_prob * sum_exp_logits) + max_sample; /* 852 */
            num_duplicate_logit = num_min_larger;
            num_keep = num_duplicate_logit - f2u(gb_div(p_pivots_sum - p, min_larger_prob));
            num_kept = 0;
            final_pivot = gb_log(p_pivot * sum_exp_logits) + max_sample; /* 860 */
        }
    }

    if (dbg) { dbg[0] = path; dbg[1] = (int32_t)num_keep; dbg[2] = (int32_t)num_duplicate_logit; memcpy(dbg + 3, &final_pivot, 4); memcpy(dbg + 4, &duplicate_logit, 4); }

    /* sixth pass, 866-889 */
    if (!(final_pivot < max_logit)) {
        final_pivot = NINF;
    } else if (final_pivot != NINF) {
        for (long j = 0; j < V; j++) {
            float x = row[j];
            int keep = x > final_pivot;
            if (num_keep < num_duplicate_logit) {
                int dm = fabsf(x - duplicate_logit) < EPS;
                if (dm) {
                    /* duplicate_count = cumsum + num_kept, kept while <= num_keep (running across tiles) */
                    num_kept += 1;
                    if (num_kept > num_keep) keep = 0;
                }
            }
            if (!keep) row[j] = mask_value;
        }
    }
}

/* logits: [batch, V] contiguous fp32, modified in place. k / p may be NULL (top-k / top-p disabled).
 * dbg: optional [batch, 5] int32 (path bits, num_keep, num_duplicate, final_pivot bits, duplicate_logit bits). */
int gb_topk_topp(float *logits, long batch, long V, const int32_t *k, const float *p, int split_covers_ponly,
                 float mask_value, const float *pct_tab, const float *cdf_tab, int32_t *dbg) {
    scratch_t s;
    s.tile = malloc(BS * sizeof(float)); s.tile2 = malloc(BS * sizeof(float));
    s.m0 = malloc(BS); s.m1 = malloc(BS);
    float *buffer = malloc((size_t)V * sizeof(float));
    if (!s.tile || !s.tile2 || !s.m0 || !s.m1 || !buffer) return -1;
    for (long r = 0; r < batch; r++)
        row_kernel(logits + r * V, V, k != NULL, p != NULL, split_covers_ponly, k ? k[r] : 0, p ? p[r] : 1.0f,
                   mask_value, buffer, pct_tab, cdf_tab, &s, dbg ? dbg + 5 * r : NULL);
    free(s.tile); free(s.tile2); free(s.m0); free(s.m1); free(buffer);
    return 0;
}
