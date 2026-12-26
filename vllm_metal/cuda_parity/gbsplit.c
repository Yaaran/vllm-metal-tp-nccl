/* CPU replay of vLLM 0.35.0's split-row top-p pipeline (_topp_sb_stats_kernel, _topp_sb_step_kernel,
 * _topp_sb_mask_kernel in vllm/v1/sample/ops/topk_topp_triton.py) as compiled by Triton 3.8.0 for a GB10.
 * CUDA ranks use it for rows with top-p and no active top-k when the batch has at most 64 rows.
 * Same rules as gbtopk.c: GPU arithmetic from gbmath.c, explicit fma only where the SASS fuses, Triton's sum order. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

float gb_exp(float), gb_log(float), gb_div(float, float);
float gb_tsum(const float *v, int B, int sq);

#define NINF (-INFINITY)
#define F 8
#define ROUNDS 5

/* _topp_sb_stats_kernel: per-slice (max, sum_exp, min, finite count); BLOCK = 8192, num_warps = 8 */
void gb_split_stats(const float *row, long V, int S, float *stats /* [S][4] */) {
    static _Thread_local float tile[8192], e[8192];
    long slice_len = (V + S - 1) / S;
    for (int sl = 0; sl < S; sl++) {
        long start = sl * slice_len, end = start + slice_len;
        if (end > V) end = V;
        float m = NINF, exp_sum = 0.0f, mn = INFINITY, cnt = 0.0f;
        for (long i = start; i < end; i += 8192) {
            long have = end - i; if (have > 8192) have = 8192;
            memcpy(tile, row + i, (size_t)have * sizeof(float));
            for (long j = have; j < 8192; j++) tile[j] = NINF;
            float tmax = NINF;
            for (int j = 0; j < 8192; j++) if (tile[j] > tmax) tmax = tile[j];
            float nm = fmaxf(m, tmax);
            float rescale = (m == NINF) ? 0.0f : gb_exp(m - nm);
            float c = 0.0f;
            for (int j = 0; j < 8192; j++) {
                int fin = tile[j] > NINF;
                e[j] = fin ? gb_exp(tile[j] - nm) : 0.0f;
                if (fin) { c += 1.0f; if (tile[j] < mn) mn = tile[j]; }
            }
            exp_sum = fmaf(exp_sum, rescale, gb_tsum(e, 8192, 0)); /* SASS: FFMA */
            m = nm;
            cnt += c;
        }
        stats[sl * 4 + 0] = m; stats[sl * 4 + 1] = exp_sum; stats[sl * 4 + 2] = mn; stats[sl * 4 + 3] = cnt;
    }
}
