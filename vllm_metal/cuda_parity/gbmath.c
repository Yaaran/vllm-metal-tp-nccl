/* Bit-exact CPU model of the fp32 arithmetic that stock vLLM's Triton sampler kernels perform on an NVIDIA GPU.
 * - '/' in Triton compiles to PTX div.full.f32 = x * MUFU.RCP(y) (hardware reciprocal approximation, table rcp_tab)
 * - tl.exp compiles to ex2.approx(x * log2e) = MUFU.EX2 (hardware 2^x approximation, tables ex2p/ex2n)
 * - tl.log compiles to libdevice __nv_logf (fma arithmetic only)
 * __nv_expf/__nv_logf themselves are NVIDIA's libdevice bitcode compiled for this CPU (nv_host.ll); this file supplies
 * the NVVM intrinsics they call. The tables were read from a GB10 (DGX Spark) by mufu_harvest.py. */
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static const float *rcp_tab, *ex2p_tab, *ex2n_tab;   /* 2^23 entries each */
int gb_prec_sqrt = 1;
int gb_ex2_ftz = 0;   /* tl.exp emits the non-ftz ex2.approx.f32 */
void gb_set_tables(const float *rcp, const float *ex2p, const float *ex2n) { rcp_tab = rcp; ex2p_tab = ex2p; ex2n_tab = ex2n; }

static inline float ftz(float r) { return (fabsf(r) < FLT_MIN && r == r) ? copysignf(0.0f, r) : r; }
int gb_reflect(const char *s) { if (!strcmp(s, "__CUDA_FTZ")) return 1; if (!strcmp(s, "__CUDA_PREC_SQRT")) return gb_prec_sqrt; return 0; }
float gb_fma_rn_ftz(float a, float b, float c) { return ftz(fmaf(ftz(a), ftz(b), ftz(c))); }
float gb_fma_rn(float a, float b, float c) { return fmaf(a, b, c); }
#pragma STDC FENV_ACCESS ON
__attribute__((noinline)) float gb_fma_rm_ftz(float a, float b, float c) {
    volatile float va = ftz(a), vb = ftz(b), vc = ftz(c); volatile float r;
    int old = fegetround(); fesetround(FE_DOWNWARD); r = fmaf(va, vb, vc); fesetround(old); return ftz(r);
}
float gb_fma_rm(float a, float b, float c) { return gb_fma_rm_ftz(a, b, c); }
float gb_saturate(float a) { return !(a > 0.0f) ? 0.0f : (a > 1.0f ? 1.0f : a); }
float gb_saturate_n(float a) { return gb_saturate(a); }
float gb_sqrt_rn(float a) { return ftz(sqrtf(ftz(a))); }
float gb_sqrt_rn_n(float a) { return sqrtf(a); }
float gb_sqrt_approx(float a) { return ftz(sqrtf(ftz(a))); }   /* not modelled: only reached if gb_prec_sqrt == 0 */
float gb_sqrt_approx_n(float a) { return sqrtf(a); }

/* MUFU.EX2: depends on t only through trunc(t * 2^23); one table per sign of the fraction. */
float gb_ex2(float t) {
    if (t != t) return t;
    if (t >= 128.0f) return INFINITY;
    if (t <= -160.0f) return 0.0f;
    float ip = truncf(t), f = fabsf(t - ip);
    uint32_t idx = (uint32_t)(f * 8388608.0f);
    float m = (t < 0.0f ? ex2n_tab : ex2p_tab)[idx];
    float r = (float)ldexp((double)m, (int)ip);
    return gb_ex2_ftz ? ftz(r) : r;
}
/* MUFU.RCP: mantissa table, exponent and sign pass through. */
float gb_rcp(float y) {
    uint32_t u; memcpy(&u, &y, 4);
    uint32_t e = (u >> 23) & 0xff, man = u & 0x7fffff;
    if (e == 0xff) return man ? y : copysignf(0.0f, y);
    if (e == 0) { if (!man) return copysignf(INFINITY, y); return 1.0f / y; }   /* subnormal: not reached by div_full */
    float r = (float)ldexp((double)rcp_tab[man], -((int)e - 127));
    return copysignf(r, y);
}
/* PTX div.full.f32 as ptxas expands it on GB10 (SASS read with cuobjdump). */
float gb_div(float x, float y) {
    if (fabsf(y) > 8.50705917302346158658e+37f) { x *= 0.25f; y *= 0.25f; }
    if (!(fabsf(y) >= FLT_MIN)) { y *= 16777216.0f; x *= 16777216.0f; }
    return gb_rcp(y) * x;
}
float __nv_expf(float), __nv_logf(float), __nv_sqrtf(float);
/* Triton does not call __nv_expf: it emits ex2.approx.f32(x * log2(e)), and ptxas expands the non-ftz ex2.approx as
 * t >= -126 ? MUFU.EX2(t) : MUFU.EX2(t/2)^2 (SASS of the sampler kernel), which is how subnormal results arise. */
float gb_exp(float x) {
    float t = x * 0x1.715476p+0f;
    if (t >= -126.0f) return gb_ex2(t);
    float r = gb_ex2(t * 0.5f);
    return r * r;
}
float gb_log(float x) { return __nv_logf(x); }
float gb_sqrt(float x) { return __nv_sqrtf(x); }
void gb_exp_v(const float *x, float *o, long n) { for (long i = 0; i < n; i++) o[i] = gb_exp(x[i]); }
void gb_log_v(const float *x, float *o, long n) { for (long i = 0; i < n; i++) o[i] = __nv_logf(x[i]); }
void gb_div_v(const float *x, const float *y, float *o, long n) { for (long i = 0; i < n; i++) o[i] = gb_div(x[i], y[i]); }

/* MUFU.SQRT (PTX sqrt.approx.ftz.f32, what tl.sqrt compiles to): one mantissa table per exponent parity. */
static const float *sqrt0_tab, *sqrt1_tab;
void gb_set_sqrt_tables(const float *s0, const float *s1) { sqrt0_tab = s0; sqrt1_tab = s1; }
float gb_msqrt(float x) {
    x = ftz(x);
    if (x != x || x < 0.0f) return NAN;
    if (x == 0.0f || isinf(x)) return x;
    uint32_t u; memcpy(&u, &x, 4);
    int e = (int)((u >> 23) & 0xff) - 127; uint32_t man = u & 0x7fffff;
    int odd = e & 1, half = (e - odd) / 2;
    return (float)ldexp((double)(odd ? sqrt1_tab : sqrt0_tab)[man], half);
}
void gb_msqrt_v(const float *x, float *o, long n) { for (long i = 0; i < n; i++) o[i] = gb_msqrt(x[i]); }
