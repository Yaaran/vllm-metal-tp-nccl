// Helper for the tensor-parallel Metal rank (see distributed/tensor_parallel.py).
//
//  mw_spin:  busy-wait until a 32-bit word in a shared MTLBuffer takes a value. The word is
//            written by the last kernel of a committed command buffer, so the CPU sees the
//            result about when the GPU finishes instead of when waitUntilCompleted wakes up.
//  mw_touch: keeps a trivial kernel running on a queue of its own while collectives are
//            arriving. An idle Apple GPU starts a newly committed command buffer 70-100 us
//            late; a busy one starts it after about 15 us. The kernel stops by itself
//            idle_ms after the last mw_touch.
//
// Build: clang -O2 -fobjc-arc -shared -framework Metal -framework Foundation -o libmetalwait.dylib metalwait.m
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <stdatomic.h>
#include <stdint.h>

static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_spin;
static id<MTLBuffer> g_buf;
static uint32_t g_spins = 20000;
static uint64_t g_idle_ticks;
static _Atomic uint64_t g_last_touch;
static atomic_int g_running;     // number of keep-alive chains in flight
static _Atomic uint64_t g_submitted;
static mach_timebase_info_data_t g_tb;

static uint64_t us_to_ticks(uint64_t us) { return us * 1000 * g_tb.denom / g_tb.numer; }

static void submit(void) {
  if (mach_absolute_time() - atomic_load(&g_last_touch) > g_idle_ticks) {
    atomic_fetch_sub(&g_running, 1);
    return;
  }
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g_spin];
    [e setBuffer:g_buf offset:0 atIndex:0];
    [e setBytes:&g_spins length:4 atIndex:1];
    [e dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> c) { submit(); }];
    [cb commit];
    atomic_fetch_add(&g_submitted, 1);
  }
}

// Returns 0 on success. spins: loop iterations of one keep-alive kernel; idle_ms: how long
// after the last mw_touch the keep-alive goes on.
int mw_init(uint32_t spins, uint32_t idle_ms) {
  @autoreleasepool {
    mach_timebase_info(&g_tb);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void spin(device float *b [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]])"
         " { float a = b[i]; for (uint j = 0; j < n; j++) a = a * 1.0000001f + 0.5f; b[i] = a; }\n"
        options:nil error:&err];
    if (!lib) return 2;
    g_spin = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"spin"] error:&err];
    if (!g_spin) return 3;
    g_queue = [dev newCommandQueue];
    g_buf = [dev newBufferWithLength:32 * 4 options:MTLResourceStorageModeShared];
    if (!g_queue || !g_buf) return 4;
    if (spins) g_spins = spins;
    g_idle_ticks = us_to_ticks((uint64_t)(idle_ms ? idle_ms : 20) * 1000);
    return 0;
  }
}

void mw_touch(void) {
  atomic_store(&g_last_touch, mach_absolute_time());
  if (g_queue && atomic_load(&g_running) == 0) {
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_running, &expected, 2)) {
      submit();   // two chains, so one is always in flight while the other is resubmitted
      submit();
    }
  }
}

uint64_t mw_submitted(void) { return atomic_load(&g_submitted); }
int mw_running(void) { return atomic_load(&g_running); }

// 1 when *p == value was seen, 0 on timeout.
int mw_spin(const volatile int32_t *p, int32_t value, uint64_t timeout_us) {
  for (int i = 0; i < 64; i++) if (*p == value) return 1;
  if (!g_tb.denom) mach_timebase_info(&g_tb);
  uint64_t end = mach_absolute_time() + us_to_ticks(timeout_us);
  for (;;) {
    for (int i = 0; i < 256; i++) if (*p == value) return 1;
    if (mach_absolute_time() > end) return *p == value;
  }
}
