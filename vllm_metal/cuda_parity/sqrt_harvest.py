import sys, numpy as np, torch, triton, triton.language as tl
@triton.jit
def _k(X, R, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=1.0)
    tl.store(R + offs, tl.sqrt(x), mask=m)
def run(x):
    x = x.contiguous(); r = torch.empty_like(x); n = x.numel(); _k[((n + 1023) // 1024,)](x, r, n, BLOCK=1024); return r
man = torch.arange(1 << 23, device="cuda", dtype=torch.int32)
fl = lambda e: (man | ((e + 127) << 23)).view(torch.float32)
s0, s1 = run(fl(0)), run(fl(1))
for e in (-40, -20, -2, 2, 4, 30):
    assert torch.equal(run(fl(e)), s0 * 2.0 ** (e // 2)), e
    assert torch.equal(run(fl(e + 1)), s1 * 2.0 ** (e // 2)), e
print("sqrt.approx: exponent-pair independent; differs from IEEE sqrt in", int((s0 != fl(0).sqrt()).sum()) + int((s1 != fl(1).sqrt()).sum()), "of", 1 << 24)
np.savez_compressed("sqrt.npz", s0=s0.cpu().numpy(), s1=s1.cpu().numpy())
