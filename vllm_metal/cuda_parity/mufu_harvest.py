"""Runs on a Spark. Characterises the two hardware approximations the stock sampler kernel relies on
(MUFU.RCP behind Triton's '/', MUFU.EX2 behind tl.exp) and writes tables for the Mac-side emulation.
usage: mufu_harvest.py <out.npz>"""
import sys, numpy as np, torch, triton, triton.language as tl


@triton.jit
def _k(X, R, E, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=1.0)
    one = tl.full((BLOCK,), 1.0, tl.float32)
    tl.store(R + offs, one / x, mask=m)
    tl.store(E + offs, tl.exp2(x), mask=m)


def run(x):
    x = x.contiguous(); r = torch.empty_like(x); e = torch.empty_like(x); n = x.numel()
    _k[((n + 1023) // 1024,)](x, r, e, n, BLOCK=1024)
    return r, e


dev = "cuda"
man = torch.arange(1 << 23, device=dev, dtype=torch.int32)


def floats(exp):  # all positive floats with unbiased exponent exp
    return (man | ((exp + 127) << 23)).view(torch.float32)


# ---- RCP: table over [1,2); check that other exponents and the sign only shift the result
rcp1, _ = run(floats(0))
for e in (-30, -3, -1, 1, 2, 17, 40):
    r, _ = run(floats(e))
    assert torch.equal(r, rcp1 * 2.0 ** (-e)), e
r, _ = run(-floats(3))
assert torch.equal(r, -rcp1 / 8)
print("rcp: exponent/sign independent; differs from correctly rounded in",
      int((rcp1 != (1.0 / floats(0).double()).float()).sum()), "of", 1 << 23)

# ---- EX2: result depends on t only through trunc(t * 2^23) (sign-magnitude, 23 fraction bits; found with
# ex2_q.py: floor and round-to-nearest fail, trunc holds for 23..26 bits on every float of exponents -30..6).
B = 23
i = torch.arange(1 << B, device=dev, dtype=torch.float64) / 2.0 ** B
_, TP = run(i.float())        # ex2 on [0,1)
_, TN = run((-i).float())     # ex2 on (-1,0]
two = torch.tensor(2.0, dtype=torch.float64, device=dev)
bad = 0
for e in range(-40, 8):
    for sgn in (1.0, -1.0):
        t = floats(e) * sgn; _, y = run(t); td = t.double(); ip = torch.trunc(td)
        idx = torch.trunc((td - ip).abs() * 2.0 ** B).long()
        tab = TP if sgn > 0 else TN
        want = (tab[idx].double() * torch.pow(two, ip)).float()
        want = torch.where(want.abs() < 1.1754943508222875e-38, torch.zeros_like(want), want)   # FTZ
        n = int((y != want).sum()); bad += n
        if n: print("mismatch", e, sgn, n, t[y != want][:3].tolist(), y[y != want][:3].tolist(), want[y != want][:3].tolist())
print("ex2 tables verified on all floats with exponents -40..7, both signs; mismatches:", bad)
print("ex2 [0,1) differs from correctly rounded in", int((TP != torch.pow(two, i).float()).sum()), "of", 1 << B)
print("TN[i] == TP[2^23-i]/2:", int((TN[1:] != TP.flip(0)[:-1] / 2).sum()), "differences")
np.savez_compressed(sys.argv[1], rcp=rcp1.cpu().numpy(), ex2p=TP.cpu().numpy(), ex2n=TN.cpu().numpy())
print(torch.cuda.get_device_name(0), triton.__version__)
