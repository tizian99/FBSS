"""
fbss_frames.py - test frames for the numerical experiments, given as functions.

Both frames are "function frames" in the sense of fbss_gpu.fbss_gpu_func: a call
frame(idx) with a NumPy integer array idx returns the vectors v_j, j in idx, as the
rows of a torch tensor on the device. Nothing of size FrameSize x FrameDim is stored,
so frames with millions of vectors are possible, and the same vector comes out
identical whenever it is requested, in any order.

The frame is DEFINED as the single-precision values returned here: the Gaussian
entries are generated in single precision, and the Fourier entries are rounded to
single precision. Everything that is computed in double precision later (frame
operator for the final check, final matrix A, condition numbers) uses exactly these
values, so all statements refer to the same frame.

GaussianFrame(m, n, key)
    Real entries, independent and standard normal. Entry (j, k) is a fixed function
    of (key, j, k): the counter-based generator Philox4x32-10 (Salmon et al., SC'11,
    the generator behind NVIDIA's cuRAND), followed by the Box-Muller transform.
    "Counter-based" means: no state is carried from one number to the next; the
    numbers for row j are computed directly from j. That is what allows any row to
    be recomputed at any time.

HyperbolicCrossFrame(d, R, n, seed)
    v_j = ( exp(2 pi i <k, x_j>) )_{k in H_R^d},  x_j uniform in [0, 1)^d (i.i.d.),
    H_R^d = { k in Z^d : prod_l (1 + |k_l|) <= R }.
    The nodes are stored (n x d numbers); the phases <k, x_j> are computed in double
    precision and reduced modulo 1 before the exponential is taken in single precision.

hyperbolic_cross(d, R)     the frequency set as an (m, d) integer array
"""
from __future__ import annotations

import math

import numpy as np
import torch

# --------------------------------------------------------------------------- #
# Philox4x32-10 with 64-bit integer tensors (values kept in [0, 2^32))
# --------------------------------------------------------------------------- #
_M0, _M1 = 0xD2511F53, 0xCD9E8D57          # multipliers
_W0, _W1 = 0x9E3779B9, 0xBB67AE85          # key increments ("Weyl sequence")
_MASK = 0xFFFFFFFF


def _mulhilo(a, M):
    """High and low 32 bits of the 64-bit product a * M (a tensor, M a constant).
    torch has no unsigned 64-bit multiplication, so the product is assembled from
    16-bit pieces; every partial result stays below 2^34 and fits into int64."""
    a_lo, a_hi = a & 0xFFFF, a >> 16
    m_lo, m_hi = M & 0xFFFF, M >> 16
    ll = a_lo * m_lo
    mid = a_lo * m_hi + a_hi * m_lo + (ll >> 16)
    lo = ((mid & 0xFFFF) << 16) | (ll & 0xFFFF)
    hi = a_hi * m_hi + (mid >> 16)
    return hi, lo


def philox4x32(c0, c1, c2, c3, k0, k1, rounds=10):
    """Philox4x32 on int64 tensors (broadcasting); returns four tensors in [0, 2^32)."""
    for r in range(rounds):
        if r > 0:
            k0, k1 = (k0 + _W0) & _MASK, (k1 + _W1) & _MASK
        hi0, lo0 = _mulhilo(c0, _M0)
        hi1, lo1 = _mulhilo(c2, _M1)
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
    return c0, c1, c2, c3


def _uniform(x):
    """32-bit integers -> uniform numbers in (0, 1), single precision (24 bits)."""
    return ((x >> 8).to(torch.float32) + 0.5) * (2.0 ** -24)


class GaussianFrame:
    """Real Gaussian frame, n vectors in R^m, see the module docstring.

    key : two integers in [0, 2^32) (the Philox key), e.g. from numpy's SeedSequence.
    Counter of the four numbers for entries 4g, ..., 4g+3 of row j: (g, j mod 2^32,
    j div 2^32, 0). Box-Muller: (u0, u1) -> entries 4g, 4g+1; (u2, u3) -> 4g+2, 4g+3.
    """

    def __init__(self, m, n, key, device="cpu", max_elements=2 ** 20):
        self.m, self.n = int(m), int(n)
        self.k0, self.k1 = int(key[0]) & _MASK, int(key[1]) & _MASK
        self.dev = torch.device(device)
        self.groups = (self.m + 3) // 4
        self.g = torch.arange(self.groups, dtype=torch.int64, device=self.dev)
        # rows per internal block: bounds the temporary memory (~16 int64 arrays of
        # rows x groups elements; 2^20 elements -> about 128 MB)
        self.block = max(1, max_elements // self.groups)

    def __call__(self, idx):
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        out = torch.empty((idx.size, self.m), dtype=torch.float32, device=self.dev)
        two_pi = 2.0 * math.pi
        for b0 in range(0, idx.size, self.block):
            j = torch.as_tensor(idx[b0:b0 + self.block], device=self.dev)
            c1 = (j & _MASK)[:, None]
            c2 = (j >> 32)[:, None]
            c0 = self.g[None, :]
            zero = torch.zeros_like(c1)
            x0, x1, x2, x3 = philox4x32(c0, c1, c2, zero, self.k0, self.k1)
            r01 = torch.sqrt(-2.0 * torch.log(_uniform(x0)))
            r23 = torch.sqrt(-2.0 * torch.log(_uniform(x2)))
            t01, t23 = two_pi * _uniform(x1), two_pi * _uniform(x3)
            Z = torch.stack((r01 * torch.cos(t01), r01 * torch.sin(t01),
                             r23 * torch.cos(t23), r23 * torch.sin(t23)), dim=2)
            out[b0:b0 + j.numel()] = Z.reshape(j.numel(), 4 * self.groups)[:, :self.m]
        return out


# --------------------------------------------------------------------------- #
# Hyperbolic cross and the Fourier frame
# --------------------------------------------------------------------------- #
def hyperbolic_cross(d, R):
    """All k in Z^d with prod_l (1 + |k_l|) <= R, as an (m, d) int64 array, in
    lexicographic order."""
    d, R = int(d), int(R)
    out = []

    def rec(prefix, budget):            # budget = largest allowed remaining product
        if len(prefix) == d:
            out.append(tuple(prefix))
            return
        a_max = budget - 1              # 1 + |a| <= budget
        for a in range(-a_max, a_max + 1):
            rec(prefix + [a], budget // (1 + abs(a)))

    if R >= 1:
        rec([], R)
    return np.array(out, dtype=np.int64).reshape(-1, d)


def hyperbolic_cross_size(d, R):
    """|H_R^d| without listing the set."""
    from functools import lru_cache

    @lru_cache(None)
    def cnt(dd, RR):
        if dd == 0:
            return 1
        s, a = cnt(dd - 1, RR), 1
        while 1 + a <= RR:
            s += 2 * cnt(dd - 1, RR // (1 + a))
            a += 1
        return s
    return cnt(int(d), int(R))


class HyperbolicCrossFrame:
    """Fourier frame with frequencies H_R^d and n random nodes, see the module docstring.

    seed : anything numpy.random.default_rng accepts (the nodes are drawn with it).
    """

    def __init__(self, d, R, n, seed, device="cpu", max_elements=2 ** 22):
        self.d, self.R, self.n = int(d), int(R), int(n)
        self.dev = torch.device(device)
        K = hyperbolic_cross(d, R)
        self.m = K.shape[0]
        self.K = torch.as_tensor(K.T.astype(np.float64), device=self.dev)        # (d, m)
        X = np.random.default_rng(seed).random((self.n, self.d))
        self.X = torch.as_tensor(X, device=self.dev)                           # (n, d), double
        self.block = max(1, max_elements // self.m)

    def __call__(self, idx):
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        out = torch.empty((idx.size, self.m), dtype=torch.complex64, device=self.dev)
        for b0 in range(0, idx.size, self.block):
            j = torch.as_tensor(idx[b0:b0 + self.block], device=self.dev)
            phase = self.X[j] @ self.K                     # <x_j, k>, double
            phase -= torch.floor(phase)                    # modulo 1, exact in double
            t = (2.0 * math.pi) * phase.to(torch.float32)
            out[b0:b0 + j.numel()] = torch.complex(torch.cos(t), torch.sin(t))
        return out


# --------------------------------------------------------------------------- #
# Self-test (python fbss_frames.py [--device cuda])
# --------------------------------------------------------------------------- #
def _selftest(device="cpu"):
    ok = True
    # known-answer tests of Philox4x32-10 (Random123, kat_vectors)
    kat = [((0, 0, 0, 0), (0, 0), (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)),
           ((_MASK,) * 4, (_MASK, _MASK), (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd)),
           ((0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344), (0xa4093822, 0x299f31d0),
            (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1))]
    for ctr, key, expect in kat:
        got = philox4x32(*[torch.tensor([c], dtype=torch.int64) for c in ctr], key[0], key[1])
        got = tuple(int(g) for g in got)
        good = got == expect
        ok &= good
        print(f"Philox4x32-10 known answer {[hex(c) for c in ctr[:1]]}...: {'ok' if good else 'WRONG ' + str([hex(g) for g in got])}")
    # Gaussian frame: reproducible, order-independent, standard normal
    F = GaussianFrame(37, 10 ** 6, (12345, 678), device)
    a = F(np.array([5, 999_999, 17]))
    b = F(np.array([17, 5]))
    same = torch.equal(a[0], b[1]) and torch.equal(a[2], b[0])
    ok &= same
    Z = F(np.arange(20000)).double().cpu().numpy()
    mean, var = Z.mean(), Z.var()
    kurt = ((Z - mean) ** 4).mean() / var ** 2
    corr = np.abs(np.corrcoef(Z[:, :8].T) - np.eye(8)).max()
    good = abs(mean) < 0.01 and abs(var - 1) < 0.01 and abs(kurt - 3) < 0.05 and corr < 0.03
    ok &= good
    print(f"Gaussian frame: same rows in any order {same}; mean {mean:+.4f}, variance {var:.4f}, "
          f"kurtosis {kurt:.3f} (3 for normal), max correlation of columns {corr:.4f}: {'ok' if good else 'SUSPICIOUS'}")
    # hyperbolic cross: sizes, definition, frame vectors
    for d, R in ((1, 10), (2, 64), (3, 24), (5, 12)):
        K = hyperbolic_cross(d, R)
        prod = np.prod(1 + np.abs(K), axis=1)
        brute = None
        if d <= 3:
            rng = np.arange(-R, R + 1)
            G = np.stack(np.meshgrid(*([rng] * d), indexing="ij"), -1).reshape(-1, d)
            brute = int((np.prod(1 + np.abs(G), axis=1) <= R).sum())
        good = (K.shape[0] == hyperbolic_cross_size(d, R) and (prod <= R).all()
                and len({tuple(k) for k in K}) == K.shape[0] and (brute is None or brute == K.shape[0]))
        ok &= good
        print(f"H_{R}^{d}: {K.shape[0]} frequencies{'' if brute is None else f' (brute force {brute})'}: {'ok' if good else 'WRONG'}")
    H = HyperbolicCrossFrame(2, 16, 500, 7, device)
    V = H(np.array([3, 4])).cpu().numpy()
    x = np.random.default_rng(7).random((500, 2))[3:5]
    ref = np.exp(2j * np.pi * x @ hyperbolic_cross(2, 16).T)
    err = np.abs(V - ref).max()
    good = err < 1e-5
    ok &= good
    print(f"Fourier frame vectors vs direct formula: max error {err:.1e}: {'ok' if good else 'WRONG'}")
    print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED")
    return ok


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    raise SystemExit(0 if _selftest(ap.parse_args().device) else 1)
