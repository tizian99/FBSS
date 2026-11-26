"""
fbss_tridiag.py - Option B for fbss_gpu.py: full epochs with A0 = H T H^* (Householder
tridiagonalization) instead of an eigendecomposition A0 = Q Lambda Q^*.

FBSS needs Q only to make the resolvents cheap; the tridiagonal form does that too:
    (A - beta I)^{-1} = H (T - beta I + Yt Yt^*)^{-1} H^*,   Yt = H^* Y (rotated skip vectors),
with the same Woodbury formula as before and (T - beta I)^{-1} (a tridiagonal solve,
O(m) per vector) in place of the diagonal D = (Lambda - beta I)^{-1}. Candidates are
rotated with H^* (the reflectors, applied in blocks) instead of Q^*. Traces and the
safety checks use the eigenvalues of T (in double precision on the CPU). The
eigenvectors are never formed, so the device holds only the reflectors:

    B1  cuSOLVER's reduction (hetrd) in place on a full m x m array (via eigh_lean.py
        and nvmath-python; on the CPU, for tests, LAPACK). Peak about 1.1 matrices.
    B2  our own blocked reduction (LAPACK's zhetrd: panel step zlatrd and trailing
        update zher2k) on the lower triangle stored as column panels, about half a
        matrix. Any GPU.

T - lI and u I - T are definite as long as l < lambda_min(T) and u > lambda_max(T);
fbss_gpu ends an epoch before the lower barrier gets close to lambda_min(T) (the
eigenvalues of A0), so the solves never meet an indefinite matrix. The solver is
cyclic reduction (stable for definite tridiagonal matrices, log2(m) parallel steps).

PyTorch functions with other NumPy/SciPy names: see fbss_gpu.py. In addition:
    torch.linalg.solve_triangular(T, I, upper=True)  ~ scipy.linalg.solve_triangular
    torch.view_as_real / view_as_complex             ~ X.view(float) / X.view(complex)
"""
from __future__ import annotations

import math

import numpy as np
import scipy.linalg as SLA
import torch

_MiB = 2 ** 20


# --------------------------------------------------------------------------- #
# Cyclic reduction for definite tridiagonal systems (batched, many right-hand sides)
# --------------------------------------------------------------------------- #
def cr_factor(dd, e):
    """Cyclic reduction of the B tridiagonal matrices tridiag(e, dd[b], e).

    dd: (B, m) diagonals, e: (m-1,) off-diagonal (shared). The systems are padded
    with identity rows to M = 2^K - 1. Level s eliminates the unknowns i with
    i = h-1 (mod 2h), h = 2^s, from the equations i = 2h-1 (mod 2h). The returned
    coefficients a, b, c hold, for every equation, its values at the level where it
    was eliminated (they are not touched afterwards).
    """
    B, m = dd.shape
    K = max(1, math.ceil(math.log2(m + 1)))
    M = 2 ** K - 1
    b = torch.ones((B, M), dtype=dd.dtype, device=dd.device)
    b[:, :m] = dd
    a = torch.zeros_like(b)
    c = torch.zeros_like(b)
    if m > 1:
        a[:, 1:m] = e
        c[:, :m - 1] = e
    al, ga = [], []
    for s in range(K - 1):
        h = 2 ** s
        Ks, Ls, Rs = slice(2 * h - 1, M - h, 2 * h), slice(h - 1, M - 2 * h, 2 * h), slice(3 * h - 1, M, 2 * h)
        alpha = -a[:, Ks] / b[:, Ls]
        gamma = -c[:, Ks] / b[:, Rs]
        b[:, Ks] = b[:, Ks] + alpha * c[:, Ls] + gamma * a[:, Rs]
        a[:, Ks] = alpha * a[:, Ls]
        c[:, Ks] = gamma * c[:, Rs]
        al.append(alpha[:, None, :])
        ga.append(gamma[:, None, :])
    return dict(K=K, M=M, m=m, a=a[:, None, :], b=b[:, None, :], c=c[:, None, :], al=al, ga=ga)


def cr_solve(F, fac):
    """Solve the B systems of cr_factor for the right-hand sides F (B, N, m), real."""
    K, M, m = fac["K"], fac["M"], fac["m"]
    B, N, _ = F.shape
    f = torch.zeros((B, N, M + 2), dtype=F.dtype, device=F.device)   # index i stored at i + 1
    f[:, :, 1:m + 1] = F
    for s in range(K - 1):
        h = 2 ** s
        f[:, :, 2 * h:M - h + 1:2 * h] += (fac["al"][s] * f[:, :, h:M - 2 * h + 1:2 * h]
                                          + fac["ga"][s] * f[:, :, 3 * h:M + 1:2 * h])
    x = torch.zeros_like(f)
    a, b, c = fac["a"], fac["b"], fac["c"]
    root = 2 ** (K - 1) - 1
    x[:, :, root + 1] = f[:, :, root + 1] / b[:, :, root]
    for s in reversed(range(K - 1)):
        h = 2 ** s
        E = slice(h - 1, M, 2 * h)                                   # eliminated at level s
        x[:, :, h:M + 1:2 * h] = (f[:, :, h:M + 1:2 * h] - a[:, :, E] * x[:, :, 0:M + 1 - h:2 * h]
                                  - c[:, :, E] * x[:, :, 2 * h:M + 2:2 * h]) / b[:, :, E]
    return x[:, :, 1:m + 1]


# --------------------------------------------------------------------------- #
# Householder reflectors (LAPACK conventions, lower case)
# --------------------------------------------------------------------------- #
def _larfg(alpha, x):
    """Elementary reflector H = I - tau v v^* with H^* [alpha; x] = [beta; 0], beta real,
    v = [1; x * scale] (LAPACK zlarfg/dlarfg, without the rescaling of tiny norms).
    Device tensors only (no synchronisation). Returns beta, tau, scale."""
    xn2 = (x.real.square() + x.imag.square()).sum() if x.is_complex() else x.square().sum()
    ar = alpha.real if alpha.is_complex() else alpha
    ai = alpha.imag if alpha.is_complex() else torch.zeros_like(alpha)
    norm = torch.sqrt(ar * ar + ai * ai + xn2)
    beta = -torch.copysign(norm, ar)
    trivial = (xn2 == 0) & (ai == 0)
    safe = torch.where(trivial, torch.ones_like(beta), beta)
    if alpha.is_complex():
        tau = torch.complex((safe - ar) / safe, -ai / safe)
    else:
        tau = (safe - ar) / safe
    den = alpha - safe
    den = torch.where(trivial, torch.ones_like(den), den)
    scale = torch.where(trivial, torch.ones_like(den), 1.0 / den)
    tau = torch.where(trivial, torch.zeros_like(tau), tau)
    beta = torch.where(trivial, ar, beta)
    return beta, tau, scale


def _hemv_panels(P, bw, m, start, x):
    """y = A[start:, start:] x for the Hermitian matrix whose lower triangle is stored
    in the column panels P (panel p: rows p*bw..m-1, columns p*bw..; the strict upper
    triangle of each diagonal block is zero)."""
    y = torch.zeros_like(x)
    for p in range(start // bw, len(P)):
        c0 = p * bw
        nb = P[p].shape[1]
        a0 = max(start, c0)
        L = P[p][a0 - c0:, a0 - c0:nb]                    # rows a0.., columns a0..c0+nb-1
        w = L.shape[1]
        o = a0 - start
        xs = x[o:o + w]
        y[o:] += L @ xs
        y[o:o + w] += L.mH @ x[o:] - torch.diagonal(L).real.to(x.dtype) * xs
    return y


def reduce_panels(P, bw, m):
    """Blocked Householder tridiagonalization (LAPACK zhetrd, lower) in place on the
    column panels P. Returns d (m,), e (m-1,), tau (m-1,) as device tensors; the
    reflector of column j is stored below the subdiagonal of column j, with the
    implicit unit (set to 1) on the subdiagonal (as zlatrd leaves it)."""
    dev, dt = P[0].device, P[0].dtype
    rdt = torch.float64 if dt in (torch.float64, torch.complex128) else torch.float32
    d = torch.zeros(m, dtype=rdt, device=dev)
    e = torch.zeros(max(1, m - 1), dtype=rdt, device=dev)
    tau = torch.zeros(max(1, m - 1), dtype=dt, device=dev)
    for p in range(len(P)):
        c0, Pp = p * bw, P[p]
        nb = Pp.shape[1]
        W = torch.zeros((m - c0, nb), dtype=dt, device=dev)
        for t in range(nb):                               # zlatrd for this panel
            j = c0 + t
            col = Pp[t:, t]                               # A(j:, j)
            if t > 0:
                col -= Pp[t:, :t] @ W[t, :t].conj() + W[t:, :t] @ Pp[t, :t].conj()
            if dt.is_complex:
                col.imag[0] = 0                           # A(j, j) is real
            d[j] = col[0].real if dt.is_complex else col[0]
            if j < m - 1:
                beta, tj, scale = _larfg(col[1], col[2:])
                col[2:] *= scale
                e[j] = beta
                tau[j] = tj
                col[1] = 1.0
                v = col[1:]                               # rows j+1.. (unit first)
                wc = _hemv_panels(P, bw, m, j + 1, v)    # A(j+1:, j+1:) v, not yet updated
                if t > 0:
                    Vt, Wt = Pp[t + 1:, :t], W[t + 1:, :t]
                    wc -= Vt @ (Wt.mH @ v)
                    wc -= Wt @ (Vt.mH @ v)
                wc *= tj
                wc += (-0.5 * tj * (wc.conj() @ v)) * v
                W[t + 1:, t] = wc
        # trailing update A22 -= V W^* + W V^* of the later panels (zher2k)
        V, Wt = Pp[nb:], W[nb:]
        for q in range(p + 1, len(P)):
            o = q * bw - (c0 + nb)
            nq = P[q].shape[1]
            P[q] -= V[o:] @ Wt[o:o + nq].mH + Wt[o:] @ V[o:o + nq].mH
            P[q][:nq, :nq].tril_()                         # keep the strict upper triangle zero
    return d, e[:max(0, m - 1)], tau[:max(0, m - 1)]


def _wy_panel(Vt, Vb, tau):
    """Compact WY form H_1 ... H_nr = I - V T V^* of one panel (LAPACK zlarft,
    forward, columnwise): T^{-1} = diag(1/tau) + triu(V^* V, 1). Reflectors with
    tau = 0 (identities) get v = 0 and tau = 1, which keeps T^{-1} invertible."""
    zero = tau == 0
    if bool(zero.any()):
        Vt[:, zero] = 0
        if Vb is not None:
            Vb[:, zero] = 0
        tau = torch.where(zero, torch.ones_like(tau), tau)
    G = Vt.mH @ Vt
    if Vb is not None and Vb.shape[0]:
        G = G + Vb.mH @ Vb
    Tinv = torch.triu(G, 1) + torch.diag(1.0 / tau)
    eye = torch.eye(Tinv.shape[0], dtype=Tinv.dtype, device=Tinv.device)
    return torch.linalg.solve_triangular(Tinv, eye, upper=True)


# --------------------------------------------------------------------------- #
# The basis of an epoch
# --------------------------------------------------------------------------- #
class TridiagonalBasis:
    """A0 = H T H^* for one epoch (Option B), from the host matrix Ahost (Fortran
    order, lower triangle of A0, double precision).

    variant "B1": hetrd in place on a full device copy (eigh_lean's backend: cuSOLVER
    or, on the CPU, LAPACK); "B2": own reduction on lower-triangle column panels.
    rotate(V) gives the rows (H^* v)^T; factor(beta) and solve(F, fac) give the rows
    of (T - beta_b I)^{-1} f for both barriers; lam are the eigenvalues of T
    (= those of A0, ascending, float64 NumPy).
    """

    def __init__(self, Ahost, prec, dev, variant, panel=512):
        m = Ahost.shape[0]
        self.m, self.p, self.dev, self.variant = m, prec, dev, variant
        bw = max(1, min(int(panel), m))
        self.panels = []                                  # (c0, nr, Vt, Vb, conj(T))
        if variant == "B1":
            import eigh_lean
            be = eigh_lean._backend(dev)
            buf = torch.empty((m, m), dtype=prec.work, device=dev)
            step = max(1, (128 * _MiB) // (16 * m))
            X = Ahost.T                                   # LAPACK sees this memory as A (column-major)
            for i0 in range(0, m, step):
                buf[i0:i0 + step] = torch.from_numpy(X[i0:i0 + step]).to(prec.work).to(dev)
            rdt = prec.real
            d = torch.empty(m, dtype=rdt, device=dev)
            e = torch.empty(max(1, m - 1), dtype=rdt, device=dev)
            tau = torch.empty(max(1, m - 1), dtype=prec.work, device=dev)
            info = torch.zeros(1, dtype=torch.int32, device=dev)
            work = be.hetrd(buf, d, e, tau, info)
            if int(info[0]) != 0:
                raise RuntimeError(f"hetrd failed (info = {int(info[0])})")
            del work
            self.store = buf                              # keeps the reflectors alive
            # LAPACK's column j (reflector j in rows j+2.. of it) is row j of buf
            for c0 in range(0, m - 1, bw):
                nr = min(bw, m - 1 - c0)
                Vt = buf[c0:c0 + nr, c0 + 1:c0 + 1 + nr].T.clone()
                Vb = buf[c0:c0 + nr, c0 + 1 + nr:].T      # view, (m - c0 - 1 - nr) x nr
                self._add_panel(c0, nr, Vt, Vb, tau[c0:c0 + nr])
            e = e[:max(0, m - 1)]
        elif variant == "B2":
            P = []
            for c0 in range(0, m, bw):
                c1 = min(m, c0 + bw)
                blk = torch.from_numpy(Ahost[c0:, c0:c1]).to(dev, prec.work, copy=True)   # a copy: rows c0.., cols c0..c1-1
                blk[:c1 - c0, :c1 - c0].tril_()
                P.append(blk)
            d, e, tau = reduce_panels(P, bw, m)
            self.store = P
            for p_, Pp in enumerate(P):
                c0 = p_ * bw
                nr = min(Pp.shape[1], m - 1 - c0)
                if nr <= 0:
                    continue
                Vt = Pp[1:1 + nr, :nr].clone()
                Vb = Pp[1 + nr:, :nr]                     # view
                self._add_panel(c0, nr, Vt, Vb, tau[c0:c0 + nr])
        else:
            raise ValueError('variant must be "B1" or "B2".')
        self.d = d.to(torch.float64).cpu().numpy()
        self.e = e.to(torch.float64).cpu().numpy()
        self.d_dev = torch.from_numpy(self.d).to(dev)
        self.e_dev = torch.from_numpy(self.e).to(dev)
        if m > 1:
            self.lam = SLA.eigvalsh_tridiagonal(self.d, self.e, check_finite=False)
        else:
            self.lam = self.d.copy()

    def _add_panel(self, c0, nr, Vt, Vb, tau):
        Vt.copy_(torch.tril(Vt, -1))                      # strict lower part (stored reflectors)
        Vt.diagonal().fill_(1.0)                          # implicit units
        if Vb is not None and Vb.shape[0] == 0:
            Vb = None
        T = _wy_panel(Vt, Vb, tau.clone())
        self.panels.append((c0, nr, Vt, Vb, T.conj().resolve_conj()))

    def rotate(self, V):
        """Rows (H^* v)^T of the rows v^T of V (C x m): with H = H_1 ... H_P (panels,
        H_p = I - V_p T_p V_p^*), R_sub <- R_sub - (R_sub conj(V_p)) conj(T_p) V_p^T."""
        R = V.clone()
        for c0, nr, Vt, Vb, Tc in self.panels:
            top = R[:, c0 + 1:c0 + 1 + nr]
            Y = top.conj() @ Vt                           # conj(R_sub conj(V)) for the top block
            if Vb is not None:
                bot = R[:, c0 + 1 + nr:]
                Y = Y + bot.conj() @ Vb
            Y = Y.conj() @ Tc
            top -= Y @ Vt.T
            if Vb is not None:
                bot -= Y @ Vb.T
        return R

    def factor(self, beta):
        """Cyclic-reduction coefficients of T - beta_b I (beta: (2,) float64 tensor)."""
        return cr_factor(self.d_dev[None, :] - beta[:, None], self.e_dev)

    def solve(self, F, fac, max_bytes=256 * _MiB):
        """Rows of (T - beta_b I)^{-1} f for the rows f^T of F (N x m) and both b:
        (2, N, m), in double precision (the solves are cheap)."""
        N, m = F.shape
        cplx = F.is_complex()
        Fd = F.to(torch.complex128 if cplx else torch.float64)
        out = torch.empty((2, N, m), dtype=Fd.dtype, device=F.device)
        per = (fac["M"] + 2) * 8 * 2 * 2 * (2 if cplx else 1)      # bytes per row (f and x, 2 sides)
        step = max(1, max_bytes // per)
        for i0 in range(0, N, step):
            blk = Fd[i0:i0 + step]
            n = blk.shape[0]
            if cplx:
                Rr = torch.view_as_real(blk).permute(0, 2, 1).reshape(2 * n, m)   # (re, im) rows
            else:
                Rr = blk
            X = cr_solve(Rr[None].expand(2, -1, -1), fac)              # (2, 2n or n, m)
            if cplx:
                X = X.reshape(2, n, 2, m).permute(0, 1, 3, 2).contiguous()
                out[:, i0:i0 + n] = torch.view_as_complex(X)
            else:
                out[:, i0:i0 + n] = X
        return out
