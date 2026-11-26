"""
fbss.py - Fast BSS (FBSS) weighted frame subsampling.

Implements Algorithm 2 (FBSS) of

    T. Sommerfeld, "Acceleration of the BSS Algorithm", arXiv:2610.35474 (2026),

and Algorithm 1 (BSS) as a reference implementation for testing.

Storage convention: Frame has shape (FrameSize, FrameDim) and its j-th ROW is
the frame vector v_j. Rotated vectors are stored as rows too:
(Q^* v)^T = v^T conj(Q).

Output: A = sum_j Weights[j] v_j v_j^* and Weights >= 0 with
|supp(Weights)| <= ceil(oversampling^2 FrameDim) and (Theorem 2.3)

    FrameBound_L I <= A <= (1 + Stability) * gamma * FrameBound_U I,
    gamma = (oversampling + 1)^2 / ((oversampling - 1)(oversampling - min_OS)).

Every eigendecomposition starts an "epoch"; the following iterations of the
epoch use the Sherman-Morrison-Woodbury formula. There are two kinds of epochs:

* full epochs (Algorithm 2 as written): A = Q Lambda Q^* from a full Hermitian
  eigendecomposition, all vectors are rotated by Q^*.
* low-rank epochs (while few updates have been made): A has rank <= k, where k
  is the number of updates so far, so A = Q_k Lambda_k Q_k^* with only k
  eigenvectors (from an SVD of the k weighted update vectors). On the
  complement of span(Q_k), A is 0, so D = (Lambda - Bar I)^{-1} is a constant
  d0 there. Hence every quantity of the algorithm can be written with the
  k-dimensional partial rotation Q_k^* v, the norm |v|^2 and the unrotated
  skip vectors; see the comments in fbss(). The very first epoch (A = 0) is
  the case k = 0, which needs no eigendecomposition and no rotation.

Line numbers in comments refer to Algorithm 2 in the paper.
"""
from __future__ import annotations

import bisect
import heapq
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as SLA
import scipy.linalg.blas as BLAS
import scipy.linalg.lapack as LAPACK
import scipy.sparse.linalg as SSL


# --------------------------------------------------------------------------- #
# Constants of the method
# --------------------------------------------------------------------------- #
def min_oversampling(ratio: float) -> float:
    """min_OS = kappa(b/a) from (2.1)."""
    t = 0.5 * (ratio + 1.0)
    return t + math.sqrt(max(t * t - 1.0, 0.0))


def gamma_constant(oversampling: float, min_OS: float) -> float:
    """gamma from (2.5)."""
    return (oversampling + 1.0) ** 2 / ((oversampling - 1.0) * (oversampling - min_OS))


@dataclass
class FBSSResult:
    A: np.ndarray            # new (rescaled) frame matrix, FrameDim x FrameDim, Hermitian
    Weights: np.ndarray      # length FrameSize; positive entries = subframe
    Support: np.ndarray      # indices j with Weights[j] > 0
    FrameBound_L: float
    FrameBound_U: float
    min_OS: float
    gamma: float
    Bar_L: float             # final lower barrier (before rescaling)
    Bar_U: float             # final upper barrier (before rescaling)
    n_eigh: int              # full epochs (Hermitian eigendecompositions)
    n_svd: int               # low-rank epochs with an SVD (the epoch with A = 0 not counted)
    n_fallbacks: int         # iterations where no vector passed the test (rounding)
    oversampling: float = float("nan")   # oversampling actually used (see round_oversampling)
    MaxVectors: int = 0      # number of iterations = ceil(oversampling^2 FrameDim) >= |Support|
    SkipsHistory: list = field(default_factory=list)   # length of every epoch
    SupportWeights: np.ndarray = None   # Weights[Support]; the only weights for frame functions
    MemoryPlan: dict = None             # memory plan of the function versions (fbss_func etc.)
    BoundsInfo: dict = None             # how estimated frame bounds were obtained and certified
    Deflation: dict = None              # iterations with deflation and largest |N| (fbss, fbss_func)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _prepare(Frame, FrameBound_L, FrameBound_U):
    Frame = np.asarray(Frame)
    if Frame.ndim != 2:
        raise ValueError("Frame must be a 2-D array (FrameSize x FrameDim), one vector per row.")
    dtype = np.result_type(Frame.dtype, np.float64)
    Frame = np.ascontiguousarray(Frame, dtype=dtype)
    if FrameBound_L is None or FrameBound_U is None:
        ev = SLA.eigh(_frame_operator(Frame), lower=True, eigvals_only=True,
                      driver="evr", check_finite=False)
        FrameBound_L = float(ev[0]) if FrameBound_L is None else float(FrameBound_L)
        FrameBound_U = float(ev[-1]) if FrameBound_U is None else float(FrameBound_U)
    if not FrameBound_L > 0:
        raise ValueError("FrameBound_L must be > 0 (the vectors must span C^FrameDim).")
    if FrameBound_U < FrameBound_L:
        raise ValueError("Need FrameBound_L <= FrameBound_U.")
    return Frame, dtype, float(FrameBound_L), float(FrameBound_U)


def _frame_operator(Frame):
    """Lower triangle of the frame operator sum_j v_j v_j^* = Frame^T conj(Frame).

    zherk/dsyrk compute only one triangle (half the work of a full product).
    Frame.T is an F-contiguous view of the C-contiguous Frame, so nothing is copied.
    """
    herk = BLAS.zherk if np.iscomplexobj(Frame) else BLAS.dsyrk
    return herk(1.0, Frame.T, trans=0, lower=1)


def _iterations_and_oversampling(oversampling, FrameDim, round_oversampling):
    """Number of iterations ceil(oversampling^2 FrameDim) and the oversampling to use.

    The number of selected vectors is bounded by the integer n_iter, so raising
    oversampling to sqrt(n_iter / FrameDim) (i.e. oversampling^2 FrameDim = n_iter
    exactly) keeps that bound but lowers gamma in (2.5), which decreases in
    oversampling. If oversampling^2 FrameDim is already an integer, nothing changes.
    The ceiling is taken once, with a relative tolerance against rounding errors
    (e.g. 2.0000000000000004 * 50 must give 100, not 101), and n_iter is then used
    directly as the loop count, never recomputed from the raised value.
    """
    x = oversampling * oversampling * FrameDim
    n_iter = int(round(x)) if abs(x - round(x)) <= 1e-12 * x else math.ceil(x)
    if round_oversampling:
        oversampling = math.sqrt(n_iter / FrameDim)
    return n_iter, oversampling


def _weighted_gram(herk, trans, Y, d):
    """Lower triangle of the r x r matrix with entries sum_a conj(Y[i, a]) d[a] Y[j, a]
    (= Y^* diag(d) Y in the column notation of the paper) for real d, via herk.

    herk computes X^H X for one matrix X, so d is split by sign:
    sum over d_a >= 0 of |d_a| ...  minus  sum over d_a < 0 of |d_a| ..., each with
    X = Y * sqrt(|d|) restricted to those columns. The upper triangle is zero.
    """
    neg = d < 0
    if not neg.any():
        return herk(1.0, (Y * np.sqrt(d)).T, trans=trans, lower=1)
    if neg.all():
        return herk(-1.0, (Y * np.sqrt(-d)).T, trans=trans, lower=1)
    pos = ~neg
    C = herk(1.0, (Y[:, pos] * np.sqrt(d[pos])).T, trans=trans, lower=1)
    return herk(-1.0, (Y[:, neg] * np.sqrt(-d[neg])).T, beta=1.0, c=C, trans=trans,
                lower=1, overwrite_c=1)


def _fill_upper(M):
    """Full Hermitian matrix from a lower triangle whose upper part is zero."""
    return M + np.tril(M, -1).conj().T


def _shift_intervals(BarUpInit_L, BarUpInit_U, min_OS, PotO0_L, PotO_L, PotO0_U, PotO_U):
    """Admissible intervals (2.2) for BarUp_L and BarUp_U."""
    lo_L = 1.0 / BarUpInit_L
    den = BarUpInit_L - min_OS * (PotO0_L - PotO_L)
    hi_L = max(lo_L, 1.0 / den) if den > 0 else lo_L
    hi_U = 1.0 / BarUpInit_U
    den = BarUpInit_U + PotO0_U - PotO_U
    lo_U = min(hi_U, 1.0 / den) if den > 0 else hi_U
    return (lo_L, hi_L), (lo_U, hi_U)


def _preferred_shifts(shift, iv_L, iv_U):
    """Preferred BarUp_L, BarUp_U from (2.2), and the other end of the BarUp_L interval.

    shift="constant": BarUp_L = 1/BarUpInit_L, BarUp_U = 1/BarUpInit_U (classical shifts)
    shift="variable": largest admissible BarUp_L, smallest admissible BarUp_U.
    """
    (lo_L, hi_L), (lo_U, hi_U) = iv_L, iv_U
    if shift == "variable":
        return hi_L, lo_U, lo_L
    if shift == "constant":
        return lo_L, hi_U, hi_L
    raise ValueError("shift must be 'constant' or 'variable'")


# CheckEigvals below is an ascending Python list of floats (not a NumPy array):
# bisect.bisect_left (binary search from Python's standard library) on a list is
# about 10 times faster than np.searchsorted for a single value.

def _shift_tol(CheckEigvals, Bar_L):
    """Minimal distance between the new lower barrier and any eigenvalue."""
    return 1e-10 * max(1.0, abs(CheckEigvals[0]), abs(CheckEigvals[-1]), abs(Bar_L))


def _is_safe(CheckEigvals, x, tol):
    """True if x has distance > tol to all entries of the ascending list CheckEigvals."""
    i = bisect.bisect_left(CheckEigvals, x)      # CheckEigvals[i-1] < x <= CheckEigvals[i]
    if i > 0 and x - CheckEigvals[i - 1] <= tol:
        return False
    if i < len(CheckEigvals) and CheckEigvals[i] - x <= tol:
        return False
    return True


def _shift_fallback(CheckEigvals, x_pref, x_other, tol):
    """Line 11, rare case: the preferred new lower barrier x_pref is too close to an
    eigenvalue. Move it (towards x_other, i.e. staying inside the admissible
    interval) just past that eigenvalue; repeat while it hits the next one of a
    cluster. Since CheckEigvals is sorted, the next eigenvalue is the neighbour.
    """
    direction = 1.0 if x_other >= x_pref else -1.0
    x = x_pref
    while not _is_safe(CheckEigvals, x, tol):
        i = bisect.bisect_left(CheckEigvals, x)
        cands = [CheckEigvals[t] for t in (i - 1, i) if 0 <= t < len(CheckEigvals)]
        nearest = min(cands, key=lambda e: abs(e - x))
        x = nearest + 2.0 * tol * direction
        if (x - x_other) * direction > 0:
            warnings.warn("No admissible lower barrier safely away from the eigenvalues; "
                          "using one just outside the interval (2.2).")
            return x
    return x


class _CandidateOrder:
    """The order in which the candidates are tried in an iteration. The paper leaves
    it open ("for v in V"); every order gives Theorem 2.3.

    "best-first" (default): by the score P_L - P_U a candidate had when it was last
        evaluated, highest first. Candidates never evaluated count as +infinity, so
        they come first, by position (the first pass runs through the frame in
        order). Ties by position.
    "cyclic": from the position after the last selected vector.

    Use per iteration:
        for idx in order.blocks(first, cap):     # positions to try, in this order
            ... evaluate them, stop at the first admissible one ...
        order.commit(k, scores, j)
    k: number of positions tried up to and including the selected one j (all tried
    positions if none was admissible), scores: their scores (in the order tried).
    Only these k scores are stored, so the selection does not depend on the sizes
    of the blocks (first doubles up to cap) in which candidates are evaluated.
    """

    def __init__(self, FrameSize, kind="best-first"):
        if kind not in ("best-first", "cyclic"):
            raise ValueError('order must be "best-first" or "cyclic".')
        self.n, self.kind = FrameSize, kind
        self.last = -1
        self.cursor = 0           # best-first: positions >= cursor were never evaluated
        self.heap = []            # best-first: (-score, position), evaluated (or put back)
        self._popped = []

    def _next(self):
        """Next position of the best-first order (None when exhausted)."""
        if self.cursor < self.n and (not self.heap or (-math.inf, self.cursor) < self.heap[0]):
            item = (-math.inf, self.cursor)
            self.cursor += 1
        elif self.heap:
            item = heapq.heappop(self.heap)
        else:
            return None
        self._popped.append(item)
        return item[1]

    def blocks(self, first, cap):
        size = max(1, min(int(first), int(cap)))
        if self.kind == "cyclic":
            start = (self.last + 1) % self.n
            b, end, wrapped = start, self.n, start == 0
            while True:
                e = min(b + size, end)
                yield np.arange(b, e)
                size = min(2 * size, cap)
                b = e
                if b == end:
                    if wrapped:
                        return
                    b, end, wrapped = 0, start, True
        self._popped = []
        while True:
            out = []
            while len(out) < size:
                q = self._next()
                if q is None:
                    break
                out.append(q)
            if not out:
                return
            yield np.array(out, dtype=np.int64)
            size = min(2 * size, cap)

    def abort(self):
        """Undo the blocks of an interrupted iteration (out-of-memory recovery): the
        popped candidates go back unchanged, as if never looked at."""
        for item in self._popped:
            heapq.heappush(self.heap, item)
        self._popped = []

    def commit(self, k, scores, j):
        self.last = int(j)
        if self.kind != "best-first":
            return
        for t, item in enumerate(self._popped):
            if t < k:   # tried: store its score
                heapq.heappush(self.heap, (-float(scores[t]), item[1]))
            else:       # evaluated beyond the selected one: as if never looked at
                heapq.heappush(self.heap, item)
        self._popped = []


def _cyclic_chunks(start, FrameSize, chunk):
    """Chunks [b, e) covering start, ..., FrameSize-1, 0, ..., start-1 in this order.

    The chunk size starts at 1 and doubles after every chunk up to the cap
    `chunk`: usually the first candidates are admissible, and if not, the
    per-chunk overhead quickly becomes negligible.
    """
    size = 1
    b, end, wrapped = start, FrameSize, start == 0
    while True:
        e = min(b + size, end)
        yield b, e
        size = min(2 * size, chunk)
        b = e
        if b == end:
            if wrapped:
                return
            b, end, wrapped = 0, start, True


def _hermitian_from_lower(A):
    """Full Hermitian matrix from the lower triangle of A."""
    return np.tril(A) + np.tril(A, -1).conj().T


def _real_view(X):
    """X as a real array without copying: each complex entry a + ib becomes the two
    neighbouring real entries a, b, so a (c, m) complex array is seen as a (c, 2m)
    real array. Real arrays are returned unchanged. Needs a contiguous last axis."""
    if X.dtype.kind != "c":
        return X
    if X.strides[-1] != X.itemsize:
        X = np.ascontiguousarray(X)
    return X.view(np.float64)


def _rowsum_abs2(X):
    """out[i] = sum_j |X[i, j]|^2, the squared norm of every row of X."""
    # With R = real view of X, |a + ib|^2 = a*a + b*b, so out[i] = sum_j R[i, j] * R[i, j].
    # np.einsum("ij,ij->i", R, R) computes exactly this: the index j appears in the
    # inputs but not in the output "->i", so it is summed over. It replaces
    # np.sum(np.square(X.real) + np.square(X.imag), axis=1) without creating the
    # temporary arrays X.real**2, X.imag**2 and their sum.
    R = _real_view(X)
    return np.einsum("ij,ij->i", R, R)


def _rowsum_re_conj_prod(X, Y):
    """out[i] = Re sum_j conj(X[i, j]) * Y[i, j] for every row i."""
    # Re(conj(a + ib) (c + id)) = a*c + b*d, i.e. the ordinary dot product of the real
    # views. np.einsum("ij,ij->i", RX, RY) gives out[i] = sum_j RX[i, j] * RY[i, j]
    # (see _rowsum_abs2). It replaces
    # np.sum(X.real * Y.real + X.imag * Y.imag, axis=1) without temporary arrays.
    return np.einsum("ij,ij->i", _real_view(X), _real_view(Y))


class _SmallInverse:
    """Inverse of a small square matrix via LAPACK getrf + getri directly."""

    def __init__(self, dtype):
        self.getrf, self.getri, self.potrf, self.potri = LAPACK.get_lapack_funcs(
            ("getrf", "getri", "potrf", "potri"), dtype=dtype)

    def positive_definite(self, M):
        """Inverse of a Hermitian positive definite M via Cholesky M = L L^* (potrf)
        and potri, which returns the lower triangle of M^{-1}. About half the work of
        LU, but measured faster only for large matrices. Falls back to LU if M is
        numerically not positive definite."""
        c, info = self.potrf(M, lower=1)          # c: lower triangle L, upper part zero
        if info != 0:
            return self(M)
        inv, info = self.potri(c, lower=1, overwrite_c=1)
        if info != 0:
            return self(M)
        return _hermitian_from_lower(inv)

    def __call__(self, M):
        lu, piv, info = self.getrf(M, overwrite_a=1)
        if info != 0:
            raise np.linalg.LinAlgError(f"getrf failed (info = {info})")
        inv, info = self.getri(lu, piv, overwrite_lu=1)
        if info != 0:
            raise np.linalg.LinAlgError(f"getri failed (info = {info})")
        return inv


def _identity_plus(M, sign):
    """I + sign * M, computed in place in M (M must be a fresh square array)."""
    if sign < 0:
        np.negative(M, out=M)
    M.flat[:: M.shape[0] + 1] += 1.0     # every (r+1)-th entry of the flat array is diagonal
    return M


def _eigh(A):
    """All eigenpairs of the Hermitian A from its lower triangle (MRRR, fallback D&C)."""
    try:
        return SLA.eigh(A, lower=True, driver="evr", check_finite=False)
    except (np.linalg.LinAlgError, ValueError):
        return SLA.eigh(A, lower=True, driver="evd", check_finite=False)


def _svd_rows(U):
    """Squared singular values and right singular vectors (rows of vh) of U (k x m, k <= m)."""
    k = U.shape[0]
    try:
        _, Singvals, vh = SSL.svds(U, k=k, solver="propack", return_singular_vectors="vh",
                                   maxiter=k << 3)
    except Exception:
        _, Singvals, vh = SLA.svd(U, full_matrices=False, check_finite=False)
    return np.square(Singvals), vh


class _SkipsController:
    """Adaptive choice of the epoch length (skip number).

    One epoch costs E (eigendecomposition) plus c(0) + ... + c(s-1), where c(r)
    is the time of an iteration with r stored skip vectors; c grows with r
    (Woodbury products of size r). The average cost per iteration

        g(s) = (E + c(0) + ... + c(s-1)) / s

    is minimal for the first s with c(s) >= g(s). After every epoch, E and a
    quadratic fit of the measured c(r) (both smoothed over epochs) give the
    length of the next epoch, which may at most double or halve.
    """

    def __init__(self, Skips, Skips_max):
        self.Skips, self.Skips_max = Skips, Skips_max
        self.E = self.coef = self.kind = None
        self.cur_E, self.cur_kind, self.samples = 0.0, None, []

    def start_epoch(self, E, kind):
        self.cur_E, self.cur_kind, self.samples = E, kind, []

    def record(self, r, t):
        self.samples.append((r, t))

    def end_epoch(self):
        if self.cur_kind == "zero" or len(self.samples) < 3:
            return self.Skips
        r, t = np.array(self.samples).T
        coef = np.polyfit(r, t, 2)
        if self.coef is None or self.kind != self.cur_kind:
            self.E, self.coef = self.cur_E, coef            # new kind of epoch: start afresh
        else:
            self.E = 0.5 * (self.E + self.cur_E)
            self.coef = 0.5 * (self.coef + coef)
        self.kind = self.cur_kind
        s_lo = max(1, self.Skips // 2)
        s_hi = max(s_lo, min(2 * self.Skips, self.Skips_max))
        c = np.maximum(np.polyval(self.coef, np.arange(s_hi)), 0.0)
        g = (self.E + np.cumsum(c)) / np.arange(1, s_hi + 1)
        self.Skips = s_lo + int(np.argmin(g[s_lo - 1:]))
        return self.Skips


# --------------------------------------------------------------------------- #
# FBSS (Algorithm 2)
# --------------------------------------------------------------------------- #
def _deflation_L(DL, Eigvals, Bar_L, thr):
    """Deflation of the lower side in a full epoch (exact reformulation).

    Within an epoch, D_L = (Lambda0 - l I)^{-1} uses the eigenvalues Lambda0 of the
    start of the epoch. When the lower barrier l approaches one of them (the
    eigenvalues of the current A have already moved up), D_L gets a huge entry
    while the true resolvent (A - l I)^{-1} stays moderate, and the Woodbury
    formula has to cancel the huge numbers; its rounding errors grow like the
    square of this growth. For i in N = {i : |D_L,i| > thr}, the diagonal entry
    g_i = lambda0_i - l is replaced by p_i = 2/thr and the difference moves into
    the low-rank part:
        Lambda0 - l I + Y Y^* = P + U C U^*,  U = [Y, e_N],  C = diag(I, g_N - p_N),
        (A - l I)^{-1} = Q (P^{-1} - P^{-1} U (C^{-1} + U^* P^{-1} U)^{-1} U^* P^{-1}) Q^*.
    Since |g_i| < 1/thr on N, P^{-1} <= thr/2 and |C^{-1}| <= thr: nothing large
    has to cancel. Returns N (None if empty), P^{-1} on N and C^{-1} on N.
    The upper side never needs this: u moves away from the old eigenvalues.
    """
    N = np.flatnonzero(np.abs(DL) > thr)
    if N.size == 0:
        return None, None, None
    g = Eigvals[N] - Bar_L
    return N, np.full(N.size, thr / 2.0), 1.0 / (g - 2.0 / thr)


def fbss(Frame, oversampling, Skips=None, Skips_max=None, Stability=0.0, FrameBound_L=None,
         FrameBound_U=None, shift="variable", chunk=256, full_rotation=False,
         svd_ratio=0.6, herk_min=64, round_oversampling=True, deflate_growth=50.0) -> FBSSResult:
    """Fast BSS weighted subsampling (Algorithm 2 of arXiv:2610.35474).

    Parameters
    ----------
    Frame : (FrameSize, FrameDim) array, real or complex; ROW j is the vector v_j.
    oversampling : sigma in the paper, must exceed min_OS = kappa(b/a).
            At most ceil(oversampling^2 * FrameDim) vectors are selected.
    Skips : skip number s in [1, FrameDim] (epoch length). None (default):
            adaptive, starting at ceil(FrameDim^(2/3)), see _SkipsController.
            An integer fixes it; Skips = 1 is plain BSS.
    Skips_max : upper bound for the adaptive Skips (default FrameDim).
    Stability : Delta >= 0 (threshold in Line 26).
    FrameBound_L, FrameBound_U : frame bounds a, b; computed if omitted.
    shift : "variable" (default) or "constant" barrier shifts, see (2.2).
    chunk : maximal number of candidate vectors evaluated at once. Candidates
            are tested in cyclic order starting after the previously selected
            vector, and the first admissible one is taken. Within an iteration
            the chunk size starts at 1 and doubles up to this cap.
    full_rotation : if True, every eigendecomposition is followed by the
            rotation of the whole frame (Line 8). If False (default), vectors
            are rotated only when they are examined (Remark 2.5).
    svd_ratio : while the number k of performed updates satisfies
            k <= svd_ratio * FrameDim, epochs are low-rank epochs (see module
            docstring); otherwise full epochs. Set to 0 to always use full epochs
            (except for the first one, where A = 0).
    herk_min : threshold for "large r": with at least this many skip vectors, the
            r x r Woodbury matrices are computed with herk (one triangle, half the
            arithmetic) instead of one stacked gemm, and the U-side inverse with a
            Cholesky decomposition instead of LU. Both only pay off for large r;
            the best value depends on the BLAS library (measured here: 48 to 64).
    round_oversampling : if True (default), oversampling is raised to
            sqrt(ceil(oversampling^2 FrameDim) / FrameDim): the same maximal
            number of vectors, but a smaller gamma. False uses it as given.
    deflate_growth : in full epochs, entries of D_L that have grown by more than this
            factor during the epoch (relative to max|D_L| / tr (A - l I)^{-1} at its
            start) are deflated, an exact reformulation that keeps long epochs
            accurate (see _deflation_L). Default 50; rounding errors may then grow
            by at most about 50^2 ~ 2500 eps ~ 5e-13. 0 switches deflation off. In
            short epochs nothing grows and the standard formula runs unchanged.
    """
    Frame, dtype, FrameBound_L, FrameBound_U = _prepare(Frame, FrameBound_L, FrameBound_U)
    FrameSize, FrameDim = Frame.shape
    is_complex = np.iscomplexobj(Frame)
    min_OS = min_oversampling(FrameBound_U / FrameBound_L)
    if not oversampling > min_OS:
        raise ValueError(f"oversampling = {oversampling} must exceed min_OS = {min_OS:.6g}. "
                         "Increase it or use fbss_parseval().")
    if Stability < 0:
        raise ValueError("Stability must be >= 0.")
    Skips_max = FrameDim if Skips_max is None else int(min(max(Skips_max, 1), FrameDim))
    adaptive = Skips is None
    if adaptive:
        Skips = min(max(1, math.ceil(FrameDim ** (2.0 / 3.0))), Skips_max)
        controller = _SkipsController(Skips, Skips_max)
    else:
        Skips = min(max(int(Skips), 1), FrameDim)
    n_iter, oversampling = _iterations_and_oversampling(oversampling, FrameDim, round_oversampling)
    gamma = gamma_constant(oversampling, min_OS)
    threshold = FrameBound_L * Stability / FrameSize * (1.0 - 1.0 / oversampling)
    herk = BLAS.zherk if is_complex else BLAS.dsyrk   # rank-r update of the lower triangle only
    herk_trans = 2 if is_complex else 1               # X^H X (complex) or X^T X (real)
    inv_small = _SmallInverse(dtype)

    # Lines 1-3: initialisation
    A = np.zeros((FrameDim, FrameDim), dtype=dtype, order="F")   # only lower triangle is kept
    Weights = np.zeros(FrameSize)
    BarUpInit_L = 1.0 + Stability
    BarUpInit_U = (FrameBound_L / FrameBound_U) * (oversampling - 1.0) / (oversampling + 1.0)
    Bar_L = -FrameDim * oversampling * min_OS / BarUpInit_L
    Bar_U = FrameDim * oversampling / BarUpInit_U
    PotO0_L, PotO0_U = FrameDim / (-Bar_L), FrameDim / Bar_U     # potentials of A = 0
    svd_max = min(FrameDim, int(math.floor(svd_ratio * FrameDim)))
    UpdateVectors = np.empty((svd_max, FrameDim), dtype=dtype)   # rows: w * Frame[j]
    FrameNorms2 = _rowsum_abs2(Frame)                # |v_j|^2

    # Per-epoch storage (rows), for at most cap skip vectors:
    #   SkipVectors: full epochs w * (Q^* v)^T; low-rank epochs w * v^T
    #   SkipVectorsK: low-rank epochs w * (Q_k^* v)^T;  SkipGram = Y~^* Y~ (low-rank epochs)
    #   EpochUpdates: w * v^T, added to A with one rank-r update at the end of the epoch
    #   WoodburyBuf, WoodburyBufK: right-hand sides of the stacked Woodbury product
    def allocate_epoch_storage(cap):
        S = np.zeros((cap, FrameDim), dtype=dtype)
        SK = np.zeros((cap, max(svd_max, 1)), dtype=dtype)
        return (S, S.conj() if is_complex else S, SK, SK.conj() if is_complex else SK,
                np.zeros((cap, cap), dtype=dtype), np.zeros((cap, FrameDim), dtype=dtype),
                np.empty((4 * cap, FrameDim), dtype=dtype),
                np.empty(4 * cap * max(svd_max, 1), dtype=dtype))
    cap = Skips
    (SkipVectors, SkipVectorsConj, SkipVectorsK, SkipVectorsKConj, SkipGram, EpochUpdates,
     WoodburyBuf, WoodburyBufK) = allocate_epoch_storage(cap)

    RotBuffer = None                # flat buffer; viewed as (FrameSize, k) or (FrameSize, FrameDim)
    RotEpoch = None
    epoch = -1
    Skips_current = 0
    PotN_L = PotN_U = ScaProds1_L = ScaProds2_L = ScaProds1_U = ScaProds2_U = w = None
    last = -1
    # average number of positions the cyclic search advances per iteration
    # (exponential moving average); used to rotate vectors ahead in blocks
    AvgAdvance = 1.0
    n_eigh = n_svd = n_fallback = 0
    defl_base, n_defl_it, max_defl = None, 0, 0           # deflation (see _deflation_L)
    SkipsHistory = []
    epoch_len = 0

    for it in range(n_iter):                                     # Line 4
        if Skips_current == 0:                                   # Lines 5-8: new epoch
            t0 = time.perf_counter()
            if it == 0:                                          # A = 0: k = 0
                low_rank, k, kind = True, 0, "zero"
                Eigvals = np.zeros(0)
                CheckEigvals = [0.0]
            elif it <= svd_max:                                  # rank(A) <= k = it
                low_rank, k, kind = True, it, "svd"
                Eigvals, vh = _svd_rows(UpdateVectors[:k])
                # rows of U are w v^T, so A = U^T conj(U) has eigenvectors vh^T:
                # Q_k = vh^T, and the row form of Q_k^* v is v^T conj(Q_k) = v^T vh^H
                EigvecsConj = vh.conj().T if is_complex else vh.T
                CheckEigvals = [0.0] + np.sort(Eigvals).tolist()
                n_svd += 1
            else:
                low_rank, k, kind = False, FrameDim, "eigh"
                Eigvals, Eigvecs = _eigh(A)                      # ascending
                EigvecsConj = Eigvecs.conj() if is_complex else Eigvecs
                CheckEigvals = Eigvals.tolist()
                n_eigh += 1
            epoch += 1
            if k > 0:
                if RotBuffer is None:
                    RotBuffer = np.empty(FrameSize * FrameDim, dtype=dtype)
                    RotEpoch = np.full(FrameSize, -1, dtype=np.int64)
                RotFrame = RotBuffer[: FrameSize * k].reshape(FrameSize, k)   # contiguous
                if full_rotation:
                    np.matmul(Frame, EigvecsConj, out=RotFrame)
                    RotEpoch[:] = epoch
            # potentials with the old barriers; the FrameDim - k eigenvalues not in
            # Eigvals are 0 (low-rank epochs)
            PotO_L = (FrameDim - k) / (-Bar_L) + float(np.reciprocal(Eigvals - Bar_L).sum())
            PotO_U = (FrameDim - k) / Bar_U + float(np.reciprocal(Bar_U - Eigvals).sum())
            if epoch > 0:
                SkipsHistory.append(epoch_len)
            epoch_len = 0
            if adaptive:
                controller.start_epoch(time.perf_counter() - t0, kind)
        else:                                                    # Line 10 (Sherman-Morrison)
            t0 = time.perf_counter()
            w2 = w * w
            PotO_L = PotN_L - w2 * ScaProds2_L / (1.0 + w2 * ScaProds1_L)
            PotO_U = PotN_U + w2 * ScaProds2_U / (1.0 - w2 * ScaProds1_U)
        t_it = time.perf_counter()

        # Lines 11-12: barrier updates (preferred values; fallback only if needed)
        iv_L, iv_U = _shift_intervals(BarUpInit_L, BarUpInit_U, min_OS, PotO0_L, PotO_L, PotO0_U, PotO_U)
        BarUp_L, BarUp_U, BarUpOther_L = _preferred_shifts(shift, iv_L, iv_U)
        tol = _shift_tol(CheckEigvals, Bar_L)
        if not _is_safe(CheckEigvals, Bar_L + BarUp_L, tol):
            BarUp_L = _shift_fallback(CheckEigvals, Bar_L + BarUp_L, Bar_L + BarUpOther_L, tol) - Bar_L
        Bar_L += BarUp_L
        Bar_U += BarUp_U

        r = Skips_current
        if low_rank:
            # B0 = (A0 - Bar I)^{-1} = d0 I + Q_k diag(InvEigvals - d0) Q_k^*, with
            # A0 = A at the start of the epoch; B0^2 analogously with squares.
            d0_L, d0_U = -1.0 / Bar_L, 1.0 / Bar_U
            InvEigvals_L = np.reciprocal(Eigvals - Bar_L)
            InvEigvals_U = np.reciprocal(Bar_U - Eigvals)
            Diff_L, Diff_U = InvEigvals_L - d0_L, InvEigvals_U - d0_U
            Diff2_L = np.square(InvEigvals_L) - d0_L * d0_L
            Diff2_U = np.square(InvEigvals_U) - d0_U * d0_U
            trB_L = (FrameDim - k) * d0_L + float(InvEigvals_L.sum())
            trB_U = (FrameDim - k) * d0_U + float(InvEigvals_U.sum())
            if r > 0:
                # Y~ = unrotated skip vectors (columns), Y~_k = Q_k^* Y~, G = Y~^* Y~:
                # Y~^* B0 Y~   = d0 G   + Y~_k^* diag(Diff)  Y~_k      (= Z^* Y in Line 16)
                # Y~^* B0^2 Y~ = d0^2 G + Y~_k^* diag(Diff2) Y~_k      (= Z^* Z in Line 17)
                Y, YC = SkipVectors[:r], SkipVectorsConj[:r]
                G = SkipGram[:r, :r]
                YBY_L, YBY_U = d0_L * G, d0_U * G
                YB2Y_L, YB2Y_U = (d0_L * d0_L) * G, (d0_U * d0_U) * G
                if k > 0 and r >= herk_min:
                    # large r: each k-part with herk (one triangle)
                    Yk, YkC = SkipVectorsK[:r, :k], SkipVectorsKConj[:r, :k]
                    YBY_L += _fill_upper(_weighted_gram(herk, herk_trans, Yk, Diff_L))
                    YBY_U += _fill_upper(_weighted_gram(herk, herk_trans, Yk, Diff_U))
                    YB2Y_L += _fill_upper(_weighted_gram(herk, herk_trans, Yk, Diff2_L))
                    YB2Y_U += _fill_upper(_weighted_gram(herk, herk_trans, Yk, Diff2_U))
                elif k > 0:
                    # the four k-parts with one stacked product, as in full epochs below
                    Yk, YkC = SkipVectorsK[:r, :k], SkipVectorsKConj[:r, :k]
                    Buf = WoodburyBufK[: 4 * r * k].reshape(4 * r, k)
                    np.multiply(Yk, Diff_L, out=Buf[:r])
                    np.multiply(Yk, Diff_U, out=Buf[r:2 * r])
                    np.multiply(Yk, Diff2_L, out=Buf[2 * r:3 * r])
                    np.multiply(Yk, Diff2_U, out=Buf[3 * r:])
                    Prod = YkC @ Buf.T                           # r x 4r
                    YBY_L += Prod[:, :r]
                    YBY_U += Prod[:, r:2 * r]
                    YB2Y_L += Prod[:, 2 * r:3 * r]
                    YB2Y_U += Prod[:, 3 * r:]
                J_L = inv_small(_identity_plus(YBY_L, +1))       # Line 16
                if r >= herk_min:                                # I - Y~^* B0_U Y~ is pos. def.
                    J_U = inv_small.positive_definite(_identity_plus(YBY_U, -1))
                else:
                    J_U = inv_small(_identity_plus(YBY_U, -1))
                # Line 17; tr(J M) = sum_ij J_ij M_ji uses only the diagonal of J M
                PotN_L = trB_L - float((J_L * YB2Y_L.T).sum().real)
                PotN_U = trB_U + float((J_U * YB2Y_U.T).sum().real)
                J_LT, J_UT = J_L.T, J_U.T
                YCT = YC.T                                       # for Y~^* v
                if k > 0:
                    WK_L = (YkC * Diff_L).T                      # k x r, for Y~_k^* diag(Diff) rho_k
                    WK_U = (YkC * Diff_U).T
            else:
                PotN_L, PotN_U = trB_L, trB_U
        else:
            InvEigvals_L = np.reciprocal(Eigvals - Bar_L)        # Line 13 (diagonal of D)
            InvEigvals_U = np.reciprocal(Bar_U - Eigvals)
            trD_L = float(InvEigvals_L.sum())
            trD_U = float(InvEigvals_U.sum())
            # Deflation of the lower side (see _deflation_L): only for entries of D_L
            # that have grown during this epoch; otherwise the formula is unchanged
            DeflN = None
            if deflate_growth:
                if r == 0:      # D is the resolvent itself: reference size for this epoch
                    defl_base = float(np.abs(InvEigvals_L).max()) / trD_L
                else:
                    DeflN, DeflP, DeflC = _deflation_L(InvEigvals_L, Eigvals, Bar_L,
                                                       deflate_growth * defl_base * PotO_L)
                    if DeflN is not None:
                        trD_L += float(DeflP.sum() - InvEigvals_L[DeflN].sum())
                        InvEigvals_L = InvEigvals_L.copy()
                        InvEigvals_L[DeflN] = DeflP              # P^{-1} instead of D_L
                        n_defl_it += 1
                        max_defl = max(max_defl, DeflN.size)
            if r > 0:                                            # Lines 14-17, rows
                Y, YC = SkipVectors[:r], SkipVectorsConj[:r]
                # The four r x r matrices of Lines 16-17,
                #   Z_L^* Y = Y^* D_L Y,  Z_U^* Y = Y^* D_U Y,  Z_L^* Z_L = Y^* D_L^2 Y,  Z_U^* Z_U = Y^* D_U^2 Y,
                # with ONE product conj(Y) @ [Z_L; Z_U; D_L Z_L; D_U Z_U]^T (an r x 4r result):
                # the same arithmetic as four products, but a single BLAS call with a wider
                # right-hand side, which runs faster.
                Buf = WoodburyBuf[: 4 * r]
                Z_L, Z_U = Buf[:r], Buf[r:2 * r]
                np.multiply(Y, InvEigvals_L, out=Z_L)            # Line 15
                np.multiply(Y, InvEigvals_U, out=Z_U)
                if r >= herk_min:
                    # Large r: the four Hermitian matrices with herk, which computes only
                    # one triangle. Z^* Z = herk(Z) directly; Y^* D Y needs sqrt(|D|) and,
                    # for D_L, a split by sign: D_L < 0 for outdated eigenvalues that the
                    # lower barrier has already passed during this epoch.
                    YDY_L = _fill_upper(_weighted_gram(herk, herk_trans, Y, InvEigvals_L))
                    YDY_U = _fill_upper(_weighted_gram(herk, herk_trans, Y, InvEigvals_U))
                    ZZ_L = _fill_upper(herk(1.0, Z_L.T, trans=herk_trans, lower=1))
                    ZZ_U = _fill_upper(herk(1.0, Z_U.T, trans=herk_trans, lower=1))
                else:
                    np.multiply(Z_L, InvEigvals_L, out=Buf[2 * r:3 * r])
                    np.multiply(Z_U, InvEigvals_U, out=Buf[3 * r:])
                    Prod = YC @ Buf.T                            # r x 4r
                    YDY_L, YDY_U = Prod[:, :r].copy(), Prod[:, r:2 * r].copy()
                    ZZ_L, ZZ_U = Prod[:, 2 * r:3 * r], Prod[:, 3 * r:]
                YCT = YC.T
                YCT_L = YCT
                if DeflN is None:
                    J_L = inv_small(_identity_plus(YDY_L, +1))   # (I + Z_L^* Y)^{-1}, Line 16
                else:
                    # U = [Y, e_N]: the r x r matrices get the rows/columns of e_N, and
                    # J_L = (C^{-1} + U^* P^{-1} U)^{-1} with C = diag(I, g_N - p_N)
                    YN, PN, nd = Y[:, DeflN], DeflP, DeflN.size
                    YDY_L = np.block([[YDY_L, YN.conj() * PN], [(YN * PN).T, np.diag(PN)]])
                    PN2 = PN * PN
                    ZZ_L = np.block([[ZZ_L, YN.conj() * PN2], [(YN * PN2).T, np.diag(PN2)]])
                    M = YDY_L.copy()
                    M[np.diag_indices_from(M)] += np.concatenate([np.ones(r), DeflC])
                    J_L = inv_small(M)
                    Ext = np.zeros((nd, FrameDim), dtype=Y.dtype)
                    Ext[np.arange(nd), DeflN] = PN
                    Z_L = np.vstack([Z_L, Ext])                  # rows of Z = U P^{-1}
                    Ext[np.arange(nd), DeflN] = 1.0
                    YCT_L = np.vstack([YC, Ext]).T               # conj(U)^T
                # (I - Z_U^* Y)^{-1}; I - Z_U^* Y is positive definite because u I - A is
                if r >= herk_min:
                    J_U = inv_small.positive_definite(_identity_plus(YDY_U, -1))
                else:
                    J_U = inv_small(_identity_plus(YDY_U, -1))
                # Line 17; tr(J M) = sum_ij J_ij M_ji uses only the diagonal of J M
                PotN_L = trD_L - float((J_L * ZZ_L.T).sum().real)
                PotN_U = trD_U + float((J_U * ZZ_U.T).sum().real)
                J_LT, J_UT = J_L.T, J_U.T
            else:
                PotN_L, PotN_U = trD_L, trD_U
        c_L = 1.0 / (PotN_L - PotO_L)
        c_U = 1.0 / (PotO_U - PotN_U)

        # Lines 18-30: first admissible vector in cyclic order after the last one
        chosen = None
        best = None
        start = (last + 1) % FrameSize
        # Expected number of positions the search still passes in this epoch, with a
        # margin of 25%: when an unrotated vector is reached, this many vectors are
        # rotated at once (Line 8 in blocks). One matrix-matrix product reads the
        # eigenvector matrix once for the whole block instead of once per vector.
        RotAhead = math.ceil(1.25 * AvgAdvance * (Skips - Skips_current)) + 1
        for b, e in _cyclic_chunks(start, FrameSize, chunk):
            if k > 0 and not full_rotation:                      # Line 8, lazily, in blocks
                if e - b == 1:                                   # common case: one vector
                    first_stale = b if RotEpoch[b] != epoch else -1
                else:
                    stale = np.flatnonzero(RotEpoch[b:e] != epoch)
                    first_stale = b + int(stale[0]) if stale.size else -1
                if first_stale >= 0:
                    stop = min(FrameSize, max(e, first_stale + RotAhead))
                    np.matmul(Frame[first_stale:stop], EigvecsConj, out=RotFrame[first_stale:stop])
                    RotEpoch[first_stale:stop] = epoch

            if low_rank:
                # S1 = v^* B v and S2 = v^* B^2 v with B = B0 -+ B0 Y~ J Y~^* B0:
                #   w = Y~^* B0 v = d0 Y~^* v + Y~_k^* diag(Diff) rho_k,  q = J w
                #   S1 = v^* B0 v -+ w^* q,  v^* B0 v = d0 |v|^2 + sum Diff |rho_k|^2
                #   B v = B0 u with u = v -+ Y~ q, so
                #   S2 = |B0 u|^2 = d0^2 |u|^2 + sum Diff2 |Q_k^* u|^2,  Q_k^* u = rho_k -+ Y~_k q
                V = Frame[b:e]
                nv = FrameNorms2[b:e]
                s1_L, s1_U = d0_L * nv, d0_U * nv
                if k > 0:
                    Rk = RotFrame[b:e]
                    absRk2 = np.square(Rk.real) + np.square(Rk.imag) if is_complex else np.square(Rk)
                    s1_L = s1_L + absRk2 @ Diff_L
                    s1_U = s1_U + absRk2 @ Diff_U
                if r > 0:
                    Yv = V @ YCT                                     # Y~^* v
                    w_L, w_U = d0_L * Yv, d0_U * Yv
                    if k > 0:
                        w_L = w_L + Rk @ WK_L
                        w_U = w_U + Rk @ WK_U
                    q_L, q_U = w_L @ J_LT, w_U @ J_UT
                    s1_L = s1_L - _rowsum_re_conj_prod(w_L, q_L)
                    s1_U = s1_U + _rowsum_re_conj_prod(w_U, q_U)
                    s2_L = (d0_L * d0_L) * _rowsum_abs2(V - q_L @ Y)
                    s2_U = (d0_U * d0_U) * _rowsum_abs2(V + q_U @ Y)
                    if k > 0:
                        uk_L, uk_U = Rk - q_L @ Yk, Rk + q_U @ Yk
                        s2_L = s2_L + (np.square(uk_L.real) + np.square(uk_L.imag)) @ Diff2_L \
                            if is_complex else s2_L + np.square(uk_L) @ Diff2_L
                        s2_U = s2_U + (np.square(uk_U.real) + np.square(uk_U.imag)) @ Diff2_U \
                            if is_complex else s2_U + np.square(uk_U) @ Diff2_U
                else:
                    s2_L, s2_U = (d0_L * d0_L) * nv, (d0_U * d0_U) * nv
                    if k > 0:
                        s2_L = s2_L + absRk2 @ Diff2_L
                        s2_U = s2_U + absRk2 @ Diff2_U
            else:
                Rc = RotFrame[b:e]
                absR2 = np.square(Rc.real) + np.square(Rc.imag) if is_complex else np.square(Rc)
                z_L = Rc * InvEigvals_L                                      # Line 19
                z_U = Rc * InvEigvals_U
                s1_L = absR2 @ InvEigvals_L
                s1_U = absR2 @ InvEigvals_U
                if r > 0:
                    w_L, w_U = z_L @ YCT_L, z_U @ YCT                        # Line 20
                    q_L, q_U = w_L @ J_LT, w_U @ J_UT                        # Line 21
                    s1_L = s1_L - _rowsum_re_conj_prod(w_L, q_L)  # Line 22
                    s1_U = s1_U + _rowsum_re_conj_prod(w_U, q_U)
                    p_L = z_L - q_L @ Z_L                                    # Line 23
                    p_U = z_U + q_U @ Z_U
                else:
                    p_L, p_U = z_L, z_U
                s2_L = _rowsum_abs2(p_L)                         # Line 24
                s2_U = _rowsum_abs2(p_U)

            P_L = c_L * s2_L - s1_L                                          # Line 25
            P_U = c_U * s2_U + s1_U
            score = P_L - P_U
            if e - b == 1:                                                   # Line 26
                i = 0 if score[0] >= threshold else -1           # one candidate: plain comparison
            else:
                hits = np.flatnonzero(score >= threshold)
                i = int(hits[0]) if hits.size else -1
            if i >= 0:
                chosen = (b + i, P_L[i], P_U[i], s1_L[i], s2_L[i], s1_U[i], s2_U[i])
                break
            i = int(np.argmax(score))
            if best is None or score[i] > best[0]:
                best = (score[i], b + i, P_L[i], P_U[i], s1_L[i], s2_L[i], s1_U[i], s2_U[i])

        if chosen is None:
            n_fallback += 1
            warnings.warn("No vector passed the selection test (rounding); "
                          "taking the best candidate.")
            chosen = best[1:]

        j, P_Lj, P_Uj, ScaProds1_L, ScaProds2_L, ScaProds1_U, ScaProds2_U = chosen
        # Line 27; a fallback candidate may have P_L + P_U <= 0: then w^2 = 1/P_U, which
        # still keeps A < Bar_U I (P_U > 0 always)
        w = math.sqrt(2.0 / (P_Lj + P_Uj)) if P_Lj + P_Uj > 0 else math.sqrt(1.0 / P_Uj)
        v = Frame[j]
        if low_rank:                                                         # Line 28
            SkipVectors[r] = w * v
            if k > 0:
                SkipVectorsK[r, :k] = w * RotFrame[j]
            if is_complex:
                SkipVectorsConj[r] = SkipVectors[r].conj()
                SkipVectorsKConj[r, :k] = SkipVectorsK[r, :k].conj()
            if r > 0:                                # new row/column of G = Y~^* Y~
                SkipGram[:r, r] = SkipVectorsConj[:r] @ SkipVectors[r]
                SkipGram[r, :r] = SkipGram[:r, r].conj()
            SkipGram[r, r] = w * w * FrameNorms2[j]
        else:
            SkipVectors[r] = w * RotFrame[j]
            if is_complex:
                SkipVectorsConj[r] = SkipVectors[r].conj()
        EpochUpdates[r] = w * v                  # added to A at the end of the epoch
        if it < svd_max:
            UpdateVectors[it] = w * v
        Weights[j] += w * w                                                  # Line 29
        AvgAdvance = 0.8 * AvgAdvance + 0.2 * ((j - start) % FrameSize + 1)
        last = j
        epoch_len += 1
        if adaptive:
            controller.record(r, time.perf_counter() - t_it)
        Skips_current += 1
        if Skips_current >= Skips:                               # end of the epoch
            # A += sum of the epoch's w^2 v v^* as one rank-Skips update (lower triangle)
            A = herk(1.0, EpochUpdates[:Skips_current].T, beta=1.0, c=A, trans=0,
                     lower=1, overwrite_c=1)
            Skips_current = 0
            if adaptive:
                Skips = controller.end_epoch()
                if Skips > cap:                      # storage is empty between epochs
                    cap = min(FrameDim, max(Skips, 2 * cap))
                    (SkipVectors, SkipVectorsConj, SkipVectorsK, SkipVectorsKConj, SkipGram,
                     EpochUpdates, WoodburyBuf, WoodburyBufK) = allocate_epoch_storage(cap)
    if Skips_current > 0:                                        # unfinished last epoch
        A = herk(1.0, EpochUpdates[:Skips_current].T, beta=1.0, c=A, trans=0,
                 lower=1, overwrite_c=1)
    SkipsHistory.append(epoch_len)

    # Line 31: rescaling
    factor = 0.5 * (FrameBound_L / Bar_L + FrameBound_U * gamma * (1.0 + Stability) / Bar_U)
    Weights *= factor
    A = factor * _hermitian_from_lower(A)

    return FBSSResult(A=A, Weights=Weights, Support=np.flatnonzero(Weights > 0),
                      FrameBound_L=FrameBound_L, FrameBound_U=FrameBound_U,
                      min_OS=min_OS, gamma=gamma, Bar_L=Bar_L, Bar_U=Bar_U,
                      n_eigh=n_eigh, n_svd=n_svd, n_fallbacks=n_fallback,
                      oversampling=oversampling, MaxVectors=n_iter,
                      SkipsHistory=SkipsHistory, SupportWeights=Weights[Weights > 0],
                      Deflation=dict(iterations=n_defl_it, max_indices=max_defl))


# --------------------------------------------------------------------------- #
# Convenience: Parseval preconditioning (BSS-perp idea from [BSU])
# --------------------------------------------------------------------------- #
def fbss_parseval(Frame, oversampling, **kwargs) -> FBSSResult:
    """Run FBSS on the whitened frame (a Parseval frame, min_OS = 1), so any
    oversampling > 1 is allowed. The weights carry over to the original frame,
    and the returned A is the weighted frame matrix of the original vectors with
    condition number <= (1 + Stability) * gamma(oversampling, 1) * b / a.
    Not part of Algorithm 2 itself.
    """
    Frame, _, _, _ = _prepare(Frame, 1.0, 1.0)                # bounds not needed here
    ev, U = SLA.eigh(_frame_operator(Frame), lower=True, check_finite=False)   # sum_j v_j v_j^*
    rho_half = (U * np.sqrt(ev)) @ U.conj().T
    rho_mhalf = (U / np.sqrt(ev)) @ U.conj().T
    res = fbss(Frame @ rho_mhalf.T, oversampling, FrameBound_L=1.0, FrameBound_U=1.0, **kwargs)
    A = rho_half @ res.A @ rho_half
    res.A = 0.5 * (A + A.conj().T)
    res.FrameBound_L, res.FrameBound_U = float(ev[0]), float(ev[-1])
    return res


# --------------------------------------------------------------------------- #
# Reference: plain BSS (Algorithm 1), O(oversampling^2 FrameSize FrameDim^3)
# Same cyclic search order and shift choice as fbss, for comparison.
# --------------------------------------------------------------------------- #
def bss_reference(Frame, oversampling, Stability=0.0, FrameBound_L=None,
                  FrameBound_U=None, shift="variable", round_oversampling=True,
                  method="eigh", order="best-first") -> FBSSResult:
    """Reference BSS (Algorithm 1 of arXiv:2610.35474) for checking FBSS.

    method="eigh" (default): Line 4 computes the full eigendecomposition A = Q Lambda Q^*,
    and B_L = Q (Lambda - l I)^{-1} Q^*, B_U = Q (u I - Lambda)^{-1} Q^* are never formed:
    with rho = Q^* v,
        v^* B v = sum_i |rho_i|^2 D_i,   v^* B^2 v = sum_i |rho_i|^2 D_i^2,   tr B = sum_i D_i,
    D = (Lambda - l I)^{-1} or (u I - Lambda)^{-1}. One matrix product per candidate
    (rho for both barriers) instead of two, no inversions.
    method="inverse": literally as the pseudocode (eigenvalues, then the inverses B_L, B_U).
    order: "best-first" (default) or "cyclic", the order in which candidates are tried
    (see _CandidateOrder); all scores are computed, the order picks the vector.
    """
    if method not in ("eigh", "inverse"):
        raise ValueError('method must be "eigh" or "inverse".')
    Frame, dtype, FrameBound_L, FrameBound_U = _prepare(Frame, FrameBound_L, FrameBound_U)
    FrameSize, FrameDim = Frame.shape
    min_OS = min_oversampling(FrameBound_U / FrameBound_L)
    if not oversampling > min_OS:
        raise ValueError("oversampling must exceed min_OS.")
    n_iter, oversampling = _iterations_and_oversampling(oversampling, FrameDim, round_oversampling)
    gamma = gamma_constant(oversampling, min_OS)
    threshold = FrameBound_L * Stability / FrameSize * (1.0 - 1.0 / oversampling)
    A = np.zeros((FrameDim, FrameDim), dtype=dtype)
    Weights = np.zeros(FrameSize)
    BarUpInit_L = 1.0 + Stability
    BarUpInit_U = (FrameBound_L / FrameBound_U) * (oversampling - 1.0) / (oversampling + 1.0)
    Bar_L = -FrameDim * oversampling * min_OS / BarUpInit_L
    Bar_U = FrameDim * oversampling / BarUpInit_U
    PotO0_L, PotO0_U = FrameDim / (-Bar_L), FrameDim / Bar_U
    I = np.eye(FrameDim)
    last = -1
    Order = _CandidateOrder(FrameSize, order)
    for _ in range(n_iter):
        if method == "eigh":
            Eigvals, Q = _eigh(A)                                # Line 4
        else:
            Eigvals = np.linalg.eigvalsh(A)
        PotO_L = float(np.reciprocal(Eigvals - Bar_L).sum())
        PotO_U = float(np.reciprocal(Bar_U - Eigvals).sum())
        iv_L, iv_U = _shift_intervals(BarUpInit_L, BarUpInit_U, min_OS, PotO0_L, PotO_L, PotO0_U, PotO_U)
        BarUp_L, BarUp_U, BarUpOther_L = _preferred_shifts(shift, iv_L, iv_U)
        CheckEigvals = Eigvals.tolist()
        tol = _shift_tol(CheckEigvals, Bar_L)
        if not _is_safe(CheckEigvals, Bar_L + BarUp_L, tol):
            BarUp_L = _shift_fallback(CheckEigvals, Bar_L + BarUp_L, Bar_L + BarUpOther_L, tol) - Bar_L
        Bar_L, Bar_U = Bar_L + BarUp_L, Bar_U + BarUp_U
        if method == "eigh":
            D_L = np.reciprocal(Eigvals - Bar_L)                 # B_L = Q diag(D_L) Q^*
            D_U = np.reciprocal(Bar_U - Eigvals)                 # B_U = Q diag(D_U) Q^*
            PotN_L, PotN_U = float(D_L.sum()), float(D_U.sum())
            R2 = Frame @ Q.conj()                                # rows rho^T = (Q^* v)^T
            R2 = np.square(R2.real) + np.square(R2.imag) if np.iscomplexobj(R2) else np.square(R2)
            s1_L, s2_L = R2 @ D_L, R2 @ np.square(D_L)
            s1_U, s2_U = R2 @ D_U, R2 @ np.square(D_U)
        else:
            B_L = np.linalg.inv(A - Bar_L * I)
            B_U = np.linalg.inv(Bar_U * I - A)
            PotN_L, PotN_U = np.trace(B_L).real, np.trace(B_U).real
            BV_L, BV_U = Frame @ B_L.T, Frame @ B_U.T            # rows (B v)^T
            s1_L = np.sum(Frame.conj() * BV_L, axis=1).real
            s1_U = np.sum(Frame.conj() * BV_U, axis=1).real
            s2_L = np.sum((BV_L.conj() * BV_L).real, axis=1)
            s2_U = np.sum((BV_U.conj() * BV_U).real, axis=1)
        P_L = s2_L / (PotN_L - PotO_L) - s1_L
        P_U = s2_U / (PotO_U - PotN_U) + s1_U
        score = P_L - P_U
        idx = np.concatenate(list(Order.blocks(FrameSize, FrameSize)))   # the whole order
        hits = np.flatnonzero(score[idx] >= threshold)
        k = int(hits[0]) + 1 if hits.size else FrameSize
        j = int(idx[k - 1]) if hits.size else int(np.argmax(score))
        Order.commit(k, score[idx[:k]], j)
        t = 2.0 / (P_L[j] + P_U[j])
        Weights[j] += t
        A += t * np.outer(Frame[j], Frame[j].conj())
        last = j
    factor = 0.5 * (FrameBound_L / Bar_L + FrameBound_U * gamma * (1.0 + Stability) / Bar_U)
    Weights *= factor
    A = 0.5 * (A + A.conj().T) * factor
    return FBSSResult(A=A, Weights=Weights, Support=np.flatnonzero(Weights > 0),
                      FrameBound_L=FrameBound_L, FrameBound_U=FrameBound_U, min_OS=min_OS,
                      gamma=gamma, Bar_L=Bar_L, Bar_U=Bar_U, n_eigh=0, n_svd=0, n_fallbacks=0,
                      oversampling=oversampling, MaxVectors=n_iter,
                      SupportWeights=Weights[Weights > 0])


# =========================================================================== #
# Frames given as functions (frames too large to be stored)
# =========================================================================== #
# The functions below work with a frame given by a function Frame(k) instead of
# an array (see fbss_func). They never store FrameSize x FrameDim (or FrameSize)
# numbers and keep their own arrays below a memory budget.

_MiB = 2 ** 20
_OVERHEAD = 64 * _MiB   # reserve for Python, NumPy, LAPACK workspaces and small objects


def available_memory():
    """Memory (bytes) currently available to this process, or None if unknown.

    Linux: MemAvailable from /proc/meminfo, further limited by the limit of the
    control group (relevant in containers). Otherwise psutil (if installed), then
    Windows (GlobalMemoryStatusEx) or macOS (vm_stat), then os.sysconf. The result is a snapshot: other processes may take memory later,
    which is why fbss_func uses only a fraction of it by default.
    """
    avail = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    for limit_file, usage_file in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                                   ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
                                    "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            with open(limit_file) as f:
                limit = f.read().strip()
            with open(usage_file) as f:
                usage = int(f.read().strip())
        except (OSError, ValueError):
            continue
        if limit != "max" and int(limit) < 2 ** 60:
            free = max(0, int(limit) - usage)
            avail = free if avail is None else min(avail, free)
        break
    if avail is None:
        try:
            import psutil
            avail = int(psutil.virtual_memory().available)
        except Exception:
            pass
    if avail is None and sys.platform.startswith("win"):
        avail = _available_windows()
    if avail is None and sys.platform == "darwin":
        avail = _available_macos()
    if avail is None:
        try:
            avail = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            pass
    return avail


def _available_windows():
    """Available physical memory on Windows (GlobalMemoryStatusEx), or None."""
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return int(st.ullAvailPhys)
    except Exception:
        pass
    return None


def _available_macos(vm_stat_output=None):
    """Available memory on macOS: free, inactive and speculative pages from vm_stat
    (pages macOS can hand out without swapping), or None."""
    try:
        if vm_stat_output is None:
            import subprocess
            vm_stat_output = subprocess.run(["vm_stat"], capture_output=True, text=True,
                                            timeout=5).stdout
        import re
        page = int(re.search(r"page size of (\d+) bytes", vm_stat_output).group(1))
        pages = 0
        for name in ("Pages free", "Pages inactive", "Pages speculative"):
            hit = re.search(name + r":\s+(\d+)", vm_stat_output)
            if hit:
                pages += int(hit.group(1))
        return pages * page if pages else None
    except Exception:
        return None


def _memory_budget(memory_limit, memory_fraction):
    """Budget in bytes: memory_limit if given, else memory_fraction * available memory."""
    if memory_limit is not None:
        return int(memory_limit)
    avail = available_memory()
    if avail is None:
        raise RuntimeError("Could not determine the available memory; please pass memory_limit (bytes).")
    return int(memory_fraction * avail)


def _largest(lo, hi, ok):
    """Largest integer x in [lo, hi] with ok(x), or None if ok(lo) is false.

    ok must be monotone (true up to some x, false after it); binary search.
    """
    if hi < lo or not ok(lo):
        return None
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _fbss_func_bytes(m, z, is_complex, s, svd_max, c, W, n_iter):
    """Estimated peak memory (bytes) of the arrays of fbss_func.

    m = FrameDim, z = bytes per number (16 complex, 8 real), s = Skips_max,
    svd_max = largest low-rank epoch, c = chunk, W = window, n_iter = iterations.
    The counts follow the code (see the memory estimate of fbss); conservative.
    """
    nC = 2 if is_complex else 1          # arrays that are also stored conjugated
    k1 = max(svd_max, 1)
    core = (3 + nC) * m * m * z          # A, Eigvecs (+ conjugate), copy of A and result in eigh
    upd = svd_max * m * z                # UpdateVectors
    epoch = (s * m * (nC + 1 + 4 + 3)    # SkipVectors (+ conj), EpochUpdates, WoodburyBuf, herk copies
             + s * k1 * (nC + 4 + 2)     # SkipVectorsK (+ conj), WoodburyBufK, WK_L and WK_U
             + 15 * s * s) * z           # SkipGram and the r x r Woodbury matrices
    win = W * (2 * m * z + 8)            # window: unrotated and rotated rows, |v|^2
    chunk = 14 * c * m * z               # vectors returned by Frame and temporaries of one chunk
    misc = 128 * n_iter + _OVERHEAD      # dictionary of weights, overhead
    return core + upd + epoch + win + chunk + misc


def _plan_fbss_memory(budget, FrameSize, FrameDim, itemsize, is_complex, n_iter,
                      Skips, Skips_max, chunk, svd_ratio, window):
    """Choose Skips_max, svd_max, chunk and window such that the estimated peak
    memory (_fbss_func_bytes) stays within budget.

    Wanted values: Skips (if fixed) or Skips_max (default min(m, 4 ceil(m^(2/3)))),
    floor(svd_ratio m), chunk and window. If they do not fit, they are lowered in
    this order: window (down to chunk), svd_max (down to 0), chunk (down to 1),
    Skips_max (down to 1). If even the minimum does not fit, MemoryError.
    """
    m, z = FrameDim, itemsize
    if Skips is not None:
        s0 = min(max(int(Skips), 1), m)
    elif Skips_max is not None:
        s0 = min(max(int(Skips_max), 1), m)
    else:
        s0 = min(m, 4 * math.ceil(m ** (2.0 / 3.0)))
    k0 = min(m, int(math.floor(svd_ratio * m)))
    c0 = max(1, int(chunk))
    W0 = min(FrameSize, max(c0, int(window)))

    def fits(s, k, c, W):
        return _fbss_func_bytes(m, z, is_complex, s, k, c, W, n_iter) <= budget

    s, k, c = s0, k0, c0
    if not fits(s, k, c, c):
        k = _largest(0, k0, lambda x: fits(s, x, c, c))
        if k is None:
            k = 0
            c = _largest(1, c0, lambda x: fits(s, 0, x, x))
            if c is None:
                c = 1
                s = _largest(1, s0, lambda x: fits(x, 0, 1, 1))
                if s is None:
                    need = _fbss_func_bytes(m, z, is_complex, 1, 0, 1, 1, n_iter)
                    raise MemoryError(f"FBSS needs at least about {need / _MiB:.0f} MiB for "
                                      f"FrameDim = {m}, but the budget is {budget / _MiB:.0f} MiB.")
    W = _largest(c, W0, lambda x: fits(s, k, c, x))
    lowered = [f"{name} {old} -> {new}" for name, old, new in
               (("Skips_max", s0, s), ("svd_max", k0, k), ("chunk", c0, c)) if new < old]
    if lowered:
        warnings.warn("Memory budget: lowered " + ", ".join(lowered) + " (slower, same result).")
    return dict(budget=budget, Skips_max=s, svd_max=k, chunk=c, window=W,
                estimated_peak=_fbss_func_bytes(m, z, is_complex, s, k, c, W, n_iter))


def _bounds_block(budget, m, z, chunk):
    """Number of vectors per block for the pass computing the frame operator
    (its memory: frame operator, copy in eigh, one block and its temporaries)."""
    block = _largest(1, max(int(chunk), 1024), lambda b: 2 * m * m * z + 3 * b * m * z + _OVERHEAD <= budget)
    if block is None:
        raise MemoryError(f"The frame operator of size {m} x {m} does not fit into the "
                          f"memory budget of {budget / _MiB:.0f} MiB.")
    return block


class _FrameFetcher:
    """Access to a frame given as a function (see fbss_func).

    fetch(idx) returns the vectors at the integer positions idx as rows of a
    (len(idx), FrameDim) array; with out=..., they are written into out.
    """

    def __init__(self, Frame, FrameSize, vectorized=True):
        self.Frame, self.FrameSize, self.vectorized = Frame, int(FrameSize), vectorized
        sample = self._call(np.zeros(1, dtype=np.int64))
        self.FrameDim = sample.shape[1]
        self.dtype = np.result_type(sample.dtype, np.float64)

    def _call(self, idx):
        if self.vectorized:
            X = np.asarray(self.Frame(idx))
        else:                                    # one vector per call
            X = np.stack([np.asarray(self.Frame(int(p))) for p in idx])
        return X.reshape(len(idx), -1)

    def __call__(self, idx, out=None):
        X = self._call(idx)
        if out is None:
            return np.ascontiguousarray(X, dtype=self.dtype)
        out[...] = X
        return out


def _frame_operator_stream(fetch, block, positions=None):
    """Lower triangle of the frame operator sum_j v_j v_j^*, computed in blocks of
    vectors (one pass over the frame, memory FrameDim^2 + one block). With
    positions (an integer array), the sum runs over these positions only."""
    herk = BLAS.zherk if fetch.dtype.kind == "c" else BLAS.dsyrk
    C = np.zeros((fetch.FrameDim, fetch.FrameDim), dtype=fetch.dtype, order="F")
    total = fetch.FrameSize if positions is None else len(positions)
    for b in range(0, total, block):
        idx = (np.arange(b, min(b + block, total)) if positions is None
               else positions[b:b + block])
        V = fetch(idx)
        C = herk(1.0, V.T, beta=1.0, c=C, trans=0, lower=1, overwrite_c=1)
    return C


def _hermitian_fill_inplace(A, block=256):
    """Fill the upper triangle of A from its lower triangle (A Hermitian), in place,
    in blocks of columns, so that only small temporary arrays are needed."""
    m = A.shape[0]
    for j0 in range(0, m, block):
        j1 = min(m, j0 + block)
        A[:j0, j0:j1] = A[j0:j1, :j0].conj().T        # rows above the diagonal block
        D = A[j0:j1, j0:j1]
        D[...] = np.tril(D) + np.tril(D, -1).conj().T  # the diagonal block itself


class _FrameWindow:
    """Cache of consecutive frame vectors in the cyclic order of the search.

    The search of FBSS runs through the positions start, start + 1, ... (cyclic);
    once it has passed a position, that position is not needed again until the
    search has gone around the whole frame. So it suffices to keep a window of
    consecutive positions base, base + 1, ..., base + len - 1 (cyclic). For each
    of them the window stores the vector v (row of V), |v|^2 (N) and, for the
    first `rot` of them, the rotated vector (Q^* v)^T (row of R).

    get(pos, count, ahead) drops all positions before pos, fetches vectors from
    Frame and rotates them in blocks (up to `ahead` positions from pos, if there
    is room), and returns views of the rows for pos, ..., pos + count - 1.
    At a new epoch (set_rotation), the unrotated vectors are kept and only rotated
    again, so Frame is not called twice for them.

    Storage: rows numbered head, head + 1, ... of the arrays; when the end of the
    arrays is reached, the rows are moved to the front (_compact).
    """

    def __init__(self, fetch, rows, fetch_block):
        n, m, dtype = fetch.FrameSize, fetch.FrameDim, fetch.dtype
        self.fetch, self.n, self.rows, self.fetch_block = fetch, n, rows, max(1, fetch_block)
        self.V = np.empty((rows, m), dtype=dtype)        # unrotated vectors (rows)
        self.N = np.empty(rows)                          # |v|^2
        self.Rflat = np.empty(rows * m, dtype=dtype)     # rotated vectors, viewed as (rows, k)
        self.R = self.Rflat[:0].reshape(rows, 0)
        self.EigvecsConj, self.k = None, 0
        self.base = self.head = self.len = self.rot = 0

    def set_rotation(self, EigvecsConj, k):
        """New epoch: rotation v^T conj(Q) with Q of k columns (k = 0: no rotation)."""
        self.EigvecsConj, self.k = EigvecsConj, k
        self.R = self.Rflat[: self.rows * k].reshape(self.rows, k)
        self.rot = 0

    def _drop_before(self, pos):
        o = (pos - self.base) % self.n                   # offset of pos in the window
        if o >= self.len:                                # nothing cached from pos on
            self.base, self.head, self.len, self.rot = pos, 0, 0, 0
        else:
            self.base = pos
            self.head += o
            self.len -= o
            self.rot = max(0, self.rot - o)

    def _compact(self):
        """Move the cached rows to the front, in pieces that do not overlap."""
        h, L = self.head, self.len
        if h == 0:
            return
        for t in range(0, L, h):
            p = min(h, L - t)
            self.V[t:t + p] = self.V[h + t:h + t + p]
            self.N[t:t + p] = self.N[h + t:h + t + p]
            if t < self.rot:
                q = min(p, self.rot - t)
                self.R[t:t + q] = self.R[h + t:h + t + q]
        self.head = 0

    def get(self, pos, count, ahead):
        self._drop_before(pos)
        want = min(self.rows, max(count, ahead))         # rows wanted from pos on
        if self.head + want > self.rows:
            self._compact()
        h = self.head
        if self.len < count:                             # fetch in blocks, up to `want`
            while self.len < want:
                cnt = min(self.fetch_block, want - self.len)
                r0 = h + self.len
                idx = (self.base + self.len + np.arange(cnt)) % self.n
                self.fetch(idx, out=self.V[r0:r0 + cnt])
                self.N[r0:r0 + cnt] = _rowsum_abs2(self.V[r0:r0 + cnt])
                self.len += cnt
        if self.k > 0 and self.rot < count:              # rotate in one block, up to `want`
            upto = min(self.len, want)
            np.matmul(self.V[h + self.rot:h + upto], self.EigvecsConj,
                      out=self.R[h + self.rot:h + upto])
            self.rot = upto
        return self.V[h:h + count], self.R[h:h + count], self.N[h:h + count]


# --------------------------------------------------------------------------- #
# Frame bounds for frames given as functions
# --------------------------------------------------------------------------- #
# Missing frame bounds (FrameBound_L and/or FrameBound_U = None) are obtained with
# bounds_method:
#   "pass"     exact: one pass over the whole frame (frame operator, eigenvalues)
#   "sample"   estimate from s random vectors: (FrameSize / s) sum_j v_j v_j^*
#   "operator" estimate with Lanczos, using a user function FrameOperator(X) that
#              returns rho X = sum_j v_j (v_j^* X) (e.g. fast with an NFFT)
# A bound that is given is always used as it is; only the missing one is computed.
#
# Why estimates are safe: the barrier argument of BSS is local. Whenever the
# selected vector passes the test of Line 26, Bar_L I < A < Bar_U I stays true,
# whatever FrameBound_L and FrameBound_U are. The frame bounds are only needed to
# prove that an admissible vector exists (and for the final scaling). So after a
# run with estimated bounds and no fallback iteration, the result is certified:
# cond(A) <= Bar_U / Bar_L, at most ceil(oversampling^2 FrameDim) vectors. If a
# fallback occurred, the estimates were too optimistic: the run is repeated with
# wider margins (bounds_retries times) and finally with the exact pass.

def _exact_bounds(fetch, budget, chunk):
    """Exact frame bounds: one pass over the frame."""
    block = _bounds_block(budget, fetch.FrameDim, fetch.dtype.itemsize, chunk)
    ev = SLA.eigh(_frame_operator_stream(fetch, block), lower=True, eigvals_only=True,
                  driver="evr", check_finite=False)
    return float(ev[0]), float(ev[-1])


def _sample_size(FrameSize, FrameDim, samples):
    """Number of random vectors for bounds_method="sample" (default about 10 m log m)."""
    if samples is None:
        samples = max(4 * FrameDim, math.ceil(10 * FrameDim * math.log(FrameDim + 1)))
    return int(min(FrameSize, samples))


def _sample_frame_operators(fetch, budget, chunk, samples, seed):
    """Estimates of the frame operator rho from s random positions (drawn with
    replacement), split into two random halves of s/2 positions each.

    Returns the lower triangles of the estimate from all s positions and of the
    two estimates from the halves, each scaled by FrameSize / (number of positions),
    so that each one is an unbiased estimate of rho.
    """
    n, m, z = fetch.FrameSize, fetch.FrameDim, fetch.dtype.itemsize
    s = max(2, _sample_size(n, m, samples))
    block = _largest(1, max(int(chunk), 1024),
                     lambda b: 4 * m * m * z + 3 * b * m * z + _OVERHEAD <= budget)
    if block is None:
        raise MemoryError("The sampled frame operators do not fit into the memory budget.")
    pos = np.random.default_rng(seed).integers(0, n, size=s)
    h = s // 2
    halves = []
    for part in (np.sort(pos[:h]), np.sort(pos[h:])):     # sorted: neighbouring positions together
        C = _frame_operator_stream(fetch, block, positions=part)
        C *= n / part.size
        halves.append(C)
    full = (h / s) * halves[0] + ((s - h) / s) * halves[1]
    return full, halves[0], halves[1]


def _sample_bounds(fetch, budget, chunk, samples, seed):
    """Frame bounds estimated from random vectors, with data-driven margins: the
    two half-sample estimates differ by about twice the typical error of the full
    estimate, so their relative difference is used as the margin (at least 1%)."""
    full, h1, h2 = _sample_frame_operators(fetch, budget, chunk, samples, seed)
    ev = [SLA.eigh(C, lower=True, eigvals_only=True, check_finite=False) for C in (full, h1, h2)]
    a_est, b_est = float(ev[0][0]), float(ev[0][-1])
    if not a_est > 0:
        raise ValueError("The random sample does not span C^FrameDim; increase bounds_samples.")
    margin_L = max(abs(ev[1][0] - ev[2][0]) / a_est, 0.01)
    margin_U = max(abs(ev[1][-1] - ev[2][-1]) / b_est, 0.01)
    info = dict(samples=_sample_size(fetch.FrameSize, fetch.FrameDim, samples),
                half_estimates_L=(float(ev[1][0]), float(ev[2][0])),
                half_estimates_U=(float(ev[1][-1]), float(ev[2][-1])))
    return a_est, b_est, margin_L, margin_U, info


def _operator_bounds(FrameOperator, m, dtype, need_L, need_U, seed, tol=1e-8):
    """Frame bounds estimated with Lanczos (scipy eigsh) from FrameOperator(X) = rho X.

    Lanczos gives Ritz values theta inside the spectrum (theta_max <= b, theta_min
    >= a, the unsafe direction). With the residual r = |rho x - theta x| (|x| = 1),
    some eigenvalue lies within r of theta; r / theta is used as the margin.
    Only the missing bounds are computed.
    """
    def apply(x):
        return np.asarray(FrameOperator(x), dtype=dtype).reshape(x.shape)
    op = SSL.LinearOperator((m, m), matvec=apply, matmat=apply, dtype=dtype)
    v0 = np.random.default_rng(seed).standard_normal(m).astype(dtype)
    result, info = {}, {}
    for which, need in (("SA", need_L), ("LA", need_U)):
        if need:
            theta, X = SSL.eigsh(op, k=1, which=which, tol=tol, v0=v0)
            x = X[:, 0] / np.linalg.norm(X[:, 0])
            r = float(np.linalg.norm(apply(x) - theta[0] * x))
            result[which] = (float(theta[0]), r)
            info["ritz_" + which] = float(theta[0])
            info["residual_" + which] = r
    a_est, margin_L = (result["SA"][0], result["SA"][1] / result["SA"][0] + 1e-6) if need_L else (None, 0.0)
    b_est, margin_U = (result["LA"][0], result["LA"][1] / result["LA"][0] + 1e-6) if need_U else (None, 0.0)
    return a_est, b_est, margin_L, margin_U, info


def _bounds_from_state(state):
    """Bounds to use: estimates widened by the margins; given bounds unchanged."""
    a = (state["a_est"] * max(1.0 - state["margin_L"], 0.1) if state["estimated_L"]
         else float(state["a_given"]))
    b = state["b_est"] * (1.0 + state["margin_U"]) if state["estimated_U"] else float(state["b_given"])
    return a, b


def _resolve_bounds(fetch, FrameBound_L, FrameBound_U, method, budget, chunk, samples, seed,
                    margin, retries, FrameOperator, state):
    """Frame bounds for a run and the state of the estimate (None if exact or given)."""
    if state is not None:                                # repeated run: bounds already chosen
        return float(FrameBound_L), float(FrameBound_U), state
    if FrameBound_L is not None and FrameBound_U is not None:
        return float(FrameBound_L), float(FrameBound_U), None
    need_L, need_U = FrameBound_L is None, FrameBound_U is None
    if method == "sample" and _sample_size(fetch.FrameSize, fetch.FrameDim, samples) >= fetch.FrameSize:
        method = "pass"                                  # the sample would be the whole frame
    if method == "pass":
        a, b = _exact_bounds(fetch, budget, chunk)
        return (a if need_L else float(FrameBound_L)), (b if need_U else float(FrameBound_U)), None
    if method == "sample":
        a_est, b_est, margin_L, margin_U, info = _sample_bounds(fetch, budget, chunk, samples, seed)
    elif method == "operator":
        if FrameOperator is None:
            raise ValueError('bounds_method="operator" needs FrameOperator.')
        a_est, b_est, margin_L, margin_U, info = _operator_bounds(
            FrameOperator, fetch.FrameDim, fetch.dtype, need_L, need_U, seed)
    else:
        raise ValueError('bounds_method must be "pass", "sample" or "operator".')
    if margin is not None:                               # margin given by the user
        margin_L = margin_U = float(margin)
    state = dict(method=method, estimated_L=need_L, estimated_U=need_U, a_est=a_est, b_est=b_est,
                 a_given=FrameBound_L, b_given=FrameBound_U, margin_L=margin_L,
                 margin_U=margin_U, attempt=0, retries=retries, history=[], estimate_info=info)
    a, b = _bounds_from_state(state)
    return a, b, state


def _next_bounds_attempt(state, fetch, budget, chunk):
    """Bounds for a repeated run after a fallback: margins doubled (at least 5%),
    and after bounds_retries repetitions the exact pass."""
    st = dict(state)
    st["attempt"] += 1
    if st["attempt"] <= st["retries"]:
        if st["estimated_L"]:
            st["margin_L"] = max(2.0 * st["margin_L"], 0.05)
        if st["estimated_U"]:
            st["margin_U"] = max(2.0 * st["margin_U"], 0.05)
        a, b = _bounds_from_state(st)
    else:
        a_ex, b_ex = _exact_bounds(fetch, budget, chunk)
        a = a_ex if st["estimated_L"] else float(st["a_given"])
        b = b_ex if st["estimated_U"] else float(st["b_given"])
        st["final"] = True
        st["method"] = st["method"] + ", then exact pass"
    return a, b, st


def _check_estimated_bounds(res, state, func, call, fetch, budget, chunk):
    """After a run: with estimated bounds, certify the result or repeat the run."""
    if state is None:
        return res
    state["history"].append(dict(attempt=state["attempt"], FrameBound_L=res.FrameBound_L,
                                 FrameBound_U=res.FrameBound_U, n_fallbacks=res.n_fallbacks))
    if res.n_fallbacks == 0 or state.get("final"):
        ev = SLA.eigh(res.A, eigvals_only=True, check_finite=False)
        res.BoundsInfo = dict(state, certified=res.n_fallbacks == 0,
                              cond_bound=res.Bar_U / res.Bar_L,
                              A_eig_min=float(ev[0]), A_eig_max=float(ev[-1]),
                              cond_A=float(ev[-1] / ev[0]))
        return res
    a, b, new_state = _next_bounds_attempt(state, fetch, budget, chunk)
    warnings.warn(f"{res.n_fallbacks} fallback iteration(s) with estimated frame bounds; "
                  f"repeating with FrameBound_L = {a:.6g}, FrameBound_U = {b:.6g} "
                  f"({new_state['method']}, attempt {new_state['attempt']}).")
    return func(**dict(call, FrameBound_L=a, FrameBound_U=b, _bounds_state=new_state))


# --------------------------------------------------------------------------- #
# Parseval preconditioning for frames given as functions
# --------------------------------------------------------------------------- #
def fbss_parseval_func(Frame, FrameSize, oversampling, vectorized=True, memory_limit=None,
                       memory_fraction=0.8, bounds_method="pass", bounds_samples=None,
                       bounds_seed=0, bounds_margin=None, bounds_retries=2, FrameOperator=None,
                       **kwargs) -> FBSSResult:
    """fbss_parseval for a frame given as a function (see fbss_func).

    With the frame matrix M (rows v_j^T) and the frame operator rho = sum_j v_j v_j^*,
    let rho = L L^* be the Cholesky decomposition. Then M^H M = conj(rho) = R^H R
    with R = L^T, i.e. M = Q R with Q = M R^{-1} (QR decomposition without storing
    Q): the rows of Q are q_j^T = v_j^T R^{-1}, that is q_j = L^{-1} v_j. The q_j
    form a Parseval frame; they are computed on the fly by a triangular solve.
    Since v_j = L q_j, the weighted frame matrix of the original vectors is
    A = L A_q L^*. (q_j differs from rho^{-1/2} v_j in fbss_parseval by a unitary
    map, which does not change the selection.)

    rho is obtained with bounds_method:
    "pass"     exact, one pass over the frame (default);
    "operator" exact, from FrameOperator applied to the FrameDim unit vectors
               (cheap if FrameOperator is fast, e.g. an NFFT);
    "sample"   estimated from random vectors (see fbss_func). Then the q_j are only
               approximately a Parseval frame. Their frame bounds 1 -+ margin are
               estimated from the two half samples, and fbss_func certifies the
               result (and repeats the run if necessary), as for estimated bounds.
               oversampling must exceed min_OS of these bounds (slightly above 1).
    The returned FrameBound_L/U are the bounds of the original frame (estimates
    for "sample").
    """
    fetch = _FrameFetcher(Frame, FrameSize, vectorized)
    m, z = fetch.FrameDim, fetch.dtype.itemsize
    budget = _memory_budget(memory_limit, memory_fraction)
    chunk = kwargs.get("chunk", 256)
    state = None
    if bounds_method == "sample" and _sample_size(FrameSize, m, bounds_samples) >= FrameSize:
        bounds_method = "pass"
    if bounds_method == "pass":
        rho = _frame_operator_stream(fetch, _bounds_block(budget, m, z, chunk))
    elif bounds_method == "operator":
        if FrameOperator is None:
            raise ValueError('bounds_method="operator" needs FrameOperator.')
        if 2 * m * m * z + _OVERHEAD > budget:
            raise MemoryError("The frame operator does not fit into the memory budget.")
        rho = np.empty((m, m), dtype=fetch.dtype, order="F")
        for j0 in range(0, m, max(1, int(chunk))):        # rho times blocks of unit vectors
            j1 = min(m, j0 + max(1, int(chunk)))
            E = np.zeros((m, j1 - j0), dtype=fetch.dtype)
            E[np.arange(j0, j1), np.arange(j1 - j0)] = 1.0
            rho[:, j0:j1] = np.asarray(FrameOperator(E)).reshape(m, j1 - j0)
    elif bounds_method == "sample":
        rho, rho1, rho2 = _sample_frame_operators(fetch, budget, chunk, bounds_samples, bounds_seed)
        # frame bounds of the q_j as estimated by the two halves: eigenvalues of
        # L^{-1} rho_half L^{-*}, i.e. the generalized eigenproblem rho_half x = lambda rho x
        g1 = SLA.eigh(rho1, rho, lower=True, eigvals_only=True, check_finite=False)
        g2 = SLA.eigh(rho2, rho, lower=True, eigvals_only=True, check_finite=False)
        margin_L = max(abs(g1[0] - g2[0]), 0.01) if bounds_margin is None else float(bounds_margin)
        margin_U = max(abs(g1[-1] - g2[-1]), 0.01) if bounds_margin is None else float(bounds_margin)
        del rho1, rho2
        state = dict(method="sample (approximate whitening)", estimated_L=True, estimated_U=True,
                     a_est=1.0, b_est=1.0, a_given=None, b_given=None, margin_L=margin_L,
                     margin_U=margin_U, attempt=0, retries=bounds_retries, history=[],
                     estimate_info=dict(samples=_sample_size(FrameSize, m, bounds_samples)))
    else:
        raise ValueError('bounds_method must be "pass", "sample" or "operator".')
    ev = SLA.eigh(rho, lower=True, eigvals_only=True, driver="evr", check_finite=False)
    L = SLA.cholesky(rho, lower=True, overwrite_a=True, check_finite=False)
    del rho

    def whitened(idx):                                   # rows q_j^T: solve L X = V^T
        V = fetch(idx)
        return SLA.solve_triangular(L, V.T, lower=True, check_finite=False).T

    # memory for L and for the temporaries of the triangular solves
    inner_budget = budget - m * m * z - 3 * max(int(chunk), 1) * m * z
    if state is None:
        res = fbss_func(whitened, FrameSize, oversampling, FrameBound_L=1.0, FrameBound_U=1.0,
                        vectorized=True, memory_limit=inner_budget, **kwargs)
    else:
        a, b = _bounds_from_state(state)
        res = fbss_func(whitened, FrameSize, oversampling, FrameBound_L=a, FrameBound_U=b,
                        vectorized=True, memory_limit=inner_budget, bounds_retries=bounds_retries,
                        _bounds_state=state, **kwargs)
    A = L @ res.A @ L.conj().T
    res.A = 0.5 * (A + A.conj().T)
    res.FrameBound_L, res.FrameBound_U = float(ev[0]), float(ev[-1])
    return res


# --------------------------------------------------------------------------- #
# Plain BSS (Algorithm 1) for frames given as functions (reference)
# --------------------------------------------------------------------------- #
def bss_reference_func(Frame, FrameSize, oversampling, Stability=0.0, FrameBound_L=None,
                       FrameBound_U=None, shift="variable", round_oversampling=True,
                       vectorized=True, memory_limit=None, memory_fraction=0.8,
                       chunk=1024, bounds_method="pass", bounds_samples=None, bounds_seed=0,
                       bounds_margin=None, bounds_retries=2, FrameOperator=None,
                       method="eigh", order="best-first", _bounds_state=None) -> FBSSResult:
    """bss_reference for a frame given as a function: each iteration runs through
    the frame (cyclically, from the position after the last selected vector) in
    chunks of at most `chunk` vectors until the first admissible one; chunk is
    lowered if the memory budget requires it. Same selection as bss_reference,
    method "eigh" (default) or "inverse" and order "best-first" (default) or
    "cyclic" as there. Frame bounds as in fbss_func
    (bounds_method etc.)."""
    if method not in ("eigh", "inverse"):
        raise ValueError('method must be "eigh" or "inverse".')
    _call = dict(locals())                       # the arguments, for a repeated run
    fetch = _FrameFetcher(Frame, FrameSize, vectorized)
    FrameDim, dtype = fetch.FrameDim, fetch.dtype
    m, z = FrameDim, dtype.itemsize
    budget = _memory_budget(memory_limit, memory_fraction)
    FrameBound_L, FrameBound_U, bounds_state = _resolve_bounds(
        fetch, FrameBound_L, FrameBound_U, bounds_method, budget, chunk, bounds_samples,
        bounds_seed, bounds_margin, bounds_retries, FrameOperator, _bounds_state)
    min_OS = min_oversampling(FrameBound_U / FrameBound_L)
    if not oversampling > min_OS:
        raise ValueError("oversampling must exceed min_OS.")
    n_iter, oversampling = _iterations_and_oversampling(oversampling, FrameDim, round_oversampling)
    # memory: A, B_L, B_U, inverse and eigvalsh copies (5 m^2), chunk temporaries (8 c m)
    chunk = _largest(1, int(chunk), lambda c: (5 * m * m + 8 * c * m) * z + 128 * n_iter + _OVERHEAD <= budget)
    if chunk is None:
        raise MemoryError("bss_reference_func: FrameDim too large for the memory budget.")
    gamma = gamma_constant(oversampling, min_OS)
    threshold = FrameBound_L * Stability / FrameSize * (1.0 - 1.0 / oversampling)
    A = np.zeros((FrameDim, FrameDim), dtype=dtype)
    WeightsDict = {}
    BarUpInit_L = 1.0 + Stability
    BarUpInit_U = (FrameBound_L / FrameBound_U) * (oversampling - 1.0) / (oversampling + 1.0)
    Bar_L = -FrameDim * oversampling * min_OS / BarUpInit_L
    Bar_U = FrameDim * oversampling / BarUpInit_U
    PotO0_L, PotO0_U = FrameDim / (-Bar_L), FrameDim / Bar_U
    I = np.eye(FrameDim)
    last = -1
    n_fallback = 0
    Order = _CandidateOrder(FrameSize, order)
    for _ in range(n_iter):
        if method == "eigh":
            Eigvals, Q = _eigh(A)                                # Line 4
            Qc = Q.conj()
        else:
            Eigvals = np.linalg.eigvalsh(A)
        PotO_L = float(np.reciprocal(Eigvals - Bar_L).sum())
        PotO_U = float(np.reciprocal(Bar_U - Eigvals).sum())
        iv_L, iv_U = _shift_intervals(BarUpInit_L, BarUpInit_U, min_OS, PotO0_L, PotO_L, PotO0_U, PotO_U)
        BarUp_L, BarUp_U, BarUpOther_L = _preferred_shifts(shift, iv_L, iv_U)
        CheckEigvals = Eigvals.tolist()
        tol = _shift_tol(CheckEigvals, Bar_L)
        if not _is_safe(CheckEigvals, Bar_L + BarUp_L, tol):
            BarUp_L = _shift_fallback(CheckEigvals, Bar_L + BarUp_L, Bar_L + BarUpOther_L, tol) - Bar_L
        Bar_L, Bar_U = Bar_L + BarUp_L, Bar_U + BarUp_U
        if method == "eigh":                                     # see bss_reference
            D_L = np.reciprocal(Eigvals - Bar_L)
            D_U = np.reciprocal(Bar_U - Eigvals)
            PotN_L, PotN_U = float(D_L.sum()), float(D_U.sum())
            D2_L, D2_U = np.square(D_L), np.square(D_U)
        else:
            B_L = np.linalg.inv(A - Bar_L * I)
            B_U = np.linalg.inv(Bar_U * I - A)
            PotN_L, PotN_U = np.trace(B_L).real, np.trace(B_U).real
        chosen = best = None
        tried = []                                               # scores in the order tried
        for idx in Order.blocks(1, chunk):
            V = fetch(idx)
            if method == "eigh":
                R2 = V @ Qc                                      # rows rho^T = (Q^* v)^T
                R2 = np.square(R2.real) + np.square(R2.imag) if np.iscomplexobj(R2) else np.square(R2)
                P_L = (R2 @ D2_L) / (PotN_L - PotO_L) - R2 @ D_L
                P_U = (R2 @ D2_U) / (PotO_U - PotN_U) + R2 @ D_U
            else:
                BV_L, BV_U = V @ B_L.T, V @ B_U.T                 # rows (B v)^T
                P_L = _rowsum_abs2(BV_L) / (PotN_L - PotO_L) - _rowsum_re_conj_prod(V, BV_L)
                P_U = _rowsum_abs2(BV_U) / (PotO_U - PotN_U) + _rowsum_re_conj_prod(V, BV_U)
            score = P_L - P_U
            hits = np.flatnonzero(score >= threshold)
            if hits.size:
                i = int(hits[0])
                tried.extend(score[:i + 1].tolist())
                chosen = (int(idx[i]), V[i].copy(), P_L[i], P_U[i])
                break
            tried.extend(score.tolist())
            i = int(np.argmax(score))
            if best is None or score[i] > best[0]:
                best = (score[i], int(idx[i]), V[i].copy(), P_L[i], P_U[i])
        if chosen is None:
            n_fallback += 1
            if bounds_state is not None and not bounds_state.get("final"):
                break        # estimated frame bounds too optimistic: stop and repeat (see the end)
            chosen = best[1:]
        Order.commit(len(tried), tried, chosen[0])
        j, v, P_Lj, P_Uj = chosen
        t = 2.0 / (P_Lj + P_Uj) if P_Lj + P_Uj > 0 else 1.0 / P_Uj
        WeightsDict[j] = WeightsDict.get(j, 0.0) + t
        A += t * np.outer(v, v.conj())
        last = j
    factor = 0.5 * (FrameBound_L / Bar_L + FrameBound_U * gamma * (1.0 + Stability) / Bar_U)
    Support = np.array(sorted(WeightsDict), dtype=np.int64)
    A = 0.5 * (A + A.conj().T) * factor
    res = FBSSResult(A=A, Weights=None, Support=Support, FrameBound_L=FrameBound_L,
                     FrameBound_U=FrameBound_U, min_OS=min_OS, gamma=gamma, Bar_L=Bar_L,
                     Bar_U=Bar_U, n_eigh=0, n_svd=0, n_fallbacks=n_fallback,
                     oversampling=oversampling, MaxVectors=n_iter,
                     SupportWeights=factor * np.array([WeightsDict[j] for j in Support.tolist()]),
                     MemoryPlan=dict(budget=budget, chunk=chunk))
    return _check_estimated_bounds(res, bounds_state, bss_reference_func, _call, fetch, budget, chunk)


def fbss_func(Frame, FrameSize, oversampling, Skips=None, Skips_max=None, Stability=0.0,
              FrameBound_L=None, FrameBound_U=None, shift="variable", chunk=256,
              svd_ratio=0.6, herk_min=64, round_oversampling=True, vectorized=True,
              memory_limit=None, memory_fraction=0.8, window=4096, bounds_method="pass",
              bounds_samples=None, bounds_seed=0, bounds_margin=None, bounds_retries=2,
              FrameOperator=None, deflate_growth=50.0, _bounds_state=None) -> FBSSResult:
    """FBSS for a frame given as a function, for frames too large to be stored.

    Frame(k) returns frame vectors. Default (vectorized=True): k is an integer
    array of positions and Frame(k) an array of shape (len(k), FrameDim) whose
    rows are the vectors v_k (the rows of the array in fbss). With
    vectorized=False, Frame is called with one integer at a time and returns one
    vector. FrameDim and the data type (real or complex) are read off Frame([0]).

    Memory: the run is planned so that the arrays of FBSS stay below a budget in
    bytes: memory_limit, or, if None, memory_fraction (default 0.8) of the
    memory currently available (see available_memory). The memory used inside
    Frame itself cannot be controlled here. The plan (_plan_fbss_memory) needs
    the O(FrameDim^2) part in any case and then, if necessary, lowers in this
    order: the window, svd_ratio, chunk and Skips_max; it is returned in the
    result as MemoryPlan. Nothing of size FrameSize x FrameDim (nor of size
    FrameSize) is stored; the weights are returned on the support only
    (Support, SupportWeights; Weights is None).

    window : maximal number of consecutive frame vectors (in the cyclic order of
            the search) kept in memory, unrotated and rotated; see _FrameWindow.
    Skips_max : default min(FrameDim, 4 ceil(FrameDim^(2/3))) here; the storage of
            an epoch is allocated once for Skips_max skip vectors.

    Frame bounds: a given bound is used as it is. Missing ones are obtained with
    bounds_method (see the section "Frame bounds for frames given as functions"):
    "pass" (default, exact, one pass over the frame), "sample" (estimate from
    bounds_samples random vectors, default about 10 FrameDim log FrameDim, drawn
    with seed bounds_seed) or "operator" (Lanczos with FrameOperator(X) = sum_j
    v_j (v_j^* X) for vectors or matrices X). Estimates are widened by a margin
    (data-driven, or bounds_margin), and the result is certified afterwards: if a
    fallback iteration occurs, the run is repeated with doubled margins
    (bounds_retries times) and finally with the exact pass. See BoundsInfo.
    The other parameters are as in fbss (there is no full_rotation here).
    """
    _call = dict(locals())                       # the arguments, for a repeated run
    fetch = _FrameFetcher(Frame, FrameSize, vectorized)
    FrameDim, dtype = fetch.FrameDim, fetch.dtype
    is_complex = dtype.kind == "c"
    budget = _memory_budget(memory_limit, memory_fraction)
    FrameBound_L, FrameBound_U, bounds_state = _resolve_bounds(
        fetch, FrameBound_L, FrameBound_U, bounds_method, budget, chunk, bounds_samples,
        bounds_seed, bounds_margin, bounds_retries, FrameOperator, _bounds_state)
    if not FrameBound_L > 0:
        raise ValueError("FrameBound_L must be > 0 (the vectors must span C^FrameDim).")
    min_OS = min_oversampling(FrameBound_U / FrameBound_L)
    if not oversampling > min_OS:
        raise ValueError(f"oversampling = {oversampling} must exceed min_OS = {min_OS:.6g}"
                         + (" (estimated frame bounds with margins)" if bounds_state else "")
                         + ". Increase it or use fbss_parseval_func().")
    if Stability < 0:
        raise ValueError("Stability must be >= 0.")
    n_iter, oversampling = _iterations_and_oversampling(oversampling, FrameDim, round_oversampling)
    plan = _plan_fbss_memory(budget, FrameSize, FrameDim, dtype.itemsize, is_complex, n_iter,
                             Skips, Skips_max, chunk, svd_ratio, window)
    Skips_max, chunk, svd_max = plan["Skips_max"], plan["chunk"], plan["svd_max"]
    adaptive = Skips is None
    if adaptive:
        Skips = min(max(1, math.ceil(FrameDim ** (2.0 / 3.0))), Skips_max)
        controller = _SkipsController(Skips, Skips_max)
    else:
        Skips = min(max(int(Skips), 1), Skips_max)
    gamma = gamma_constant(oversampling, min_OS)
    threshold = FrameBound_L * Stability / FrameSize * (1.0 - 1.0 / oversampling)
    herk = BLAS.zherk if is_complex else BLAS.dsyrk   # rank-r update of the lower triangle only
    herk_trans = 2 if is_complex else 1               # X^H X (complex) or X^T X (real)
    inv_small = _SmallInverse(dtype)

    # Lines 1-3: initialisation
    A = np.zeros((FrameDim, FrameDim), dtype=dtype, order="F")   # only lower triangle is kept
    WeightsDict = {}                     # position j -> weight (only the support)
    BarUpInit_L = 1.0 + Stability
    BarUpInit_U = (FrameBound_L / FrameBound_U) * (oversampling - 1.0) / (oversampling + 1.0)
    Bar_L = -FrameDim * oversampling * min_OS / BarUpInit_L
    Bar_U = FrameDim * oversampling / BarUpInit_U
    PotO0_L, PotO0_U = FrameDim / (-Bar_L), FrameDim / Bar_U     # potentials of A = 0
    UpdateVectors = np.empty((svd_max, FrameDim), dtype=dtype)   # rows: w * v_j^T

    # Per-epoch storage (rows), for at most cap skip vectors:
    #   SkipVectors: full epochs w * (Q^* v)^T; low-rank epochs w * v^T
    #   SkipVectorsK: low-rank epochs w * (Q_k^* v)^T;  SkipGram = Y~^* Y~ (low-rank epochs)
    #   EpochUpdates: w * v^T, added to A with one rank-r update at the end of the epoch
    #   WoodburyBuf, WoodburyBufK: right-hand sides of the stacked Woodbury product
    def allocate_epoch_storage(cap):
        S = np.zeros((cap, FrameDim), dtype=dtype)
        SK = np.zeros((cap, max(svd_max, 1)), dtype=dtype)
        return (S, S.conj() if is_complex else S, SK, SK.conj() if is_complex else SK,
                np.zeros((cap, cap), dtype=dtype), np.zeros((cap, FrameDim), dtype=dtype),
                np.empty((4 * cap, FrameDim), dtype=dtype),
                np.empty(4 * cap * max(svd_max, 1), dtype=dtype))
    cap = Skips_max                      # allocated once (planned memory)
    (SkipVectors, SkipVectorsConj, SkipVectorsK, SkipVectorsKConj, SkipGram, EpochUpdates,
     WoodburyBuf, WoodburyBufK) = allocate_epoch_storage(cap)

    # cache of consecutive frame vectors (unrotated, rotated, |v|^2), see _FrameWindow
    Window = _FrameWindow(fetch, plan["window"], chunk)
    epoch = -1
    Skips_current = 0
    PotN_L = PotN_U = ScaProds1_L = ScaProds2_L = ScaProds1_U = ScaProds2_U = w = None
    last = -1
    # average number of positions the cyclic search advances per iteration
    # (exponential moving average); used to rotate vectors ahead in blocks
    AvgAdvance = 1.0
    n_eigh = n_svd = n_fallback = 0
    defl_base, n_defl_it, max_defl = None, 0, 0           # deflation (see _deflation_L)
    SkipsHistory = []
    epoch_len = 0

    for it in range(n_iter):                                     # Line 4
        if Skips_current == 0:                                   # Lines 5-8: new epoch
            t0 = time.perf_counter()
            if it == 0:                                          # A = 0: k = 0
                low_rank, k, kind = True, 0, "zero"
                Eigvals = np.zeros(0)
                CheckEigvals = [0.0]
            elif it <= svd_max:                                  # rank(A) <= k = it
                low_rank, k, kind = True, it, "svd"
                Eigvals, vh = _svd_rows(UpdateVectors[:k])
                # rows of U are w v^T, so A = U^T conj(U) has eigenvectors vh^T:
                # Q_k = vh^T, and the row form of Q_k^* v is v^T conj(Q_k) = v^T vh^H
                EigvecsConj = vh.conj().T if is_complex else vh.T
                CheckEigvals = [0.0] + np.sort(Eigvals).tolist()
                n_svd += 1
            else:
                low_rank, k, kind = False, FrameDim, "eigh"
                Eigvals, Eigvecs = _eigh(A)                      # ascending
                EigvecsConj = Eigvecs.conj() if is_complex else Eigvecs
                CheckEigvals = Eigvals.tolist()
                n_eigh += 1
            epoch += 1
            Window.set_rotation(EigvecsConj if k > 0 else None, k)   # Line 8 happens lazily
            # potentials with the old barriers; the FrameDim - k eigenvalues not in
            # Eigvals are 0 (low-rank epochs)
            PotO_L = (FrameDim - k) / (-Bar_L) + float(np.reciprocal(Eigvals - Bar_L).sum())
            PotO_U = (FrameDim - k) / Bar_U + float(np.reciprocal(Bar_U - Eigvals).sum())
            if epoch > 0:
                SkipsHistory.append(epoch_len)
            epoch_len = 0
            if adaptive:
                controller.start_epoch(time.perf_counter() - t0, kind)
        else:                                                    # Line 10 (Sherman-Morrison)
            t0 = time.perf_counter()
            w2 = w * w
            PotO_L = PotN_L - w2 * ScaProds2_L / (1.0 + w2 * ScaProds1_L)
            PotO_U = PotN_U + w2 * ScaProds2_U / (1.0 - w2 * ScaProds1_U)
        t_it = time.perf_counter()

        # Lines 11-12: barrier updates (preferred values; fallback only if needed)
        iv_L, iv_U = _shift_intervals(BarUpInit_L, BarUpInit_U, min_OS, PotO0_L, PotO_L, PotO0_U, PotO_U)
        BarUp_L, BarUp_U, BarUpOther_L = _preferred_shifts(shift, iv_L, iv_U)
        tol = _shift_tol(CheckEigvals, Bar_L)
        if not _is_safe(CheckEigvals, Bar_L + BarUp_L, tol):
            BarUp_L = _shift_fallback(CheckEigvals, Bar_L + BarUp_L, Bar_L + BarUpOther_L, tol) - Bar_L
        Bar_L += BarUp_L
        Bar_U += BarUp_U

        r = Skips_current
        if low_rank:
            # B0 = (A0 - Bar I)^{-1} = d0 I + Q_k diag(InvEigvals - d0) Q_k^*, with
            # A0 = A at the start of the epoch; B0^2 analogously with squares.
            d0_L, d0_U = -1.0 / Bar_L, 1.0 / Bar_U
            InvEigvals_L = np.reciprocal(Eigvals - Bar_L)
            InvEigvals_U = np.reciprocal(Bar_U - Eigvals)
            Diff_L, Diff_U = InvEigvals_L - d0_L, InvEigvals_U - d0_U
            Diff2_L = np.square(InvEigvals_L) - d0_L * d0_L
            Diff2_U = np.square(InvEigvals_U) - d0_U * d0_U
            trB_L = (FrameDim - k) * d0_L + float(InvEigvals_L.sum())
            trB_U = (FrameDim - k) * d0_U + float(InvEigvals_U.sum())
            if r > 0:
                # Y~ = unrotated skip vectors (columns), Y~_k = Q_k^* Y~, G = Y~^* Y~:
                # Y~^* B0 Y~   = d0 G   + Y~_k^* diag(Diff)  Y~_k      (= Z^* Y in Line 16)
                # Y~^* B0^2 Y~ = d0^2 G + Y~_k^* diag(Diff2) Y~_k      (= Z^* Z in Line 17)
                Y, YC = SkipVectors[:r], SkipVectorsConj[:r]
                G = SkipGram[:r, :r]
                YBY_L, YBY_U = d0_L * G, d0_U * G
                YB2Y_L, YB2Y_U = (d0_L * d0_L) * G, (d0_U * d0_U) * G
                if k > 0 and r >= herk_min:
                    # large r: each k-part with herk (one triangle)
                    Yk, YkC = SkipVectorsK[:r, :k], SkipVectorsKConj[:r, :k]
                    YBY_L += _fill_upper(_weighted_gram(herk, herk_trans, Yk, Diff_L))
                    YBY_U += _fill_upper(_weighted_gram(herk, herk_trans, Yk, Diff_U))
                    YB2Y_L += _fill_upper(_weighted_gram(herk, herk_trans, Yk, Diff2_L))
                    YB2Y_U += _fill_upper(_weighted_gram(herk, herk_trans, Yk, Diff2_U))
                elif k > 0:
                    # the four k-parts with one stacked product, as in full epochs below
                    Yk, YkC = SkipVectorsK[:r, :k], SkipVectorsKConj[:r, :k]
                    Buf = WoodburyBufK[: 4 * r * k].reshape(4 * r, k)
                    np.multiply(Yk, Diff_L, out=Buf[:r])
                    np.multiply(Yk, Diff_U, out=Buf[r:2 * r])
                    np.multiply(Yk, Diff2_L, out=Buf[2 * r:3 * r])
                    np.multiply(Yk, Diff2_U, out=Buf[3 * r:])
                    Prod = YkC @ Buf.T                           # r x 4r
                    YBY_L += Prod[:, :r]
                    YBY_U += Prod[:, r:2 * r]
                    YB2Y_L += Prod[:, 2 * r:3 * r]
                    YB2Y_U += Prod[:, 3 * r:]
                J_L = inv_small(_identity_plus(YBY_L, +1))       # Line 16
                if r >= herk_min:                                # I - Y~^* B0_U Y~ is pos. def.
                    J_U = inv_small.positive_definite(_identity_plus(YBY_U, -1))
                else:
                    J_U = inv_small(_identity_plus(YBY_U, -1))
                # Line 17; tr(J M) = sum_ij J_ij M_ji uses only the diagonal of J M
                PotN_L = trB_L - float((J_L * YB2Y_L.T).sum().real)
                PotN_U = trB_U + float((J_U * YB2Y_U.T).sum().real)
                J_LT, J_UT = J_L.T, J_U.T
                YCT = YC.T                                       # for Y~^* v
                if k > 0:
                    WK_L = (YkC * Diff_L).T                      # k x r, for Y~_k^* diag(Diff) rho_k
                    WK_U = (YkC * Diff_U).T
            else:
                PotN_L, PotN_U = trB_L, trB_U
        else:
            InvEigvals_L = np.reciprocal(Eigvals - Bar_L)        # Line 13 (diagonal of D)
            InvEigvals_U = np.reciprocal(Bar_U - Eigvals)
            trD_L = float(InvEigvals_L.sum())
            trD_U = float(InvEigvals_U.sum())
            # Deflation of the lower side (see _deflation_L): only for entries of D_L
            # that have grown during this epoch; otherwise the formula is unchanged
            DeflN = None
            if deflate_growth:
                if r == 0:      # D is the resolvent itself: reference size for this epoch
                    defl_base = float(np.abs(InvEigvals_L).max()) / trD_L
                else:
                    DeflN, DeflP, DeflC = _deflation_L(InvEigvals_L, Eigvals, Bar_L,
                                                       deflate_growth * defl_base * PotO_L)
                    if DeflN is not None:
                        trD_L += float(DeflP.sum() - InvEigvals_L[DeflN].sum())
                        InvEigvals_L = InvEigvals_L.copy()
                        InvEigvals_L[DeflN] = DeflP              # P^{-1} instead of D_L
                        n_defl_it += 1
                        max_defl = max(max_defl, DeflN.size)
            if r > 0:                                            # Lines 14-17, rows
                Y, YC = SkipVectors[:r], SkipVectorsConj[:r]
                # The four r x r matrices of Lines 16-17,
                #   Z_L^* Y = Y^* D_L Y,  Z_U^* Y = Y^* D_U Y,  Z_L^* Z_L = Y^* D_L^2 Y,  Z_U^* Z_U = Y^* D_U^2 Y,
                # with ONE product conj(Y) @ [Z_L; Z_U; D_L Z_L; D_U Z_U]^T (an r x 4r result):
                # the same arithmetic as four products, but a single BLAS call with a wider
                # right-hand side, which runs faster.
                Buf = WoodburyBuf[: 4 * r]
                Z_L, Z_U = Buf[:r], Buf[r:2 * r]
                np.multiply(Y, InvEigvals_L, out=Z_L)            # Line 15
                np.multiply(Y, InvEigvals_U, out=Z_U)
                if r >= herk_min:
                    # Large r: the four Hermitian matrices with herk, which computes only
                    # one triangle. Z^* Z = herk(Z) directly; Y^* D Y needs sqrt(|D|) and,
                    # for D_L, a split by sign: D_L < 0 for outdated eigenvalues that the
                    # lower barrier has already passed during this epoch.
                    YDY_L = _fill_upper(_weighted_gram(herk, herk_trans, Y, InvEigvals_L))
                    YDY_U = _fill_upper(_weighted_gram(herk, herk_trans, Y, InvEigvals_U))
                    ZZ_L = _fill_upper(herk(1.0, Z_L.T, trans=herk_trans, lower=1))
                    ZZ_U = _fill_upper(herk(1.0, Z_U.T, trans=herk_trans, lower=1))
                else:
                    np.multiply(Z_L, InvEigvals_L, out=Buf[2 * r:3 * r])
                    np.multiply(Z_U, InvEigvals_U, out=Buf[3 * r:])
                    Prod = YC @ Buf.T                            # r x 4r
                    YDY_L, YDY_U = Prod[:, :r].copy(), Prod[:, r:2 * r].copy()
                    ZZ_L, ZZ_U = Prod[:, 2 * r:3 * r], Prod[:, 3 * r:]
                YCT = YC.T
                YCT_L = YCT
                if DeflN is None:
                    J_L = inv_small(_identity_plus(YDY_L, +1))   # (I + Z_L^* Y)^{-1}, Line 16
                else:
                    # U = [Y, e_N]: the r x r matrices get the rows/columns of e_N, and
                    # J_L = (C^{-1} + U^* P^{-1} U)^{-1} with C = diag(I, g_N - p_N)
                    YN, PN, nd = Y[:, DeflN], DeflP, DeflN.size
                    YDY_L = np.block([[YDY_L, YN.conj() * PN], [(YN * PN).T, np.diag(PN)]])
                    PN2 = PN * PN
                    ZZ_L = np.block([[ZZ_L, YN.conj() * PN2], [(YN * PN2).T, np.diag(PN2)]])
                    M = YDY_L.copy()
                    M[np.diag_indices_from(M)] += np.concatenate([np.ones(r), DeflC])
                    J_L = inv_small(M)
                    Ext = np.zeros((nd, FrameDim), dtype=Y.dtype)
                    Ext[np.arange(nd), DeflN] = PN
                    Z_L = np.vstack([Z_L, Ext])                  # rows of Z = U P^{-1}
                    Ext[np.arange(nd), DeflN] = 1.0
                    YCT_L = np.vstack([YC, Ext]).T               # conj(U)^T
                # (I - Z_U^* Y)^{-1}; I - Z_U^* Y is positive definite because u I - A is
                if r >= herk_min:
                    J_U = inv_small.positive_definite(_identity_plus(YDY_U, -1))
                else:
                    J_U = inv_small(_identity_plus(YDY_U, -1))
                # Line 17; tr(J M) = sum_ij J_ij M_ji uses only the diagonal of J M
                PotN_L = trD_L - float((J_L * ZZ_L.T).sum().real)
                PotN_U = trD_U + float((J_U * ZZ_U.T).sum().real)
                J_LT, J_UT = J_L.T, J_U.T
            else:
                PotN_L, PotN_U = trD_L, trD_U
        c_L = 1.0 / (PotN_L - PotO_L)
        c_U = 1.0 / (PotO_U - PotN_U)

        # Lines 18-30: first admissible vector in cyclic order after the last one
        chosen = None
        best = None
        start = (last + 1) % FrameSize
        # Expected number of positions the search still passes in this epoch, with a
        # margin of 25%: when an unrotated vector is reached, this many vectors are
        # rotated at once (Line 8 in blocks). One matrix-matrix product reads the
        # eigenvector matrix once for the whole block instead of once per vector.
        RotAhead = math.ceil(1.25 * AvgAdvance * (Skips - Skips_current)) + 1
        for b, e in _cyclic_chunks(start, FrameSize, chunk):
            # Line 8, lazily: the vectors at positions b, ..., e-1, unrotated (V), rotated
            # (Rk) and |v|^2 (nv). The window fetches and rotates them in blocks, up to
            # RotAhead positions after start, and drops the positions before b.
            V, Rk, nv = Window.get(b, e - b, RotAhead - (b - start) % FrameSize)

            if low_rank:
                # S1 = v^* B v and S2 = v^* B^2 v with B = B0 -+ B0 Y~ J Y~^* B0:
                #   w = Y~^* B0 v = d0 Y~^* v + Y~_k^* diag(Diff) rho_k,  q = J w
                #   S1 = v^* B0 v -+ w^* q,  v^* B0 v = d0 |v|^2 + sum Diff |rho_k|^2
                #   B v = B0 u with u = v -+ Y~ q, so
                #   S2 = |B0 u|^2 = d0^2 |u|^2 + sum Diff2 |Q_k^* u|^2,  Q_k^* u = rho_k -+ Y~_k q
                s1_L, s1_U = d0_L * nv, d0_U * nv
                if k > 0:
                    absRk2 = np.square(Rk.real) + np.square(Rk.imag) if is_complex else np.square(Rk)
                    s1_L = s1_L + absRk2 @ Diff_L
                    s1_U = s1_U + absRk2 @ Diff_U
                if r > 0:
                    Yv = V @ YCT                                     # Y~^* v
                    w_L, w_U = d0_L * Yv, d0_U * Yv
                    if k > 0:
                        w_L = w_L + Rk @ WK_L
                        w_U = w_U + Rk @ WK_U
                    q_L, q_U = w_L @ J_LT, w_U @ J_UT
                    s1_L = s1_L - _rowsum_re_conj_prod(w_L, q_L)
                    s1_U = s1_U + _rowsum_re_conj_prod(w_U, q_U)
                    s2_L = (d0_L * d0_L) * _rowsum_abs2(V - q_L @ Y)
                    s2_U = (d0_U * d0_U) * _rowsum_abs2(V + q_U @ Y)
                    if k > 0:
                        uk_L, uk_U = Rk - q_L @ Yk, Rk + q_U @ Yk
                        s2_L = s2_L + (np.square(uk_L.real) + np.square(uk_L.imag)) @ Diff2_L \
                            if is_complex else s2_L + np.square(uk_L) @ Diff2_L
                        s2_U = s2_U + (np.square(uk_U.real) + np.square(uk_U.imag)) @ Diff2_U \
                            if is_complex else s2_U + np.square(uk_U) @ Diff2_U
                else:
                    s2_L, s2_U = (d0_L * d0_L) * nv, (d0_U * d0_U) * nv
                    if k > 0:
                        s2_L = s2_L + absRk2 @ Diff2_L
                        s2_U = s2_U + absRk2 @ Diff2_U
            else:
                Rc = Rk
                absR2 = np.square(Rc.real) + np.square(Rc.imag) if is_complex else np.square(Rc)
                z_L = Rc * InvEigvals_L                                      # Line 19
                z_U = Rc * InvEigvals_U
                s1_L = absR2 @ InvEigvals_L
                s1_U = absR2 @ InvEigvals_U
                if r > 0:
                    w_L, w_U = z_L @ YCT_L, z_U @ YCT                        # Line 20
                    q_L, q_U = w_L @ J_LT, w_U @ J_UT                        # Line 21
                    s1_L = s1_L - _rowsum_re_conj_prod(w_L, q_L)  # Line 22
                    s1_U = s1_U + _rowsum_re_conj_prod(w_U, q_U)
                    p_L = z_L - q_L @ Z_L                                    # Line 23
                    p_U = z_U + q_U @ Z_U
                else:
                    p_L, p_U = z_L, z_U
                s2_L = _rowsum_abs2(p_L)                         # Line 24
                s2_U = _rowsum_abs2(p_U)

            P_L = c_L * s2_L - s1_L                                          # Line 25
            P_U = c_U * s2_U + s1_U
            score = P_L - P_U
            if e - b == 1:                                                   # Line 26
                i = 0 if score[0] >= threshold else -1           # one candidate: plain comparison
            else:
                hits = np.flatnonzero(score >= threshold)
                i = int(hits[0]) if hits.size else -1
            if i >= 0:
                chosen = (b + i, V[i], Rk[i], nv[i], P_L[i], P_U[i], s1_L[i], s2_L[i], s1_U[i], s2_U[i])
                break
            i = int(np.argmax(score))
            if best is None or score[i] > best[0]:
                best = (score[i], b + i, V[i].copy(), Rk[i].copy(), nv[i],
                        P_L[i], P_U[i], s1_L[i], s2_L[i], s1_U[i], s2_U[i])

        if chosen is None:
            n_fallback += 1
            if bounds_state is not None and not bounds_state.get("final"):
                break        # estimated frame bounds too optimistic: stop and repeat (see the end)
            warnings.warn("No vector passed the selection test (rounding); "
                          "taking the best candidate.")
            chosen = best[1:]

        j, v, Rot_j, norm_j, P_Lj, P_Uj, ScaProds1_L, ScaProds2_L, ScaProds1_U, ScaProds2_U = chosen
        # Line 27; a fallback candidate may have P_L + P_U <= 0: then w^2 = 1/P_U, which
        # still keeps A < Bar_U I (P_U > 0 always)
        w = math.sqrt(2.0 / (P_Lj + P_Uj)) if P_Lj + P_Uj > 0 else math.sqrt(1.0 / P_Uj)
        if low_rank:                                                         # Line 28
            SkipVectors[r] = w * v
            if k > 0:
                SkipVectorsK[r, :k] = w * Rot_j
            if is_complex:
                SkipVectorsConj[r] = SkipVectors[r].conj()
                SkipVectorsKConj[r, :k] = SkipVectorsK[r, :k].conj()
            if r > 0:                                # new row/column of G = Y~^* Y~
                SkipGram[:r, r] = SkipVectorsConj[:r] @ SkipVectors[r]
                SkipGram[r, :r] = SkipGram[:r, r].conj()
            SkipGram[r, r] = w * w * norm_j
        else:
            SkipVectors[r] = w * Rot_j
            if is_complex:
                SkipVectorsConj[r] = SkipVectors[r].conj()
        EpochUpdates[r] = w * v                  # added to A at the end of the epoch
        if it < svd_max:
            UpdateVectors[it] = w * v
        WeightsDict[j] = WeightsDict.get(j, 0.0) + w * w                    # Line 29
        AvgAdvance = 0.8 * AvgAdvance + 0.2 * ((j - start) % FrameSize + 1)
        last = j
        epoch_len += 1
        if adaptive:
            controller.record(r, time.perf_counter() - t_it)
        Skips_current += 1
        if Skips_current >= Skips:                               # end of the epoch
            # A += sum of the epoch's w^2 v v^* as one rank-Skips update (lower triangle)
            A = herk(1.0, EpochUpdates[:Skips_current].T, beta=1.0, c=A, trans=0,
                     lower=1, overwrite_c=1)
            Skips_current = 0
            if adaptive:
                Skips = controller.end_epoch()       # <= Skips_max = cap
    if Skips_current > 0:                                        # unfinished last epoch
        A = herk(1.0, EpochUpdates[:Skips_current].T, beta=1.0, c=A, trans=0,
                 lower=1, overwrite_c=1)
    SkipsHistory.append(epoch_len)

    # Line 31: rescaling
    factor = 0.5 * (FrameBound_L / Bar_L + FrameBound_U * gamma * (1.0 + Stability) / Bar_U)
    Support = np.array(sorted(WeightsDict), dtype=np.int64)
    SupportWeights = factor * np.array([WeightsDict[j] for j in Support.tolist()])
    _hermitian_fill_inplace(A)                   # upper triangle from the lower one, in place
    A *= factor

    res = FBSSResult(A=A, Weights=None, Support=Support,
                     FrameBound_L=FrameBound_L, FrameBound_U=FrameBound_U,
                     min_OS=min_OS, gamma=gamma, Bar_L=Bar_L, Bar_U=Bar_U,
                     n_eigh=n_eigh, n_svd=n_svd, n_fallbacks=n_fallback,
                     oversampling=oversampling, MaxVectors=n_iter,
                     SkipsHistory=SkipsHistory, SupportWeights=SupportWeights,
                     MemoryPlan=plan, Deflation=dict(iterations=n_defl_it, max_indices=max_defl))
    # estimated frame bounds: certify the result, or repeat the run with wider bounds
    return _check_estimated_bounds(res, bounds_state, fbss_func, _call, fetch, budget, chunk)


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #
def _report(name, res, Frame, oversampling, Stability, t):
    FrameDim = Frame.shape[1]
    A_check = Frame.T @ (Frame.conj() * res.Weights[:, None])
    ev = np.linalg.eigvalsh(res.A)
    ok_bounds = ev[0] >= res.FrameBound_L * (1 - 1e-9) and \
        ev[-1] <= (1 + Stability) * res.gamma * res.FrameBound_U * (1 + 1e-9)
    ok_card = res.Support.size <= res.MaxVectors
    print(f"{name:<26} time {t:7.3f}s | |supp| = {res.Support.size:4d} "
          f"(<= {res.MaxVectors}) | cond = {ev[-1]/ev[0]:.3f} | "
          f"A consistent: {np.allclose(A_check, res.A, rtol=1e-8, atol=1e-8 * ev[-1])} | "
          f"Thm 2.3: {ok_bounds and ok_card} | eigh/svd: {res.n_eigh}/{res.n_svd}")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    fbss(rng.standard_normal((300, 10)), 5.0)        # warm-up (imports, LAPACK)

    FrameSize, FrameDim = 4000, 40
    Frame = (rng.standard_normal((FrameSize, FrameDim))
             + 1j * rng.standard_normal((FrameSize, FrameDim))) / math.sqrt(2)
    ev = np.linalg.eigvalsh(Frame.conj().T @ Frame)
    min_OS = min_oversampling(ev[-1] / ev[0])
    oversampling, Stability = min_OS + 1.0, 0.0
    print(f"Gaussian frame FrameDim={FrameDim}, FrameSize={FrameSize}, "
          f"b/a={ev[-1]/ev[0]:.3f}, min_OS={min_OS:.3f}, oversampling={oversampling:.3f}")

    runs = {}
    t0 = time.perf_counter(); runs["BSS (Algorithm 1)"] = bss_reference(Frame, oversampling); t = time.perf_counter() - t0
    _report("BSS (Algorithm 1)", runs["BSS (Algorithm 1)"], Frame, oversampling, Stability, t)
    for name, kw in [("FBSS (adaptive Skips)", {}), ("FBSS, Skips=7", dict(Skips=7)),
                     ("FBSS, full epochs only", dict(svd_ratio=0.0)),
                     ("FBSS, low-rank to 0.9m", dict(svd_ratio=0.9)),
                     ("FBSS, full_rotation", dict(full_rotation=True)),
                     ("FBSS, Skips=1", dict(Skips=1)), ("FBSS, chunk=1", dict(chunk=1)),
                     ("FBSS, herk for all r", dict(herk_min=1)),
                     ("FBSS, herk, low-rank 0.9m", dict(herk_min=1, svd_ratio=0.9))]:
        t0 = time.perf_counter(); runs[name] = fbss(Frame, oversampling, **kw); t = time.perf_counter() - t0
        _report(name, runs[name], Frame, oversampling, Stability, t)
    ref = runs["BSS (Algorithm 1)"].Weights
    print("  max rel. weight difference to BSS:")
    for name, res in runs.items():
        if name.startswith("FBSS"):
            print(f"    {name:<24} {np.max(np.abs(res.Weights - ref)) / ref.max():.1e}")
    print("  adaptive epoch lengths:", runs["FBSS (adaptive Skips)"].SkipsHistory)

    Frame_r = rng.standard_normal((3000, 30))
    ev = np.linalg.eigvalsh(Frame_r.T @ Frame_r)
    osr = min_oversampling(ev[-1] / ev[0]) + 0.7
    print("\nReal Gaussian frame FrameDim=30, FrameSize=3000, constant shifts, Stability=0.5")
    r_ref = bss_reference(Frame_r, osr, Stability=0.5, shift="constant")
    t0 = time.perf_counter(); r_fb = fbss(Frame_r, osr, Stability=0.5, shift="constant"); t = time.perf_counter() - t0
    _report("FBSS", r_fb, Frame_r, osr, 0.5, t)
    print(f"  max rel. weight difference to BSS: {np.max(np.abs(r_fb.Weights - r_ref.Weights)) / r_ref.Weights.max():.1e}")

    N, FrameSize = 64, 5000
    K = np.arange(-N // 2, N // 2)
    X = rng.random(FrameSize)
    F = np.exp(2j * np.pi * np.outer(X, K))          # rows = frame vectors
    print(f"\nFourier frame FrameDim={N}, FrameSize={FrameSize} (Parseval preconditioning, oversampling = 2)")
    t0 = time.perf_counter(); r_f = fbss_parseval(F, 2.0); t = time.perf_counter() - t0
    _report("FBSS + Parseval precond", r_f, F, 2.0, 0.0, t)

    print("\nThe same complex Gaussian frame, given as a function (fbss_func)")
    t0 = time.perf_counter()
    r_fn = fbss_func(lambda idx: Frame[idx], Frame.shape[0], oversampling)
    t = time.perf_counter() - t0
    W_fn = np.zeros(Frame.shape[0])
    W_fn[r_fn.Support] = r_fn.SupportWeights
    W_ar = runs["FBSS (adaptive Skips)"].Weights
    plan = r_fn.MemoryPlan
    print(f"  time {t:.3f}s | max rel. weight difference to fbss {np.abs(W_fn - W_ar).max() / W_ar.max():.1e} | "
          f"memory plan: budget {plan['budget'] / 2**20:.0f} MiB, estimated peak "
          f"{plan['estimated_peak'] / 2**20:.0f} MiB, window {plan['window']}, chunk {plan['chunk']}")
