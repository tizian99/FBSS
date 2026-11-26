"""
fbss_gpu.py - Fast BSS (FBSS) weighted frame subsampling on the GPU, with PyTorch.

Implements Algorithm 2 (FBSS) of

    T. Sommerfeld, "Acceleration of the BSS Algorithm", arXiv:2610.35474 (2026),

and Algorithm 1 (BSS) as a reference, for GPUs (NVIDIA, AMD) and, with the same
code, for the CPU (device="cpu"). The scalar logic (barrier updates, admissible
intervals (2.2), adaptive skip number) is imported unchanged from fbss_new.py,
the CPU version, which must be importable (same folder).

Entry points
    fbss_gpu(Frame, oversampling, ...)              Frame: NumPy array or torch tensor,
                                                    one vector per ROW (as in fbss_new.fbss)
    fbss_gpu_func(Frame, FrameSize, oversampling, ...)
                                                    Frame: function idx -> rows (as in
                                                    fbss_new.fbss_func); it may return a
                                                    NumPy array (computed on the CPU) or a
                                                    torch tensor (e.g. computed on the GPU)
    fbss_parseval_gpu, fbss_parseval_gpu_func       Parseval preconditioning
    bss_gpu, bss_gpu_func                           reference BSS (Algorithm 1)
    compare_selections(res, res_ref)                do two runs select the same vectors?

The result is an FBSSResult (as in fbss_new.py) with a few more fields, see GPUResult.

------------------------------------------------------------------------------
Differences to fbss_new.py
------------------------------------------------------------------------------
1. One formula for both barriers. With the resolvent R(beta) = (A - beta I)^{-1},
   the matrices of the paper are B_L = R(l) and B_U = -R(u). Write

       s1(beta) = v^* R(beta) v,   s2(beta) = v^* R(beta)^2 v,   psi(beta) = tr R(beta),

   and phi(beta) = tr R(beta) for the barrier before its update. Then
       S1_L = s1(l), S1_U = -s1(u), S2_L = s2(l), S2_U = s2(u),
       Psi_L = psi(l), Psi_U = -psi(u), Phi_L = phi(l), Phi_U = -phi(u),
   and Line 25 takes the SAME form for both barriers:
       P_L = s2(l) / (psi(l) - phi(l)) - s1(l),   P_U = s2(u) / (psi(u) - phi(u)) - s1(u).
   Also the Woodbury formula (Lines 14-17) has one form: in an epoch,
       R(beta) = Q (D - D Y J Y^* D) Q^*,  D = (Lambda - beta I)^{-1},  J = (I + Y^* D Y)^{-1},
   for both barriers, and Line 10 reads phi = psi - w^2 s2 / (1 + w^2 s1) for both.
   So everything is computed once for the pair beta = (l, u): the tensors have a
   leading axis of length 2 (index 0: lower barrier l, index 1: upper barrier u).
   On a GPU this halves the number of (mostly small) operations per iteration.

2. Precision ("fp32", "mixed", "fp64"). "mixed" (default): the large arrays (frame
   vectors, eigenvectors, skip vectors) and all products with them in single
   precision; the eigenvalues, the traces (potentials), the r x r Woodbury
   matrices and their inverses, and all scalars in double precision. This
   protects the difference psi - phi in Line 25, a difference of two nearly
   equal numbers. "fp32": everything in single precision (for comparison).
   "fp64": everything in double precision (for checks; slow on consumer GPUs).

3. The frame is accessed by position through _FrameStore: unrotated vectors in
   device slots (the whole frame if it fits, so each vector is fetched once per
   run), backed by host RAM; rotated vectors of the current epoch in device slots
   (released during decompositions), backed by host RAM. Consecutive positions
   (cyclic order, first pass of best-first) are rotated ahead in blocks of at
   least rot_min vectors.

4. A is kept in host memory (CPU RAM), in double precision, lower triangle only;
   it is updated at the end of each epoch with one rank-r update. Only for the
   eigendecomposition is a single-precision copy put on the device. So the
   device holds one m x m matrix between eigendecompositions (the eigenvectors,
   needed for the rotation). The eigendecomposition itself (torch.linalg.eigh,
   i.e. cuSOLVER) needs about 6 m x m matrices of device memory at its peak,
   input included (measured, eigh_memory_factor); if that does not fit, it is
   done on the CPU (eigh_on="host"), which is much slower.

5. Low-rank epochs (while few vectors have been selected) are computed from the
   support and the weights alone (no stored update vectors): with the k' selected
   vectors as columns of M (scaled by sqrt(weight)), A = M M^*. Default: a QR
   decomposition M = Q_M R and the small eigenproblem R R^* = V Lambda V^*, so
   that A = (Q_M V) Lambda (Q_M V)^*; alternatively an SVD of M.

6. Candidates are tried in the order of fbss_new._CandidateOrder: "best-first"
   (default; by the score a candidate had when last evaluated) or "cyclic". They
   are evaluated in blocks; the first admissible one in this order is selected,
   and the result does not depend on the block sizes. Note: with best-first, the
   order itself depends on stored scores, so rounding can reorder nearly equal
   ones; runs in different precisions then select different (equally admissible)
   vectors after the first pass. For comparisons between precisions use "cyclic".

7. At the end, A is recomputed in double precision from the support and the
   weights, with the original frame vectors, and checked (Theorem 2.3):
   certify="eig" (eigenvalues, also gives the condition number), "cholesky"
   (two Cholesky decompositions, much cheaper for large FrameDim), "auto", None.

8. Accuracy of long epochs. During an epoch, the lower barrier l approaches old
   eigenvalues of A0 (the eigenvalues of the current A have already moved up).
   Then D_L = (Lambda - l I)^{-1} becomes large although (A - l I)^{-1} stays
   moderate, and the Woodbury formula has to cancel these large numbers; its
   rounding errors grow like the square of the growth of max|D_L| / tr (A - l I)^{-1}
   since the start of the epoch (measured; also present, but harmless, in double
   precision). In full epochs, the few entries concerned are deflated (an exact
   reformulation, see _deflation; parameter deflate_growth), so long epochs stay
   accurate in single precision. Without such entries (short epochs, double
   precision) the standard formula runs unchanged. In low-rank epochs (cheap
   decompositions anyway) an epoch is ended early instead (growth_max).

For computations on the CPU, fbss_new.py is faster than this code with device="cpu".

------------------------------------------------------------------------------
PyTorch functions and their NumPy/SciPy counterparts (where the name differs)
------------------------------------------------------------------------------
    torch.linalg.eigh(A)             scipy.linalg.eigh(A, lower=True) (lower triangle)
    torch.linalg.eigvalsh(A)         scipy.linalg.eigh(A, eigvals_only=True)
    torch.linalg.qr(M)               numpy.linalg.qr(M)  (reduced)
    torch.linalg.svd(M, full_matrices=False)    scipy.linalg.svd(M, full_matrices=False)
    torch.linalg.inv(M)              numpy.linalg.inv(M) (also for stacks M[0], M[1], ...)
    torch.linalg.cholesky(M)         numpy.linalg.cholesky(M) (lower triangular L)
    torch.linalg.solve_triangular(L, B, upper=False)  scipy.linalg.solve_triangular(L, B, lower=True)
    X.mH                             X.conj().T      (conjugate transpose of a matrix)
    X.T, X.transpose(1, 2)           X.T, np.swapaxes(X, 1, 2)
    X.conj_physical_()               np.conjugate(X, out=X)   (in place)
    X[None], X.unsqueeze(0)          X[None, ...]   (new axis)
    torch.einsum                     numpy.einsum
    X.to(dtype), X.to(device)        X.astype(dtype); copy to another device
    X.cpu().numpy()                  (copy to the CPU and view as NumPy array)
    torch.from_numpy(X)              (NumPy array as torch tensor, no copy)
    torch.empty / zeros / eye / arange    numpy.empty / zeros / eye / arange
    torch.argmax, torch.stack        numpy.argmax, numpy.stack
"""
from __future__ import annotations

import gc
import json
import math
import sys
from pathlib import Path
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as SLA
import scipy.linalg.blas as BLAS
import torch

import fbss_new as cpu
import fbss_tridiag as TB
from fbss_new import (FBSSResult, _iterations_and_oversampling, _is_safe, _largest,
                      _preferred_shifts, _shift_fallback, _shift_intervals, _shift_tol,
                      _SkipsController, available_memory, gamma_constant, min_oversampling)

_MiB = 2 ** 20

# Against fragmentation of the device memory (many tensors of changing sizes): PyTorch's
# expandable segments, unless the user configured the allocator (PYTORCH_CUDA_ALLOC_CONF).
import os as _os
if torch.cuda.is_available() and "PYTORCH_CUDA_ALLOC_CONF" not in _os.environ:
    try:                                   # newer PyTorch versions
        torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
    except Exception:
        try:                               # older ones
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        except Exception:
            pass


@dataclass
class GPUResult(FBSSResult):
    Precision: str = ""
    Device: str = ""
    SelectionOrder: list = field(default_factory=list)   # selected position in every iteration
    EarlyEpochEnds: int = 0                              # epochs ended early for accuracy
    Deflation: dict = None                               # iterations with deflation, max |N|
    Certificate: dict = None                             # check of Theorem 2.3, see _certify
    Timings: dict = field(default_factory=dict)          # seconds per phase


# --------------------------------------------------------------------------- #
# Device and precision
# --------------------------------------------------------------------------- #
def _device(device):
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _sync(dev):
    """Wait until the device has finished all queued work. GPU operations return
    to Python immediately (they are only queued), so this is needed for timings."""
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


class _Precision:
    """Data types for the three precision modes (see the module docstring, point 2).

    work  : large arrays (frame vectors, eigenvectors, skip vectors)
    real  : real counterpart of work (eigenvalues on the device, |v|^2)
    small : eigenvalue sums, potentials, scalars (double except "fp32")
    mat   : r x r Woodbury matrices (= work)
    """

    def __init__(self, name, is_complex):
        if name not in ("fp32", "mixed", "fp64"):
            raise ValueError('precision must be "fp32", "mixed" or "fp64".')
        self.name, self.is_complex = name, is_complex
        self.real = torch.float64 if name == "fp64" else torch.float32
        self.small_real = torch.float32 if name == "fp32" else torch.float64
        if is_complex:
            self.work = torch.complex128 if name == "fp64" else torch.complex64
            self.small = torch.complex64 if name == "fp32" else torch.complex128
        else:
            self.work, self.small = self.real, self.small_real
        # r x r Woodbury matrices and their inverses: the working precision (in "mixed"
        # single precision: with deflation the inverted matrix is well-conditioned, and
        # a double inverse costs up to 19x more on consumer GPUs); traces are summed
        # in the small precision
        self.mat = self.work
        self.np_small = np.float32 if name == "fp32" else np.float64
        self.np_work = {torch.complex64: np.complex64, torch.complex128: np.complex128,
                        torch.float32: np.float32, torch.float64: np.float64}[self.work]
        self.z = torch.empty(0, dtype=self.work).element_size()          # bytes per number
        self.zr = torch.empty(0, dtype=self.real).element_size()
        self.host = np.complex128 if is_complex else np.float64          # host matrix A


def _abs2(X):
    """|X|^2 elementwise (real result)."""
    if X.is_complex():
        return X.real.square() + X.imag.square()
    return X.square()


def _rowsum_abs2(X):
    """Squared norm of every row (sum over the last axis) of X."""
    if X.is_complex():
        return torch.view_as_real(X).square().sum((-2, -1))    # view_as_real: (..., m, 2) real view
    return X.square().sum(-1)


def _tr_resolvent(eig, beta, m, k):
    """tr (A - beta I)^{-1} for A with the eigenvalues eig (a NumPy array, whose type
    sets the precision) and m - k further eigenvalues 0."""
    t = eig.dtype.type
    b = t(beta)
    return float(t(m - k) * (t(-1.0) / b) + np.reciprocal(eig - b).sum(dtype=eig.dtype))


# --------------------------------------------------------------------------- #
# Frame access
# --------------------------------------------------------------------------- #
class _FrameSource:
    """Access to the frame vectors (rows), on the device, in the working precision.

    Frame is an array (NumPy array or torch tensor on any device, one vector per
    row) or a function. A function receives a NumPy integer array idx and returns
    the vectors at these positions as rows, either as a NumPy array (computed on
    the CPU; it is copied to the device) or as a torch tensor (e.g. computed on the
    GPU). With vectorized=False it is called with one integer at a time and
    returns one vector.
    """

    def __init__(self, Frame, FrameSize, dev, vectorized=True):
        self.dev, self.vectorized = dev, vectorized
        self.func = self.array = self.tensor = None
        if callable(Frame) and not isinstance(Frame, torch.Tensor):
            if FrameSize is None:
                raise ValueError("FrameSize is required for a frame given as a function.")
            self.func = Frame
        elif isinstance(Frame, torch.Tensor):
            if Frame.ndim != 2:
                raise ValueError("Frame must be 2-D (FrameSize x FrameDim), one vector per row.")
            self.tensor, FrameSize = Frame, Frame.shape[0]
        else:
            Frame = np.asarray(Frame)
            if Frame.ndim != 2:
                raise ValueError("Frame must be 2-D (FrameSize x FrameDim), one vector per row.")
            self.array, FrameSize = np.ascontiguousarray(Frame), Frame.shape[0]
        self.FrameSize = int(FrameSize)
        sample = self._raw(np.zeros(1, dtype=np.int64))
        self.FrameDim = int(sample.shape[1])
        self.is_complex = (sample.is_complex() if isinstance(sample, torch.Tensor)
                           else np.iscomplexobj(sample))
        self.prec = None

    def set_precision(self, prec):
        self.prec = prec

    def _raw(self, idx):
        """Vectors at the positions idx as rows, in the type the frame provides."""
        if self.tensor is not None:
            return self.tensor[torch.as_tensor(idx, device=self.tensor.device)]
        if self.array is not None:
            return self.array[idx]
        if self.vectorized:
            X = self.func(idx)
        else:
            X = [self.func(int(p)) for p in idx]
            X = torch.stack(X) if isinstance(X[0], torch.Tensor) else np.stack([np.asarray(x) for x in X])
        if not isinstance(X, torch.Tensor):
            X = np.asarray(X)
        return X.reshape(len(idx), -1)

    def _to_device(self, X, out=None):
        if not isinstance(X, torch.Tensor):
            X = torch.from_numpy(np.ascontiguousarray(X)).to(self.prec.work)   # cast on the CPU
        X = X.to(self.dev, self.prec.work)
        if out is None:
            return X
        out.copy_(X)
        return out

    def fetch(self, idx, out=None):
        """Rows at the integer positions idx (NumPy array), on the device."""
        return self._to_device(self._raw(np.asarray(idx, dtype=np.int64)), out)

    def fetch_range(self, start, count, out=None):
        """Rows at the positions start, start+1, ..., start+count-1 (cyclic)."""
        n = self.FrameSize
        if self.func is None and start + count <= n:             # arrays: plain slice
            X = self.tensor[start:start + count] if self.tensor is not None else self.array[start:start + count]
            return self._to_device(X, out)
        return self.fetch((start + np.arange(count)) % n, out)

    def fetch_native(self, idx):
        """Rows at idx as a NumPy array on the CPU, in double precision (for the final A)."""
        X = self._raw(np.asarray(idx, dtype=np.int64))
        if isinstance(X, torch.Tensor):
            X = X.cpu().numpy()
        return np.asarray(X, dtype=np.complex128 if self.is_complex else np.float64)


class _WhitenedSource(_FrameSource):
    """The frame q_j = L^{-1} v_j (Parseval preconditioning), L lower triangular."""

    def __init__(self, base, L):
        self.__dict__.update(base.__dict__)
        self.base, self.L = base, L

    def _to_device(self, X, out=None):
        V = self.base._to_device(X)
        Wt = torch.linalg.solve_triangular(self.L, V.T, upper=False)   # L X = V^T
        if out is None:
            return Wt.T.contiguous()
        out.copy_(Wt.T)
        return out

    def fetch_native(self, idx):
        raise RuntimeError("not used")


class _SlotCache:
    """Rows of a frame-sized table (unrotated or rotated vectors) in S slots, on the
    device or in host memory. When the slots are full, the least recently used rows
    are replaced (with S >= FrameSize nothing is ever replaced). Every row carries the
    tag of the epoch it was stored in; rows with an older tag are invalid (rotated
    vectors after a new decomposition). The bookkeeping lives in NumPy arrays."""

    def __init__(self, n, S, width, dtype, device, pinned=False):
        self.n, self.S, self.width = n, int(S), width
        kw = {}
        if pinned and torch.cuda.is_available():
            kw["pin_memory"] = True
        try:
            self.data = torch.empty((self.S, width), dtype=dtype, device=device, **kw)
        except RuntimeError:                       # pinning failed: normal memory
            self.data = torch.empty((self.S, width), dtype=dtype, device=device)
        self.slot_of = np.full(n, -1, dtype=np.int64)
        self.pos_of = np.full(self.S, -1, dtype=np.int64)
        self.tag_of = np.zeros(self.S, dtype=np.int64)
        self.used = np.zeros(self.S, dtype=np.int64)
        self.clock = self.tag = self.fill = 0

    def lookup(self, pos):
        """Slots of the positions pos (-1 where missing or stale)."""
        sl = self.slot_of[pos]
        ok = sl >= 0
        ok[ok] = self.tag_of[sl[ok]] == self.tag
        return np.where(ok, sl, -1)

    def touch(self, slots):
        self.clock += 1
        self.used[slots] = self.clock

    def store(self, pos, rows, protect=None):
        """Store rows for the positions pos (all missing). Returns the positions and
        rows that were replaced (still valid ones only), for a lower tier."""
        cnt = len(pos)
        free = min(cnt, self.S - self.fill)
        new = np.arange(self.fill, self.fill + free, dtype=np.int64)
        self.fill += free
        ev_pos, ev_rows = np.zeros(0, dtype=np.int64), None
        if cnt > free:
            u = self.used[:self.S].copy()
            u[self.tag_of[:self.S] != self.tag] = -1   # stale rows go first
            u[new] = np.iinfo(np.int64).max        # never the slots just taken from the free ones
            if protect is not None and len(protect):
                u[protect] = np.iinfo(np.int64).max
            vic = np.argpartition(u, cnt - free - 1)[:cnt - free]
            valid = (self.pos_of[vic] >= 0) & (self.tag_of[vic] == self.tag)
            if valid.any():
                ev_pos = self.pos_of[vic[valid]]
                ev_rows = self.gather(vic[valid], self._home)
            old = self.pos_of[vic]
            self.slot_of[old[old >= 0]] = -1
            new = np.concatenate([new, vic])
        self._write(new, rows)
        self.slot_of[pos] = new
        self.pos_of[new] = pos
        self.tag_of[new] = self.tag
        self.touch(new)
        return ev_pos, ev_rows

    @property
    def _home(self):
        return self.data.device

    def _write(self, slots, rows):
        self.data[torch.as_tensor(slots, device=self.data.device)] = rows.to(self.data.device)

    def gather(self, slots, device):
        return self.data[torch.as_tensor(slots, device=self.data.device)].to(device, non_blocking=True)


class _HostSlotCache(_SlotCache):
    """_SlotCache in host RAM that grows as it fills: memory is allocated in pieces of
    about 512 MiB when slots are first needed, not all at once. Before every piece the
    available RAM is checked again; if less than `reserve` would remain (other users
    or programs need memory), the cache stops growing and from then on replaces its
    least recently used rows. Ordinary (pageable) memory: pinned memory cannot be
    swapped out and was measured only ~15% faster to copy."""

    def __init__(self, n, S, width, dtype, piece_bytes=512 * _MiB, reserve=4 * 2 ** 30):
        self.n, self.width, self.dtype = n, width, dtype
        self.S_max = int(S)
        self.S = 0                                  # allocated slots
        isz = torch.empty(0, dtype=dtype).element_size()
        self.per = max(1, piece_bytes // (width * isz))
        self.reserve, self.pieces = reserve, []
        self.slot_of = np.full(n, -1, dtype=np.int64)
        self.pos_of = np.full(self.S_max, -1, dtype=np.int64)
        self.tag_of = np.zeros(self.S_max, dtype=np.int64)
        self.used = np.zeros(self.S_max, dtype=np.int64)
        self.clock = self.tag = self.fill = 0

    @property
    def _home(self):
        return torch.device("cpu")

    def _grow(self, need):
        isz = torch.empty(0, dtype=self.dtype).element_size()
        while self.S < min(need, self.S_max):
            rows = min(self.per, self.S_max - self.S)
            avail = available_memory()
            if avail is not None and avail - rows * self.width * isz < self.reserve:
                self.S_max = self.S                  # stop growing
                break
            try:
                self.pieces.append(torch.empty((rows, self.width), dtype=self.dtype))
            except RuntimeError:
                self.S_max = self.S
                break
            self.S += rows

    def store(self, pos, rows, protect=None):
        self._grow(self.fill + len(pos))
        if self.S == 0:
            return np.zeros(0, dtype=np.int64), None
        if len(pos) > self.S:                       # more than the cache can ever hold
            pos, rows = pos[: self.S], rows[: self.S]
        return _SlotCache.store(self, pos, rows, protect)

    def _write(self, slots, rows):
        rows = rows.to("cpu")
        piece = slots // self.per
        for q in np.unique(piece):
            sel = np.flatnonzero(piece == q)
            self.pieces[q][torch.as_tensor(slots[sel] % self.per)] = rows[torch.as_tensor(sel)]

    def gather(self, slots, device):
        out = torch.empty((len(slots), self.width), dtype=self.dtype)
        piece = slots // self.per
        for q in np.unique(piece):
            sel = np.flatnonzero(piece == q)
            out[torch.as_tensor(sel)] = self.pieces[q][torch.as_tensor(slots[sel] % self.per)]
        return out.to(device)


class _FrameStore:
    """Access to the frame vectors by position, for any order of the candidates.

    Unrotated vectors: slots on the device (the whole frame if it fits: then each
    vector is fetched once per run), backed by slots in host RAM for vectors that
    no longer fit on the device. Rotated vectors (Q^* v)^T = v^T conj(Q) for the
    current epoch: slots on the device, released before every decomposition (the
    memory peak), backed by slots in host RAM; a host copy costs about 5 us per
    vector at m = 16,000, a new rotation about 90 us.
    get(pos) returns (V, R, |v|^2) for the positions pos as new device tensors.
    """

    def __init__(self, source, plan):
        n, m, p, dev = source.FrameSize, source.FrameDim, source.prec, source.dev
        self.src, self.n, self.m, self.p, self.dev = source, n, m, p, dev
        self.U = _SlotCache(n, plan["dev_rows"], m, p.work, dev)
        self.Uh = _HostSlotCache(n, plan["host_rows"], m, p.work) if plan["host_rows"] else None
        self.rot_rows, self.host_rot_rows = plan["window"], plan["host_rot_rows"]
        self.Rh = None
        self.R, self.Qc, self.k, self.epoch = None, None, 0, 0
        self.n_fetched = self.n_rotated = self.n_host_hits = 0

    def release(self):
        self.R = None                              # frees the device rows (rotated)

    def shrink(self):
        """Halve the device caches (out-of-memory recovery, calibration). Their contents
        are dropped: unrotated rows come back from host RAM or are fetched again,
        rotated rows are computed again."""
        n, m, p, dev = self.n, self.m, self.p, self.dev
        newU = max(1, self.U.S // 2)
        self.U = None
        self.rot_rows = max(1, self.rot_rows // 2)
        k, Qc = self.k, self.Qc
        self.R = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        self.U = _SlotCache(n, newU, m, p.work, dev)
        if k > 0 and Qc is not None:
            self.R = _SlotCache(n, self.rot_rows, k, p.work, dev)

    def set_rotation(self, Qc, k):
        self.Qc, self.k = Qc, k
        self.epoch += 1
        if k > 0:
            self.R = _SlotCache(self.n, self.rot_rows, k, self.p.work, self.dev)
            if self.host_rot_rows:
                if self.Rh is None or self.Rh.width != k:
                    self.Rh = _HostSlotCache(self.n, self.host_rot_rows, k, self.p.work)
                self.Rh.tag = self.epoch           # rows of earlier epochs become stale
        else:
            self.R = None

    def _from_lower(self, top, low, pos, rows_fn):
        """Rows for pos from the cache `top`, then `low`, then rows_fn(missing)."""
        sl = top.lookup(pos)
        hit = sl >= 0
        out = torch.empty((len(pos), top.width), dtype=top.data.dtype, device=self.dev)
        if hit.any():
            out[torch.as_tensor(np.flatnonzero(hit), device=self.dev)] = top.gather(sl[hit], self.dev)
        miss = np.flatnonzero(~hit)
        if miss.size:
            mp = pos[miss]
            rows = torch.empty((miss.size, top.width), dtype=top.data.dtype, device=self.dev)
            todo = np.arange(miss.size)
            if low is not None:
                sh = low.lookup(mp)
                hh = sh >= 0
                if hh.any():
                    rows[torch.as_tensor(np.flatnonzero(hh), device=self.dev)] = low.gather(sh[hh], self.dev)
                    low.touch(sh[hh])
                    self.n_host_hits += int(hh.sum())
                todo = np.flatnonzero(~hh)
            if todo.size:
                rows[torch.as_tensor(todo, device=self.dev)] = rows_fn(mp[todo])
            cap = top.S - int(hit.sum())            # rows beyond the capacity go to the lower tier
            ns = max(0, min(cap, miss.size))
            spill_pos, spill_rows = [], []
            if ns > 0:
                ev_pos, ev_rows = top.store(mp[:ns], rows[:ns], protect=sl[hit])
                if ev_pos.size:                         # replaced rows
                    spill_pos.append(ev_pos)
                    spill_rows.append(ev_rows)
            if ns < miss.size:                          # rows that did not fit at all
                spill_pos.append(mp[ns:])
                spill_rows.append(rows[ns:])
            if low is not None:
                for sp, sr in zip(spill_pos, spill_rows):
                    keep = np.flatnonzero(low.lookup(sp) < 0)[: getattr(low, "S_max", low.S)]
                    if keep.size:
                        low.store(sp[keep], sr[torch.as_tensor(keep, device=sr.device)])
            out[torch.as_tensor(miss, device=self.dev)] = rows
        if hit.any():
            top.touch(sl[hit])
        return out

    def _fetch(self, pos):
        self.n_fetched += len(pos)
        if np.all(np.diff(pos) == 1):              # consecutive: one slice
            return self.src.fetch_range(int(pos[0]), len(pos))
        return self.src.fetch(pos)

    def fetch_rows(self, pos):
        """Unrotated rows at the positions pos."""
        return self._from_lower(self.U, self.Uh, np.asarray(pos, dtype=np.int64), self._fetch)

    def _rotate(self, pos):
        self.n_rotated += len(pos)
        rows = self.fetch_rows(pos)
        return self.Qc(rows) if callable(self.Qc) else rows @ self.Qc   # Option B: reflectors

    def rotated(self, pos):
        return self._from_lower(self.R, self.Rh, np.asarray(pos, dtype=np.int64), self._rotate)

    def prefetch(self, pos, limit):
        """Rotate the positions pos ahead in one block: at most `limit` rows (the
        memory plan allows a candidate block) and at most half of each device cache
        (so that the look-ahead does not evict its own rows)."""
        if self.k == 0 or len(pos) == 0:
            return
        pos = np.asarray(pos, dtype=np.int64)[: max(0, min(limit, self.R.S // 2, self.U.S // 2))]
        miss = pos[self.R.lookup(pos) < 0]
        if miss.size:
            self.rotated(miss)

    def get(self, pos):
        pos = np.asarray(pos, dtype=np.int64)
        V = self.fetch_rows(pos)
        R = self.rotated(pos) if self.k > 0 else V.new_empty((len(pos), 0))
        return V, R, _rowsum_abs2(V)


# --------------------------------------------------------------------------- #
# Memory
# --------------------------------------------------------------------------- #
def _device_budget(dev, memory_limit, memory_fraction):
    """Bytes the run may use on the device."""
    if memory_limit is not None:
        return int(memory_limit)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(dev)
        return int(memory_fraction * free)
    avail = available_memory()
    if avail is None:
        raise RuntimeError("Could not determine the available memory; please pass memory_limit.")
    return int(memory_fraction * avail)


def _fbss_device_bytes(m, p, s, c, W, lr, eigh_on_device, eigh_factor, cache_rows=None, persist=1.0,
                       cand=12):
    """Estimated peak device memory of an FBSS run (bytes); conservative.

    s: capacity for skip vectors, c: candidate block, W: window rows,
    lr: largest low-rank epoch, eigh_factor: m x m matrices needed by the
    eigendecomposition (input copy, eigenvectors, workspace; see gpu_probe.py).
    cache_rows: unrotated rows on the device (default c); W: rotated rows (released
    during decompositions). eigh_factor applies when eigh_on_device is true; persist:
    m x m matrices kept during an epoch (1: Q or the B1 array, 0.56: B2 panels).
    """
    z, zr = p.z, p.zr
    mat = m * m * z
    start = max(eigh_factor * mat if eigh_on_device else persist * mat,   # decomposition
                5 * lr * m * z + 2 * lr * lr * z)                     # low-rank decomposition
    during = persist * mat + cand * c * m * z                         # Q (or H) and a candidate block
    skip = (2 * s * m + 4 * s * s) * z + 6 * s * m * z                # skip vectors, Gram, Woodbury temporaries
                                                                      # (with up to s/2 deflated rows)
    cache = (c if cache_rows is None else cache_rows) * m * z         # unrotated rows
    return max(start, during + W * m * z) + skip + cache + 512 * _MiB  # + reserve (workspaces)


_LEAN_FACTOR = 2.6          # Option A (eigh_lean): measured peak 2.0-2.6 m x m matrices
_DEFAULT_FACTORS = {"device": 6.2, "lean": _LEAN_FACTOR, "B1": 1.15, "B2": 0.62}


def _calibration_path(setting):
    """File for measured memory factors: "auto" = the user's cache folder
    (~/.cache/fbss_gpu on Linux, %LOCALAPPDATA%\\fbss_gpu on Windows,
    ~/Library/Caches/fbss_gpu on macOS), a path, or None/False (off)."""
    if setting is None or setting is False:
        return None
    if setting != "auto":
        return Path(setting)
    home = Path.home()
    if sys.platform.startswith("win"):
        base = Path(_os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = home / "Library" / "Caches"
    else:
        base = Path(_os.environ.get("XDG_CACHE_HOME") or home / ".cache")
    return base / "fbss_gpu" / "calibration.json"


def _calibration_key(dev, p, mode):
    return (f"{torch.cuda.get_device_name(dev)} | torch {torch.__version__} | "
            f"CUDA {torch.version.cuda} | {str(p.work).replace('torch.', '')} | {mode}")


def _calibration_load(path, dev, p, m):
    """Measured factors {mode: factor} for this GPU, PyTorch/CUDA version and type,
    from runs with a similar FrameDim (at least m/2), with a 5% margin."""
    if path is None or dev.type != "cuda":
        return {}
    try:
        data = json.loads(path.read_text())
    except Exception:
        return {}
    out = {}
    for mode in _DEFAULT_FACTORS:
        entries = [f for mm, f in data.get(_calibration_key(dev, p, mode), []) if mm >= m / 2]
        if entries:
            out[mode] = 1.05 * max(entries)
    return out


def _calibration_save(path, dev, p, mode, m, factor):
    """Add a measured factor (keeps the last 20 per key); never fails the run."""
    if path is None or dev.type != "cuda":
        return
    try:
        try:
            data = json.loads(path.read_text())
        except Exception:
            data = {}
        key = _calibration_key(dev, p, mode)
        data[key] = (data.get(key, []) + [[int(m), round(float(factor), 4)]])[-20:]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        _os.replace(tmp, path)                     # atomic: other runs never see half a file
    except Exception as err:
        warnings.warn(f"Could not write the calibration file {path}: {err}")


def _lean_available(dev):
    """Option A (eigh_lean.py with nvmath-python) usable on this device?"""
    if dev.type != "cuda":
        return False
    try:
        import eigh_lean
        eigh_lean._backend(dev)
        return True
    except Exception:
        return False


def _plan(budget, n, m, p, s0, c0, W0, lr0, eigh_on, eigh_factor, dev, frame_cache="auto",
          host_cache="auto", host_fraction=0.5, overrides=None):
    """Memory plan of an FBSS run.

    Decomposition (eigh_on "auto"), the first that fits without lowering anything
    (otherwise the first that fits with minimal settings):
    torch.linalg.eigh on the device (eigh_factor matrices), Option A (eigh_lean, about
    2.6), Option B1 (tridiagonal, cuSOLVER's reduction on a full array, about 1.15),
    Option B2 (tridiagonal, own reduction on lower-triangle panels, about 0.6), the
    CPU. Option A and B1 need nvmath-python (NVIDIA). Then Skips_max, chunk and the low-rank
    limit are lowered until the estimate fits: the low-rank limit, Skips_max (to a
    quarter), chunk (to 64), then both further. The remaining device memory goes to
    unrotated rows (the whole frame if possible; frame_cache=False: only chunk rows)
    and rotated rows (at least min(FrameSize, max(chunk, 2048)), at most `window`).
    Host RAM (host_cache "auto", host_fraction of the available RAM minus the
    matrix A) backs the unrotated rows that do not fit on the device, then the
    rotated rows.
    """
    # (peak factor of the decomposition, matrices kept during the epoch)
    factors = {"device": (eigh_factor, 1.0), "lean": (_LEAN_FACTOR, 1.0), "B1": (1.15, 1.0),
               "B2": (0.62, 0.56), "host": (None, 1.0)}
    for md, f in (overrides or {}).items():          # measured (calibration file)
        factors[md] = (f, factors[md][1])

    def need(mode, s, c, W, lr, rows=None):
        f, keep = factors[mode]
        cand = 20 if mode in ("B1", "B2") else 12      # Option B: solves in double precision
        return _fbss_device_bytes(m, p, s, c, W, lr, f is not None, f or 1.0, rows, keep, cand)

    if eigh_on == "auto":
        nv = _lean_available(dev)
        modes = ["device"] + (["lean", "B1"] if nv else []) + ["B2", "host"]
        # the first that fits without lowering Skips_max, chunk or the low-rank limit;
        # if none does, the first that fits with minimal settings
        mode = next((md for md in modes if md != "host" and need(md, s0, c0, c0, lr0) <= budget), None)
        if mode is None:
            mode = next((md for md in modes
                         if md == "host" or need(md, min(s0, 64), min(c0, 64), min(W0, 1024, n), 0) <= budget),
                        "host")
    elif eigh_on in factors:
        mode = eigh_on
        if mode == "lean" and not _lean_available(dev):
            raise ValueError('eigh_on="lean" needs eigh_lean.py and nvmath-python on a CUDA device.')
        if mode == "B1" and dev.type == "cuda" and not _lean_available(dev):
            raise ValueError('eigh_on="B1" needs eigh_lean.py and nvmath-python on a CUDA device.')
    else:
        raise ValueError('eigh_on must be "auto", "device", "lean", "B1", "B2" or "host".')

    def lowered_settings(md):
        """Skips_max, chunk and low-rank limit for mode md, lowered step by step until
        the estimate fits: the low-rank limit, Skips_max (to a quarter), chunk (to 64),
        then both further."""
        fits = lambda s_, c_, lr_: need(md, s_, c_, c_, lr_) <= budget
        s_, c_, lr_ = s0, c0, lr0
        for name, floor in [("lr", 0), ("s", min(s0, max(64, s0 // 4))), ("c", min(c0, 64)),
                            ("s", 1), ("c", 1)]:
            if fits(s_, c_, lr_):
                break
            if name == "lr":
                lr_ = _largest(floor, lr_, lambda x: fits(s_, c_, x)) or floor
            elif name == "s":
                s_ = _largest(floor, s_, lambda x: fits(x, c_, lr_)) or floor
            else:
                c_ = _largest(floor, c_, lambda x: fits(s_, x, lr_)) or floor
        return s_, c_, lr_, fits(s_, c_, lr_)

    if eigh_on == "auto" and need(mode, s0, c0, c0, lr0) > budget:
        # nothing fits without cuts: the first mode in the order of preference (the
        # faster decompositions first; measured on an RTX 4070 Ti Super: B2's own
        # reduction is about 4x slower than B1's) that keeps at least a quarter of the
        # skip capacity and a chunk of 64; otherwise the one with the smallest cuts
        best_mode, best_key, chosen = mode, None, None
        for md in modes:
            s_, c_, lr_, ok = lowered_settings(md)
            if not ok:
                continue
            if chosen is None and s_ >= s0 / 4 and c_ >= min(c0, 64):
                chosen = md
            if best_key is None or (s_, c_) > best_key:
                best_mode, best_key = md, (s_, c_)
        mode = chosen or best_mode
    s, c, lr, ok = lowered_settings(mode)
    fits = lambda s_, c_, lr_: need(mode, s_, c_, c_, lr_) <= budget
    if not fits(s, c, lr):
        raise MemoryError(f"FBSS needs about {need(mode, 1, 1, 1, 0) / _MiB:.0f} MiB of {dev} memory "
                          f"for FrameDim = {m}, but the budget is {budget / _MiB:.0f} MiB"
                          + ("" if mode != "host" else " (eigendecomposition already on the host)") + ".")
    lowered = [f"{name} {old} -> {new}" for name, old, new in
               (("Skips_max", s0, s), ("lowrank_max", lr0, lr), ("chunk", c0, c)) if new < old]
    if lowered:
        warnings.warn("Memory budget: lowered " + ", ".join(lowered) + " (slower, same result).")
    Wcap = max(c, min(W0, n))
    Wmin = min(Wcap, max(c, min(n, 2048)))
    Wmin = _largest(c, Wmin, lambda x: need(mode, s, c, x, lr, c) <= budget) or c
    if frame_cache is False:
        rows = c
    else:
        rows = _largest(c, n, lambda x: need(mode, s, c, Wmin, lr, x) <= budget) or c
        if frame_cache is True and rows < n:
            raise MemoryError("frame_cache=True, but the frame does not fit into the device memory.")
    W = _largest(Wmin, Wcap, lambda x: need(mode, s, c, x, lr, rows) <= budget) or Wmin
    host_rows = host_rot = 0
    avail = hb = None
    if host_cache is not False and frame_cache is not False and rows < n:
        avail = available_memory() or 0
        hostA = 2 * m * m * (16 if p.is_complex else 8)    # A, and A again at the end (final check)
        hb = int(host_fraction * avail) - hostA - 2 * 2 ** 30
        if hb <= 0:
            warnings.warn(f"Host tier off: only {avail / 2**30:.1f} GiB of RAM are reported as available "
                          "(MemAvailable, or a cgroup limit); see MemoryPlan['host_available'].")
        if hb > 0:
            host_rows = min(n - rows, hb // (m * p.z))
            hb -= host_rows * m * p.z
            host_rot = min(max(0, n - W), max(0, hb) // (m * p.z))
    return dict(budget=budget, Skips_max=s, chunk=c, window=W, lowrank_max=lr, eigh_on=mode,
                dev_rows=rows, frame_cached=rows >= n, host_rows=int(host_rows),
                host_rot_rows=int(host_rot), host_available=avail, host_budget=hb,
                factors={md: f for md, (f, _) in factors.items() if f is not None},
                estimated_peak=need(mode, s, c, W, lr, rows))


# --------------------------------------------------------------------------- #
# Decompositions at the start of an epoch
# --------------------------------------------------------------------------- #
def _full_eigh(Ahost, p, dev, on_device):
    """Eigendecomposition of A (lower triangle of the host matrix Ahost).
    Returns the eigenvalues (device, ascending) and conj(Q) (device, m x m)."""
    m = Ahost.shape[0]
    if on_device:
        # Ahost is Fortran-ordered with A in its lower triangle. Read as a C-ordered
        # array, the same memory is A^T = conj(A) (A is Hermitian), with A's lower
        # triangle as its UPPER triangle. Its eigenvectors are conj(Q), exactly what
        # the rotation v^T conj(Q) needs. Copied in contiguous row blocks (~128 MiB),
        # cast to the working precision on the CPU.
        X = Ahost.T                                       # C-contiguous view, no copy
        buf = torch.empty((m, m), dtype=p.work, device=dev)
        step = max(1, (128 * _MiB) // (16 * m))
        for i0 in range(0, m, step):
            buf[i0:i0 + step] = torch.from_numpy(X[i0:i0 + step]).to(p.work).to(dev)
        # ~ scipy.linalg.eigh(X, lower=False); needs about 6 m x m matrices of device
        # memory including buf (measured with gpu_probe.py), see eigh_memory_factor
        lam, Qc = torch.linalg.eigh(buf, UPLO="U")
        del buf
    else:
        lam_np, Q_np = cpu._eigh(Ahost.astype(p.np_work))   # LAPACK on the CPU (lower triangle)
        lam = torch.from_numpy(lam_np).to(dev, p.real)
        Qc = torch.from_numpy(Q_np).to(dev, p.work)
        del Q_np
        if Qc.is_complex():
            Qc.conj_physical_()                           # now conj(Q), in place
    return lam, Qc


def _full_eigh_lean(Ahost, p, dev):
    """Option A (eigh_lean.py): the eigendecomposition in place with cuSOLVER's
    reduction, the tridiagonal problem on the CPU and the back transformation in
    panels; peak about 2-2.6 m x m matrices instead of 6.2. Same interface as
    _full_eigh; on lack of device memory it falls back to the CPU."""
    import eigh_lean
    m = Ahost.shape[0]
    buf = None
    try:
        X = Ahost.T                                       # as in _full_eigh: conj(A), upper triangle
        buf = torch.empty((m, m), dtype=p.work, device=dev)
        step = max(1, (128 * _MiB) // (16 * m))
        for i0 in range(0, m, step):
            buf[i0:i0 + step] = torch.from_numpy(X[i0:i0 + step]).to(p.work).to(dev)
        return eigh_lean.eigh_lean_(buf)                  # eigenvalues, conj(Q) (a view of buf)
    except torch.cuda.OutOfMemoryError:
        del buf
        torch.cuda.empty_cache()
        warnings.warn("eigh_lean: out of device memory; this eigendecomposition runs on the CPU.")
        return _full_eigh(Ahost, p, dev, False)


def _lowrank_decomposition(src, win, WeightsDict, method):
    """Eigenpairs of A = sum_j W_j v_j v_j^* over the support, from the support and
    the weights alone (k' = |support| <= FrameDim). Returns the k' eigenvalues and
    conj(Q_k) (m x k')."""
    idx = np.array(sorted(WeightsDict), dtype=np.int64)
    sw = torch.tensor([math.sqrt(WeightsDict[j]) for j in idx.tolist()], dtype=src.prec.real,
                      device=src.dev)
    M = win.fetch_rows(idx)
    M.mul_(sw[:, None])                                         # rows sqrt(W_j) v_j^T; A = M^T conj(M)
    if method == "qr":
        Qm, R = torch.linalg.qr(M.T)                      # M^T = Qm R  (~ numpy.linalg.qr)
        del M
        lam, Vr = torch.linalg.eigh(R @ R.mH)             # A = Qm (R R^*) Qm^*
        Qk = Qm @ Vr
    elif method == "svd":
        _, S, Vh = torch.linalg.svd(M, full_matrices=False)   # M = U S Vh: A = Vh^T S^2 conj(Vh)
        lam, Qk = S.square(), Vh.T.contiguous()
    else:
        raise ValueError('lowrank_method must be "qr" or "svd".')
    if Qk.is_complex():
        Qk.conj_physical_()
    return lam, Qk


def _deflation(DL, eig, Bar_L, Bar_U, thr):
    """Indices to deflate in a full epoch, and the modified diagonals.

    Within an epoch, D_L = (Lambda0 - l I)^{-1} uses the eigenvalues Lambda0 of the
    start of the epoch. When l approaches one of them, D_L has a huge entry while
    the true resolvent (A - l I)^{-1} stays moderate, and the Woodbury formula has
    to cancel the huge numbers (rounding errors grow like the square of the
    growth). Deflation splits the diagonal g = Lambda0 - l into a harmless part and
    a few corrections: for i in N = {i : |D_L,i| > thr}, g_i is replaced by p_i,
    and the difference goes into the low-rank part,
        Lambda0 - l I + Y Y^* = P + U C U^*,  U = [Y, e_N],  C = diag(I, g_N - p_N),
    so that, exactly (Woodbury),
        (A - l I)^{-1} = Q (P^{-1} - P^{-1} U (C^{-1} + U^* P^{-1} U)^{-1} U^* P^{-1}) Q^*.
    With p_i = 2/thr (|g_i| < 1/thr for i in N): P^{-1} has no entry above thr/2 and
    |C^{-1}| <= thr, so nothing large has to cancel. The upper side never needs it
    (u moves away from the old eigenvalues), but the GPU code computes both sides
    as one batch, so it uses the same N there with p_i = 2 g_i (exact as well,
    and harmless: P^{-1} = D_U / 2, C^{-1} = -D_U).

    DL: D_L on the host; eig: the eigenvalues (host, small precision); l, u: barriers.
    Returns N (None if empty), P^{-1} (2, |N|), C^{-1} (2, |N|) and the change of
    the traces tr P^{-1} - tr D for both sides.
    """
    N = np.flatnonzero(np.abs(DL) > thr)
    if N.size == 0:
        return None, None, None, None
    t = eig.dtype.type
    gL = eig[N] - t(Bar_L)                             # g = lambda0 - l (tiny, any sign)
    c2 = t(2.0 / thr)                                  # p_i = 2/thr
    DU = np.reciprocal(eig[N] - t(Bar_U))              # upper side, = 1/(lambda0 - u) < 0
    Pinv = np.stack([np.full(N.size, t(thr / 2.0)), DU / t(2.0)])
    Cinv = np.stack([np.reciprocal(gL - c2), -DU])
    dtr = (float(Pinv[0].sum() - DL[N].sum()), float(Pinv[1].sum() - DU.sum()))
    return N, Pinv, Cinv, dtr


# --------------------------------------------------------------------------- #
# FBSS engine (Algorithm 2)
# --------------------------------------------------------------------------- #
def _fbss_engine(src, oversampling, *, Skips, Skips_max, Stability, FrameBound_L, FrameBound_U,
                 shift, round_oversampling, chunk, cand_min, rot_min, window, lowrank_ratio,
                 lowrank_method, eigh_on, eigh_memory_factor, memory_limit, memory_fraction,
                 growth_max, deflate_growth, deflate_max, frame_cache, bounds_state,
                 order="best-first", host_cache="auto", host_fraction=0.5, bss_method=None,
                 woodbury_precision="auto", tridiag_panel=512, calibration_file="auto",
                 max_recoveries=8):
    dev, p = src.dev, src.prec
    n, m = src.FrameSize, src.FrameDim
    is_complex = p.is_complex
    if not FrameBound_L > 0:
        raise ValueError("FrameBound_L must be > 0 (the vectors must span the space).")
    min_OS = min_oversampling(FrameBound_U / FrameBound_L)
    if not oversampling > min_OS:
        raise ValueError(f"oversampling = {oversampling} must exceed min_OS = {min_OS:.6g}. "
                         "Increase it or use the Parseval version.")
    if Stability < 0:
        raise ValueError("Stability must be >= 0.")
    n_iter, oversampling = _iterations_and_oversampling(oversampling, m, round_oversampling)
    gamma = gamma_constant(oversampling, min_OS)
    threshold = FrameBound_L * Stability / n * (1.0 - 1.0 / oversampling)

    s0 = (min(m, 4 * math.ceil(m ** (2.0 / 3.0))) if Skips_max is None
          else min(max(int(Skips_max), 1), m))
    if Skips is not None:
        s0 = min(max(int(Skips), 1), m)
    lr0 = min(m, int(math.floor(lowrank_ratio * m)))
    budget = _device_budget(dev, memory_limit, memory_fraction)
    run_peak = 0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        mem_base = torch.cuda.memory_allocated(dev)
    calib_path = _calibration_path(calibration_file)
    calib = _calibration_load(calib_path, dev, p, m)
    if eigh_memory_factor is not None:               # given explicitly: it wins
        calib["device"] = eigh_memory_factor
    plan = _plan(budget, n, m, p, s0, max(1, int(chunk)), n if window is None else int(window),
                 lr0, eigh_on, calib.get("device", _DEFAULT_FACTORS["device"]), dev, frame_cache,
                 host_cache, host_fraction, overrides={md: f for md, f in calib.items() if md != "device"})
    plan["calibration_file"] = str(calib_path) if calib_path else None
    plan["calibrated"] = sorted(calib)
    Skips_max, chunk, lowrank_max = plan["Skips_max"], plan["chunk"], plan["lowrank_max"]
    eigh_mode = plan["eigh_on"]
    host_need = m * m * np.dtype(p.host).itemsize * (2 if eigh_mode == "host" else 1)
    avail = available_memory()
    if avail is not None and host_need > avail:
        warnings.warn(f"The host matrix A needs about {host_need / 2**30:.1f} GiB, but only "
                      f"{avail / 2**30:.1f} GiB of RAM seem to be available.")
    adaptive = Skips is None
    if adaptive:
        Skips = min(max(1, math.ceil(m ** (2.0 / 3.0))), Skips_max)
        controller = _SkipsController(Skips, Skips_max)
    else:
        Skips = min(max(int(Skips), 1), Skips_max)

    if woodbury_precision not in ("auto", "double"):
        raise ValueError('woodbury_precision must be "auto" or "double".')
    p.mat = p.small if woodbury_precision == "double" else p.work
    if growth_max is None:
        growth_max = 100.0 if p.name == "fp64" else 4.0
    if deflate_growth is None:
        deflate_growth = 50.0 if p.name == "fp64" else 2.0
    T = dict(decomposition=0.0, A_update=0.0)
    with torch.inference_mode():                           # no gradient bookkeeping
        # Lines 1-3: initialisation
        Ahost = np.zeros((m, m), dtype=p.host, order="F")  # lower triangle of A (CPU, double)
        herk = BLAS.zherk if is_complex else BLAS.dsyrk
        WeightsDict = {}
        BarUpInit_L = 1.0 + Stability
        BarUpInit_U = (FrameBound_L / FrameBound_U) * (oversampling - 1.0) / (oversampling + 1.0)
        Bar_L = -m * oversampling * min_OS / BarUpInit_L
        Bar_U = m * oversampling / BarUpInit_U
        PotO0_L, PotO0_U = m / (-Bar_L), m / Bar_U       # potentials of A = 0
        cap = Skips_max
        Uskip = torch.zeros((cap, m), dtype=p.work, device=dev)   # rows w v^T (unrotated)
        Kskip = torch.zeros((cap, m), dtype=p.work, device=dev)   # rows w (Q_k^* v)^T (first k columns)
        Gram = torch.zeros((cap, cap), dtype=p.work, device=dev)  # Y~^* Y~ (low-rank epochs)
        eye_s = torch.eye(cap, dtype=p.mat, device=dev)            # identity, sliced to r x r
        win = _FrameStore(src, plan)
        Order = cpu._CandidateOrder(n, order)
        Qc = None
        epoch, Skips_current, last = -1, 0, -1
        AvgAdvance = 1.0
        n_eigh = n_lowrank = n_fallback = n_early = 0
        growth_base = defl_base = None
        n_defl_it = max_defl = 0
        Recoveries, n_recover, dec_fail, epoch_fail = [], 0, 0, 0
        cap_next = cap
        l0 = defl_base = None
        SkipsHistory, Selection = [], []
        epoch_len = 0
        psi = s1c = s2c = None
        w = None

        for it in range(n_iter):                                      # Line 4
            abort_run = False
            while True:          # repeated after a recovery from an out-of-memory error
                if Skips_current == 0:                                # Lines 5-8: new epoch
                    if cap_next < cap:                                # smaller skip capacity (recovery)
                        cap = cap_next
                        Uskip = Kskip = Gram = eye_s = None
                        Uskip = torch.zeros((cap, m), dtype=p.work, device=dev)
                        Kskip = torch.zeros((cap, m), dtype=p.work, device=dev)
                        Gram = torch.zeros((cap, cap), dtype=p.work, device=dev)
                        eye_s = torch.eye(cap, dtype=p.mat, device=dev)
                        Skips = min(Skips, cap)
                        if adaptive:
                            controller.Skips_max = cap
                            controller.Skips = min(controller.Skips, cap)
                    dec_ok = False
                    kind = "decomposition"
                    try:
                        _sync(dev)
                        t0 = time.perf_counter()
                        win.release()                                         # free rotated vectors and
                        win.set_rotation(None, 0)
                        Qc = tri = None                                       # the old eigenvectors / reflectors
                        if dev.type == "cuda":                                # calibration: peak of this decomposition
                            run_peak = max(run_peak, torch.cuda.max_memory_allocated(dev))
                            torch.cuda.reset_peak_memory_stats(dev)
                            dec_base = torch.cuda.memory_allocated(dev)
                        if it == 0:                                           # A = 0
                            kind, k = "zero", 0
                            lam = torch.zeros(0, dtype=p.real, device=dev)
                        elif it <= lowrank_max:                               # rank(A) <= it <= lowrank_max
                            kind = "lowrank"
                            lam, Qc = _lowrank_decomposition(src, win, WeightsDict, lowrank_method)
                            k = lam.shape[0]
                            n_lowrank += 1
                        else:
                            kind, k = "eigh", m
                            if eigh_mode in ("B1", "B2"):                    # Option B: A0 = H T H^*
                                tri = TB.TridiagonalBasis(Ahost, p, dev, eigh_mode, tridiag_panel)
                                lam = torch.from_numpy(tri.lam).to(dev, p.real)
                                Qc = tri.rotate                               # rotation rho = H^* v
                                kind = "tridiagonal"
                            elif eigh_mode == "lean":
                                lam, Qc = _full_eigh_lean(Ahost, p, dev)
                            else:
                                lam, Qc = _full_eigh(Ahost, p, dev, eigh_mode == "device")
                            n_eigh += 1
                        low_rank = k < m
                        if dev.type == "cuda" and kind in ("eigh", "tridiagonal") and eigh_mode in _DEFAULT_FACTORS:
                            fm = (torch.cuda.max_memory_allocated(dev) - dec_base) / (m * m * p.z)
                            meas = plan.setdefault("factors_measured", {})
                            meas[eigh_mode] = max(fm, meas.get(eigh_mode, 0.0))
                            _calibration_save(calib_path, dev, p, eigh_mode, m, fm)
                            assumed = plan["factors"].get(eigh_mode)
                            if assumed and fm > 1.02 * assumed:
                                extra = (fm - assumed) * m * m * p.z
                                plan["factors"][eigh_mode] = fm
                                plan["estimated_peak"] += extra
                                if plan["estimated_peak"] > budget:           # would not fit next time: shrink now
                                    win.shrink()
                                    plan["estimated_peak"] -= extra
                                    Recoveries.append(dict(iteration=it, phase="calibration", mode=eigh_mode,
                                                           measured=round(fm, 3), assumed=round(assumed, 3)))
                        eig_h = lam.cpu().numpy().astype(p.np_small)          # eigenvalues on the host
                        lam_d = lam.to(p.small_real)
                        CheckEigvals = ([0.0] if low_rank else []) + np.sort(eig_h).astype(np.float64).tolist()
                        if k > 0:
                            win.set_rotation(Qc, k)                           # Line 8, lazily
                        epoch += 1
                        # potentials with the old barriers: phi = tr R(beta) for beta = (l, u)
                        phi = [_tr_resolvent(eig_h, Bar_L, m, k), _tr_resolvent(eig_h, Bar_U, m, k)]
                        _sync(dev)
                        T["decomposition"] += time.perf_counter() - t0
                        if epoch > 0:
                            SkipsHistory.append(epoch_len)
                        epoch_len = 0
                        if adaptive:
                            controller.start_epoch(time.perf_counter() - t0, kind)
                        dec_ok = True
                    except Exception as err:
                        if not _oom(err):
                            raise
                        oom_msg = str(err)[:200]
                    if not dec_ok:   # the decomposition ran out of memory: nothing was committed
                        n_recover += 1
                        Recoveries.append(dict(iteration=it, phase=kind, mode=eigh_mode, error=oom_msg))
                        if n_recover > max_recoveries:
                            raise MemoryError(f"FBSS: out of device memory {n_recover} times; last: {oom_msg}")
                        lam = Qc = tri = None
                        win.release()
                        gc.collect()
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                        dec_fail += 1
                        if kind == "lowrank" and dec_fail >= 2:
                            lowrank_max = 0                           # full epochs from now on
                        elif dec_fail == 1 or kind == "lowrank":
                            win.shrink()
                        else:                                         # the next decomposition option
                            order_ = ["device"] + (["lean", "B1"] if _lean_available(dev) else []) + ["B2", "host"]
                            nxt = order_[min(len(order_) - 1, order_.index(eigh_mode) + 1)] \
                                if eigh_mode in order_ else "host"
                            plan["eigh_on"] = f"{plan['eigh_on']} -> {nxt}"
                            eigh_mode, dec_fail = nxt, 0
                        warnings.warn(f"FBSS: out of device memory in a {kind} decomposition (iteration {it}); "
                                      f"retrying (recovery {n_recover}).")
                        continue
                    dec_fail = epoch_fail = 0
                else:                                                 # Line 10 (Sherman-Morrison)
                    w2 = w * w
                    phi = [psi[b] - w2 * s2c[b] / (1.0 + w2 * s1c[b]) for b in (0, 1)]
                t_it = time.perf_counter()
                # the tentative part of the iteration: it changes only these scalars (and
                # the candidate order) before the selection is committed below
                snap = (Bar_L, Bar_U, l0, n_defl_it, max_defl, defl_base)
                step_ok = False
                try:

                    # Lines 11-12: barrier updates (scalar logic of fbss_new.py)
                    PotO_L, PotO_U = phi[0], -phi[1]
                    iv_L, iv_U = _shift_intervals(BarUpInit_L, BarUpInit_U, min_OS, PotO0_L, PotO_L, PotO0_U, PotO_U)
                    BarUp_L, BarUp_U, BarUpOther_L = _preferred_shifts(shift, iv_L, iv_U)
                    tol = _shift_tol(CheckEigvals, Bar_L)
                    if not _is_safe(CheckEigvals, Bar_L + BarUp_L, tol):
                        BarUp_L = _shift_fallback(CheckEigvals, Bar_L + BarUp_L, Bar_L + BarUpOther_L, tol) - Bar_L
                    Bar_L += BarUp_L
                    Bar_U += BarUp_U
                    if Skips_current == 0:
                        l0 = Bar_L                                            # lower barrier at the epoch start

                    # Line 13: D = (Lambda - beta I)^{-1} for beta = (l, u); in low-rank epochs
                    # R0(beta) = d0 I + Q_k diag(Diff) Q_k^*, d0 = -1/beta, Diff = D - d0
                    r = Skips_current
                    trB_h = [_tr_resolvent(eig_h, Bar_L, m, k), _tr_resolvent(eig_h, Bar_U, m, k)]
                    # Deflation (full epochs, see _deflation): decided on the host from the
                    # eigenvalues; N is empty (standard formula) unless D_L has grown
                    Nd = None
                    if not low_rank and k > 0 and deflate_growth and tri is None:
                        DL_h = np.reciprocal(eig_h - eig_h.dtype.type(Bar_L))
                        if r == 0:      # D is the resolvent itself: reference size for this epoch
                            defl_base = float(np.abs(DL_h).max()) / trB_h[0]
                        else:
                            Nd, Pinv_h, Cinv_h, dtr = _deflation(DL_h, eig_h, Bar_L, Bar_U,
                                                                 deflate_growth * defl_base * phi[0])
                            if Nd is not None:
                                trB_h = [trB_h[0] + dtr[0], trB_h[1] + dtr[1]]
                                n_defl_it += 1
                                max_defl = max(max_defl, Nd.size)
                    # all scalars of this iteration in ONE copy to the device: barriers, tr D, phi
                    scal = torch.tensor([Bar_L, Bar_U, trB_h[0], trB_h[1], phi[0], phi[1]],
                                        dtype=p.small_real).to(dev, non_blocking=True)
                    beta, trB, phi_d = scal[0:2], scal[2:4], scal[4:6]
                    InvEig = torch.reciprocal(lam_d[None, :] - beta[:, None])          # (2, k)
                    if Nd is not None:                                         # deflated diagonal P^{-1}
                        Nd_d = torch.as_tensor(Nd, device=dev)
                        InvEig[:, Nd_d] = torch.as_tensor(Pinv_h, device=dev, dtype=p.small_real)
                    if low_rank:
                        d0 = -1.0 / beta
                        Diff = InvEig - d0[:, None]
                        Diff2 = InvEig.square() - d0.square()[:, None]
                    else:
                        Diff, Diff2 = InvEig, InvEig.square()
                    Diff_w, Diff2_w = Diff.to(p.real), Diff2.to(p.real)
                    if tri is not None:          # Option B: (T - beta I)^{-1} by tridiagonal solves
                        fac = tri.factor(beta.to(torch.float64))
                        if r > 0:
                            Yk = Kskip[:r, :k]                                # rows of Yt = H^* Y
                            Zs = tri.solve(Yk, fac).to(p.work)               # rows of M Yt, M = (T - beta I)^{-1}
                            YDY = (Yk.conj()[None] @ Zs.transpose(1, 2)).to(p.mat)      # Yt^* M Yt
                            YD2Y = (Zs.conj() @ Zs.transpose(1, 2)).to(p.mat)           # Yt^* M^2 Yt
                            J = torch.linalg.inv(eye_s[:r, :r] + YDY)        # Line 16
                            psi_d = trB - (J * YD2Y.transpose(1, 2)).real.to(p.small_real).sum((1, 2))
                            JT_w = J.transpose(1, 2).to(p.work)
                            WK = Zs.conj().transpose(1, 2)                    # rho^T WK = (Yt^* M rho)^T
                        else:
                            psi_d = trB
                    elif r > 0:                                               # Lines 14-17
                        Yk = Kskip[:r, :k]                                    # rows: rotated skip vectors
                        if Nd is not None:      # deflation: unit rows e_i (i in N) appended to Y
                            E = torch.zeros((Nd.size, k), dtype=p.work, device=dev)
                            E[torch.arange(Nd.size, device=dev), Nd_d] = 1.0
                            Yk = torch.cat([Yk, E])                           # U = [Y, e_N] in rows
                        # Y^* D Y (paper) = conj(Y) diag(D) Y^T in rows, for both barriers at once
                        YcD = Yk.conj()[None] * Diff_w[:, None, :]            # (2, r, k)
                        YDY = (YcD @ Yk.T).to(p.mat)                          # (2, r, r)   = Z^* Y, Line 16
                        YD2Y = ((Yk.conj()[None] * Diff2_w[:, None, :]) @ Yk.T).to(p.mat)    # Z^* Z, Line 17
                        if low_rank:
                            Yu = Uskip[:r]                                    # unrotated skip vectors
                            G = Gram[:r, :r].to(p.mat)
                            YDY = YDY + d0[:, None, None].to(p.mat) * G
                            YD2Y = YD2Y + d0.square()[:, None, None].to(p.mat) * G
                        if Nd is None:
                            J = torch.linalg.inv(eye_s[:r, :r] + YDY)         # Line 16 (both barriers)
                        else:                   # (C^{-1} + U^* P^{-1} U)^{-1}, C = diag(I, g_N - p_N)
                            dg = torch.cat([torch.ones((2, r), dtype=p.small_real, device=dev),
                                            torch.as_tensor(Cinv_h, device=dev, dtype=p.small_real)], 1)
                            J = torch.linalg.inv(torch.diag_embed(dg.to(p.mat)) + YDY)
                        # Line 17: tr(J Z^*Z) = sum_ij J_ij (Z^*Z)_ji
                        psi_d = trB - (J * YD2Y.transpose(1, 2)).sum((1, 2)).real
                        JT_w = J.transpose(1, 2).to(p.work)                   # for the rows q^T = w^T J^T
                        WK = YcD.transpose(1, 2)                              # (2, k, r): rho^T WK = (Y^* D rho)^T
                    else:
                        psi_d = trB
                    c_d = torch.reciprocal(psi_d - phi_d)                     # 1 / (psi - phi), (2,)
                    # Accuracy indicator of the Woodbury formula: max|D_L| / psi_L. At the start
                    # of an epoch, D = (Lambda - l I)^{-1} is the resolvent itself. When the lower
                    # barrier approaches old eigenvalues of A0 (those of the current A have moved
                    # up), D_L grows although (A - l I)^{-1} stays moderate, and the formula has
                    # to cancel these large numbers: the rounding errors grow like the square of
                    # the growth of this ratio. (The upper side is harmless: u moves away.)
                    maxD_L = InvEig[0].abs().max() if k > 0 else torch.zeros((), dtype=p.small_real, device=dev)
                    if low_rank:
                        maxD_L = torch.maximum(maxD_L, d0[0].abs())
                    ratio_d = maxD_L / psi_d[0]
                    if low_rank:
                        d0_s, d0sq_s = d0[:, None], d0.square()[:, None]
                        d0_w = d0.to(p.real)

                    def evaluate(V, Rk, nv):
                        """Lines 19-25 for a block of candidates (rows): returns P (2, C),
                        s1 (2, C), s2 (2, C) in the small precision."""
                        if tri is not None:     # Option B: z = M rho by solves (double precision)
                            z = tri.solve(Rk, fac)                            # (2, C, m)
                            s1 = (Rk.conj().to(z.dtype)[None] * z).real.sum(-1)          # rho^* M rho
                            if r > 0:
                                wv = Rk @ WK                                  # Line 20: w = Yt^* M rho
                                q = wv @ JT_w                                 # Line 21
                                s1 = s1 - (wv.conj() * q).real.sum(-1).to(s1.dtype)      # Line 22
                                x = z.to(p.work) - q @ Zs                     # Line 23: M (rho - Yt q)
                            else:
                                x = z
                            s1, s2 = s1.to(p.small_real), _rowsum_abs2(x).to(p.small_real)   # Line 24
                            return c_d[:, None] * s2 - s1, s1, s2             # Line 25
                        absR = _abs2(Rk)                                      # |rho|^2, (C, k)
                        s1 = (absR @ Diff_w.T).T                              # rho^* D rho, (2, C)
                        if r > 0:
                            wv = Rk @ WK                                      # Line 20: (2, C, r)
                            if low_rank:
                                wv = wv + d0_w[:, None, None] * (V @ Yu.mH)[None]
                            q = wv @ JT_w                                     # Line 21: q = J w
                            s1 = s1 - (wv.conj() * q).real.sum(-1)            # Line 22
                            uk = Rk[None] - q @ Yk                            # Q_k^* (v - Y q), (2, C, k)
                            s2 = torch.einsum("bck,bk->bc", _abs2(uk), Diff2_w)   # Lines 23-24
                            s1, s2 = s1.to(p.small_real), s2.to(p.small_real)
                            if low_rank:
                                u = V[None] - q @ Yu                          # v - Y~ q, (2, C, m)
                                s2 = s2 + d0sq_s * _rowsum_abs2(u).to(p.small_real)
                        else:
                            s2 = (absR @ Diff2_w.T).T
                            s1, s2 = s1.to(p.small_real), s2.to(p.small_real)
                            if low_rank:
                                s2 = s2 + d0sq_s * nv.to(p.small_real)[None]
                        if low_rank:
                            s1 = s1 + d0_s * nv.to(p.small_real)[None]
                        P = c_d[:, None] * s2 - s1                            # Line 25 (both barriers)
                        return P, s1, s2

                    # Lines 18-30: the first admissible vector in the order of _CandidateOrder
                    # (best-first or cyclic), evaluated in blocks
                    chosen = best = None
                    tried = []                                                # scores in the order tried
                    RotAhead = max(rot_min, math.ceil(1.25 * AvgAdvance * (Skips - Skips_current)) + 1)
                    first = max(cand_min, math.ceil(2.0 * AvgAdvance))
                    for idx in Order.blocks(first, chunk):
                        if len(idx) > 1 and idx[-1] - idx[0] == len(idx) - 1:
                            # consecutive positions (cyclic order, first pass of best-first):
                            # rotate the stretch ahead in one efficient block
                            win.prefetch(np.arange(idx[0], min(n, idx[0] + max(RotAhead, len(idx)))),
                                         max(rot_min, chunk))
                        V, Rk, nv = win.get(idx)
                        P, s1, s2 = evaluate(V, Rk, nv)
                        score = P[0] - P[1]                                   # Line 26
                        ok = (score >= threshold).to(p.small_real)
                        i_ok = torch.argmax(ok)                               # first admissible (0 if none)
                        best_score, i_best = torch.max(score, 0)
                        # everything the CPU needs in ONE transfer (which waits for the device):
                        # [ok, P_L, P_U, s1_L, s1_U, s2_L, s2_U] at i_ok, then i_ok, i_best,
                        # the best score, psi_L, psi_U, the accuracy ratio, and all scores
                        rows = torch.cat([ok[None], P, s1, s2])[:, i_ok]
                        pack = torch.cat([rows, torch.stack([i_ok.to(p.small_real), i_best.to(p.small_real),
                                                             best_score]), psi_d, ratio_d[None], score]).tolist()
                        scores = pack[13:]
                        if pack[0] > 0.5:
                            i = int(pack[7])
                            tried.extend(scores[:i + 1])
                            chosen = (int(idx[i]), V[i], Rk[i], nv[i], pack[1:7] + pack[10:13])
                            break
                        tried.extend(scores)
                        if best is None or pack[9] > best[0]:
                            best = (pack[9], int(idx[int(pack[8])]))

                    if chosen is None:
                        n_fallback += 1
                        if bounds_state is not None and not bounds_state.get("final"):
                            abort_run = True
                            break        # estimated frame bounds too optimistic: stop, the caller repeats
                        warnings.warn("No vector passed the selection test (rounding); taking the best candidate.")
                        jb = best[1]
                        V, Rk, nv = win.get(np.array([jb]))
                        P, s1, s2 = evaluate(V, Rk, nv)
                        vals = torch.stack([P[0, 0], P[1, 0], s1[0, 0], s1[1, 0], s2[0, 0], s2[1, 0],
                                            psi_d[0], psi_d[1], ratio_d]).tolist()
                        chosen = (jb, V[0], Rk[0], nv[0], vals)
                    Order.commit(len(tried), tried, chosen[0])
                    step_ok = True
                except Exception as err:
                    if not _oom(err):
                        raise
                    oom_msg = str(err)[:200]
                if step_ok or abort_run:
                    break
                # out of memory in the tentative part: restore, shrink, repeat
                n_recover += 1
                Recoveries.append(dict(iteration=it, phase="iteration", r=Skips_current, chunk=chunk,
                                       error=oom_msg))
                if n_recover > max_recoveries:
                    raise MemoryError(f"FBSS: out of device memory {n_recover} times; last: {oom_msg}")
                Order.abort()
                Bar_L, Bar_U, l0, n_defl_it, max_defl, defl_base = snap
                V = Rk = nv = P = s1 = s2 = score = YcD = YDY = YD2Y = J = JT_w = WK = Zs = fac = None
                chosen = best = None
                chunk = max(16, chunk // 2)
                win.shrink()
                epoch_fail += 1
                if Skips_current > 0 and epoch_fail >= 2:
                    # again in this epoch: end it now (the Woodbury terms grow with the epoch)
                    U_h = Uskip[:Skips_current].cpu().numpy().astype(p.host)
                    Ahost = herk(1.0, U_h.T, beta=1.0, c=Ahost, trans=0, lower=1, overwrite_c=1)
                    Skips_current = 0
                    if adaptive:
                        Skips = controller.end_epoch()
                    cap_next = max(1, cap // 2)
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                warnings.warn(f"FBSS: out of device memory in iteration {it}; continuing with smaller "
                              f"caches and blocks (recovery {n_recover}).")
            if abort_run:
                break

            j, v_j, rho_j, nv_j, vals = chosen
            P_Lj, P_Uj, s1c, s2c = vals[0], vals[1], vals[2:4], vals[4:6]
            psi = vals[6:8]
            if r == 0:
                growth_base = vals[8]
            growth = vals[8] / growth_base if growth_base > 0 else 1.0
            # Line 27; for a fallback candidate with P_L + P_U <= 0, w^2 = 1/P_U
            w = math.sqrt(2.0 / (P_Lj + P_Uj)) if P_Lj + P_Uj > 0 else math.sqrt(1.0 / P_Uj)
            # Line 28 (stored as rows)
            Uskip[r] = w * v_j
            if k > 0:
                Kskip[r, :k] = w * rho_j
            if low_rank:                                              # new row/column of Y~^* Y~
                if r > 0:
                    g = Uskip[:r].conj() @ Uskip[r]
                    Gram[:r, r] = g
                    Gram[r, :r] = g.conj()
                Gram[r, r] = (w * w) * nv_j
            WeightsDict[j] = WeightsDict.get(j, 0.0) + w * w          # Line 29
            Selection.append(j)
            AvgAdvance = 0.8 * AvgAdvance + 0.2 * len(tried)          # candidates tried
            last = j
            epoch_len += 1
            if adaptive:
                controller.record(r, time.perf_counter() - t_it)
            Skips_current += 1
            limit = deflate_max if deflate_max is not None else max(64, r // 2)
            early = (growth > growth_max or (Nd is not None and Nd.size > limit)) \
                and Skips_current < Skips
            if tri is not None and not early and Skips_current < Skips:
                # Option B keeps T - lI definite: end the epoch if the next step could bring
                # l within (lambda_min(T) - l0) / growth_max of lambda_min(T)
                w2n = w * w
                phn = [psi[b] - w2n * s2c[b] / (1.0 + w2n * s1c[b]) for b in (0, 1)]
                ivn, _ = _shift_intervals(BarUpInit_L, BarUpInit_U, min_OS, PotO0_L, phn[0], PotO0_U, -phn[1])
                lmin = float(tri.lam[0])
                early = Bar_L + ivn[1] >= lmin - (lmin - l0) / growth_max
            n_early += early
            if Skips_current >= Skips or early or it == n_iter - 1:   # end of the epoch
                t0 = time.perf_counter()
                # A += sum of the epoch's w^2 v v^*: one rank-r update of the lower
                # triangle on the CPU, in double precision (zherk/dsyrk)
                U_h = Uskip[:Skips_current].cpu().numpy().astype(p.host)
                Ahost = herk(1.0, U_h.T, beta=1.0, c=Ahost, trans=0, lower=1, overwrite_c=1)
                T["A_update"] += time.perf_counter() - t0
                Skips_current = 0
                if adaptive:
                    Skips = controller.end_epoch()                    # <= Skips_max = cap
        SkipsHistory.append(epoch_len)

    factor = 0.5 * (FrameBound_L / Bar_L + FrameBound_U * gamma * (1.0 + Stability) / Bar_U)  # Line 31
    Support = np.array(sorted(WeightsDict), dtype=np.int64)
    SupportWeights = factor * np.array([WeightsDict[j] for j in Support.tolist()])
    plan.update(n_rotated=win.n_rotated, n_fetched=win.n_fetched, n_host_hits=win.n_host_hits)
    if dev.type == "cuda":
        plan["measured_peak"] = max(run_peak, torch.cuda.max_memory_allocated(dev)) - mem_base
    plan["recoveries"] = Recoveries
    return GPUResult(A=None, Weights=None, Support=Support, FrameBound_L=FrameBound_L,
                     FrameBound_U=FrameBound_U, min_OS=min_OS, gamma=gamma, Bar_L=Bar_L,
                     Bar_U=Bar_U, n_eigh=n_eigh, n_svd=n_lowrank, n_fallbacks=n_fallback,
                     oversampling=oversampling, MaxVectors=n_iter, SkipsHistory=SkipsHistory,
                     SupportWeights=SupportWeights, MemoryPlan=plan, Precision=p.name,
                     Device=str(dev), SelectionOrder=Selection, Timings=T,
                     EarlyEpochEnds=n_early,
                     Deflation=dict(iterations=n_defl_it, max_indices=max_defl))


# --------------------------------------------------------------------------- #
# BSS engine (Algorithm 1), reference
# --------------------------------------------------------------------------- #
def _bss_engine(src, oversampling, *, Stability, FrameBound_L, FrameBound_U, shift,
                round_oversampling, chunk, cand_min, bounds_state, bss_method="eigh",
                frame_cache="auto", memory_limit=None, memory_fraction=0.8,
                order="best-first", **_unused):
    """Algorithm 1 (BSS) on the device, the reference for FBSS.

    In every iteration (Line 4) the eigendecomposition A = Q Lambda Q^*; then the
    candidates in blocks in cyclic order until the first admissible one (the
    selection rule of FBSS). bss_method="eigh" (default): B_L and B_U are never
    formed; with rho = Q^* v, v^* R(beta) v = sum |rho_i|^2 / (lambda_i - beta),
    v^* R(beta)^2 v = sum |rho_i|^2 / (lambda_i - beta)^2 (R(beta) = (A - beta I)^{-1},
    B_L = R(l), B_U = -R(u)): one product per candidate for both barriers.
    bss_method="inverse": literally as the pseudocode (eigenvalues, then the two
    inverses, one batched inversion). The frame is cached on the device if it fits.
    Candidates are tried in the order of fbss_new._CandidateOrder (as in FBSS). The
    decomposition is always torch.linalg.eigh (6.2 m x m matrices, independent of
    eigh_memory_factor, which eigh_lean.install() may lower for FBSS).
    """
    if bss_method not in ("eigh", "inverse"):
        raise ValueError('bss_method must be "eigh" or "inverse".')
    dev, p = src.dev, src.prec
    n, m = src.FrameSize, src.FrameDim
    min_OS = min_oversampling(FrameBound_U / FrameBound_L)
    if not oversampling > min_OS:
        raise ValueError(f"oversampling must exceed min_OS = {min_OS:.6g}.")
    n_iter, oversampling = _iterations_and_oversampling(oversampling, m, round_oversampling)
    gamma = gamma_constant(oversampling, min_OS)
    threshold = FrameBound_L * Stability / n * (1.0 - 1.0 / oversampling)
    # memory: A, the decomposition (or the inverses), candidate blocks; frame cache if it fits
    budget = _device_budget(dev, memory_limit, memory_fraction)
    z, zr = p.z, p.zr
    base = (6.2 + 1) * m * m * z + 256 * _MiB
    c = _largest(1, max(1, int(chunk)), lambda x: base + 10 * x * m * z <= budget)
    if c is None:
        raise MemoryError(f"bss_gpu: FrameDim = {m} does not fit into the {dev} memory budget.")
    rows = c if frame_cache is False else (
        _largest(c, n, lambda x: base + 10 * c * m * z + (x + c) * m * z <= budget) or c)
    cached = rows >= n
    if frame_cache is True and not cached:
        raise MemoryError("frame_cache=True, but the frame does not fit into the device memory.")
    with torch.inference_mode():
        win = _FrameStore(src, dict(dev_rows=rows, host_rows=0, window=c, host_rot_rows=0))
        Order = cpu._CandidateOrder(n, order)
        A = torch.zeros((m, m), dtype=p.work, device=dev)
        eye = torch.eye(m, dtype=p.work, device=dev) if bss_method == "inverse" else None
        WeightsDict, Selection = {}, []
        BarUpInit_L = 1.0 + Stability
        BarUpInit_U = (FrameBound_L / FrameBound_U) * (oversampling - 1.0) / (oversampling + 1.0)
        Bar_L = -m * oversampling * min_OS / BarUpInit_L
        Bar_U = m * oversampling / BarUpInit_U
        PotO0_L, PotO0_U = m / (-Bar_L), m / Bar_U
        last, n_fallback, AvgAdvance = -1, 0, 1.0
        for _ in range(n_iter):
            win.release()
            if bss_method == "eigh":                                  # Line 4
                lam, Qc = torch.linalg.eigh(A)                        # ~ scipy.linalg.eigh(A)
                if Qc.is_complex():
                    Qc.conj_physical_()                               # conj(Q), for rho^T = v^T conj(Q)
                win.set_rotation(Qc, m)
            else:
                lam = torch.linalg.eigvalsh(A)                        # ~ numpy.linalg.eigvalsh
                win.set_rotation(None, 0)
            eig_h = lam.cpu().numpy().astype(p.np_small)
            phi = [_tr_resolvent(eig_h, Bar_L, m, m), _tr_resolvent(eig_h, Bar_U, m, m)]
            iv_L, iv_U = _shift_intervals(BarUpInit_L, BarUpInit_U, min_OS, PotO0_L, phi[0], PotO0_U, -phi[1])
            BarUp_L, BarUp_U, BarUpOther_L = _preferred_shifts(shift, iv_L, iv_U)
            CheckEigvals = np.sort(eig_h).astype(np.float64).tolist()
            tol = _shift_tol(CheckEigvals, Bar_L)
            if not _is_safe(CheckEigvals, Bar_L + BarUp_L, tol):
                BarUp_L = _shift_fallback(CheckEigvals, Bar_L + BarUp_L, Bar_L + BarUpOther_L, tol) - Bar_L
            Bar_L, Bar_U = Bar_L + BarUp_L, Bar_U + BarUp_U
            # psi = tr R(beta) from the same eigenvalues as phi (consistent rounding)
            psi = [_tr_resolvent(eig_h, Bar_L, m, m), _tr_resolvent(eig_h, Bar_U, m, m)]
            c_d = torch.tensor([1.0 / (psi[0] - phi[0]), 1.0 / (psi[1] - phi[1])],
                               dtype=p.small_real, device=dev)
            beta = torch.tensor([Bar_L, Bar_U], dtype=p.real, device=dev)
            if bss_method == "eigh":
                D = torch.reciprocal(lam[None, :] - beta[:, None])    # (2, m): R(beta) = Q diag(D) Q^*
                D2 = D.square()
            else:
                Rb = torch.linalg.inv(A[None] - beta[:, None, None] * eye)   # R(l), R(u): (2, m, m)
            chosen = best = None
            tried = []
            for idx in Order.blocks(max(cand_min, math.ceil(2 * AvgAdvance)), c):
                V, Rv, _ = win.get(idx)                               # Rv: rows rho^T (eigh)
                if bss_method == "eigh":
                    absR = _abs2(Rv)
                    s1 = (absR @ D.T).T.to(p.small_real)              # v^* R(beta) v
                    s2 = (absR @ D2.T).T.to(p.small_real)             # v^* R(beta)^2 v
                else:
                    BV = V @ Rb.transpose(1, 2)                       # rows (R v)^T, (2, C, m)
                    s1 = (V.conj()[None] * BV).real.sum(-1).to(p.small_real)
                    s2 = _rowsum_abs2(BV).to(p.small_real)
                P = c_d[:, None] * s2 - s1
                score = P[0] - P[1]
                ok = (score >= threshold).to(p.small_real)
                i_ok = torch.argmax(ok)
                best_score, i_best = torch.max(score, 0)
                pack = torch.cat([torch.stack([ok[i_ok], i_ok.to(p.small_real), i_best.to(p.small_real),
                                               best_score, P[0, i_ok], P[1, i_ok]]), score]).tolist()
                scores = pack[6:]
                if pack[0] > 0.5:
                    i = int(pack[1])
                    tried.extend(scores[:i + 1])
                    chosen = (int(idx[i]), V[i], pack[4], pack[5])
                    break
                tried.extend(scores)
                if best is None or pack[3] > best[0]:
                    ib = int(pack[2])
                    best = (pack[3], int(idx[ib]), V[ib].clone(), P[0, ib].item(), P[1, ib].item())
            if chosen is None:
                n_fallback += 1
                if bounds_state is not None and not bounds_state.get("final"):
                    break
                chosen = best[1:]
            Order.commit(len(tried), tried, chosen[0])
            j, v, P_Lj, P_Uj = chosen
            t = 2.0 / (P_Lj + P_Uj) if P_Lj + P_Uj > 0 else 1.0 / P_Uj
            WeightsDict[j] = WeightsDict.get(j, 0.0) + t
            A += t * torch.outer(v, v.conj())                         # ~ numpy.outer
            Selection.append(j)
            AvgAdvance = 0.8 * AvgAdvance + 0.2 * len(tried)
            last = j
    factor = 0.5 * (FrameBound_L / Bar_L + FrameBound_U * gamma * (1.0 + Stability) / Bar_U)
    Support = np.array(sorted(WeightsDict), dtype=np.int64)
    return GPUResult(A=None, Weights=None, Support=Support, FrameBound_L=FrameBound_L,
                     FrameBound_U=FrameBound_U, min_OS=min_OS, gamma=gamma, Bar_L=Bar_L,
                     Bar_U=Bar_U, n_eigh=n_iter if bss_method == "eigh" else 0, n_svd=0,
                     n_fallbacks=n_fallback, oversampling=oversampling, MaxVectors=n_iter,
                     SupportWeights=factor * np.array([WeightsDict[j] for j in Support.tolist()]),
                     Precision=p.name, Device=str(dev), SelectionOrder=Selection, Timings={},
                     MemoryPlan=dict(budget=budget, chunk=c, frame_cached=cached,
                                     n_fetched=win.n_fetched, n_rotated=win.n_rotated))


# --------------------------------------------------------------------------- #
# Frame bounds (as in fbss_new.py, frame operators on the device)
# --------------------------------------------------------------------------- #
def _frame_operator_device(src, positions=None, block=4096):
    """Frame operator sum_j v_j v_j^* (over all positions, or the given ones), on the device."""
    m = src.FrameDim
    C = torch.zeros((m, m), dtype=src.prec.work, device=src.dev)
    total = src.FrameSize if positions is None else len(positions)
    block = max(1, min(block, (256 * _MiB) // (m * src.prec.z)))
    for b in range(0, total, block):
        if positions is None:
            V = src.fetch_range(b, min(block, total - b))
        else:
            V = src.fetch(positions[b:b + block])
        C += V.T @ V.conj()                                   # sum_j v_j v_j^*
    return C


class _HostFetch:
    """The frame as the CPU routines of fbss_new.py expect it (NumPy rows, double)."""

    def __init__(self, src):
        self.src, self.FrameSize, self.FrameDim = src, src.FrameSize, src.FrameDim
        self.dtype = np.dtype(np.complex128 if src.is_complex else np.float64)

    def __call__(self, idx, out=None):
        X = self.src.fetch_native(idx)
        if out is None:
            return X
        out[...] = X
        return out


def _oom(err):
    return isinstance(err, torch.cuda.OutOfMemoryError) or "out of memory" in str(err).lower()


def _frame_operator(src, positions=None):
    """Frame operator sum_j v_j v_j^*: on the device if it fits (a tensor, full
    matrix), otherwise on the CPU in double precision (a NumPy array, lower triangle)."""
    m, dev = src.FrameDim, src.dev
    if 3 * m * m * src.prec.z <= _device_budget(dev, None, 0.85):
        try:
            return _frame_operator_device(src, positions)
        except RuntimeError as err:
            if not _oom(err):
                raise
            torch.cuda.empty_cache()
    block = max(1, (256 * _MiB) // (16 * m))
    return cpu._frame_operator_stream(_HostFetch(src), block, positions)


def _extreme_eigs(C):
    """Smallest and largest eigenvalue of a frame operator from _frame_operator."""
    if isinstance(C, torch.Tensor):
        try:
            ev = torch.linalg.eigvalsh(C)                     # ~ scipy.linalg.eigh(C, eigvals_only=True)
            return float(ev[0]), float(ev[-1])
        except RuntimeError as err:
            if not _oom(err):
                raise
            torch.cuda.empty_cache()
            C = C.cpu().numpy()
    ev = SLA.eigh(C, lower=True, eigvals_only=True, check_finite=False)
    return float(ev[0]), float(ev[-1])


def _exact_bounds_device(src):
    with torch.inference_mode():
        return _extreme_eigs(_frame_operator(src))


def _sample_bounds_device(src, samples, seed):
    """As fbss_new._sample_bounds, with the two half-sample frame operators on the device."""
    n, m = src.FrameSize, src.FrameDim
    s = max(2, cpu._sample_size(n, m, samples))
    pos = np.random.default_rng(seed).integers(0, n, size=s)
    h = s // 2
    with torch.inference_mode():
        evs = []
        for part in (np.sort(pos[:h]), np.sort(pos[h:])):
            C = _frame_operator(src, part) * (n / part.size)
            evs.append(_extreme_eigs(C))
            del C
        # the full sample: the average of the two halves (weights as in fbss_new.py)
        C = (_frame_operator(src, np.sort(pos[:h])) * (n / h) * (h / s)
             + _frame_operator(src, np.sort(pos[h:])) * (n / (s - h)) * ((s - h) / s))
        a_est, b_est = _extreme_eigs(C)
        del C
    if not a_est > 0:
        raise ValueError("The random sample does not span the space; increase bounds_samples.")
    margin_L = max(abs(evs[0][0] - evs[1][0]) / a_est, 0.01)
    margin_U = max(abs(evs[0][1] - evs[1][1]) / b_est, 0.01)
    info = dict(samples=s, half_estimates_L=(evs[0][0], evs[1][0]),
                half_estimates_U=(evs[0][1], evs[1][1]))
    return a_est, b_est, margin_L, margin_U, info


def _resolve_bounds(src, FrameBound_L, FrameBound_U, method, samples, seed, margin, retries,
                    FrameOperator):
    """Frame bounds for a run and the state of an estimate (None if exact or given);
    see 'Frame bounds for frames given as functions' in fbss_new.py."""
    if FrameBound_L is not None and FrameBound_U is not None:
        return float(FrameBound_L), float(FrameBound_U), None
    need_L, need_U = FrameBound_L is None, FrameBound_U is None
    n, m = src.FrameSize, src.FrameDim
    if method == "sample" and cpu._sample_size(n, m, samples) >= n:
        method = "pass"
    if method == "pass":
        a, b = _exact_bounds_device(src)
        return (a if need_L else float(FrameBound_L)), (b if need_U else float(FrameBound_U)), None
    if method == "sample":
        a_est, b_est, margin_L, margin_U, info = _sample_bounds_device(src, samples, seed)
    elif method == "operator":
        if FrameOperator is None:
            raise ValueError('bounds_method="operator" needs FrameOperator.')
        a_est, b_est, margin_L, margin_U, info = cpu._operator_bounds(
            FrameOperator, m, np.complex128 if src.is_complex else np.float64, need_L, need_U, seed)
    else:
        raise ValueError('bounds_method must be "pass", "sample" or "operator".')
    if margin is not None:
        margin_L = margin_U = float(margin)
    state = dict(method=method, estimated_L=need_L, estimated_U=need_U, a_est=a_est, b_est=b_est,
                 a_given=FrameBound_L, b_given=FrameBound_U, margin_L=margin_L,
                 margin_U=margin_U, attempt=0, retries=retries, history=[], estimate_info=info)
    a, b = cpu._bounds_from_state(state)
    return a, b, state


def _run_with_bounds(engine, src, oversampling, bounds, opts):
    """Run the engine; with estimated frame bounds, repeat with wider margins (and
    finally with the exact pass) as long as fallback iterations occur."""
    a, b, state = bounds
    while True:
        res = engine(src, oversampling, FrameBound_L=a, FrameBound_U=b, bounds_state=state, **opts)
        if state is None:
            return res
        state["history"].append(dict(attempt=state["attempt"], FrameBound_L=a, FrameBound_U=b,
                                     n_fallbacks=res.n_fallbacks))
        if res.n_fallbacks == 0 or state.get("final"):
            res.BoundsInfo = dict(state, certified=res.n_fallbacks == 0,
                                  cond_bound=res.Bar_U / res.Bar_L)
            return res
        state["attempt"] += 1
        if state["attempt"] <= state["retries"]:
            if state["estimated_L"]:
                state["margin_L"] = max(2.0 * state["margin_L"], 0.05)
            if state["estimated_U"]:
                state["margin_U"] = max(2.0 * state["margin_U"], 0.05)
            a, b = cpu._bounds_from_state(state)
        else:
            a_ex, b_ex = _exact_bounds_device(src)
            a = a_ex if state["estimated_L"] else float(state["a_given"])
            b = b_ex if state["estimated_U"] else float(state["b_given"])
            state["final"] = True
            state["method"] += ", then exact pass"
        warnings.warn(f"{res.n_fallbacks} fallback iteration(s) with estimated frame bounds; "
                      f"repeating with FrameBound_L = {a:.6g}, FrameBound_U = {b:.6g}.")


# --------------------------------------------------------------------------- #
# Final A and certificate
# --------------------------------------------------------------------------- #
def _recompute_A(src, Support, SupportWeights, block=None):
    """A = sum_j W_j v_j v_j^* over the support, in double precision on the CPU, with
    the frame vectors as the frame provides them (lower triangle via herk, then filled)."""
    m = src.FrameDim
    host = np.complex128 if src.is_complex else np.float64
    herk = BLAS.zherk if src.is_complex else BLAS.dsyrk
    A = np.zeros((m, m), dtype=host, order="F")
    block = block or max(1, (128 * _MiB) // (16 * m))
    for b in range(0, len(Support), block):
        V = src.fetch_native(Support[b:b + block]) * np.sqrt(SupportWeights[b:b + block])[:, None]
        A = herk(1.0, np.ascontiguousarray(V).T, beta=1.0, c=A, trans=0, lower=1, overwrite_c=1)
    cpu._hermitian_fill_inplace(A)
    return A


def _certify(A, lower, upper, method, n_support, n_max):
    """Check lower I <= A <= upper I (Theorem 2.3) and |supp| <= n_max, in double precision.

    "eig": all eigenvalues (also the condition number); "cholesky": A - lower I and
    upper I - A positive (semi)definite via Cholesky, which is much cheaper.
    A relative tolerance of 1e-9 is allowed for rounding.
    """
    m = A.shape[0]
    if method == "auto":
        method = "eig" if m <= 4000 else "cholesky"
    out = dict(method=method, support_ok=bool(n_support <= n_max), lower=lower, upper=upper)
    if method == "eig":
        ev = SLA.eigh(A, eigvals_only=True, check_finite=False)
        out.update(eig_min=float(ev[0]), eig_max=float(ev[-1]), cond=float(ev[-1] / ev[0]),
                   lower_ok=bool(ev[0] >= lower * (1 - 1e-9)),
                   upper_ok=bool(ev[-1] <= upper * (1 + 1e-9)))
    elif method == "cholesky":
        I = np.eye(m)
        def pd(M):
            try:
                SLA.cholesky(M, lower=True, overwrite_a=True, check_finite=False)
                return True
            except np.linalg.LinAlgError:
                return False
        out.update(lower_ok=pd(A - lower * (1 - 1e-9) * I), upper_ok=pd(upper * (1 + 1e-9) * I - A))
    else:
        raise ValueError('certify must be "eig", "cholesky", "auto" or None.')
    out["ok"] = out["lower_ok"] and out["upper_ok"] and out["support_ok"]
    return out


def _finalize(res, src_native, a, b, Stability, certify, keep_weights, n):
    t0 = time.perf_counter()
    res.A = _recompute_A(src_native, res.Support, res.SupportWeights)
    res.Timings["final_A"] = time.perf_counter() - t0
    if certify is not None:
        t0 = time.perf_counter()
        res.Certificate = _certify(res.A, a, (1.0 + Stability) * res.gamma * b, certify,
                                   res.Support.size, res.MaxVectors)
        res.Timings["certify"] = time.perf_counter() - t0
    if keep_weights:
        res.Weights = np.zeros(n)
        res.Weights[res.Support] = res.SupportWeights
    return res


# --------------------------------------------------------------------------- #
# Public functions
# --------------------------------------------------------------------------- #
_FBSS_DEFAULTS = dict(Skips=None, Skips_max=None, Stability=0.0, shift="variable",
                      round_oversampling=True, chunk=1024, cand_min=32, rot_min=256, window=None,
                      lowrank_ratio=0.6, lowrank_method="qr", eigh_on="auto",
                      eigh_memory_factor=None, memory_limit=None, memory_fraction=0.8,
                      growth_max=None, deflate_growth=None, deflate_max=None,
                      frame_cache="auto", bss_method="eigh", order="best-first",
                      host_cache="auto", host_fraction=0.5, woodbury_precision="auto",
                      tridiag_panel=512, calibration_file="auto", max_recoveries=8)
_BOUNDS_DEFAULTS = dict(FrameBound_L=None, FrameBound_U=None, bounds_method="pass",
                        bounds_samples=None, bounds_seed=0, bounds_margin=None, bounds_retries=2,
                        FrameOperator=None)

_DOC_PARAMETERS = """
    Parameters (all keyword arguments are optional)
    ----------
    oversampling : sigma, must exceed min_OS = kappa(b/a).
    device : "cuda", "cuda:1", "cpu", ...; default "cuda" if available, else "cpu".
    precision : "mixed" (default), "fp32" or "fp64", see the module docstring.
    Skips, Skips_max, Stability, shift, round_oversampling : as in fbss_new.fbss
            (Skips_max default min(FrameDim, 4 ceil(FrameDim^(2/3)))).
    FrameBound_L, FrameBound_U : frame bounds; missing ones are obtained with
            bounds_method "pass" (exact), "sample" or "operator" (with
            bounds_samples, bounds_seed, bounds_margin, bounds_retries,
            FrameOperator), as in fbss_new.fbss_func.
    chunk : largest block of candidates evaluated at once (default 1024).
    cand_min : smallest first block of candidates in an iteration (default 32).
    rot_min : smallest block of vectors rotated at once (default 256).
    window : number of consecutive frame vectors kept on the device (unrotated and
            rotated); default: as many as the memory budget allows, at most FrameSize.
    lowrank_ratio : low-rank epochs while the iteration number is <= lowrank_ratio * FrameDim
            (default 0.6; 0 switches them off).
    lowrank_method : "qr" (default) or "svd", see the module docstring, point 5. ("svd"
            is much slower on the GPU: measured 4-12x the full eigendecomposition
            for k >= 0.6 FrameDim, against 0.3-0.8x for "qr".)
    eigh_on : "auto" (default): the first that fits of torch.linalg.eigh on the device
            ("device", 6.2 m x m matrices), Option A ("lean", eigh_lean.py, ~2.6),
            Option B1 ("B1", tridiagonal form, cuSOLVER's reduction, ~1.15), Option B2
            ("B2", tridiagonal form, own reduction on lower-triangle panels, ~0.6) and
            the CPU ("host"). "lean" and "B1" need nvmath-python (NVIDIA); see
            fbss_tridiag.py for Option B.
    tridiag_panel : panel width of Option B (default 512).
    eigh_memory_factor : m x m matrices torch.linalg.eigh needs on the device at its
            peak, input included. Default None: a measured value from the calibration
            file if there is one, otherwise 6.2 (measured on an RTX 4070 Ti Super,
            PyTorch 2.15 / cuSOLVER). A given value always wins.
    calibration_file : "auto" (default): the peaks of the decompositions measured in a
            run are stored in the user's cache folder (Linux ~/.cache/fbss_gpu, Windows
            %LOCALAPPDATA%\\fbss_gpu, macOS ~/Library/Caches/fbss_gpu), per GPU,
            PyTorch/CUDA version, type and decomposition, and later runs plan with them
            (the factors of all four decompositions). A path: that file. None: off.
            Within a run the measurement is used in any case: if a decomposition needed
            more than planned, the caches shrink before the next one.
    max_recoveries : out-of-memory errors that FBSS recovers from (default 8): it
            restores the state of the interrupted iteration, halves the device caches
            and the candidate block, ends the epoch on a second failure in it, and
            switches to the next decomposition option if a decomposition fails twice.
            Each recovery is listed in MemoryPlan["recoveries"]. In double precision
            the result is unchanged; in mixed precision the selection can differ
            slightly (as with any change of epoch lengths), certified as always.
    memory_limit : device memory budget in bytes; default memory_fraction (0.8) of
            the free device memory.
    deflate_growth : in full epochs, entries of D_L that have grown by more than this
            factor (relative to max|D_L| / tr(A - l I)^{-1} at the start of the epoch)
            are deflated (see _deflation); default 2 for "fp32" and "mixed", 50 for
            "fp64"; 0 switches deflation off. With no such entries (short epochs,
            double precision) the standard formula is used unchanged.
    deflate_max : at most this many deflated entries per iteration; with more, the
            epoch ends after the iteration (default max(64, r/2), r = number of skip
            vectors; each deflated entry costs about as much as one more skip vector).
    growth_max : an epoch is ended early (new decomposition) when max|D_L| / psi_L
            has grown by this factor since the start of the epoch; the rounding errors
            of the Woodbury formula grow like the square of this factor. With
            deflation this only happens in low-rank epochs. Default 4 for "fp32" and
            "mixed", 100 for "fp64".
    order : "best-first" (default) or "cyclic": the order in which candidates are
            tried in an iteration (fbss_new._CandidateOrder); the BSS references
            accept the same option, so FBSS and BSS select identically.
    frame_cache : "auto" (default): keep the whole frame on the device (fetched and,
            for the Parseval version, whitened once) if it fits next to the
            decomposition, otherwise as many vectors as fit (most recently used);
            True: the whole frame is required; False: only `chunk` rows.
    host_cache, host_fraction : "auto" (default): vectors that do not fit on the device
            are kept in host RAM (up to host_fraction = 0.5 of the available RAM,
            minus twice the matrix A), unrotated ones first, then rotated ones;
            allocated in pieces as the cache fills, and never more than leaves 4 GiB
            of RAM to others; False: off.
    window : at most this many rotated vectors on the device (default: as many as fit).
    woodbury_precision : "auto" (default): the r x r Woodbury matrices in the working
            precision (single in "mixed"; measured: weights within ~3e-5 of double
            precision, same selections); "double": in double precision (about 5-19x
            slower inversions on consumer GPUs for r = 256-2048).
    certify : "auto" (default), "eig", "cholesky" or None, see _certify.
"""


def _split_opts(kwargs, defaults):
    opts = dict(defaults)
    for key in list(kwargs):
        if key in defaults:
            opts[key] = kwargs.pop(key)
    return opts


def _run(engine, Frame, FrameSize, oversampling, vectorized, keep_weights, device, precision,
         certify, kwargs):
    dev = _device(device)
    src = _FrameSource(Frame, FrameSize, dev, vectorized)
    src.set_precision(_Precision(precision, src.is_complex))
    bopts = _split_opts(kwargs, _BOUNDS_DEFAULTS)
    opts = _split_opts(kwargs, _FBSS_DEFAULTS)
    if kwargs:
        raise TypeError(f"unknown arguments: {', '.join(kwargs)}")
    t0 = time.perf_counter()
    bounds = _resolve_bounds(src, bopts["FrameBound_L"], bopts["FrameBound_U"],
                             bopts["bounds_method"], bopts["bounds_samples"], bopts["bounds_seed"],
                             bopts["bounds_margin"], bopts["bounds_retries"], bopts["FrameOperator"])
    t_bounds = time.perf_counter() - t0
    res = _run_with_bounds(engine, src, oversampling, bounds, opts)
    _sync(dev)
    res.Timings["bounds"] = t_bounds
    res.Timings["run"] = time.perf_counter() - t0 - t_bounds
    res = _finalize(res, src, res.FrameBound_L, res.FrameBound_U, opts["Stability"], certify,
                    keep_weights, src.FrameSize)
    res.Timings["total"] = time.perf_counter() - t0
    return res


def fbss_gpu(Frame, oversampling, device=None, precision="mixed", certify="auto", **kwargs) -> GPUResult:
    """FBSS for a frame given as an array (NumPy array or torch tensor on any device;
    ROW j is the vector v_j). Returns Weights (length FrameSize), Support,
    SupportWeights and A (double precision, recomputed from the support)."""
    return _run(_fbss_engine, Frame, None, oversampling, True, True, device, precision,
                certify, kwargs)


def fbss_gpu_func(Frame, FrameSize, oversampling, vectorized=True, device=None,
                  precision="mixed", certify="auto", **kwargs) -> GPUResult:
    """FBSS for a frame given as a function Frame(idx) (see _FrameSource). Nothing of
    size FrameSize is stored; the weights are returned on the support only."""
    return _run(_fbss_engine, Frame, FrameSize, oversampling, vectorized, False, device,
                precision, certify, kwargs)


def bss_gpu(Frame, oversampling, device=None, precision="mixed", certify="auto", **kwargs) -> GPUResult:
    """Reference BSS (Algorithm 1) for an array frame, on the device. bss_method="eigh"
    (default) uses the eigendecomposition of A for v^* B v and v^* B^2 v (no
    inversions), "inverse" follows the pseudocode literally; see _bss_engine.
    Further options: chunk, cand_min, frame_cache, memory_limit, memory_fraction,
    and the frame bounds options of fbss_gpu."""
    return _run(_bss_engine, Frame, None, oversampling, True, True, device, precision,
                certify, kwargs)


def bss_gpu_func(Frame, FrameSize, oversampling, vectorized=True, device=None,
                 precision="mixed", certify="auto", **kwargs) -> GPUResult:
    """bss_gpu for a frame given as a function (see fbss_gpu_func)."""
    return _run(_bss_engine, Frame, FrameSize, oversampling, vectorized, False, device,
                precision, certify, kwargs)


fbss_gpu.__doc__ += _DOC_PARAMETERS
fbss_gpu_func.__doc__ += _DOC_PARAMETERS


def _parseval(Frame, FrameSize, oversampling, vectorized, keep_weights, device, precision,
              certify, bounds_method, FrameOperator, kwargs):
    dev = _device(device)
    src = _FrameSource(Frame, FrameSize, dev, vectorized)
    p = _Precision(precision, src.is_complex)
    src.set_precision(p)
    m = src.FrameDim
    t0 = time.perf_counter()
    with torch.inference_mode():
        if bounds_method == "pass":
            rho = _frame_operator(src)                  # device, or CPU if too large
        elif bounds_method == "operator":
            if FrameOperator is None:
                raise ValueError('bounds_method="operator" needs FrameOperator.')
            rho = torch.empty((m, m), dtype=p.work, device=dev)
            for j0 in range(0, m, 256):                 # rho times blocks of unit vectors
                j1 = min(m, j0 + 256)
                E = np.zeros((m, j1 - j0), dtype=np.complex128 if src.is_complex else np.float64)
                E[np.arange(j0, j1), np.arange(j1 - j0)] = 1.0
                X = FrameOperator(E)
                X = X if isinstance(X, torch.Tensor) else torch.from_numpy(np.asarray(X))
                rho[:, j0:j1] = X.reshape(m, j1 - j0).to(dev, p.work)
        else:
            raise ValueError('The Parseval version supports bounds_method "pass" or "operator".')
        a, b = _extreme_eigs(rho)
        L = None
        if isinstance(rho, torch.Tensor):
            try:
                L = torch.linalg.cholesky(rho)          # rho = L L^*  (~ numpy.linalg.cholesky)
            except RuntimeError as err:
                if not _oom(err):
                    raise
                torch.cuda.empty_cache()
                rho = rho.cpu().numpy()
        if L is None:                                   # on the CPU, in double precision
            L = torch.from_numpy(SLA.cholesky(rho, lower=True, check_finite=False)).to(dev, p.work)
        del rho
    wsrc = _WhitenedSource(src, L)                      # q_j = L^{-1} v_j, a Parseval frame
    opts = _split_opts(kwargs, _FBSS_DEFAULTS)
    if kwargs:
        raise TypeError(f"unknown arguments: {', '.join(kwargs)}")
    t_bounds = time.perf_counter() - t0
    res = _fbss_engine(wsrc, oversampling, FrameBound_L=1.0, FrameBound_U=1.0, bounds_state=None, **opts)
    _sync(dev)
    res.Timings["bounds"] = t_bounds
    res.Timings["run"] = time.perf_counter() - t0 - t_bounds
    res.FrameBound_L, res.FrameBound_U = a, b
    # A of the ORIGINAL vectors (= L A_q L^*), checked against the original frame bounds
    res = _finalize(res, src, a, b, opts["Stability"], certify, keep_weights, src.FrameSize)
    res.Timings["total"] = time.perf_counter() - t0
    return res


def fbss_parseval_gpu(Frame, oversampling, device=None, precision="mixed", certify="auto",
                      bounds_method="pass", FrameOperator=None, **kwargs) -> GPUResult:
    """FBSS on the whitened frame q_j = L^{-1} v_j (rho = L L^* the frame operator,
    Cholesky), which is a Parseval frame, so any oversampling > 1 is allowed (as
    fbss_new.fbss_parseval_func). rho is computed in one pass on the device
    (bounds_method="pass") or from FrameOperator ("operator"). The returned A is the
    weighted frame matrix of the original vectors, checked against
    lambda_min(rho) I <= A <= (1 + Stability) gamma lambda_max(rho) I."""
    return _parseval(Frame, None, oversampling, True, True, device, precision, certify,
                     bounds_method, FrameOperator, kwargs)


def fbss_parseval_gpu_func(Frame, FrameSize, oversampling, vectorized=True, device=None,
                           precision="mixed", certify="auto", bounds_method="pass",
                           FrameOperator=None, **kwargs) -> GPUResult:
    """fbss_parseval_gpu for a frame given as a function."""
    return _parseval(Frame, FrameSize, oversampling, vectorized, False, device, precision,
                     certify, bounds_method, FrameOperator, kwargs)


def compare_selections(res, ref):
    """How far two runs agree: the first iteration where the selected vectors differ
    (None if never), the fraction of iterations with the same selection, and whether
    the supports are equal. The weights may differ slightly in any case."""
    a, b = res.SelectionOrder, ref.SelectionOrder
    L = min(len(a), len(b))
    diff = next((i for i in range(L) if a[i] != b[i]), None)
    same = sum(1 for i in range(L) if a[i] == b[i])
    return dict(first_difference=diff, fraction_equal=same / max(L, 1),
                same_support=bool(np.array_equal(res.Support, ref.Support)),
                iterations=(len(a), len(b)))
