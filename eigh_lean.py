"""
eigh_lean.py - memory-lean Hermitian eigendecomposition on the GPU ("Option A").

torch.linalg.eigh (cuSOLVER) needs about 6.2 m x m matrices of device memory at its
peak. This module assembles the decomposition from its three LAPACK steps so that
the device holds little more than the matrix itself:

  1. A = H T H^*   Householder reduction, cuSOLVER hetrd/sytrd, IN PLACE (the
                   reflectors overwrite A); T is real tridiagonal (d, e).
  2. T = Z L Z^T   on the CPU in double precision (LAPACK stevd = divide and
                   conquer, multithreaded through BLAS; or stemr = MRRR, which needs
                   less host memory). Meanwhile the GPU runs step 3.
  3. H             cuSOLVER ungtr/orgtr turns the reflectors into H, IN PLACE.
  4. Q = H Z       in place, in panels: a row panel of Q depends only on the same
                   row panel of H. Z^T is put on the device if it fits, otherwise
                   it is streamed from (pinned) host memory, once per panel.

Peak device memory: the matrix + cuSOLVER workspace + one panel (+ Z^T if it fits).

Entry points
    eigh_lean_(B)            like torch.linalg.eigh(B, UPLO="U"), but IN PLACE: B is
                             overwritten. Returns (lam, V): lam ascending in float64
                             (on B's device), V the eigenvectors as columns, a
                             (transposed) view of B's storage. B: square, contiguous,
                             float32/float64/complex64/complex128.
    workspace_report(m, dtype, device)
                             cuSOLVER workspace sizes (no large allocation)
    install(fbss_gpu)        makes fbss_gpu use this decomposition (replaces
                             fbss_gpu._full_eigh, lowers eigh_memory_factor);
                             uninstall(fbss_gpu) restores the original.

Requires, for CUDA devices: nvmath-python (pip install nvmath-python[cu12] or [cu13],
matching the CUDA version of your PyTorch: python -c "import torch; print(torch.version.cuda)").
On device="cpu" the same code runs with SciPy's LAPACK (used for testing).
NVIDIA only; on other GPUs, keep torch.linalg.eigh (do not call install()).
"""
from __future__ import annotations

import math
import os
import time
import warnings

import numpy as np
import scipy.linalg as SLA
import scipy.linalg.lapack as LAPACK
import torch

_MiB = 2 ** 20
LOWER = 0                      # cublasFillMode_t CUBLAS_FILL_MODE_LOWER
_EIG_MODE_VECTOR = 1           # cusolverEigMode_t CUSOLVER_EIG_MODE_VECTOR

_REAL = {torch.float32: torch.float32, torch.float64: torch.float64,
         torch.complex64: torch.float32, torch.complex128: torch.float64}
# LAPACK name parts: (type letter, reduction, generation)
_NAMES = {torch.float32: ("s", "sytrd", "orgtr", "orgqr"), torch.float64: ("d", "sytrd", "orgtr", "orgqr"),
          torch.complex64: ("c", "hetrd", "ungtr", "ungqr"), torch.complex128: ("z", "hetrd", "ungtr", "ungqr")}


# --------------------------------------------------------------------------- #
# Backends: cuSOLVER (via nvmath-python) and LAPACK (SciPy, for tests on the CPU)
# Both see the tensor's memory COLUMN-MAJOR (as LAPACK does), with lda = m.
# --------------------------------------------------------------------------- #
class _CusolverBackend:
    _handles = {}

    def __init__(self, dev):
        from nvmath.bindings import cusolverDn
        self.S, self.dev = cusolverDn, dev
        key = dev.index if dev.index is not None else torch.cuda.current_device()
        if key not in self._handles:
            with torch.cuda.device(dev):
                self._handles[key] = cusolverDn.create()
        self.handle = self._handles[key]

    def _bind(self):
        self.S.set_stream(self.handle, torch.cuda.current_stream(self.dev).cuda_stream)

    def trd_lwork(self, buf, d, e, tau):
        c, trd, _, _ = _NAMES[buf.dtype]
        m = buf.shape[0]
        return getattr(self.S, f"{c}{trd}_buffer_size")(self.handle, LOWER, m, buf.data_ptr(), m,
                                                         d.data_ptr(), e.data_ptr(), tau.data_ptr())

    def gtr_lwork(self, buf, tau):
        c, _, gtr, _ = _NAMES[buf.dtype]
        m = buf.shape[0]
        return getattr(self.S, f"{c}{gtr}_buffer_size")(self.handle, LOWER, m, buf.data_ptr(), m,
                                                         tau.data_ptr())

    def hetrd(self, buf, d, e, tau, info):
        """Reduction of the lower triangle (column-major) of buf, in place (asynchronous)."""
        c, trd, _, _ = _NAMES[buf.dtype]
        m = buf.shape[0]
        self._bind()
        lwork = self.trd_lwork(buf, d, e, tau)
        work = torch.empty(max(1, lwork), dtype=buf.dtype, device=buf.device)
        getattr(self.S, f"{c}{trd}")(self.handle, LOWER, m, buf.data_ptr(), m, d.data_ptr(), e.data_ptr(),
                                      tau.data_ptr(), work.data_ptr(), lwork, info.data_ptr())
        return work                                     # keep alive until the stream has used it

    def ungtr(self, buf, tau, info):
        """H from the reflectors, in place (asynchronous)."""
        c, _, gtr, _ = _NAMES[buf.dtype]
        m = buf.shape[0]
        self._bind()
        lwork = self.gtr_lwork(buf, tau)
        work = torch.empty(max(1, lwork), dtype=buf.dtype, device=buf.device)
        getattr(self.S, f"{c}{gtr}")(self.handle, LOWER, m, buf.data_ptr(), m, tau.data_ptr(),
                                      work.data_ptr(), lwork, info.data_ptr())
        return work

    def heevd_lwork(self, buf, w):
        c = _NAMES[buf.dtype][0]
        name = f"{c}heevd_buffer_size" if buf.is_complex() else f"{c}syevd_buffer_size"
        m = buf.shape[0]
        return getattr(self.S, name)(self.handle, _EIG_MODE_VECTOR, LOWER, m, buf.data_ptr(), m, w.data_ptr())


class _LapackBackend:
    """The same steps with SciPy's LAPACK on CPU tensors (for tests without a GPU).
    LAPACK has no ungtr in SciPy; it is done as LAPACK does it, with ungqr."""

    def hetrd(self, buf, d, e, tau, info):
        c, trd, _, _ = _NAMES[buf.dtype]
        F = buf.numpy().T                               # column-major view of the same memory
        a, d_, e_, tau_, inf = getattr(LAPACK, c + trd)(F, lower=1, overwrite_a=1)
        if not np.shares_memory(a, F):
            F[...] = a
        m = F.shape[0]
        d.copy_(torch.from_numpy(np.asarray(d_)))
        if m > 1:
            e[:m - 1].copy_(torch.from_numpy(np.asarray(e_)[:m - 1]))
            tau[:m - 1].copy_(torch.from_numpy(np.asarray(tau_)[:m - 1]))
        info.fill_(int(inf))
        return None

    def ungtr(self, buf, tau, info):
        c, _, _, gqr = _NAMES[buf.dtype]
        F = buf.numpy().T
        m = F.shape[0]
        # uplo = "L": H = diag(1, ungqr(A[1:, :m-1], tau)) (LAPACK ?ungtr)
        q = None
        if m > 1:
            q, _, inf = getattr(LAPACK, c + gqr)(np.array(F[1:, :m - 1]), tau[:m - 1].numpy())
            info.fill_(int(inf))
        F[...] = 0
        F[0, 0] = 1
        if q is not None:
            F[1:, 1:] = q
        return None


def _backend(dev):
    if dev.type == "cuda":
        return _CusolverBackend(dev)
    if dev.type == "cpu":
        return _LapackBackend()
    raise RuntimeError(f"eigh_lean: device {dev} is not supported (CUDA or CPU only).")


# --------------------------------------------------------------------------- #
# Host side
# --------------------------------------------------------------------------- #
def _host_available():
    """Available host memory in bytes (None if unknown); the detection of fbss_new.py
    (Linux incl. memory limits, Windows, macOS) if it is available."""
    try:
        from fbss_new import available_memory
        return available_memory()
    except ImportError:
        pass
    try:
        import psutil
        return psutil.virtual_memory().available
    except ImportError:
        pass
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _tridiagonal_eig(d, e, driver):
    """Eigenvalues (ascending) and eigenvectors (columns, Fortran order) of the real
    symmetric tridiagonal matrix (d, e), in double precision on the CPU."""
    m = d.size
    if m == 1:
        return d.astype(np.float64), np.ones((1, 1), order="F")
    if driver == "auto":
        avail = _host_available()
        driver = "stevd" if avail is None or avail > 2.5 * 8 * m * m else "stemr"
    if driver == "stevd":                               # divide and conquer: Z + m^2 workspace
        lam, Z, info = LAPACK.dstevd(d, e)
        if info != 0:
            raise np.linalg.LinAlgError(f"dstevd failed (info = {info})")
    elif driver == "stemr":                             # MRRR: Z + O(m) workspace
        lam, Z = SLA.eigh_tridiagonal(d, e, lapack_driver="stemr", check_finite=False)
    else:
        raise ValueError('tridiagonal must be "auto", "stevd" or "stemr".')
    return lam, Z


def _device_free(dev):
    """Free device memory including what PyTorch's allocator holds in its cache."""
    if dev.type != "cuda":
        avail = _host_available()
        return avail if avail is not None else 1 << 40
    free, _ = torch.cuda.mem_get_info(dev)
    return free + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)


# --------------------------------------------------------------------------- #
# The decomposition
# --------------------------------------------------------------------------- #
def eigh_lean_(B, tridiagonal="auto", z_placement="auto", panel_bytes=None, timings=None):
    """In-place eigendecomposition of the Hermitian (real symmetric) matrix in B.

    Like torch.linalg.eigh(B, UPLO="U"): only the upper triangle of B (in PyTorch's
    row-major indexing) is read. B is overwritten. Returns (lam, V): lam ascending
    (float64, on B's device), V a view of B's storage with B = V diag(lam) V^*.

    tridiagonal : "auto" (stevd if the host has room for two m x m double matrices,
                  else stemr), "stevd" (divide and conquer) or "stemr" (MRRR).
    z_placement : "auto", "device" (Z^T on the device: +m^2 real numbers) or
                  "stream" (Z^T streamed from host memory, once per panel).
    panel_bytes : size of the panel buffer (default: up to 1 GiB, at most 1/4 of
                  the free device memory).
    timings     : optional dict; the seconds of each phase are added to it.
    """
    if B.ndim != 2 or B.shape[0] != B.shape[1] or not B.is_contiguous():
        raise ValueError("B must be a square contiguous tensor.")
    if B.dtype not in _NAMES:
        raise TypeError(f"unsupported dtype {B.dtype}")
    dev, m = B.device, B.shape[0]
    rdt = _REAL[B.dtype]
    T = timings if timings is not None else {}
    be = _backend(dev)
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)

    # Memory layout: LAPACK reads B's memory column-major, i.e. it sees C = B^T. B's
    # upper triangle is C's lower triangle, and C = conj(B) for Hermitian B, whose
    # eigenvectors are conj(Q_B). Conjugating the result at the end gives Q_B.
    t0 = time.perf_counter()
    d = torch.empty(m, dtype=rdt, device=dev)
    e = torch.empty(max(1, m - 1), dtype=rdt, device=dev)
    tau = torch.empty(max(1, m - 1), dtype=B.dtype, device=dev)
    info = torch.zeros(2, dtype=torch.int32, device=dev)
    work = be.hetrd(B, d, e, tau, info[0:1])                       # step 1 (async on the GPU)
    d_h = d.double().cpu().numpy()                                 # waits for step 1
    e_h = e[:max(0, m - 1)].double().cpu().numpy()
    del work
    t1 = time.perf_counter()
    T["reduction"] = T.get("reduction", 0.0) + t1 - t0
    if int(info[0]) != 0:
        raise RuntimeError(f"eigh_lean: {_NAMES[B.dtype][1]} failed (info = {int(info[0])})")

    work = be.ungtr(B, tau, info[1:2])                             # step 3, async: overlaps step 2
    lam, Z = _tridiagonal_eig(d_h, e_h, tridiagonal)               # step 2 on the CPU
    del d_h, e_h
    t2 = time.perf_counter()
    T["tridiagonal_cpu"] = T.get("tridiagonal_cpu", 0.0) + t2 - t1
    if B.is_complex():
        B.conj_physical_()                                         # C -> conj(H) (still in B)
    sync()
    del work, tau, d, e
    if int(info[1]) != 0:
        raise RuntimeError(f"eigh_lean: {_NAMES[B.dtype][2]} failed (info = {int(info[1])})")
    t3 = time.perf_counter()
    T["form_H_wait"] = T.get("form_H_wait", 0.0) + t3 - t2

    # Step 4. In B's row-major indexing B = conj(H)^T; column panel P of B:
    #   B[:, P] <- Z^T B[:, P]   gives   B = (conj(H) Z)^T = conj(Q_C)^T = Q_B^T.
    # For complex B, Z^T (real) multiplies the real and imaginary parts: the panel is
    # viewed as a real m x 2b matrix (columns: re, im, re, im, ...).
    Zt_h = np.ascontiguousarray(Z.T, dtype=np.float32 if rdt == torch.float32 else np.float64)
    del Z
    zb = Zt_h.itemsize
    Br = torch.view_as_real(B).reshape(m, 2 * m) if B.is_complex() else B
    cols_per = 2 if B.is_complex() else 1                          # real columns per column of B
    free = _device_free(dev)
    if panel_bytes is None:
        panel_bytes = int(min(1024 * _MiB, max(16 * _MiB, free // 4)))
    on_dev = z_placement == "device" or (
        z_placement == "auto" and free > m * m * zb + panel_bytes + 256 * _MiB)
    if z_placement not in ("auto", "device", "stream"):
        raise ValueError('z_placement must be "auto", "device" or "stream".')
    b = max(1, min(m, panel_bytes // (m * zb * cols_per)))         # columns of B per panel
    tmp = torch.empty(m * b * cols_per, dtype=rdt, device=dev)
    if on_dev:
        Zt = torch.from_numpy(Zt_h).to(dev)
        del Zt_h
        for c0 in range(0, m, b):
            w = (min(m, c0 + b) - c0) * cols_per
            X = Br[:, c0 * cols_per:c0 * cols_per + w]            # strided view (row stride 2m or m)
            out = tmp[:m * w].view(m, w)
            torch.mm(Zt, X, out=out)
            X.copy_(out)
        del Zt
    else:
        # Z^T in pinned host memory (faster, asynchronous copies), in row blocks
        if dev.type == "cuda":
            try:
                Zp = torch.empty((m, m), dtype=rdt, pin_memory=True)
                Zp.numpy()[...] = Zt_h
                del Zt_h
            except RuntimeError:                                   # pinning failed: pageable memory
                Zp = torch.from_numpy(Zt_h)
        else:
            Zp = torch.from_numpy(Zt_h)
        rb = max(1, min(m, (256 * _MiB) // (m * zb)))              # rows of Z^T per copy
        stage = torch.empty((rb, m), dtype=rdt, device=dev)
        for c0 in range(0, m, b):
            w = (min(m, c0 + b) - c0) * cols_per
            X = Br[:, c0 * cols_per:c0 * cols_per + w]
            out = tmp[:m * w].view(m, w)
            for r0 in range(0, m, rb):
                r1 = min(m, r0 + rb)
                s = stage[:r1 - r0]
                s.copy_(Zp[r0:r1], non_blocking=True)
                torch.mm(s, X, out=out[r0:r1])
            X.copy_(out)
        del stage, Zp
    del tmp
    # Now B = (conj(H) Z)^T = conj(H Z)^T = conj(Q_C)^T = Q_B^T, since Q_C = conj(Q_B).
    sync()
    t4 = time.perf_counter()
    T["back_transformation"] = T.get("back_transformation", 0.0) + t4 - t3
    T["z_on_device"] = on_dev
    return torch.from_numpy(np.ascontiguousarray(lam)).to(dev), B.T


# --------------------------------------------------------------------------- #
# Workspace sizes
# --------------------------------------------------------------------------- #
def workspace_report(m, dtype=torch.complex64, device="cuda"):
    """cuSOLVER workspace (in m x m matrices of `dtype`) of the reduction (hetrd),
    of forming H (ungtr) and, for comparison, of heevd (what eigh uses), for an
    m x m matrix. Allocates only small dummy arrays (the sizes are queried)."""
    dev = torch.device(device)
    be = _CusolverBackend(dev)
    dummy = torch.empty(4, dtype=dtype, device=dev)
    rdummy = torch.empty(4, dtype=_REAL[dtype], device=dev)

    class _Fake:                                       # what the queries need: shape, dtype, pointer
        def __init__(self, t, n):
            self.t, self.shape, self.dtype = t, (n, n), t.dtype
        def data_ptr(self):
            return self.t.data_ptr()
        def is_complex(self):
            return self.t.is_complex()

    A = _Fake(dummy, m)
    mm = float(m) * m
    return dict(m=m, dtype=str(dtype),
                hetrd=be.trd_lwork(A, rdummy, rdummy, dummy) / mm,
                ungtr=be.gtr_lwork(A, dummy) / mm,
                heevd=be.heevd_lwork(A, rdummy) / mm)


# --------------------------------------------------------------------------- #
# fbss_gpu integration
# --------------------------------------------------------------------------- #
_ORIG = {}
LEAN_OPTIONS = dict(tridiagonal="auto", z_placement="auto", panel_bytes=None)
STATS = dict(calls=0, fallbacks=0, timings={})


def _full_eigh_lean(Ahost, p, dev, on_device):
    """Drop-in for fbss_gpu._full_eigh: eigenvalues (device, ascending) and conj(Q)."""
    orig = _ORIG["full_eigh"]
    if not on_device or dev.type not in ("cuda", "cpu"):
        return orig(Ahost, p, dev, on_device)
    m = Ahost.shape[0]
    buf = None
    try:
        # Exactly as fbss_gpu._full_eigh: Ahost is Fortran-ordered with A in its lower
        # triangle; read C-ordered, the same memory is A^T = conj(A), with A's lower
        # triangle as its upper triangle. Its eigenvectors are conj(Q).
        X = Ahost.T
        buf = torch.empty((m, m), dtype=p.work, device=dev)
        step = max(1, (128 * _MiB) // (16 * m))
        for i0 in range(0, m, step):
            buf[i0:i0 + step] = torch.from_numpy(X[i0:i0 + step]).to(p.work).to(dev)
        lam, Qc = eigh_lean_(buf, timings=STATS["timings"], **LEAN_OPTIONS)
        STATS["calls"] += 1
        return lam, Qc
    except torch.cuda.OutOfMemoryError:
        del buf
        torch.cuda.empty_cache()
        STATS["fallbacks"] += 1
        warnings.warn("eigh_lean: out of device memory; this eigendecomposition runs on the CPU.")
        return orig(Ahost, p, dev, False)


def install(G, memory_factor=1.3, **options):
    """Make fbss_gpu (the imported module G) use eigh_lean for its full
    eigendecompositions. memory_factor: m x m matrices the memory plan reserves for
    the decomposition (the matrix + workspace + panel; Z^T goes to the device only
    if there is room, otherwise it is streamed). options: see LEAN_OPTIONS."""
    if "full_eigh" not in _ORIG:
        _ORIG["full_eigh"] = G._full_eigh
        _ORIG["factor"] = G._FBSS_DEFAULTS["eigh_memory_factor"]
    G._full_eigh = _full_eigh_lean
    G._FBSS_DEFAULTS["eigh_memory_factor"] = memory_factor
    LEAN_OPTIONS.update(options)


def uninstall(G):
    if "full_eigh" in _ORIG:
        G._full_eigh = _ORIG.pop("full_eigh")
        G._FBSS_DEFAULTS["eigh_memory_factor"] = _ORIG.pop("factor")
