"""
run_experiments.py - numerical experiments of the FBSS paper: BSS (Algorithm 1) versus
FBSS (Algorithm 2) on the GPU, for Gaussian frames and Fourier frames with
hyperbolic-cross frequencies. Runs unattended for days and survives failures.

Usage (in the folder with fbss_gpu.py, fbss_new.py, fbss_tridiag.py, eigh_lean.py,
fbss_frames.py, make_report.py; inside screen):

    python run_experiments.py --quick        # test of the whole chain, about 10 minutes
    python make_report.py results_quick      # tables and plots of the test
    python run_experiments.py                # the real experiments (results in results/)
    python run_experiments.py --status       # progress (from another terminal)
    python run_experiments.py --list         # the plan, without running anything
    python make_report.py results            # tables and plots, any time, also partial

Starting the same command again continues where it stopped: finished runs are not
repeated (failed ones neither, unless --retry-failed is given).

------------------------------------------------------------------------------
Design
------------------------------------------------------------------------------
Frames (see fbss_frames.py), all given as functions, generated on the GPU:
    G  real Gaussian frame, n vectors in R^m
    H  Fourier frame, frequencies H_R^d, n uniform random nodes in [0, 1)^d
Variants:
    P  Parseval preconditioning: fbss_parseval_gpu_func and, as reference, BSS on the
       same whitened frame (bss_parseval_gpu_func below); sigma = 2
    S  plain (no preconditioning): fbss_gpu_func and bss_gpu_func; sigma = 3.5. Only
       if a frame has kappa(b/a) >= 3.5, sigma = kappa + 0.5 is used (recorded).
Precision "mixed" for both algorithms, default candidate order and shifts
(shift="variable"); final check with all eigenvalues of A in double precision
(certify="eig"), which gives the final condition number. In "mixed", bss_gpu keeps A
on the device in single precision, FBSS on the host in double precision (review R3-15;
recorded as A_storage in every result). calibration_file=None: no run reads or writes
~/.cache/fbss_gpu/calibration.json, so one run cannot change the memory plan of later
runs (review R3-07).

Recorded for every run, besides times and condition numbers: the SHA-256 hashes of
fbss_gpu.py, fbss_new.py, fbss_tridiag.py, eigh_lean.py (and of the experiment files)
and the paths the modules were loaded from; the full MemoryPlan (decomposition mode and
its changes, recoveries, lowered values); all warnings with counts (e.g. Option A
falling back to the CPU, counted as lean_cpu_fallbacks); n_fallbacks; the candidates
tried per iteration (total, mean, maximum, histogram; counted by a wrapper around
fbss_new._CandidateOrder.commit, which changes nothing else).
The outcome of every successful run is stored as outcomes/<id>_i<instance>_<alg>.npz:
Support, SupportWeights, SkipsHistory, SelectionOrder, frame_seed (the SeedSequence
entropy of the frame) and meta (JSON). Saving can never fail a run; if it fails, the
reason is in outcome_error.

Unit of work: one algorithm on one random frame ("instance") of one setting. Every
unit runs in a worker process (a separately started Python program), several units of
the same frame share one worker. If a worker crashes (error, GPU memory, segfault,
hang), the operating system frees everything it held; this supervising program
records the failure and continues. Each finished unit is appended at once to
results/results.jsonl (one line per unit, written to disk immediately).

Timing: the time of a unit is that of the algorithm proper (frame bounds or Parseval
preconditioning + main loop, measured by fbss_gpu after waiting for the GPU), without
the final recomputation of A and the eigenvalue check. Each worker first runs a tiny
untimed problem (warm-up: library start-up, kernel compilation).

Instances: instance 0 of a setting runs all its algorithms; with T = their total time,
the setting gets 5 instances if T < 2 min, 3 if T < 30 min, otherwise 1. Every instance
is a new random frame (seed from the setting and the instance number); both algorithms
see the same frames. The order of the algorithms alternates between instances.

Failures and limits:
    - a unit running longer than --timeout-hours (default 20) is stopped ("timeout");
    - if an algorithm fails (instance 0) or times out at some m, it is not started at
      larger m of the same series (frame type, variant, n/m, d);
    - no unit is started whose predicted end (from the previous size of its series)
      is after --stop (default 2026-11-23 12:00), and running units are stopped then;
    - a worker that dies before starting its first unit is retried once.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BASE_SEED = 20261116
SIGMA = {"P": 2.0, "S": 3.5}
SMALL_RATIOS = {"P": [10, 20, 40, 80, 120], "S": [50, 100, 150, 200]}
MAIN_RATIO = {"P": 10, "S": 100}
ALGS = ("BSS", "FBSS")
FAILED = ("error", "crash", "timeout")
CODE_FILES = ("fbss_gpu.py", "fbss_new.py", "fbss_tridiag.py", "eigh_lean.py")
EXP_FILES = ("fbss_frames.py", "run_experiments.py")
PRECISION = "mixed"
# where A lives in "mixed" (review R3-15): bss_gpu keeps A on the device in single
# precision; FBSS keeps A on the host in double precision
A_STORAGE = {"BSS": "device, single precision", "FBSS": "host, double precision"}


def code_fingerprint():
    """SHA-256 of the four algorithm files (and of the experiment files), plus one
    combined hash of the four algorithm files ("code_sha256")."""
    import hashlib
    files = {}
    for f in CODE_FILES + EXP_FILES:
        q = HERE / f
        files[f] = hashlib.sha256(q.read_bytes()).hexdigest() if q.exists() else None
    combined = hashlib.sha256("".join(f"{f}:{files[f]};" for f in CODE_FILES).encode()).hexdigest()
    return dict(code_sha256=combined, code_files=files)


def _jsonable(x, depth=0):
    """A JSON-safe copy (NumPy numbers -> Python numbers, unknown objects -> str)."""
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            x = x.tolist()
    except ImportError:
        pass
    if depth > 6:
        return str(x)
    if isinstance(x, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        y = [_jsonable(v, depth + 1) for v in x[:500]]
        return y + ([f"... {len(x) - 500} more"] if len(x) > 500 else [])
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    return str(x)


# =========================================================================== #
# Plan
# =========================================================================== #
def _setting(phase, family, variant, ratio, algs, m=None, d=None, R=None):
    from fbss_frames import hyperbolic_cross_size
    if family == "H":
        m = hyperbolic_cross_size(d, R)
        sid = f"H-{variant}-d{d}-R{R}-m{m}-n{ratio * m}"
    else:
        sid = f"G-{variant}-m{m}-n{ratio * m}"
    return dict(id=sid, phase=phase, family=family, variant=variant, ratio=ratio, m=m,
                n=ratio * m, d=d, R=R, sigma=SIGMA[variant], algs=list(algs),
                series=f"{family}-{variant}-r{ratio}" + (f"-d{d}" if family == "H" else ""))


def full_plan():
    S = []
    both, fb = ALGS, ("FBSS",)
    # phase 1: small sizes, all n/m ratios (other d: main ratio only)
    for v in "PS":
        for r in SMALL_RATIOS[v]:
            S += [_setting(1, "G", v, r, both, m=m) for m in (100, 200, 300, 400, 500, 600, 800, 1000)]
            S += [_setting(1, "H", v, r, both, d=3, R=R) for R in (8, 12, 16, 20, 24, 28, 30)]
        S += [_setting(1, "H", v, MAIN_RATIO[v], both, d=d, R=R) for d, R in ((2, 64), (4, 16), (5, 12), (6, 10))]
    # phase 2: medium sizes, BSS and FBSS
    for v in "PS":
        r = MAIN_RATIO[v]
        S += [_setting(2, "G", v, r, both, m=m) for m in (1500, 2000, 3000, 4000)]
        S += [_setting(2, "H", v, r, both, d=3, R=R) for R in (40, 48, 64, 72)]
        S += [_setting(2, "H", v, r, both, d=d, R=R) for d, R in ((2, 128), (4, 32), (5, 24))]
    # phase 3: large sizes, FBSS only, Parseval
    S += [_setting(3, "G", "P", 10, fb, m=m) for m in (8000, 12000, 16000)]
    S += [_setting(3, "H", "P", 10, fb, d=3, R=R) for R in (128, 153, 188)]
    S += [_setting(3, "H", "P", 10, fb, d=d, R=R) for d, R in ((2, 512), (4, 64), (6, 32))]
    # phase 4: large sizes, FBSS only, plain
    S += [_setting(4, "G", "S", 100, fb, m=m) for m in (6000, 8000, 12000, 16000)]
    S += [_setting(4, "H", "S", 100, fb, d=3, R=R) for R in (96, 128, 153, 188)]
    S += [_setting(4, "H", "S", 100, fb, d=d, R=R) for d, R in ((2, 512), (4, 64), (6, 32))]
    # phase 5 (optional): BSS and FBSS at m ~ 6000, Parseval
    S += [_setting(5, "G", "P", 10, both, m=6000), _setting(5, "H", "P", 10, both, d=3, R=96)]
    return _ordered(S)


def quick_plan():
    """Tiny version of every phase, to test the whole chain on the GPU machine."""
    S = []
    both, fb = ALGS, ("FBSS",)
    for v in "PS":
        for r in SMALL_RATIOS[v][:2]:
            S += [_setting(1, "G", v, r, both, m=m) for m in (40, 80)]
            S += [_setting(1, "H", v, r, both, d=3, R=R) for R in (5, 7)]
        S += [_setting(1, "H", v, MAIN_RATIO[v], both, d=2, R=12)]
        S += [_setting(2, "G", v, MAIN_RATIO[v], both, m=150)]
        S += [_setting(2, "H", v, MAIN_RATIO[v], both, d=3, R=10)]
    S += [_setting(3, "G", "P", 10, fb, m=300), _setting(3, "H", "P", 10, fb, d=3, R=14)]
    S += [_setting(4, "G", "S", 100, fb, m=300), _setting(4, "H", "S", 100, fb, d=3, R=14)]
    S += [_setting(5, "G", "P", 10, both, m=200)]
    return _ordered(S)


def _ordered(S):
    """Phase by phase; within a phase by size, so partial results are balanced."""
    key = {"G": 0, "H": 1}
    return sorted(S, key=lambda s: (s["phase"], s["m"], key[s["family"]], s["variant"], s["ratio"], s["d"] or 0))


def n_instances(T):
    """Number of random frames of a setting, from the total time T (seconds) of instance 0."""
    return 5 if T < 120 else 3 if T < 1800 else 1


# =========================================================================== #
# Results file
# =========================================================================== #
class Results:
    def __init__(self, path):
        self.path = Path(path)
        self.recs = {}
        if self.path.exists():
            with open(self.path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:          # a line cut off by a crash
                        continue
                    self.recs[(r["id"], r["instance"], r["alg"])] = r

    def get(self, sid, inst, alg):
        return self.recs.get((sid, inst, alg))

    def add(self, rec):
        line = json.dumps(rec, default=_json_default)
        with open(self.path, "a") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.recs[(rec["id"], rec["instance"], rec["alg"])] = rec

    def drop_failed(self):
        self.recs = {k: r for k, r in self.recs.items() if r.get("status") == "ok"}


def _json_default(x):
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
    except ImportError:
        pass
    return str(x)


def _read_events(path):
    ev = []
    if Path(path).exists():
        with open(path) as f:
            for line in f:
                try:
                    ev.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return ev


def _emit(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, default=_json_default) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _now():
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# =========================================================================== #
# Driver (the supervising program)
# =========================================================================== #
class Driver:
    def __init__(self, args, plan, outdir):
        self.args, self.plan, self.out = args, plan, Path(outdir)
        for sub in ("partial", "logs"):
            (self.out / sub).mkdir(parents=True, exist_ok=True)
        self.res = Results(self.out / "results.jsonl")
        if args.retry_failed:
            self.res.drop_failed()
        self.stop = (_dt.datetime.strptime(args.stop, "%Y-%m-%d %H:%M").timestamp()
                     if args.stop else math.inf)
        self.timeout = args.timeout_hours * 3600.0
        self.stopped = False
        self.by_id = {s["id"]: s for s in plan}

    def log(self, msg):
        line = f"[{_now()}] {msg}"
        print(line, flush=True)
        with open(self.out / "driver.log", "a") as f:
            f.write(line + "\n")

    def status(self, **kw):
        kw["updated"] = _now()
        tmp = self.out / "status.json.tmp"
        tmp.write_text(json.dumps(kw, default=_json_default, indent=1))
        tmp.replace(self.out / "status.json")

    # ---- decisions ------------------------------------------------------- #
    def _ok_time(self, sid, inst, alg):
        r = self.res.get(sid, inst, alg)
        return r["time"] if r and r.get("status") == "ok" else None

    def instances(self, s):
        T = sum(t for a in s["algs"] if (t := self._ok_time(s["id"], 0, a)) is not None)
        return n_instances(T)

    def blocked(self, s, alg, inst):
        """Reason not to start this unit, or None."""
        r0 = self.res.get(s["id"], 0, alg)
        if inst > 0 and r0 and r0.get("status") in FAILED:
            return f"failed ({r0['status']}) on instance 0"
        best = None                                     # largest smaller m of the series
        for (sid, i, a), r in self.res.recs.items():
            o = self.by_id.get(sid)
            if o is None or a != alg or o["series"] != s["series"] or o["m"] >= s["m"]:
                continue
            st = r.get("status")
            if st == "timeout" or (i == 0 and st in FAILED):
                return f"{alg} failed ({st}) at the smaller size {sid}"
            if st == "ok" and (best is None or o["m"] > best[0]):
                best = (o["m"], r["time"])
        # predicted duration: instance 0 of the same setting, or the next smaller size
        t0 = self._ok_time(s["id"], 0, alg) if inst > 0 else None
        if t0 is not None:
            pred = t0
        elif best is not None:
            pred = best[1] * (s["m"] / best[0]) ** (4.0 if alg == "BSS" else 3.5)
        else:
            pred = None
        if pred is not None and time.time() + pred > self.stop:
            return f"predicted {pred / 3600:.1f} h would end after the stop time"
        if pred is not None and pred > self.timeout:
            return f"predicted {pred / 3600:.1f} h exceeds the time limit"
        return None

    # ---- main loop ------------------------------------------------------- #
    def run(self):
        fp = code_fingerprint()
        self.log(f"start: {len(self.plan)} settings, results in {self.out}, stop "
                 f"{self.args.stop or 'none'}, limit per unit {self.args.timeout_hours} h")
        self.log(f"code version {fp['code_sha256'][:16]} " +
                 ", ".join(f"{f} {h[:12] if h else 'MISSING'}" for f, h in fp["code_files"].items()))
        for s in self.plan:
            inst = 0
            while not self.stopped:
                if inst > 0 and inst >= self.instances(s):
                    break
                algs = s["algs"] if inst % 2 == 0 else s["algs"][::-1]
                todo = []
                for a in algs:
                    if self.res.get(s["id"], inst, a) is not None:
                        continue
                    why = self.blocked(s, a, inst)
                    if why:
                        self.log(f"skip {s['id']} #{inst} {a}: {why}")
                    else:
                        todo.append(a)
                if todo:
                    self.run_group(s, inst, todo)
                inst += 1
            if self.stopped or time.time() >= self.stop:
                self.stopped = True
                self.log("stop time reached; no further runs")
                break
        self.status(running=None, finished=True)
        self.log("driver finished")

    def run_group(self, s, inst, algs):
        """Run the units (s, inst, alg) for alg in algs in worker processes."""
        partial = self.out / "partial" / f"{s['id']}_i{inst}.jsonl"
        logf = self.out / "logs" / f"{s['id']}_i{inst}.log"
        self._harvest(s, inst, algs, partial, {})       # from an interrupted earlier driver
        remaining = [a for a in algs if self.res.get(s["id"], inst, a) is None]
        idle_launches = 0
        while remaining and not self.stopped:
            if partial.exists():
                partial.unlink()
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(s),
                   "--instance", str(inst), "--algs", ",".join(remaining), "--partial", str(partial)]
            if self.args.device:
                cmd += ["--device", self.args.device]
            self.log(f"run {s['id']} #{inst} {'+'.join(remaining)}")
            with open(logf, "a") as lf:
                lf.write(f"\n===== {_now()} {' '.join(cmd[2:4])} =====\n")
                lf.flush()
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(HERE),
                                        start_new_session=True)
                killed = self._monitor(proc, s, inst, partial)
            started = self._harvest(s, inst, remaining, partial, killed, proc.returncode, logf)
            remaining = [a for a in remaining if self.res.get(s["id"], inst, a) is None]
            idle_launches = 0 if started else idle_launches + 1
            if remaining and idle_launches >= 2:
                for a in remaining:
                    self._record(s, inst, a, "crash", f"worker died twice before starting "
                                 f"(exit code {proc.returncode}), see {logf.name}")
                remaining = []

    def _monitor(self, proc, s, inst, partial):
        """Wait for the worker; stop it at the time limit or at the stop time.
        Returns {alg: reason} for a unit that was stopped."""
        killed = {}
        while proc.poll() is None:
            time.sleep(self.args.poll)
            cur = None
            for e in _read_events(partial):
                if e.get("event") == "start":
                    cur = e
                elif e.get("event") == "done" and cur and e.get("alg") == cur["alg"]:
                    cur = None
            self.status(running=dict(id=s["id"], instance=inst, alg=cur and cur["alg"],
                                     since=cur and cur["clock"], pid=proc.pid))
            reason = None
            if time.time() >= self.stop:
                reason, self.stopped = "deadline", True
            elif cur and time.time() - cur["t"] > self.timeout:
                reason = "timeout"
            if reason:
                self.log(f"stopping {s['id']} #{inst} {cur and cur['alg']}: {reason}")
                _kill(proc)
                if cur:
                    killed[cur["alg"]] = reason
        return killed

    def _harvest(self, s, inst, algs, partial, killed, returncode=None, logf=None):
        """Record the units of a worker run; returns True if any unit was started."""
        started = False
        done = {}
        for e in _read_events(partial):
            if e.get("event") == "start":
                started = True
                done.setdefault(e["alg"], None)
            elif e.get("event") == "done":
                done[e["alg"]] = e
        for a in algs:
            if a not in done or self.res.get(s["id"], inst, a) is not None:
                continue
            e = done[a]
            if e is not None:
                rec = {k: v for k, v in e.items() if k != "event"}
                self.res.add(rec)
                msg = (f"{rec['time']:.1f} s, cond {rec.get('cond_start', 0):.3f} -> "
                       f"{rec.get('cond_final') or float('nan'):.3f}, certificate {rec.get('cert_ok')}"
                       if rec["status"] == "ok" else rec.get("error", "")[:300])
                self.log(f"  {s['id']} #{inst} {a}: {rec['status']} {msg}")
            elif returncode is not None:
                reason = killed.get(a, "crash")
                tail = _tail(logf) if logf else ""
                self._record(s, inst, a, reason, f"exit code {returncode}; log: {tail}")
        return started

    def _record(self, s, inst, alg, status, error):
        rec = _base_record(s, inst, alg)
        rec.update(status=status, error=error, end=_now())
        self.res.add(rec)
        self.log(f"  {s['id']} #{inst} {alg}: {status} {error[:300]}")


def _kill(proc):
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=60)
    except Exception:
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
            proc.wait(timeout=60)
        except Exception:
            pass


def _tail(path, n=600):
    try:
        return Path(path).read_text(errors="replace")[-n:].replace("\n", " | ")
    except OSError:
        return ""


def _base_record(s, inst, alg):
    rec = {k: s[k] for k in ("id", "phase", "family", "variant", "ratio", "m", "n", "d", "R", "series")}
    rec.update(instance=inst, alg=alg, sigma_requested=s["sigma"], host=socket.gethostname())
    return rec


# =========================================================================== #
# Worker (runs in its own process)
# =========================================================================== #
def frame_seed(s, inst):
    import numpy as np
    return np.random.SeedSequence([BASE_SEED, zlib.crc32(s["id"].encode()), inst])


def make_frame(s, inst, dev, seed=None):
    from fbss_frames import GaussianFrame, HyperbolicCrossFrame
    ss = frame_seed(s, inst) if seed is None else seed
    if s["family"] == "G":
        return GaussianFrame(s["m"], s["n"], ss.generate_state(2), dev)
    return HyperbolicCrossFrame(s["d"], s["R"], s["n"], ss, dev)


def bss_parseval_gpu_func(Frame, FrameSize, oversampling, vectorized=True, device=None,
                          precision="mixed", certify="auto", **kwargs):
    """BSS (Algorithm 1) on the whitened frame q_j = L^{-1} v_j: the reference for
    fbss_gpu.fbss_parseval_gpu_func. A copy of fbss_gpu._parseval (bounds_method
    "pass") with the BSS engine instead of the FBSS engine; the returned A is that of
    the original vectors, checked against the original frame bounds."""
    import numpy as np  # noqa: F401
    import scipy.linalg as SLA
    import torch
    import fbss_gpu as G
    dev = G._device(device)
    src = G._FrameSource(Frame, FrameSize, dev, vectorized)
    p = G._Precision(precision, src.is_complex)
    src.set_precision(p)
    t0 = time.perf_counter()
    with torch.inference_mode():
        rho = G._frame_operator(src)
        a, b = G._extreme_eigs(rho)
        L = None
        if isinstance(rho, torch.Tensor):
            try:
                L = torch.linalg.cholesky(rho)
            except RuntimeError as err:
                if not G._oom(err):
                    raise
                torch.cuda.empty_cache()
                rho = rho.cpu().numpy()
        if L is None:
            L = torch.from_numpy(SLA.cholesky(rho, lower=True, check_finite=False)).to(dev, p.work)
        del rho
    wsrc = G._WhitenedSource(src, L)
    opts = G._split_opts(kwargs, G._FBSS_DEFAULTS)
    if kwargs:
        raise TypeError(f"unknown arguments: {', '.join(kwargs)}")
    t_bounds = time.perf_counter() - t0
    res = G._bss_engine(wsrc, oversampling, FrameBound_L=1.0, FrameBound_U=1.0, bounds_state=None, **opts)
    G._sync(dev)
    res.Timings["bounds"] = t_bounds
    res.Timings["run"] = time.perf_counter() - t0 - t_bounds
    res.FrameBound_L, res.FrameBound_U = a, b
    res = G._finalize(res, src, a, b, opts["Stability"], certify, False, src.FrameSize)
    res.Timings["total"] = time.perf_counter() - t0
    return res


def _call(alg, variant, frame, n, sigma, dev, certify="eig"):
    import fbss_gpu as G
    # calibration_file=None: every run plans its memory from the fixed default factors
    # and does not read or write ~/.cache/fbss_gpu/calibration.json, so a bad
    # measurement in one run cannot change later runs (review R3-07)
    kw = dict(device=dev, precision=PRECISION, certify=certify, calibration_file=None)
    if variant == "P":
        f = G.fbss_parseval_gpu_func if alg == "FBSS" else bss_parseval_gpu_func
    else:
        f = G.fbss_gpu_func if alg == "FBSS" else G.bss_gpu_func
    return f(frame, n, sigma, **kw)


def _other_gpu_processes():
    """Other programs on the GPU (nvidia-smi), to spot disturbed timings."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return None
    me = str(os.getpid())
    return [l.strip() for l in out.splitlines() if l.strip() and not l.strip().startswith(me + ",")]


def _warmup(s, algs, dev):
    """Tiny untimed runs of the same kind, so that start-up costs are not timed."""
    import numpy as np
    tiny = dict(s, m=12, n=12 * (10 if s["variant"] == "P" else 50), d=2, R=6)
    if s["family"] == "H":
        from fbss_frames import hyperbolic_cross_size
        tiny["m"] = hyperbolic_cross_size(2, 6)
        tiny["n"] = tiny["m"] * (10 if s["variant"] == "P" else 50)
    frame = make_frame(tiny, 0, dev, seed=np.random.SeedSequence(1))
    for a in algs:
        try:
            _call(a, s["variant"], frame, tiny["n"], 2.0 if s["variant"] == "P" else 4.5, dev)
        except Exception as err:                       # never fatal; noted in the log
            print(f"warm-up {a} failed: {err!r}", flush=True)


class _CandidateCounter:
    """Counts the candidates tried per iteration. fbss_gpu does not report them; both
    engines call fbss_new._CandidateOrder.commit(k, ...) once per iteration with k =
    number of candidates tried. The wrapper only counts; it changes nothing else."""

    def __init__(self):
        import fbss_new as C
        self.reset()
        orig = C._CandidateOrder.commit
        counter = self

        def commit(order, k, scores, j):
            k = int(k)
            counter.iterations += 1
            counter.tried += k
            counter.max = max(counter.max, k)
            b = max(0, k - 1).bit_length()           # buckets 1, 2, 3-4, 5-8, 9-16, ...
            counter.hist[b] = counter.hist.get(b, 0) + 1
            return orig(order, k, scores, j)
        C._CandidateOrder.commit = commit

    def reset(self):
        self.iterations, self.tried, self.max, self.hist = 0, 0, 0, {}

    def summary(self):
        labels = {b: (f"{2 ** (b - 1) + 1}-{2 ** b}" if b > 1 else str(b + 1)) for b in self.hist}
        return dict(iterations=self.iterations, tried=self.tried, max=self.max,
                    mean=self.tried / self.iterations if self.iterations else None,
                    histogram={labels[b]: c for b, c in sorted(self.hist.items())})


def _save_outcome(path, res, s, inst, alg, meta):
    """Store the outcome of a run as <run id>.npz: Support, SupportWeights, SkipsHistory,
    SelectionOrder, plus the frame seed and run data (meta, as JSON). Written to a
    temporary file first and then renamed, so an existing file is always complete.
    Never raises: returns (file name, None) or (None, error text)."""
    import numpy as np
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        sw = res.SupportWeights if res.SupportWeights is not None else res.Weights[res.Support]
        with open(tmp, "wb") as f:
            np.savez_compressed(
                f, Support=np.asarray(res.Support, dtype=np.int64),
                SupportWeights=np.asarray(sw, dtype=np.float64),
                SkipsHistory=np.asarray(res.SkipsHistory or [], dtype=np.int64),
                SelectionOrder=np.asarray(res.SelectionOrder or [], dtype=np.int64),
                frame_seed=np.asarray([BASE_SEED, zlib.crc32(s["id"].encode()), inst], dtype=np.int64),
                meta=np.array(json.dumps(meta, default=_json_default)))
        os.replace(tmp, path)
        return path.name, None
    except Exception as err:                       # saving must never fail the run
        return None, repr(err)[:500]


def _summarize_warnings(wlist):
    from collections import Counter
    c = Counter((w.category.__name__, str(w.message)[:400]) for w in wlist)
    return [dict(category=k[0], message=k[1], count=n) for k, n in c.most_common(50)]


def _run_unit(s, inst, alg, dev, counter, outcome_dir):
    import torch
    import fbss_gpu as G
    import fbss_new as C
    frame = make_frame(s, inst, dev)
    other = _other_gpu_processes()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    import warnings
    sigma, fallback = s["sigma"], None
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        counter.reset()
        t0 = time.perf_counter()
        try:
            res = _call(alg, s["variant"], frame, s["n"], sigma, dev)
        except ValueError as err:
            if s["variant"] != "S" or "min_OS" not in str(err):
                raise
            src = G._FrameSource(frame, s["n"], dev, True)
            src.set_precision(G._Precision(PRECISION, src.is_complex))
            a, b = G._exact_bounds_device(src)
            kappa = C.min_oversampling(b / a)
            sigma = kappa + 0.5
            fallback = f"kappa = {kappa:.4f} >= {s['sigma']}; sigma = kappa + 0.5"
            print(f"sigma fallback: {fallback}", flush=True)
            counter.reset()
            t0 = time.perf_counter()
            res = _call(alg, s["variant"], frame, s["n"], sigma, dev)
        wall = time.perf_counter() - t0
    for w in wlist:                                   # also into the worker log
        print(f"warning: {w.category.__name__}: {w.message}", flush=True)
    warn = _summarize_warnings(wlist)
    T, cert = res.Timings, res.Certificate or {}
    a, b = float(res.FrameBound_L), float(res.FrameBound_U)
    plan = res.MemoryPlan if isinstance(res.MemoryPlan, dict) else {}
    out = dict(
        time=T["bounds"] + T["run"], t_bounds=T["bounds"], t_run=T["run"],
        t_final_A=T.get("final_A"), t_certify=T.get("certify"), t_wall=wall,
        a=a, b=b, cond_start=b / a, kappa=C.min_oversampling(b / a),
        sigma=float(res.oversampling), sigma_used=sigma, sigma_fallback=fallback,
        gamma=float(res.gamma), max_vectors=int(res.MaxVectors), support=int(res.Support.size),
        cond_final=cert.get("cond"), eig_min=cert.get("eig_min"), eig_max=cert.get("eig_max"),
        cert_ok=cert.get("ok"), cert_lower_ok=cert.get("lower_ok"), cert_upper_ok=cert.get("upper_ok"),
        cert_support_ok=cert.get("support_ok"), cert_upper=cert.get("upper"),
        n_eigh=res.n_eigh, n_svd=res.n_svd, n_fallbacks=res.n_fallbacks,
        early_epoch_ends=getattr(res, "EarlyEpochEnds", None),
        n_epochs=len(res.SkipsHistory or []), deflation=_jsonable(getattr(res, "Deflation", None)),
        precision=getattr(res, "Precision", PRECISION), A_storage=A_STORAGE[alg],
        candidates=counter.summary(),
        warnings=warn, n_warnings=sum(w["count"] for w in warn),
        lean_cpu_fallbacks=sum(w["count"] for w in warn if "eigh_lean: out of device memory" in w["message"]),
        memory_plan=_jsonable(plan),
        recoveries=len(plan.get("recoveries") or []), eigh_on=plan.get("eigh_on"),
        timings={k: float(v) for k, v in T.items()},
        other_gpu_processes=other)
    if dev.type == "cuda":
        out["peak_device_GiB"] = torch.cuda.max_memory_allocated(dev) / 2 ** 30
    meta = {k: s[k] for k in ("id", "family", "variant", "ratio", "m", "n", "d", "R")}
    meta.update(instance=inst, alg=alg, a=a, b=b, sigma=out["sigma"], precision=out["precision"],
                cond_final=out["cond_final"], eig_min=out["eig_min"], eig_max=out["eig_max"],
                frame_seed_note="numpy.random.SeedSequence(frame_seed); G: GaussianFrame(m, n, "
                                "seq.generate_state(2)), H: HyperbolicCrossFrame(d, R, n, seq)")
    meta.update(code_fingerprint())
    out["outcome_file"], out["outcome_error"] = _save_outcome(
        Path(outcome_dir) / f"{s['id']}_i{inst}_{alg}.npz", res, s, inst, alg, meta)
    if out["outcome_error"]:
        print(f"outcome not saved: {out['outcome_error']}", flush=True)
    del res
    return out


def _injected_fault(s, inst, alg):
    """For testing the failure handling only: FBSS_EXP_FAULT="<crash|hang|error>:<id>:<alg>"
    makes instance 0 of that unit fail in that way. Without the variable: nothing."""
    fault = os.environ.get("FBSS_EXP_FAULT")
    if not fault:
        return
    kind, fid, falg = fault.split(":")
    if fid == s["id"] and falg == alg and inst == 0:
        if kind == "crash":
            os._exit(3)
        if kind == "hang":
            time.sleep(10 ** 6)
        raise RuntimeError("injected test error")


def worker(args):
    import gc
    import warnings
    import torch
    import fbss_gpu as G
    s = json.loads(args.worker)
    inst, algs, partial = args.instance, args.algs.split(","), args.partial
    dev = G._device(args.device)
    warnings.simplefilter("default")
    import importlib.util
    info = dict(pid=os.getpid(), host=socket.gethostname(), torch=torch.__version__, device=str(dev))
    info.update(code_fingerprint())
    info["module_files"] = {f: getattr(importlib.util.find_spec(f[:-3]), "origin", None) for f in CODE_FILES}
    counter = _CandidateCounter()
    if dev.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(dev)
    print(f"worker {json.dumps(info)}", flush=True)
    _warmup(s, algs, dev)
    for alg in algs:
        _emit(partial, dict(event="start", alg=alg, t=time.time(), clock=_now()))
        rec = _base_record(s, inst, alg)
        rec.update(info, start=_now())
        try:
            _injected_fault(s, inst, alg)
            rec.update(_run_unit(s, inst, alg, dev, counter, Path(partial).parent.parent / "outcomes"))
            rec["status"] = "ok"
        except Exception as err:
            rec.update(status="error", error=repr(err)[:2000], traceback=traceback.format_exc()[-4000:])
            print(traceback.format_exc(), flush=True)
        rec["end"] = _now()
        _emit(partial, dict(event="done", **rec))
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()


# =========================================================================== #
# Status and plan listing
# =========================================================================== #
def show_status(plan, outdir):
    out = Path(outdir)
    res = Results(out / "results.jsonl")
    print(f"results: {out / 'results.jsonl'} ({len(res.recs)} units)")
    by_phase = {}
    for s in plan:
        ph = by_phase.setdefault(s["phase"], dict(settings=0, started=0, ok=0, failed=0))
        ph["settings"] += 1
        recs = [r for (sid, _, _), r in res.recs.items() if sid == s["id"]]
        ph["started"] += bool(recs)
        ph["ok"] += sum(r["status"] == "ok" for r in recs)
        ph["failed"] += sum(r["status"] != "ok" for r in recs)
    for ph, c in sorted(by_phase.items()):
        print(f"  phase {ph}: {c['started']:3d}/{c['settings']:3d} settings started, "
              f"{c['ok']} units ok, {c['failed']} failed")
    bad = [r for r in res.recs.values() if r["status"] != "ok"]
    if bad:
        print("failed units:")
        for r in bad[-15:]:
            print(f"  {r['id']} #{r['instance']} {r['alg']}: {r['status']} {str(r.get('error', ''))[:150]}")
    cert = [r for r in res.recs.values() if r["status"] == "ok" and r.get("cert_ok") is False]
    if cert:
        print(f"certificate failed in {len(cert)} units, e.g. {cert[0]['id']} #{cert[0]['instance']} {cert[0]['alg']}")
    st = out / "status.json"
    if st.exists():
        print("status:", st.read_text())
    log = out / "driver.log"
    if log.exists():
        print("last log lines:")
        print("".join(log.read_text().splitlines(keepends=True)[-8:]), end="")


def list_plan(plan):
    for s in plan:
        print(f"phase {s['phase']}  {s['id']:34s} sigma {s['sigma']}  {'+'.join(s['algs'])}")
    print(f"{len(plan)} settings")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="tiny test plan (results_quick/)")
    ap.add_argument("--out", default=None, help="results folder (default results/ or results_quick/)")
    ap.add_argument("--stop", default=None, help='no runs after this local time, "YYYY-MM-DD HH:MM" '
                    '(default 2026-11-23 12:00 for the real plan)')
    ap.add_argument("--timeout-hours", type=float, default=None, help="limit per unit (default 20; quick: 0.25)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--retry-failed", action="store_true", help="run failed units again")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--poll", type=float, default=2.0, help=argparse.SUPPRESS)
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--instance", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--algs", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--partial", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args)
    plan = quick_plan() if args.quick else full_plan()
    outdir = args.out or (HERE / ("results_quick" if args.quick else "results"))
    if args.list:
        return list_plan(plan)
    if args.status:
        return show_status(plan, outdir)
    if args.stop is None and not args.quick:
        args.stop = "2026-11-23 12:00"
    if args.timeout_hours is None:
        args.timeout_hours = 0.25 if args.quick else 20.0
    Driver(args, plan, outdir).run()


if __name__ == "__main__":
    main()
