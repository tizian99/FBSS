"""
make_report.py - tables and plots from the results of run_experiments.py.

    python make_report.py results          # writes results/report/...
    python make_report.py results_quick

Can be run at any time, also while the experiments are running (partial results).
Needs only Python and NumPy; compiles a preview with pdflatex if it is installed.

Output in <results>/report/:
    tables/main_<G|H>_<P|S>.tex   one row per size at the main n/m (P: 10, S: 100);
                                  for H all d, sorted by d and m (tabular, booktabs)
    tables/sweep_<G|H>_<P|S>.tex  small sizes, all n/m ratios (longtable, for an appendix;
                                  for H only d = 3)
    plots/fig_<G|H>_<P|S>_main.tex   time against m at the main n/m, BSS and FBSS
    plots/fig_<G|H>_<P|S>_small.tex  m <= ~1000, one colour per n/m; FBSS solid, BSS dashed
    plots/data/*.dat              the plotted numbers (median times)
    summary.csv                   one row per setting and algorithm (medians, spreads)
    runs.csv                      one row per single run (unit)
    notes.txt                     what the marks mean, failures, number of frames
    preview.tex / preview.pdf     all tables and plots in one document

Values: medians over the random frames of a setting (time, final condition number,
start condition number). "--": not run, or no successful run. Marks: ^\\dagger the
certificate of Theorem 2.3 failed for at least one frame; ^* sigma had to be raised
(kappa >= 3.5) for at least one frame.

In your paper: \\usepackage{booktabs,longtable,pgfplots} and \\pgfplotsset{compat=1.18};
the plots read their data from \\fbssdatadir (default plots/data), e.g.
    \\newcommand{\\fbssdatadir}{figures/fbss-data}
before \\input{fig_G_P_main.tex}.
"""
from __future__ import annotations

import csv
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

MAIN_RATIO = {"P": 10, "S": 100}
NAMES = {"G": "Gaussian frames", "H": "hyperbolic-cross Fourier frames",
         "P": "Parseval preconditioning, $\\sigma = 2$", "S": "no preconditioning, $\\sigma = 3.5$"}
COLORS = ["blue", "red", "teal", "orange", "violet", "brown", "olive", "black"]


# --------------------------------------------------------------------------- #
# Reading and aggregation
# --------------------------------------------------------------------------- #
def load(path):
    recs = {}
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            recs[(r["id"], r["instance"], r["alg"])] = r        # later lines win (retries)
    return list(recs.values())


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def aggregate(recs):
    """{setting id: dict(meta..., start, alg={BSS: {...}, FBSS: {...}})}"""
    S = {}
    for r in recs:
        s = S.setdefault(r["id"], dict({k: r.get(k) for k in ("id", "phase", "family", "variant", "ratio",
                                                              "m", "n", "d", "R", "series")},
                                       alg={}, starts={}))
        a = s["alg"].setdefault(r["alg"], dict(ok=[], failed=[]))
        if r["status"] == "ok":
            a["ok"].append(r)
            s["starts"][r["instance"]] = r["cond_start"]
        else:
            a["failed"].append(r)
    for s in S.values():
        s["start"] = med(list(s["starts"].values()))
        for a in s["alg"].values():
            ok = a["ok"]
            times = [r["time"] for r in ok]
            a.update(time=med(times), tmin=min(times) if times else None, tmax=max(times) if times else None,
                     cond=med([r.get("cond_final") for r in ok]), frames=len(ok),
                     cert_fail=any(r.get("cert_ok") is False for r in ok),
                     fallback=any(r.get("sigma_fallback") for r in ok),
                     support=med([r.get("support") for r in ok]),
                     sigma=med([r.get("sigma") for r in ok]))
    return S


# --------------------------------------------------------------------------- #
# Number formatting
# --------------------------------------------------------------------------- #
def _group(s):
    """Thin spaces between groups of three digits (numbers with 5 or more digits)."""
    head, dot, tail = s.partition(".")
    if len(head) >= 5:
        head = "{,}".join([head[max(0, i - 3):i] for i in range(len(head), 0, -3)][::-1])
        head = head.replace("{,}", "\\,")
    return head + dot + tail


def f_int(x):
    return _group(str(int(x)))


def f_time(x):
    if x is None:
        return "--"
    if x < 1:
        return f"{x:.3f}"
    if x < 10:
        return f"{x:.2f}"
    if x < 100:
        return f"{x:.1f}"
    return _group(f"{x:.0f}")


def f_cond(x):
    if x is None:
        return "--"
    return f"{x:.3f}" if x < 10 else f"{x:.2f}" if x < 100 else _group(f"{x:.1f}")


def marks(a):
    if a is None:
        return ""
    return ("$^\\dagger$" if a["cert_fail"] else "") + ("$^*$" if a["fallback"] else "")


def cell_time(s, alg):
    a = s["alg"].get(alg)
    return f_time(a["time"] if a else None) + marks(a)


def cell_cond(s, alg):
    a = s["alg"].get(alg)
    return f_cond(a["cond"] if a else None) + marks(a)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def _header(family, long=False):
    pre = "$d$ & $R$ & " if family == "H" else ""
    off = 2 if family == "H" else 0
    cols = ("rr" if family == "H" else "") + "rrrrrrr"
    top = (f"{' & ' * (off + 2)}\\multicolumn{{2}}{{c}}{{time [s]}} & & "
           f"\\multicolumn{{2}}{{c}}{{final cond.}} \\\\\n"
           f"\\cmidrule(lr){{{off + 3}-{off + 4}}}\\cmidrule(lr){{{off + 6}-{off + 7}}}\n"
           f"{pre}$m$ & $n$ & BSS & FBSS & start cond. & BSS & FBSS \\\\\n")
    return cols, top


def _row(s):
    pre = f"{s['d']} & {s['R']} & " if s["family"] == "H" else ""
    return (f"{pre}{f_int(s['m'])} & {f_int(s['n'])} & {cell_time(s, 'BSS')} & {cell_time(s, 'FBSS')} & "
            f"{f_cond(s['start'])} & {cell_cond(s, 'BSS')} & {cell_cond(s, 'FBSS')} \\\\")


def table_main(S, family, variant):
    rows = [s for s in S.values() if s["family"] == family and s["variant"] == variant
            and s["ratio"] == MAIN_RATIO[variant]]
    if not rows:
        return None
    rows.sort(key=lambda s: ((s["d"] or 0), s["m"]))
    cols, top = _header(family)
    lines = [f"% {NAMES[family]}, {NAMES[variant]}, n = {MAIN_RATIO[variant]} m; medians over the random frames",
             f"\\begin{{tabular}}{{{cols}}}", "\\toprule", top.rstrip("\n"), "\\midrule"]
    last_d = None
    for s in rows:
        if family == "H" and last_d is not None and s["d"] != last_d:
            lines.append("\\addlinespace")
        last_d = s["d"]
        lines.append(_row(s))
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_sweep(S, family, variant, caption):
    rows = [s for s in S.values() if s["family"] == family and s["variant"] == variant
            and s["phase"] == 1 and (family == "G" or s["d"] == 3)]
    if not rows:
        return None
    rows.sort(key=lambda s: (s["m"], s["ratio"]))
    cols, top = _header(family)
    lines = [f"% {NAMES[family]}, {NAMES[variant]}, small sizes, all n/m; medians over the random frames",
             f"\\begin{{longtable}}{{{cols}}}", f"\\caption{{{caption}}}\\\\", "\\toprule", top.rstrip("\n"),
             "\\midrule", "\\endfirsthead", "\\toprule", top.rstrip("\n"), "\\midrule", "\\endhead",
             "\\bottomrule", "\\endlastfoot"]
    last_m = None
    for s in rows:
        if last_m is not None and s["m"] != last_m:
            lines.append("\\addlinespace")
        last_m = s["m"]
        lines.append(_row(s))
    lines.append("\\end{longtable}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Plots (pgfplots)
# --------------------------------------------------------------------------- #
def _write_dat(path, pts):
    with open(path, "w") as f:
        f.write("m time\n")
        for m, t in sorted(pts):
            f.write(f"{m} {t:.6g}\n")


def _curve(S, family, variant, ratio, alg, phase1_only):
    pts = []
    for s in S.values():
        if (s["family"] != family or s["variant"] != variant or s["ratio"] != ratio
                or (family == "H" and s["d"] != 3) or (phase1_only and s["phase"] != 1)):
            continue
        a = s["alg"].get(alg)
        if a and a["time"] is not None:
            pts.append((s["m"], a["time"]))
    return pts


def _axis_open(title):
    return ["\\begin{tikzpicture}", "\\begin{loglogaxis}[",
            "  width=0.9\\linewidth, height=0.6\\linewidth,",
            "  xlabel={$m$}, ylabel={time [s]},",
            "  grid=major, legend cell align=left, legend style={font=\\small},",
            "  legend pos=north west,",
            f"  % {title}", "]"]


def fig_main(S, family, variant, datadir):
    r = MAIN_RATIO[variant]
    plots, ms = [], set()
    for alg, style in (("FBSS", "blue, solid, mark=*"), ("BSS", "red, dashed, mark=square*")):
        pts = _curve(S, family, variant, r, alg, False)
        if not pts:
            continue
        ms |= {m for m, _ in pts}
        name = f"{family}_{variant}_r{r}_{alg}.dat"
        _write_dat(datadir / name, pts)
        plots += [f"\\addplot[{style}] table[x=m, y=time] {{\\fbssdatadir/{name}}};",
                  f"\\addlegendentry{{{alg}}}"]
    if len(ms) < 2:                          # pgfplots fails on a log axis with one x value
        return None
    title = f"{NAMES[family]}, {NAMES[variant]}, n = {r} m" + (", d = 3" if family == "H" else "")
    return "\n".join(["\\providecommand{\\fbssdatadir}{plots/data}"] + _axis_open(title) + plots +
                     ["\\end{loglogaxis}", "\\end{tikzpicture}"]) + "\n"


def fig_small(S, family, variant, datadir):
    ratios = sorted({s["ratio"] for s in S.values() if s["family"] == family and s["variant"] == variant
                     and s["phase"] == 1})
    plots, ms = [], set()
    for i, r in enumerate(ratios):
        c = COLORS[i % len(COLORS)]
        for alg, style in (("FBSS", f"{c}, solid, mark=*"), ("BSS", f"{c}, dashed, mark=square*, mark options={{solid}}")):
            pts = _curve(S, family, variant, r, alg, True)
            if not pts:
                continue
            ms |= {m for m, _ in pts}
            name = f"{family}_{variant}_small_r{r}_{alg}.dat"
            _write_dat(datadir / name, pts)
            plots += [f"\\addplot[{style}] table[x=m, y=time] {{\\fbssdatadir/{name}}};",
                      f"\\addlegendentry{{{alg}, $n = {r}m$}}"]
    if len(ms) < 2:
        return None
    title = f"{NAMES[family]}, {NAMES[variant]}, small sizes" + (", d = 3" if family == "H" else "")
    lines = ["\\providecommand{\\fbssdatadir}{plots/data}"] + _axis_open(title)
    lines[-3] = "  legend pos=outer north east,"
    lines[3] = "  width=0.62\\linewidth, height=0.55\\linewidth,"
    return "\n".join(lines + plots + ["\\end{loglogaxis}", "\\end{tikzpicture}"]) + "\n"


# --------------------------------------------------------------------------- #
# CSV, notes, preview
# --------------------------------------------------------------------------- #
def write_csv(S, recs, out):
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "phase", "family", "variant", "d", "R", "m", "n", "ratio", "alg", "frames_ok",
                    "frames_failed", "time_median", "time_min", "time_max", "cond_start_median",
                    "cond_final_median", "certificate_failed", "sigma_fallback", "sigma", "support_median"])
        for s in sorted(S.values(), key=lambda s: (s["phase"], s["family"], s["variant"], s["d"] or 0, s["m"], s["ratio"])):
            for alg, a in sorted(s["alg"].items()):
                w.writerow([s["id"], s["phase"], s["family"], s["variant"], s["d"], s["R"], s["m"], s["n"],
                            s["ratio"], alg, a["frames"], len(a["failed"]), a["time"], a["tmin"], a["tmax"],
                            s["start"], a["cond"], a["cert_fail"], a["fallback"], a["sigma"], a["support"]])
    keys = ["id", "instance", "alg", "status", "time", "t_bounds", "t_run", "t_final_A", "t_certify",
            "cond_start", "cond_final", "cert_ok", "sigma", "sigma_fallback", "support", "max_vectors",
            "n_eigh", "n_fallbacks", "recoveries", "eigh_on", "lean_cpu_fallbacks", "n_warnings",
            "cand_mean", "cand_max", "precision", "A_storage", "peak_device_GiB", "other_gpu_processes",
            "code_sha256", "outcome_file", "outcome_error", "start", "end", "error"]
    for r in recs:                                       # flatten the candidate statistics
        c = r.get("candidates") or {}
        r["cand_mean"], r["cand_max"] = c.get("mean"), c.get("max")
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in sorted(recs, key=lambda r: (r["id"], r["instance"], r["alg"])):
            w.writerow([str(r.get(k, ""))[:300] if k in ("error", "other_gpu_processes") else r.get(k, "")
                        for k in keys])


def write_notes(S, recs, out):
    lines = ["Marks in the tables:",
             "  dagger: the certificate of Theorem 2.3 failed for at least one frame of the setting",
             "  *     : sigma was raised (kappa >= 3.5) for at least one frame",
             "  --    : not run, or no successful run", "",
             "All values are medians over the random frames of a setting:"]
    for s in sorted(S.values(), key=lambda s: (s["phase"], s["family"], s["variant"], s["d"] or 0, s["m"], s["ratio"])):
        parts = [f"{alg} {a['frames']} ok" + (f", {len(a['failed'])} failed" if a["failed"] else "")
                 for alg, a in sorted(s["alg"].items())]
        lines.append(f"  {s['id']:34s} {'; '.join(parts)}")
    bad = [r for r in recs if r["status"] != "ok"]
    if bad:
        lines += ["", "Failed runs:"]
        lines += [f"  {r['id']} #{r['instance']} {r['alg']}: {r['status']} {str(r.get('error', ''))[:200]}"
                  for r in sorted(bad, key=lambda r: (r["id"], r["instance"], r["alg"]))]
    versions = {}
    for r in recs:
        if r["status"] == "ok":
            versions.setdefault(r.get("code_sha256") or "unknown", []).append(r)
    lines += ["", "Code versions (SHA-256 of fbss_gpu.py, fbss_new.py, fbss_tridiag.py, eigh_lean.py):"]
    for v, rs in versions.items():
        files = rs[0].get("code_files") or {}
        lines.append(f"  {v[:16]}: {len(rs)} runs, {rs[0].get('start')} to {rs[-1].get('end')}; "
                     + ", ".join(f"{f} {h[:12]}" for f, h in files.items() if h))
    if len(versions) > 1:
        lines.append("  WARNING: the results come from more than one code version.")
    suspect = [r for r in recs if r["status"] == "ok" and (
        r.get("lean_cpu_fallbacks") or r.get("recoveries") or "host" in str(r.get("eigh_on") or "")
        or "->" in str(r.get("eigh_on") or ""))]
    if suspect:
        lines += ["", "Runs with CPU decompositions, mode changes or memory recoveries (timings possibly distorted):"]
        lines += [f"  {r['id']} #{r['instance']} {r['alg']}: eigh_on {r.get('eigh_on')}, "
                  f"Option A on CPU {r.get('lean_cpu_fallbacks')}x, recoveries {r.get('recoveries')}"
                  for r in suspect]
    warned = [r for r in recs if r.get("n_warnings")]
    if warned:
        lines += ["", "Runs with warnings (all warnings are stored in results.jsonl):"]
        for r in warned:
            first = (r.get("warnings") or [{}])[0]
            lines.append(f"  {r['id']} #{r['instance']} {r['alg']}: {r['n_warnings']} warning(s), e.g. "
                         f"{str(first.get('message', ''))[:150]}")
    unsaved = [r for r in recs if r["status"] == "ok" and not r.get("outcome_file")]
    if unsaved:
        lines += ["", "Successful runs whose outcome (.npz) was not saved:"]
        lines += [f"  {r['id']} #{r['instance']} {r['alg']}: {r.get('outcome_error') or 'older result without outcome'}"
                  for r in unsaved]
    lines += ["", 'Precision: "mixed" for both algorithms; bss_gpu keeps A on the device in single precision,',
              "FBSS on the host in double precision (field A_storage)."]
    disturbed = [r for r in recs if r.get("other_gpu_processes")]
    if disturbed:
        lines += ["", "Runs during which other programs used the GPU (timings may be disturbed):"]
        lines += [f"  {r['id']} #{r['instance']} {r['alg']}: {r['other_gpu_processes']}" for r in disturbed]
    (out / "notes.txt").write_text("\n".join(lines) + "\n")


def _cap(t):
    return t[:1].upper() + t[1:]


def write_preview(out, tables, figs):
    L = ["\\documentclass[11pt]{article}", "\\usepackage[a4paper,margin=2cm]{geometry}",
         "\\usepackage{booktabs,longtable,pgfplots}", "\\pgfplotsset{compat=1.18}",
         "\\newcommand{\\fbssdatadir}{plots/data}", "\\begin{document}",
         "\\section*{FBSS experiments (preview)}",
         "Medians over the random frames of each setting. $^\\dagger$: certificate failed for at least "
         "one frame; $^*$: $\\sigma$ raised; --: not run or no successful run."]
    for kind, fam, var, name in tables:
        if kind == "main":
            L += ["\\begin{table}[ht]\\centering\\small",
                  f"\\caption{{{_cap(NAMES[fam])}, {NAMES[var]}, $n = {MAIN_RATIO[var]}m$.}}",
                  f"\\input{{tables/{name}}}", "\\end{table}"]
        else:
            L += ["{\\small", f"\\input{{tables/{name}}}", "}"]
    L.append("\\clearpage")
    for fam, var, name, cap in figs:
        L += ["\\begin{figure}[ht]\\centering", f"\\input{{plots/{name}}}", f"\\caption{{{cap}}}", "\\end{figure}"]
    L.append("\\end{document}")
    (out / "preview.tex").write_text("\n".join(L) + "\n")
    if shutil.which("pdflatex"):
        for _ in range(2):                                   # longtable needs two passes
            p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "preview.tex"],
                               cwd=out, capture_output=True, text=True)
        print("preview.pdf written" if p.returncode == 0 else
              "pdflatex failed, see report/preview.log:\n" + p.stdout[-1500:])
    else:
        print("pdflatex not found; compile report/preview.tex yourself")


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    recs = load(folder / "results.jsonl")
    if not recs:
        print("no results yet")
        return
    out = folder / "report"
    for sub in ("tables", "plots", "plots/data"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for old in list((out / "plots" / "data").glob("*.dat")) + list((out / "tables").glob("*.tex")) \
            + list((out / "plots").glob("*.tex")):
        old.unlink()                                         # no stale files from earlier calls
    S = aggregate(recs)
    tables, figs = [], []
    for fam in "GH":
        for var in "PS":
            t = table_main(S, fam, var)
            if t:
                name = f"main_{fam}_{var}.tex"
                (out / "tables" / name).write_text(t)
                tables.append(("main", fam, var, name))
            cap = f"{_cap(NAMES[fam])}, {NAMES[var]}, small sizes, all ratios $n/m$."
            t = table_sweep(S, fam, var, cap)
            if t:
                name = f"sweep_{fam}_{var}.tex"
                (out / "tables" / name).write_text(t)
                tables.append(("sweep", fam, var, name))
            f = fig_main(S, fam, var, out / "plots" / "data")
            if f:
                name = f"fig_{fam}_{var}_main.tex"
                (out / "plots" / name).write_text(f)
                figs.append((fam, var, name, f"Running times, {NAMES[fam]}"
                             + (" ($d = 3$)" if fam == "H" else "") + f", {NAMES[var]}, $n = {MAIN_RATIO[var]}m$."))
            f = fig_small(S, fam, var, out / "plots" / "data")
            if f:
                name = f"fig_{fam}_{var}_small.tex"
                (out / "plots" / name).write_text(f)
                figs.append((fam, var, name, f"Running times for small sizes, {NAMES[fam]}"
                             + (" ($d = 3$)" if fam == "H" else "") + f", {NAMES[var]}."))
    write_csv(S, recs, out)
    write_notes(S, recs, out)
    write_preview(out, tables, figs)
    n_ok = sum(r["status"] == "ok" for r in recs)
    print(f"{len(recs)} runs ({n_ok} ok) in {len(S)} settings -> {out}")


if __name__ == "__main__":
    main()
