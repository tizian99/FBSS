# FBSS – Fast BSS frame subsampling

A Python implementation of the Fast BSS (FBSS) algorithm for weighted subsampling of
finite frames, for the CPU (NumPy/SciPy) and the GPU (PyTorch), together with the
original BSS algorithm as a reference. FBSS replaces most eigendecompositions of BSS by
low-rank updates (Sherman–Morrison–Woodbury formula) and reduces the complexity from
O(σ² n m³) to O(σ² n m^{5/2}) for a frame of n vectors of dimension m.

The algorithms and their analysis are described in

> T. Sommerfeld, *Acceleration of the BSS Algorithm*, arXiv:2610.35474, 2026.
> https://arxiv.org/abs/2610.35474

## This version

This is the **reference version** of the paper's numerical experiments (Git tag
`experiments-2026-11`): the code exactly as it was used for the experiments run from
16 to 23 November 2026, together with their results. It is kept unchanged. Later,
maintained versions of the code are published as further releases of this repository.

## Files

| File | Content |
| --- | --- |
| `fbss_new.py` | FBSS and BSS on the CPU (NumPy/SciPy) |
| `fbss_gpu.py` | FBSS and BSS on the GPU (PyTorch); entry points `fbss_gpu`, `fbss_gpu_func`, `fbss_parseval_gpu`, `fbss_parseval_gpu_func`, `bss_gpu`, `bss_gpu_func` |
| `fbss_tridiag.py` | variant of `fbss_gpu.py` using a tridiagonal form instead of an eigendecomposition |
| `eigh_lean.py` | memory-saving Hermitian eigendecomposition on the GPU |
| `fbss_frames.py` | the test frames: Gaussian frames and Fourier frames with hyperbolic-cross frequencies |
| `run_experiments.py` | runs all experiments of the paper |
| `make_report.py` | turns the results into LaTeX tables and pgfplots figures |
| `requirements-experiments.txt` | the Python packages (with versions) used for the experiments |
| `gpu-info-experiments.txt` | the GPU and driver used for the experiments |
| `results/` | the results of the experiments (see below) |

## Requirements

Python 3 with NumPy, SciPy and PyTorch. For the GPU version, PyTorch with CUDA (NVIDIA)
or ROCm (AMD) support. `make_report.py` needs only NumPy; if `pdflatex` is installed, it
also compiles a preview of all tables and figures.

## Reproducing the experiments

Each command is run in the folder containing the files above. A full run takes several
days, so starting it inside `screen` or `tmux` is recommended.

```
python run_experiments.py --quick                      # short test of the whole chain
python make_report.py results_quick                    # report of the test
python run_experiments.py --stop "YYYY-MM-DD HH:MM"    # the actual experiments
python run_experiments.py --status                     # progress (from another terminal)
python make_report.py results                          # tables and figures
```

The `--stop` option sets the time after which no further runs are started. Without it,
the stop time of the original experiments (23 November 2026, 12:00) is used, so a
new run would stop immediately. Since the program skips settings whose predicted end
lies after the stop time, which settings are completed depends on the GPU and on the
stop time. The random frames are generated from fixed seeds.

## Results

- `results/results.jsonl`: one line per run (one algorithm on one random frame), with
  times, condition numbers, memory usage and warnings.
- `results/status.json`: the state of the experiments when they ended.
- `results/report/`: the output of `make_report.py` (tables, figures with their data,
  `summary.csv`, `runs.csv`, `notes.txt`, `preview.tex`, `preview.pdf`). The tables and
  figures in the paper were reformatted by hand from these files, and two of the
  figures were not included in the paper.

The selected subframes of each run (about 117 MB of `.npz` files) and the log files
are not included in this repository because of their size.

**Checking the code version.** Every line of `results.jsonl` records the SHA-256 hashes
of the code files that produced it (field `code_files`), together with the PyTorch
version and the GPU. Comparing them with `sha256sum *.py` shows that the files in this
repository are the ones used for the experiments.

## License

Copyright (C) 2026 Tizian Sommerfeld

This program is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License (file `LICENSE`) for more
details.
