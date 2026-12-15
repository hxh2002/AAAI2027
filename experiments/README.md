# CD-GAUGE: When a Dynamical Generator Is Not a Flow · Experiments

This package can be used on its own. It contains the code, exact parameter extracts, n1024 checkpoint, three batches of starting states and paired terminal and decoded arrays, numerical evidence, feature statistics and plot sources. The scripts use the original directory names to preserve the links between inputs and results.

- [Theorems and scope](docs/RESEARCH.md) describes the 219-step proof and the limits of each claim.
- [Evidence map](docs/EVIDENCE.md) traces paper results to computations, tables and arrays.
- [Sources](docs/SOURCES.md) lists publications, original model files and software.
- [External controls](docs/CONTROLS.md) records additional dependencies and unavailable self-trained checkpoints.
- [Attribution](THIRD_PARTY.md) gives the source and terms for third-party assets.

## Quick start

Run commands in the directory containing this README and the experiment Makefile. Python 3.12 on a 64-bit Linux CPU was used for the portable implementation. The first two commands use only the Python standard library.

```sh
python cdgauge_v6/charts.py
python cdgauge_v6/patterns.py
```

The first checks the three binary witnesses, a common witness, the local radii, the terminal error bounds and the contracting region. The second enumerates the 128 patterns per width, certifies signs across a wider step interval and replays 20 archived witnesses.

For the complete environment, create an isolated environment. CPU-only PyTorch is sufficient.

```sh
python3.12 -m venv .venv
. .venv/bin/activate

# On Linux CPU hosts
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
# On all hosts, including macOS with Apple silicon
python -m pip install -r requirements.txt
make theory
make audit
make smoke
make tests
make figures
```

For an offline audit use the first two make commands after installation. The full reference environment is listed in requirements.txt. For only the plots, table aggregation and integer threshold proof, requirements-audit.txt is sufficient. The pytest suite for the feature resampling control also needs PyTorch. Use Python 3.12 and a standard 64-bit NumPy build. The full environment also supports source archive checks in the parent repository.

The default target is `report`. It verifies the four RGB digests against the archived feature study, checks the pairing, reproduces the stored bootstrap quantiles and recounts the signed paths and solver sweep. It writes eight CSV files under `work/tables`. It does not integrate trajectories or extract Inception features. The reference tables are in [results/tables](cdgauge_v6/results/tables). Set `OUT` to redirect fresh run outputs, for example `make generation OUT=work/run2`.

## Reproduction routes

| Command | What it computes | Inputs |
| --- | --- | --- |
| make theory | Recomputes common and binary signs, the scalar error examples and the complete 1–219 proof with the positive tail | NumPy, bundled model |
| make audit | Checks initial tensors, four diagnostic clocks, all eight tables and the v6 regression tests | Full environment, offline |
| `make pure` | All factor certificates, 90,000 enclosed signs, exact constant and CPU clock comparisons, and 10,000 population boxes | Standard library and included bytes |
| `make verify` | Adds the full-state pair, two-sided step-count tests, numerical cross-checks, sign recount and bootstrap checks | NumPy, SciPy, included n1024 weights |
| `make checks` | Also tests the PyTorch grid and dense derivatives, reads the decoder and validates named checkpoint tensors | Full Python environment |
| `make widths` | Fetches missing n2048/n4096 files and verifies all three configurations, tensor layouts, digests and patterns | Network for missing checkpoints |
| `make smoke` | Two matched examples through all four arms and one ten-step full Jacobian trajectory | Included n1024 weights |
| `make generation` | All three CPU seeds, four integrators, matched decoding, per-input distances and correlations | Included n1024 weights |
| `make archived-fid` | Extracts features and evaluates Clean-FID from all 12,000 packaged images | Downloads pinned Inception and reference statistics |
| `make archived-quality` | Adds reference features, Recall@5 and 200 paired stratified draws for stored images | Also downloads the CIFAR-10 archive |
| `make fid` or `make quality` | Same metrics on newly generated images | Run `make generation` first |
| `make compare` | Reuses verified features for matching RGB digests and compares an independent generation with the archive | Run `make generation` first |
| `make sweep` | Reintegrates 160 starts for all 11 solver settings and checks 48,800 full and factor sign pairs | Included state bank and n1024 weights |
| `make otflow` | Runs both MiniBooNE controls with the reference OT-Flow checkpoint | Bundled model, source subset and data |
| `make run` | Runs the main checks, tests, all widths, generation, quality, sweep and OT-Flow | Network and substantial CPU time |

The dense sweep and feature study are the expensive paths. The full bootstrap keeps two 3,000 by 50,000 distance arrays in double precision. A 16 GB host or larger is recommended. The optional external controls have separate upstream software requirements. The determinations at 218 and 219 steps require no integration of 219-step trajectories.

### Selected calculations

```sh
python cdgauge_v6/threshold.py
python cdgauge_v6/right_inverse.py
python cdgauge_v6/boundary.py cdgauge_v6/weights
python cdgauge_v6/pair.py cdgauge_v6/weights
python cdgauge_v6/paths.py --width 1024 --save n1024-signs.csv
python cdgauge_v6/generate.py cdgauge_v6/weights work/generated --seed 20261025
python cdgauge_v6/sweep.py --weights cdgauge_v6/weights --scheme euler10 --count 1
```

The signs writer creates a new file. For a complete review of the pinned weights, run `make widths` followed by `python cdgauge_v6/verify.py --torch --all-weights cdgauge_v6/weights`. The integer proof uses stored parameter values interpreted as real coefficients. CPU software output remains a distinct measurement.

## Rebuilding the figures

Run `make figures` in this directory. The plotting scripts use the same five archived inputs under `cdgauge_v6/results/` and require no downloads. They write separate layouts to `work/figures/CameraReady/Figures` and `work/figures/arXiv/Figures`. Set `PAPER_ROOT` to change the output root. Use an empty directory to preserve the published files.

| AAAI | Preprint | Figure | Input |
| --- | --- | --- | --- |
| 1 | 1 | Angular gap after one step | Analytic example with coupling 1.6 |
| 2 | 2 | First meetings | Schematic with a square for early and a diamond for late |
| — | 3 | Continuous right-inverse error | Angular example and running envelopes |
| — | 4 | Clearance and contraction | Certified constants from the preprint |
| 3 | 5 | Reversal counts by prefix | signs.csv |
| 5 | 6 | Sampled signs and certified class bounds | sweep.json and boundary.json |
| 4 | 7 | Two solvers across ten classes | examples.npz, first start per class at seed 20261025 |
| — | 8 | State and image differences | distances.csv |

The exact PDFs were produced with Python 3.9.6, Matplotlib 3.9.4, NumPy 2.0.2 and Times New Roman regular and bold. For this separate plotting environment use `python -m pip install -r requirements-figures.txt`. The full experiment environment can also generate the figures. Font substitution and library versions can change label spacing or PDF bytes. All manuscript sources include the final figures with text converted to vector paths.

## Code license and citation

The [MIT license](LICENSE) covers our original code for the audits, simulations, analyses, tests and plots, including the scripts and Makefile in this archive. Retain the copyright and permission notices when sharing copies or substantial portions of that software. The [component notices](THIRD_PARTY.md) explain which files come from other projects. The software license excludes weights, tensor extracts, datasets, feature statistics, outputs and figures.

To cite this work, see the [paper and software metadata](https://github.com/hxh2002/cd-gauge/blob/v1.0.0/CITATION.cff). This archive is part of release [v1.0.0](https://github.com/hxh2002/cd-gauge/releases/tag/v1.0.0).

## Data and attribution

The full n1024 checkpoint and extracts from the other two widths are included for noncommercial research under CC BY-NC 4.0. The release includes Clean-FID training statistics. The complete larger checkpoints, Inception model and CIFAR-10 training images are optional downloads handled by the digest-checking asset script. The external KOD and AKOrN controls retain archived results and adapters. Their original self-trained checkpoints were unavailable. The main study is independent of those checkpoints.

To check the files before starting, run `shasum -a 256 -c SHA256SUMS` in this directory. Generated results under `work` are separate from the archived records.
