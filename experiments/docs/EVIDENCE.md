# From a result to the calculation

All paths below are relative to `cdgauge_v6`. There are three distinct objects in the experiment. The learned velocity field defines a continuous trajectory. A specified sequence of real Euler steps defines a state map. A software implementation also chooses a clock, a precision, a readout and a decoder. The reports keep these distinctions explicit.

## Reproducibility map

| Result | Program | Fixed inputs or output |
| --- | --- | --- |
| Three released configurations and five tensor layouts | checkpoint.py, core.py | results/checkpoints.json, params.json |
| Binary patterns, a common phase, step interval, quotient and contraction | charts.py, patterns.py | results/charts.log, results/patterns.log, data/legacy.json |
| Signs on 9,000 factor paths, first meetings and two inverse charts | paths.py | phases.f32, results/signs.csv, results/paths.log |
| Actual CPU time increments as exact dyadic constants | grid.py | results/grid.json |
| Uniform-cell lower confidence bound | population.py | holdout.u64, holdout.sha256, results/population.log |
| One full-state inverse near a candidate in the initialization cube | pair.py | data/pair.f64, results/pair.json |
| Sharp all-class threshold across all positive integer counts | threshold.py, boundary.py | results/threshold.json, results/boundary.json |
| Circle error and rational linear examples | right_inverse.py, tests/test_solver.py | results/right_inverse.json and the preprint figure inverse.pdf |
| Negative Schur complements and uniform positivity from 219 steps | boundary.py | results/boundary.json, results/tables/class_bounds.csv |
| Dense floating-point comparisons and bootstrap index audit | checks.py, crosscheck.py | results/checks.log, data/quality.json |
| Reintegrated 160-state bank | sweep.py | data/sweep.npz, results/sweep.json, results/sweepcheck.log |
| Four matched batches of decoded outputs for each seed | generate.py, paired.py, pixels.py | data/pixels.npz, results/examples.npz, results/diagnostics.json |
| Matched observable errors, ranks and quantiles | observables.py | results/blocks.csv, results/distances.csv, results/observables.json |
| Feature evaluation and resampling | quality.py, compare.py | data/quality.json, results/fid_from_archived_pixels.json, results/fid_regenerated.json |
| Tables and figures | report.py, figures.py | results/tables and work/figures in the experiments directory |

The class, seed and within-class indices use the original ordering. The three seeds are 20261025, 20261026 and 20261027. Each seed contributes 100 rows for each of ten classes. Only width 1024 has corresponding full-state samples. The other widths use the same 3,000 driving phase vectors as probes. The holdout is a separate 640,000-byte draw of 80,000 little-endian unsigned words. Its population interpretation assumes independent uniform words.

## Reading the evidence

- The signs concern real updates with stored coefficients. In `signs.csv`, each bit records a negative determinant of an individual eight-phase step. Summing the bits gives the number of first-meeting opportunities. Their parity gives the sign of the composed factor. A distinct partner can be anywhere in the continuous domain. A collision between two specific discrete seeds would require a separate test.
- For n1024 the sum of all hit counts is 21,724. Rows 478 and 1975 have no negative step. A second inverse chart proves existence for both at a constant step and throughout the independent per-step band. The separate unequal clock calculation in `grid.py` checks signs only.
- `boundary.py` works with exact dyadic coefficients. Numerical square roots and Cholesky factorizations propose bounds that must pass integer checks. The 219 result allows time dependence and a field different from the learned one. Gray cells in AAAI Figure 5 and preprint Figure 6 indicate unresolved cases.
- The paired generator and numerical sweep are different experiments. The sweep uses NumPy log determinants. If the backend signals a floating-point exception, it recomputes the sign from SciPy LU pivot parity and diagonal signs. Both computations are numerical diagnostics. The threshold proof uses separate integer checks. The 160-row sweep uses a separate state bank. A step is counted per trajectory and index. The 3,000 matched starts are used for the distributional study. The full-state proof uses a deliberately constructed class-4 pair.
- For bootstrap draws the archived v5 object stores factory minus DOPRI5. The v6 paper tables use DOPRI5 minus factory. The reporting script changes the sign of each draw before computing percentiles. The paired reference set remains fixed.
- Data in `results/blocks.csv` and `results/distances.csv` were extracted from archived terminal arrays and decoded images. The per-input summaries use the same order as the n1024 signs. The deciles use stable sorting by wrapped state RMS. The largest bin and smallest bin each have 300 inputs. A correlation is descriptive across instances of one model.

## Recreating the compact inputs

Start in the experiments directory. The three paired runs are included. Recover the phase inputs and the paired summaries directly from them.

~~~sh
python cdgauge_v6/extract.py cdgauge_v5
python cdgauge_v6/paired.py cdgauge_v5 work/recovery/paired
python cdgauge_v6/observables.py work/recovery/paired > work/recovery/paired/observables.json
~~~

The [compact inputs](../cdgauge_v6/data) contain the sweep bank, full-state pair, legacy patterns and decoded RGB archive. To recheck the pair and patterns and regenerate the RGB archive in a scratch copy, run the following commands from the experiments directory.

~~~sh
python cdgauge_v6/patterns.py
python cdgauge_v6/pair.py cdgauge_v6/weights
python cdgauge_v6/sweep.py
mkdir -p work/recovery
cp -R cdgauge_v6 work/recovery/
PYTHONPATH="$PWD/cdgauge_v5" python work/recovery/cdgauge_v6/pixels.py "$PWD/cdgauge_v5"
~~~

The sweep command above recounts the stored signs. To regenerate all 48,800 rows from the included 160-state bank, run `make sweep`. The historical importer `freeze.py` documents how the original search outputs were reduced to the compact inputs distributed here. No earlier checkout is needed for these commands.

The quality archive uses run IDs 20261025T092451Z-fc2d74d9b192, 20261025T120526Z-d96df63846bb and 20261025T121139Z-b3cbb29b7d29. The E2 banks come from 20261024T185621Z-e79e6388c1ca and 20261024T193753Z-ffbe111bb0a7. E5 candidates come from 20261025T155905Z-094184e97130. `freeze.py` checks input identities and cardinalities. The full 50,000-image historical experiment has no matched adaptive counterpart here. Its score is included only as background in the preprint.
