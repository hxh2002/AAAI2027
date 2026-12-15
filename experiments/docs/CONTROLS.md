# External controls

The external experiments test which hypotheses transfer to other models. Their archived results are descriptive. They do not enter the Un-0 proof. The four files under `cdgauge_v6/data/external` are stored summaries from the original experiment. Selected per-task records are under `cdgauge_v6/data/external/traces`. Host-specific path prefixes in the traces have been removed.

## OT-Flow

The MiniBooNE checkpoint and the required subset of [OT-Flow](https://github.com/EmoryMLIP/OT-Flow/tree/4d66618e2a2f4d8e8ce080cf1b3c769c78b2590d) are under `external/OT-Flow`. Run `make otflow` for the 18-step and step-count experiments. Results are written under `cdgauge_v5/runs_external`. The reference stepper is checked against the upstream code. Its stage convention is separate from classical RK4 in the Un-0 sweep. Summaries 20261025T172101 and 20261025T172532 cover these controls. The noncompact model has no certified degree at infinity in this analysis.

## Kuramoto Orientation Diffusion

The [source snapshot](https://github.com/KingJamesSong/OrientationDiffusion/tree/1c9af47aef3c2fe78edadf3c8fb3bb286bf4db2b) supplies the software used for source inspection. The experiment freezes noise path by path and separately varies the schedule. The 500-epoch checkpoint in the archived experiment was self-trained. Its full bytes were not in the original repository snapshot. Its digest is in 20261029T064001.json. A fresh training run creates a new control. It cannot be assumed to recover the archived trained parameters.

From the experiments directory, with Git, the declared Python environment and the upstream dependencies installed, the source-only control can be launched as follows.

```sh
git clone https://github.com/KingJamesSong/OrientationDiffusion.git external/OrientationDiffusion
git -C external/OrientationDiffusion checkout --detach 1c9af47aef3c2fe78edadf3c8fb3bb286bf4db2b
make kod-source
```

The training adapter is `cdgauge_v5/scripts/kod_train.py`. Its `--dataset-path` argument expects the parent of a CIFAR-10 batch folder with the checksums in the adapter. The separate `kod_cifar_from_hf_cache.py` helper converts the identified Arrow cache release to this layout. The upstream training environment also uses TensorBoard, pytorch-fid, einops, lmdb and its dataset dependencies. Two import shims are in `cdgauge_v5/vendor/kod_shim`. They supply no learned components. To test a retrained checkpoint, set its path in `cdgauge_v5/configs/external_kod_sampler.yaml` and run `make kod`.

## AKOrN

The [AKOrN snapshot](https://github.com/autonomousvision/akorn/tree/eabbe2728c5b83836ce44f6d780b7cc37eea2a31) is the reference for the sphere-valued layer. The archived summary 20261027T040253 records the digest of the separate, self-trained epoch-49 checkpoint. Its bytes are unavailable in the study snapshot.

```sh
git clone https://github.com/autonomousvision/akorn.git external/akorn
git -C external/akorn checkout --detach eabbe2728c5b83836ce44f6d780b7cc37eea2a31
```

Use the upstream synthetic-object training environment and recipe. The helper `cdgauge_v5/scripts/akorn_tetrominoes.py` accepts a local `--source` TFRecord and `--output-dir` for the split arrays. The trained checkpoint path and first-layer dimensions are in `cdgauge_v5/configs/external_akorn.yaml`. Run `make akorn` with those assets present. A radial zero of an ambient derivative provides no evidence of a sign change on the sphere.
