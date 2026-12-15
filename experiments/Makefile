PYTHON ?= python3
.DEFAULT_GOAL := report
V := cdgauge_v6
W := $(V)/weights
OUT ?= work
export OMP_NUM_THREADS := 2
export OPENBLAS_NUM_THREADS := 2
export TORCH_COMPILE_DISABLE := 1
export PYTHONPATH := $(CURDIR)/cdgauge_v6:$(CURDIR)/cdgauge_v5:$(PYTHONPATH)
.PHONY: report compare archived-quality verify pure checks tests figures run smoke assets widths generation fid quality archived-fid sweep otflow
report:
	$(PYTHON) $(V)/report.py $(OUT)/tables
pure:
	$(PYTHON) $(V)/verify.py --pure
verify:
	$(PYTHON) $(V)/verify.py
checks:
	$(PYTHON) $(V)/verify.py --torch
tests:
	$(PYTHON) -m pytest -q -rs $(V)/tests cdgauge_v5/tests
figures:
	$(PYTHON) $(V)/figures.py
smoke:
	$(PYTHON) $(V)/generate.py $(W) $(OUT)/smoke --smoke
	$(PYTHON) $(V)/sweep.py --weights $(W) --scheme euler10 --count 1
assets:
	$(PYTHON) $(V)/assets.py $(W) --metrics
widths:
	$(PYTHON) $(V)/assets.py $(W) --all-widths
	$(PYTHON) $(V)/patterns.py $(W)
	$(PYTHON) $(V)/checkpoint.py $(W) --all-widths
generation:
	$(PYTHON) $(V)/generate.py $(W) $(OUT)/generated
	$(PYTHON) $(V)/paired.py $(OUT)/generated $(OUT)/paired
	$(PYTHON) $(V)/observables.py $(OUT)/paired > $(OUT)/paired/observables.json
fid: assets
	$(PYTHON) $(V)/quality.py $(OUT)/generated $(W) $(OUT)/fid --stats $(W)/cifar10_clean_train_32.npz
archived-fid: assets
	$(PYTHON) $(V)/quality.py $(V)/data/pixels.npz $(W) $(OUT)/archive --stats $(W)/cifar10_clean_train_32.npz
compare: archived-fid
	$(PYTHON) $(V)/compare.py $(V)/data/pixels.npz $(OUT)/generated $(W) $(OUT)/archive $(OUT)/comparison
archived-quality:
	$(PYTHON) $(V)/assets.py $(W) --metrics --training-images
	$(PYTHON) $(V)/quality.py $(V)/data/pixels.npz $(W) $(OUT)/archived-quality --stats $(W)/cifar10_clean_train_32.npz --reference $(W)/cifar10/train --bootstrap 200
quality:
	$(PYTHON) $(V)/assets.py $(W) --metrics --training-images
	$(PYTHON) $(V)/quality.py $(OUT)/generated $(W) $(OUT)/quality --stats $(W)/cifar10_clean_train_32.npz --reference $(W)/cifar10/train --bootstrap 200
sweep:
	$(PYTHON) $(V)/sweep.py --weights $(W) --scheme all --count 160
otflow:
	$(PYTHON) -m cdgauge_v5.external.runner cdgauge_v5/configs/external_otflow.yaml --resume-latest
	$(PYTHON) -m cdgauge_v5.external.runner cdgauge_v5/configs/external_otflow_sweep.yaml --resume-latest
run:
	$(MAKE) report checks tests widths
	$(MAKE) generation
	$(MAKE) quality
	$(MAKE) sweep
	$(MAKE) otflow

.PHONY: kod-source kod akorn
kod-source:
	$(PYTHON) -m cdgauge_v5.external.runner cdgauge_v5/configs/external_kod.yaml --resume-latest
kod:
	$(PYTHON) -m cdgauge_v5.external.runner cdgauge_v5/configs/external_kod_sampler.yaml --resume-latest
akorn:
	$(PYTHON) -m cdgauge_v5.external.runner cdgauge_v5/configs/external_akorn.yaml --resume-latest

.PHONY: theory audit
theory:
	$(PYTHON) $(V)/charts.py
	$(PYTHON) $(V)/patterns.py
	$(PYTHON) $(V)/right_inverse.py
	$(PYTHON) $(V)/threshold.py

audit:
	$(PYTHON) -m pytest -q $(V)/tests
	$(PYTHON) $(V)/extract.py cdgauge_v5
	$(PYTHON) $(V)/crosscheck.py
	$(PYTHON) $(V)/report.py $(OUT)/tables
