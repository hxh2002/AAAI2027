PYTHON ?= python3
export PYTHONDONTWRITEBYTECODE := 1
.DEFAULT_GOAL := papers
.PHONY: papers release verify figures audit
papers:
	$(PYTHON) build.py
release:
	$(PYTHON) build.py --release
	$(PYTHON) package_experiments.py
verify:
	$(PYTHON) verify_release.py
figures:
	$(MAKE) -C experiments figures PYTHON="$(PYTHON)"
audit:
	$(MAKE) -C experiments audit PYTHON="$(PYTHON)"
