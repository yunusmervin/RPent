PYTHON ?= $(abspath .venv/bin/python)
UV ?= uv
RUFF ?= ruff

.PHONY: test test-memory lint e2e package

test:
	cd embodiment/rpent && $(PYTHON) -m pytest tests/unit_tests/ -q
	$(MAKE) -C memory-kernel test

test-memory:
	cd embodiment/rpent && $(PYTHON) -m pytest tests/unit_tests/ -k "memory or episode" -q

lint:
	$(RUFF) check .

e2e:
	$(PYTHON) tools/e2e_dsh_rpent.py --local

package:
	$(MAKE) -C memory-kernel package
