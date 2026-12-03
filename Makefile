PYTHON ?= $(abspath .venv/bin/python)
UV ?= uv
RUFF ?= $(abspath .venv/bin/ruff)
E2E_SERVICE_PYTHON ?= $(abspath deploy/process/.venv/bin/python)
E2E_MODEL_DIR ?= $(abspath deploy/models/Qwen3-VL-Embedding-2B)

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
	$(PYTHON) tests/e2e/memory_dual_path.py --service-python "$(E2E_SERVICE_PYTHON)" --model-dir "$(E2E_MODEL_DIR)"
	$(PYTHON) tests/e2e/memory_sync_hot_window.py --service-python "$(E2E_SERVICE_PYTHON)" --model-dir "$(E2E_MODEL_DIR)"
	$(PYTHON) tests/e2e/memory_data_pipeline.py --service-python "$(E2E_SERVICE_PYTHON)" --model-dir "$(E2E_MODEL_DIR)"
	$(PYTHON) tests/e2e/memory_fleet.py --service-python "$(E2E_SERVICE_PYTHON)" --model-dir "$(E2E_MODEL_DIR)"

package:
	$(MAKE) -C memory-kernel package
	deploy/packaging/build_process_package.sh
	deploy/packaging/build_docker_package.sh
