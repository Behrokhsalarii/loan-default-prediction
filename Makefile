# Loan default prediction - reproducible pipeline.
#
#   make reproduce   fetch + verify data, audit, ablations, train, locked test, fairness/SHAP, report
#   make test        unit + integration tests
#   make clean       remove generated outputs (keeps the raw data)
#
# Every target is idempotent and logs to reports/logs/. Steps are numbered because the order
# matters: no model is trained before the leakage audit, and the test split is opened once.

SHELL := /bin/bash
PY ?= python
LOG_DIR := reports/logs
SRC := PYTHONPATH=src

.PHONY: help reproduce data audit ablation train test-eval fairness explain report test ci clean all

help:
	@echo "Targets:"
	@echo "  make reproduce   full pipeline (data -> report)"
	@echo "  make data        fetch + verify the raw dataset"
	@echo "  make audit       data contract, missingness/leakage audit, admissibility matrix"
	@echo "  make ablation    cohort sensitivity, preprocessing placement, leakage ladder"
	@echo "  make train       imbalance axis, nested tuning, calibration, threshold, artifact"
	@echo "  make test-eval   single locked-test evaluation"
	@echo "  make fairness    fairness audit, proxy review, permutation importance, SHAP"
	@echo "  make report      report + README results block + model card"
	@echo "  make test        pytest suite"
	@echo "  make clean       remove generated outputs"

$(LOG_DIR):
	@mkdir -p $(LOG_DIR)

data: | $(LOG_DIR)
	@$(SRC) $(PY) scripts/00_fetch_data.py 2>&1 | tee $(LOG_DIR)/00_fetch_data.log

audit: data
	@$(SRC) $(PY) scripts/01_audit.py 2>&1 | tee $(LOG_DIR)/01_audit.log

ablation: audit
	@$(SRC) $(PY) scripts/02_ablation.py 2>&1 | tee $(LOG_DIR)/02_ablation.log

train: ablation
	@$(SRC) $(PY) scripts/03_train.py 2>&1 | tee $(LOG_DIR)/03_train.log

test-eval: train
	@$(SRC) $(PY) scripts/04_locked_test.py 2>&1 | tee $(LOG_DIR)/04_locked_test.log

fairness: test-eval
	@$(SRC) $(PY) scripts/05_fairness_explain.py 2>&1 | tee $(LOG_DIR)/05_fairness_explain.log

report: fairness
	@$(SRC) $(PY) scripts/06_report.py 2>&1 | tee $(LOG_DIR)/06_report.log

reproduce: report
	@echo ""
	@echo "Reproduction complete. Review:"
	@echo "  reports/model_report.md   (the deliverable)"
	@echo "  README.md                 (results block regenerated)"
	@echo "  artifacts/model_card.json (hashes, versions, threshold, limitations)"
	@echo "  results/*.json            (machine-readable evidence for every number)"

test:
	@$(SRC) $(PY) -m pytest -q tests

ci: test
	@$(SRC) $(PY) scripts/00_fetch_data.py --check

clean:
	@rm -rf results reports/figures reports/logs reports/README_RESULTS.md \
	        artifacts/loan_default_scorer_v1.joblib artifacts/model_card.json \
	        artifacts/LOCKED_TEST_EVALUATIONS.json artifacts/training_summary.json \
	        data/processed .pytest_cache
	@find . -name "__pycache__" -type d -prune -exec rm -rf {} +
	@echo "Cleaned generated outputs (raw data kept)."
