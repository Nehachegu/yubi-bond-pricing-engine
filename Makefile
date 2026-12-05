VENV := .venv
PY   := $(VENV)/bin/python

.PHONY: run test docker
$(PY): requirements.txt
	python3 -m venv $(VENV)
	$(PY) -m pip install -q -r requirements.txt
	@touch $(PY)

run: $(PY)      ## end-to-end demo on sample data (isolated venv, pinned deps, <1 min)
	PYTHONPATH=src $(PY) -m bondengine demo --data data --out results
test: $(PY)
	PYTHONPATH=src $(PY) -m pytest tests -q
docker:         ## containerised equivalent
	docker build -t yubi-p1 . && docker run --rm yubi-p1
