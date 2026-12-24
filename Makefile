PY ?= .venv/bin/python

.PHONY: setup data train evaluate shapes cost tagger leak diagram pretrained api smoke test all clean

setup:
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) scripts/prepare_corpus.py

train:
	mkdir -p results models
	$(PY) scripts/train_lm.py --epochs 120 --patience 20 --seeds 0,1,2 2>&1 | tee results/train_log.txt

evaluate:
	$(PY) scripts/evaluate_lm.py

shapes:
	$(PY) scripts/shape_walkthrough.py

cost:
	$(PY) scripts/attention_experiments.py

tagger:
	$(PY) scripts/train_tagger.py 2>&1 | tee results/tagging_train.log

leak:
	$(PY) scripts/leakage_demo.py

diagram:
	$(PY) scripts/make_diagram.py

# Optional: needs torch/transformers and ~500 MB of weights.
pretrained:
	$(PY) scripts/inspect_pretrained.py

api:
	$(PY) scripts/serve.py --port 8017

# Starts the API, records real request bodies (including 422s), stops it again.
smoke:
	@$(PY) scripts/serve.py --port 8017 > /tmp/day17_uvicorn.log 2>&1 & \
	pid=$$!; sleep 3; \
	$(PY) scripts/api_smoke.py --base http://127.0.0.1:8017; \
	kill $$pid

test:
	$(PY) -m pytest 2>&1 | tee results/test_output.txt

all: data train leak evaluate shapes cost tagger diagram test

clean:
	rm -rf .pytest_cache results models
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
