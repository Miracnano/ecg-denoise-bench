.DEFAULT_GOAL := help

PYTHON ?= python
BENCH_OUT ?= results/results.csv
BENCH_ARGS ?=
# Yeni veri mevcut doğrulanmış veri kümesinden ayrı üretilir.
DATA_OUT ?= data/processed_candidate

.PHONY: help bench app test data

help:
	@echo "make bench : evaluate the existing dataset and trained checkpoint"
	@echo "make app   : start the local Streamlit viewer on 127.0.0.1:8501"
	@echo "make test  : run the unittest suite"
	@echo "make data  : generate data in DATA_OUT (default: data/processed_candidate)"
	@echo "Overrides: PYTHON, BENCH_OUT, BENCH_ARGS, DATA_OUT; see README.md"

bench:
	"$(PYTHON)" -B -m src.benchmark --out "$(BENCH_OUT)" $(BENCH_ARGS)

app:
	"$(PYTHON)" -B -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501

test:
	"$(PYTHON)" -B -m unittest discover -s tests -v

data:
	"$(PYTHON)" -B -m src.make_dataset --seed 42 --out "$(DATA_OUT)"
