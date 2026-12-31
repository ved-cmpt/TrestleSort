PORT ?= 8501
PYTHON ?= python3.11

.PHONY: setup demo develop test verify serve reproduce track

setup demo develop test verify reproduce track:
	$(PYTHON) tasks.py $@

serve:
	$(PYTHON) tasks.py serve --port $(PORT)
