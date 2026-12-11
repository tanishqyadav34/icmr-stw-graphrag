SHELL := /bin/bash
PY := python
export PYTHONIOENCODING := utf-8
export PYTHONUTF8 := 1

.PHONY: setup data parse graph ask ui eval test all clean

setup:            ## create venv (optional) and install pinned deps + .env
	$(PY) -m pip install -r requirements.txt
	@test -f .env || (cp .env.example .env && echo "Created .env - add your GROQ_API_KEY")

data:             ## download ICMR STW PDFs into data/raw
	$(PY) scripts/download_stws.py

parse:            ## parse PDFs -> data/processed/chunks.jsonl
	$(PY) -m ingest.parse

graph:            ## extract triples, normalise, build graph + viz -> data/graph
	$(PY) -m kg.build

ask:              ## ask a question, e.g. make ask Q="..."
	$(PY) -m app.cli ask "$(Q)"

ui:               ## launch Streamlit UI
	streamlit run app/ui.py

eval:             ## run evaluation over 3 retrieval modes -> eval/results.md
	$(PY) -m eval.run_eval

test:             ## run test suite (no network / no Groq calls)
	$(PY) -m pytest -q

all: data parse graph eval  ## end-to-end pipeline

clean:            ## remove generated artifacts (keeps raw PDFs)
	rm -rf data/processed data/graph data/cache
