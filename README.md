# ICMR STW Clinical Q&A — a provenance-first knowledge graph

A question-answering system over official **ICMR Standard Treatment Workflows (STWs)**. It parses the
poster PDFs, extracts a clinical knowledge graph with LLM triple extraction, retrieves with a hybrid
GraphRAG strategy, and answers **only from retrieved STW text** with page-level citations. Doses are
copied verbatim and out-of-scope questions are refused.

> Decision support only. ICMR STWs are advisory and do not replace clinical judgement.

## Problem statement

Clinicians need fast, trustworthy answers from India's STWs, but the documents are dense one-page
flowcharts. Plain RAG over them is weak: the layout is boxed, doses are easy to lose, and retrieval
gives no structured trace of *why* an answer is supported. This project builds a small but complete
pipeline that (1) preserves section/box structure, (2) extracts an explicit clinical graph with
verbatim provenance for every edge, and (3) answers with citations that are checked against the
retrieved evidence.

## Architecture

```mermaid
flowchart LR
    A[ICMR STW PDFs<br/>data/raw] --> B[ingest/parse.py<br/>layout blocks → sections → chunks]
    B --> C[data/processed/chunks.jsonl]
    C --> D[kg/extract.py<br/>LLM triples + evidence filter]
    D --> E[data/processed/extractions.jsonl]
    E --> F[kg/build.py<br/>normalise + embed-merge]
    F --> G[(GraphStore<br/>NetworkX MultiDiGraph)]
    G --> H[data/graph/graph.json + .graphml + viz/]
    Q[Question] --> R[qa/retrieve.py]
    G --> R
    C --> R
    R --> S[qa/answer.py<br/>grounded answer + citation check]
    S --> T[CLI / Streamlit UI]
    T --> U[eval/run_eval.py<br/>judge + citation + refusal metrics]
```

### Modules

| Path | Responsibility |
|---|---|
| `scripts/download_stws.py` | Polite downloader for the ICMR STW page |
| `ingest/parse.py` | PyMuPDF block extraction, reading order, heading detection, disclaimer stripping, ~400-token section chunks |
| `kg/schema.py` | Fixed pydantic ontology, provenance model, intent → edge map |
| `kg/extract.py` | JSON-mode LLM triple extraction, evidence-substring filter, resumable JSONL |
| `kg/build.py` | Synonym normalisation, embedding merge (>0.92), graph build, stats, pyvis views |
| `kg/store.py` | `GraphStore` interface + `NetworkXGraphStore` (Neo4j-swappable) |
| `qa/retrieve.py` | Entity/intent linking, 1–2 hop graph retrieval, vector retrieval, token-capped merge |
| `qa/answer.py` | Grounded answering, exact refusal, citation verification, disclaimer |
| `app/cli.py`, `app/ui.py` | CLI and Streamlit UI |
| `eval/run_eval.py` | 3-mode evaluation and `results.md` |

## Ontology

Node types: `Condition, Symptom, Sign, Investigation, Drug, DosageRegimen, Procedure, RedFlag,
ReferralCriterion, CareLevel (Primary/Secondary/Tertiary), PatientGroup (adult/child/pregnant),
SourceChunk`.

| Edge | Meaning |
|---|---|
| `HAS_SYMPTOM` | condition → symptom/sign |
| `DIAGNOSED_BY` | condition → investigation/procedure |
| `TREATED_WITH` | condition → drug/procedure |
| `HAS_DOSAGE` | drug → dosage regimen (verbatim text) |
| `FIRST_LINE_FOR` | drug/procedure → condition |
| `CONTRAINDICATED_IN` | drug/intervention → condition/patient group |
| `HAS_RED_FLAG` | condition → red flag |
| `REFER_IF` | condition/red flag → referral criterion |
| `MANAGED_AT` | condition/procedure → care level |
| `APPLIES_TO` | clinical item → patient group |
| `COMPLICATION_OF` | complication → condition |
| `SUPPORTED_BY` | any clinical node/edge → `SourceChunk` |

Every extracted edge stores `{doc, page, chunk_id, evidence}` where `evidence` is a **verbatim span of
at most 30 words** from the chunk. Triples whose evidence is not a substring after whitespace
normalisation are dropped and the drop rate is logged.

## Corpus

10 single-condition STWs across nephrology, pulmonology, cardiology and obstetrics (177 chunks).
Full list with ICD codes and source URLs: [`data/CORPUS.md`](data/CORPUS.md). The other 166
downloaded PDFs are parked in `data/raw_unused/` because of the Groq free-tier token budget.

## How to run

```bash
cp .env.example .env            # 1. add GROQ_API_KEY
pip install -r requirements.txt # 2. install
make data                       # 3. download PDFs (optional: data is reproducible)
make parse graph                # 4. chunks -> triples -> graph
python -m app.cli ask "What is the first-line management of hyperkalemia in AKI?"
```

Optional:

```bash
streamlit run app/ui.py     # UI with citations, evidence panel, graph view, 3 modes
make eval                   # 3-mode evaluation -> eval/results.md
make test                   # pytest (no network, no Groq calls)
```

`make all` runs `data → parse → graph → eval`.

## Groq models and token usage

Requested defaults were validated at startup against `GET /openai/v1/models`. This account exposes
only `openai/gpt-oss-120b`, `openai/gpt-oss-20b` and `qwen/qwen3.8-27b`, so:

| Stage | Requested | Used | Why |
|---|---|---|---|
| Extraction | `llama-3.3-70b-versatile` | `openai/gpt-oss-20b` (substitution logged) | cheapest capable JSON extractor; 8k TPM |
| Answering | `openai/gpt-oss-120b` | `openai/gpt-oss-120b` | strongest available grounded answerer |
| Judging | `llama-3.3-70b-versatile` | `qwen/qwen3.8-27b` | independent of the answerer; separate quota |

All calls are `temperature=0` with `seed=42`, disk-cached by SHA-256 of `(model, messages)`, throttled
to 25 req/min and ~6k tokens/min, with `Retry-After` / exponential backoff on 429. `reasoning_effort=low`
is set for gpt-oss so JSON output is not truncated by hidden reasoning tokens.

Token usage per stage is printed by every make target (see `eval/results.md` for the eval run).
Extraction consumed ~200k tokens for 160/177 chunks before hitting gpt-oss-20b's 200k/day cap; the
remaining chunks were completed on `qwen/qwen3.8-27b`, demonstrating the resumable design.

## Sample questions

_(filled from the final run)_

## Evaluation

_(filled from `eval/results.md`)_

## Design decisions and trade-offs

_(filled after evaluation)_

## Limitations

_(filled after evaluation)_

## Next steps

_(filled after evaluation)_
