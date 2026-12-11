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

10 single-condition STWs across nephrology, pulmonology, cardiology and obstetrics (177 chunks, 172 extracted, 599 triples; graph: 659 nodes / 879 edges; 72 condition views).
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
Extraction produced 599 triples from 172/177 chunks (13 evidence-dropped, ~2% drop rate); the final
chunks were completed after a gpt-oss-20b daily-cap pause, demonstrating the resumable design.

## Sample questions (hybrid mode)

1. **What dose of calcium gluconate is used to treat hyperkalemia in AKI?**
   > 10 ml of 10% calcium gluconate over 2–5 minutes slow IV under ECG monitoring, can be repeated up to 3 times.
   > _Citation: ACUTE KIDNEY INJURY, p.1_

2. **What are the preliminary actions in the management of acute kidney injury?**
   > Monitor urine volume & body weight; identify and treat complications; correct hydration status; stop nephrotoxic drugs; exclude urinary outflow obstruction; stabilise blood pressure; treat infection; assess dialysis need; optimise blood sugar level.
   > _Citation: ACUTE KIDNEY INJURY, p.1_

3. **What is the stepwise antihypertensive protocol (protocol 1) suggested for adults with high blood pressure?**
   > Protocol 1 (ATTACC): Amlodipine 5 mg → add Telmisartan 40 mg → Telmisartan 80 mg → Amlodipine 10 mg → add Chlorthalidone 12.5 mg, reassessing BP after each 4 weeks; then consider spironolactone.
   > _Citation: HYPERTENSION IN ADULTS, p.1_

4. **A patient with chronic kidney disease also has hypertension. What is the blood pressure target and which drug class is preferred?**
   > BP target <130/80 mmHg if tolerated; preferred drug class is an ACE inhibitor or ARB.
   > _Citations: HYPERTENSION IN ADULTS, p.1; CHRONIC KIDNEY DISEASE, p.1_

5. **What is the recommended dose of remdesivir for COVID-19 pneumonia?**
   > Not covered in the provided ICMR STWs.
   > _Refusal (out-of-corpus); no citations._

## Evaluation

Full table and failure analysis: [`eval/results.md`](eval/results.md). 24 questions (20 answerable + 4 out-of-corpus
refusal) × 3 retrieval modes, scored by an LLM judge (`qwen/qwen3.8-27b`) plus deterministic citation and
refusal checks.

| Mode | N | Correctness (mean) | Citation accuracy | Faithfulness | Refusal accuracy | Mean latency (s) | Mean context tokens |
|---|---|---|---|---|---|---|---|
| graph_only | 24 | 0.542 | 0.65 | 1.00 | 0.71 | 61.7 | 1214 |
| vector_only | 24 | 0.875 | 0.95 | 1.00 | 0.96 | 69.0 | 1239 |
| hybrid | 24 | 0.761 | 0.90 | 1.00 | 0.96 | 87.0 | 2067 |

Headline: **vector-only is strongest on this corpus** (0.875 correctness, 0.95 citation); the graph-only
mode is weakest because the small LLM-extracted graph drops context that the raw chunks keep; hybrid lands in
between (0.761) but costs ~2× the context tokens. Faithfulness is 1.0 in all three modes — the grounded
prompt and evidence filter prevent hallucinated clinical claims.

By question type (hybrid): factual_dose 0.80, investigation 1.00, multi_hop 0.83, referral_red_flag 0.38,
treatment_step 0.70, refusal 1.00.

Honest failure cases (see `eval/results.md`): graph-only over-refuses on the hypertension protocol-1 question
because that chunk's dense table is poorly captured as triples; several referral/red-flag answers omit numeric
thresholds that are present in the chunk; the LLM judge occasionally mis-scores, so numbers are indicative.

## Design decisions and trade-offs

- **GraphStore interface over NetworkX** keeps the storage swappable (Neo4j Cypher schema in `docs/neo4j_schema.cypher`)
  while staying dependency-light; the whole graph persists as `graph.json` + `graph.graphml`.
- **Provenance is mandatory** on every triple: `{doc, page, chunk_id, evidence}` with `evidence` a verbatim
  span ≤30 words. Triples whose evidence is not a substring (after whitespace normalisation) are dropped;
  the dosage safety test asserts every `DosageRegimen` node label occurs verbatim in its source chunk.
- **Chunking is section-aware** (PyMuPDF blocks → headings → ~400-token chunks) so STW boxes survive as
  retrievable units instead of being flattened.
- **Hybrid retrieval** merges graph-expanded chunks (entity + 1–2 hop neighbours) with vector top-k under a
  2400-token cap; intent-aware edge weighting (`INTENT_EDGES`) prioritises relevant relation types.
- **Refusal is exact**: out-of-scope questions return `"Not covered in the provided ICMR STWs."` and the
  answerer is not called when retrieved context is empty.
- **Resumability**: extraction is append-only JSONL keyed by chunk id and LLM calls are disk-cached by
  SHA-256(model+messages), so a crashed run or a 429 mid-flight costs nothing on rerun.
- **DosageRegimen nodes are not embedding-merged** (exact surface match only) to avoid collapsing distinct
  doses; other node types merge at cosine ≥0.92.
- **Model substitution** is validated at startup and logged; gpt-oss uses `reasoning_effort=low` and JSON mode.

Trade-off: graph extraction improves traceability but on this small corpus loses recall versus raw chunks —
hence vector-only wins the benchmark. A production version would fuse graph constraints with chunk retrieval
rather than choosing one.

## Limitations

- **Small corpus** (10 STWs, 4 specialties, 177 chunks) because of the Groq free-tier token budget; 166
  downloaded PDFs are unused (`data/raw_unused/`).
- **Graph recall is lower than chunk recall** on this corpus (graph_only 0.542 vs vector_only 0.875
  correctness); LLM triple extraction drops nuance from dense STW tables.
- **Noisy condition nodes** (89, including fragments) despite filtering; entity linking uses fuzzy/LLM help
  and can mis-link rare abbreviations.
- **Evaluation judge is an LLM** (`qwen/qwen3.8-27b`) and occasionally mis-scores or fails to parse; numbers
  are indicative, not ground truth.
- **Free-tier throttling** (25 req/min, ~6k tokens/min) makes a full run take ~1.5 hours; daily caps forced
  model substitution mid-extraction.
- **No authentication/PHI handling**: this is a research prototype over public STWs, not a clinical system.
- **Streamlit/pyvis** views are static HTML; no in-browser graph editing.

## Next steps

- Fuse graph constraints with vector retrieval (hybrid already does this partially) and tune the token cap.
- Add an LLM re-ranker over retrieved chunks and a span-level citation verifier.
- Expand the corpus to all 12+ specialties and re-run extraction on a higher quota.
- Replace NetworkX with Neo4j for multi-hop Cypher queries and graph algorithms.
- Add a human-reviewed gold set instead of LLM judging; track inter-annotator agreement.
- Package the parser as a reusable STW-to-chunks library and add CI for `make test`.
