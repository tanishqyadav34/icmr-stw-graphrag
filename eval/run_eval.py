"""Evaluation harness.

For every question and each retrieval mode (graph_only, vector_only, hybrid):
  * answer with the grounded pipeline (cached LLM calls),
  * score answer correctness with JUDGE_MODEL against a rubric (0 / 0.5 / 1),
  * score faithfulness of claims to the retrieved context (0 / 1),
  * compute citation accuracy deterministically against the gold doc+page,
  * compute refusal accuracy for out-of-corpus questions,
  * record latency and context-token estimates.

Writes eval/results.json (raw) and eval/results.md (comparison + failure cases).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import threading
import time
from collections import defaultdict
from pathlib import Path

import config
import llm
from qa.answer import REFUSAL, answer_question
from qa.retrieve import retrieve

log = logging.getLogger(__name__)

QUESTIONS = config.EVAL_DIR / "questions.jsonl"
RESULTS_JSON = config.EVAL_DIR / "results.json"
RESULTS_MD = config.EVAL_DIR / "results.md"

JUDGE_PROMPT = """You are a strict clinical evaluation judge. Compare a candidate answer with the gold answer,
using ONLY the provided ICMR STW context as ground truth.
Return exactly three lines:
CORRECTNESS: <0 or 0.5 or 1>
FAITHFUL: <0 or 1>
RATIONALE: <one short sentence>
CORRECTNESS rubric: 1 = all key clinical facts/doses match the gold; 0.5 = partially correct or minor omission;
0 = wrong, missing, or contradicts the gold. A refusal when the question is out of scope is CORRECTNESS 1 only if
the gold answer is also the refusal string.
FAITHFUL is 1 only if every clinical claim in the candidate is supported by the context, else 0."""


def load_questions(limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in QUESTIONS.open(encoding="utf-8") if line.strip()]
    return rows[:limit] if limit else rows


def judge(question: dict, candidate: str, context: str) -> dict:
    """Score one answer with the judge model. Returns correctness/faithful/rationale."""
    user = (
        f"QUESTION: {question['question']}\n"
        f"GOLD ANSWER: {question['gold_answer']}\n"
        f"CANDIDATE: {candidate[:2500]}\n"
        f"CONTEXT:\n{context[:3000]}"
    )
    try:
        raw = llm.chat(
            [{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": user}],
            model=config.JUDGE_MODEL, stage="judge", max_tokens=300,
        )
    except Exception as exc:  # noqa: BLE001
        log.error("judge failed for %s: %s", question["id"], exc)
        return {"correctness": None, "faithful": None, "rationale": f"judge failed: {exc}"}

    def num(key: str) -> float | None:
        m = re.search(rf"{key}\s*:\s*([01](?:\.5)?)", raw, re.I)
        return float(m.group(1)) if m else None

    rationale = ""
    m = re.search(r"RATIONALE\s*:\s*(.+)", raw, re.I | re.S)
    if m:
        rationale = " ".join(m.group(1).split())[:300]
    return {"correctness": num("CORRECTNESS"), "faithful": num("FAITHFUL"), "rationale": rationale}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", default="graph_only,vector_only,hybrid")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=str(RESULTS_JSON))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    llm.verify_models()
    questions = load_questions(args.limit)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    log.info("evaluating %d questions x %d modes", len(questions), len(modes))

    # Resume: keep results already computed for this (mode, id) pair.
    out_path = Path(args.out)
    records: list[dict] = []
    if out_path.exists():
        try:
            records = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            records = []
    done = {(r["mode"], r["id"]) for r in records}
    lock = threading.Lock()

    def checkpoint() -> None:
        with lock:
            ordered = sorted(records, key=lambda r: (modes.index(r["mode"]), r["id"]))
        out_path.write_text(json.dumps(ordered, indent=1, ensure_ascii=False), encoding="utf-8")

    def evaluate_mode(mode: str) -> None:
        for q in questions:
            if (mode, q["id"]) in done:
                continue
            start = time.perf_counter()
            try:
                result = retrieve(q["question"], mode=mode)
                ans = answer_question(q["question"], mode=mode, result=result)
            except llm.DailyQuotaExhausted as exc:
                log.error("daily quota exhausted during %s %s: %s", mode, q["id"], exc)
                return
            except Exception as exc:  # noqa: BLE001
                log.error("failed %s %s: %s", mode, q["id"], exc)
                continue

            cited = {(c["doc"].upper(), int(c["page"])) for c in ans.citations}
            if q["answerable"]:
                expected = (q["gold_doc"].upper(), int(q["gold_page"]))
                citation_hit = 1 if expected in cited else 0
            else:
                citation_hit = None

            verdict = judge(q, ans.answer, result.context)
            refusal_ok = ans.refused if not q["answerable"] else (not ans.refused)
            rec = {
                "id": q["id"], "type": q["type"], "mode": mode, "answerable": q["answerable"],
                "question": q["question"], "gold_answer": q["gold_answer"],
                "answer": ans.answer, "citations": ans.citations,
                "invalid_citations": ans.invalid_citations, "uncited": ans.uncited,
                "refused": ans.refused, "refusal_ok": refusal_ok,
                "correctness": verdict["correctness"], "faithful": verdict["faithful"],
                "rationale": verdict["rationale"], "citation_hit": citation_hit,
                "latency_s": round(time.perf_counter() - start, 3),
                "context_tokens": ans.tokens_estimate,
            }
            with lock:
                records.append(rec)
            checkpoint()
            log.info("[%s] %s corr=%s cit=%s ref=%s %.1fs",
                     mode, q["id"], rec["correctness"], citation_hit, ans.refused, rec["latency_s"])

    threads = [threading.Thread(target=evaluate_mode, args=(m,), name=f"eval-{m}") for m in modes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    checkpoint()
    records = json.loads(out_path.read_text(encoding="utf-8"))
    write_markdown(records, len(questions), modes)
    llm.log_usage_summary()
    return 0


def _mean(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return round(statistics.mean(clean), 3) if clean else None


def write_markdown(records: list[dict], n_questions: int, modes: list[str]) -> None:
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_mode[r["mode"]].append(r)

    lines = [
        "# Evaluation results", "",
        f"{n_questions} questions x {len(modes)} retrieval modes. Scores: correctness 0/0.5/1 (LLM judge, "
        f"`{config.JUDGE_MODEL}`), citation accuracy is exact gold doc+page match, refusal accuracy is whether "
        "the model refused exactly when the question is out of corpus (and did not refuse in-corpus questions).",
        "",
        "| Mode | N | Correctness (mean) | Citation accuracy | Faithfulness | Refusal accuracy | Mean latency (s) | Mean context tokens |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode in modes:
        rs = by_mode.get(mode, [])
        if not rs:
            continue
        ans = [r for r in rs if r["answerable"] and r["citation_hit"] is not None]
        cit = sum(r["citation_hit"] for r in ans) / len(ans) if ans else float("nan")
        ref = sum(1 for r in rs if r["refusal_ok"]) / len(rs)
        lines.append(
            f"| {mode} | {len(rs)} | {_mean([r['correctness'] for r in rs])} | "
            f"{cit:.2f} | {_mean([r['faithful'] for r in rs])} | {ref:.2f} | "
            f"{_mean([r['latency_s'] for r in rs])} | {int(_mean([r['context_tokens'] for r in rs]) or 0)} |"
        )

    # per-type breakdown for the hybrid mode
    lines += ["", "## Correctness by question type (hybrid)", "", "| Type | N | Mean correctness | Citation accuracy |", "|---|---|---|---|"]
    hybrid = [r for r in by_mode.get("hybrid", [])]
    for qtype in sorted({r["type"] for r in hybrid}):
        rs = [r for r in hybrid if r["type"] == qtype]
        ans = [r for r in rs if r["answerable"] and r["citation_hit"] is not None]
        cit = sum(r["citation_hit"] for r in ans) / len(ans) if ans else float("nan")
        lines.append(f"| {qtype} | {len(rs)} | {_mean([r['correctness'] for r in rs])} | {cit:.2f} |")

    failures = [r for r in records if (r["correctness"] is not None and r["correctness"] < 1)
                or r["citation_hit"] == 0 or r["refusal_ok"] is False]
    seen: set[str] = set()
    picked: list[dict] = []
    for r in failures:
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        picked.append(r)
        if len(picked) >= 5:
            break

    lines += ["", "## Failure cases (honest analysis)", ""]
    if not picked:
        lines.append("No failures recorded.")
    for r in picked:
        lines += [
            f"### {r['id']} ({r['type']}, {r['mode']}) — correctness {r['correctness']}, citation_hit {r['citation_hit']}",
            f"- Question: {r['question']}",
            f"- Gold: {r['gold_answer']}",
            f"- Model: {' '.join(r['answer'].split())[:700]}",
            f"- Judge: {r['rationale']}",
            f"- Analysis: {'refused an in-corpus question (over-refusal)' if r['answerable'] and r['refused'] else ('failed to refuse an out-of-corpus question' if not r['answerable'] and not r['refused'] else ('citation did not map to the gold doc/page' if r['citation_hit'] == 0 else 'content gap or partial match'))}.",
            "",
        ]

    usage = llm.usage_summary()
    lines += ["", "## Token usage by stage (this run)", "", "| Stage | Calls | Prompt tokens | Completion tokens | Cache hits |", "|---|---|---|---|---|"]
    for stage, u in usage.items():
        lines.append(f"| {stage} | {u['calls']} | {u['prompt']} | {u['completion']} | {u['cache_hits']} |")

    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("wrote %s", RESULTS_MD)


if __name__ == "__main__":
    raise SystemExit(main())
