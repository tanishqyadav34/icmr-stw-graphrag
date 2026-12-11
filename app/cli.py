"""Command-line interface.

Usage:
    python -m app.cli ask "What is the first-line management of hyperkalemia in AKI?"
    python -m app.cli ask "..." --mode graph_only --evidence
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import config
import llm
from qa.answer import answer_question


def _render(ans, evidence: bool) -> str:
    out = [ans.answer, ""]
    if ans.citations:
        out.append("Citations: " + "; ".join(f"[{c['doc']}, p.{c['page']}]" for c in ans.citations))
    out.append(f"mode={ans.retrieval_mode}  confidence={ans.confidence:.2f}  "
               f"refused={ans.refused}  latency={ans.latency_s:.2f}s")
    if ans.invalid_citations:
        out.append(f"WARNING unmapped citations: {ans.invalid_citations}")
    if ans.uncited:
        out.append("WARNING answer has no mapped citations")
    if evidence:
        out.append("\nEvidence chunks:")
        for c in ans.evidence_chunks:
            out.append(f"  [{c['doc']}, p.{c['page']}] {c['section']}: {c['text'][:220]}...")
        if ans.triples_used:
            out.append("\nTriples used:")
            out.extend(f"  - {t}" for t in ans.triples_used)
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="app.cli", description="ICMR STW clinical Q&A")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ask = sub.add_parser("ask", help="ask a clinical question")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--mode", choices=["hybrid", "graph_only", "vector_only"], default="hybrid")
    ask.add_argument("--json", action="store_true", help="emit structured JSON")
    ask.add_argument("--evidence", action="store_true", help="show retrieved chunks/triples")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    if args.cmd == "ask":
        question = " ".join(args.question)
        llm.verify_models()
        ans = answer_question(question, mode=args.mode)
        if args.json:
            print(json.dumps(ans.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(_render(ans, args.evidence))
        llm.log_usage_summary()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
