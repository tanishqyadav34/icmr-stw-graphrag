"""Refusal behaviour tests (LLM mocked; no Groq calls)."""

from __future__ import annotations

import json

import pytest

import llm
from qa.answer import DISCLAIMER, REFUSAL, AnswerPayload, answer_question
from qa.retrieve import RetrievalResult


def test_empty_context_refuses_without_llm(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("LLM must not be called when context is empty")

    monkeypatch.setattr(llm, "chat", boom)
    ans = answer_question("What is the chemotherapy for Hodgkin lymphoma?",
                          result=RetrievalResult(question="q", mode="hybrid", intent="general"))
    assert ans.refused
    assert ans.answer.startswith(REFUSAL)
    assert ans.citations == []


def test_out_of_scope_refusal_keeps_exact_string(monkeypatch):
    monkeypatch.setattr(
        llm, "chat",
        lambda *a, **k: json.dumps({"answer": REFUSAL, "citations": [],
                                    "triples_used": [], "confidence": 0.0}),
    )
    result = RetrievalResult(
        question="q", mode="hybrid", intent="general", context="[ASTHMA, p.1] unrelated text",
        chunks=[], triples=[],
    )
    ans = answer_question("What is the dose of remdesivir?", result=result)
    assert ans.refused
    assert ans.answer.startswith(REFUSAL)
    assert DISCLAIMER in ans.answer


def test_refused_flag_property():
    assert AnswerPayload(answer=REFUSAL).refused
    assert AnswerPayload(answer=REFUSAL + ".").refused
    assert not AnswerPayload(answer="Give oxygen.").refused


def test_uncited_answer_is_flagged(monkeypatch):
    monkeypatch.setattr(
        llm, "chat",
        lambda *a, **k: json.dumps({"answer": "Give oxygen and monitor.",
                                    "citations": [], "triples_used": [], "confidence": 0.4}),
    )
    result = RetrievalResult(question="q", mode="hybrid", intent="general",
                             context="[ASTHMA, p.1] give oxygen")
    ans = answer_question("Oxygen in asthma?", result=result)
    assert ans.uncited
    assert not ans.refused
