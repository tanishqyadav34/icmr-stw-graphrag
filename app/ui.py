"""Streamlit UI for the ICMR STW clinical Q&A pipeline.

Run: streamlit run app/ui.py
"""

from __future__ import annotations

import logging

import streamlit as st

import config
from qa.answer import DISCLAIMER, answer_question
from qa.retrieve import retrieve

st.set_page_config(page_title="ICMR STW Clinical Q&A", page_icon="🩺", layout="wide")

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")


@st.cache_resource(show_spinner=False)
def _warm() -> bool:
    """Load chunks, embeddings and graph once."""
    from qa.retrieve import get_chunks, get_chunk_vectors, get_store

    get_chunks()
    get_chunk_vectors()
    get_store()
    return True


def _subgraph_html(result) -> str:
    """Small pyvis view of the triples used for this answer."""
    from pyvis.network import Network

    net = Network(height="420px", width="100%", directed=True, notebook=False,
                  cdn_resources="in_line")
    net.barnes_hut(gravity=-8000, spring_length=180)
    colours = {"Condition": "#e45756", "Drug": "#4c78a8", "DosageRegimen": "#72b7b2",
               "Investigation": "#f58518", "Symptom": "#54a24b", "Sign": "#54a24b",
               "RedFlag": "#b279a2", "ReferralCriterion": "#b279a2", "CareLevel": "#9d755d",
               "Procedure": "#8c6d31", "PatientGroup": "#bab0ac"}
    added: dict[str, str] = {}
    for t in result.triples[:60]:
        for name in (t.subject, t.object):
            if name not in added:
                colour = colours.get("Condition" if name in result.linked_nodes else "", "#adb5bd")
                net.add_node(name, label=name, title=name, color=colour)
                added[name] = name
        net.add_edge(t.subject, t.object, label=t.predicate, title=f"[{t.doc}, p.{t.page}] {t.evidence}")
    if not added:
        return ""
    return net.generate_html(notebook=False)


st.title("ICMR Standard Treatment Workflow Q&A")
st.caption("Grounded answers with verbatim evidence spans. Decision support only.")

with st.sidebar:
    st.header("Settings")
    mode_label = st.radio(
        "Retrieval mode",
        ["Hybrid (graph + vectors)", "Graph only", "Vector only"],
        index=0,
    )
    mode = {"Hybrid (graph + vectors)": "hybrid", "Graph only": "graph_only",
            "Vector only": "vector_only"}[mode_label]
    st.markdown("---")
    st.write("**Corpus:** 10 ICMR STWs — nephrology, pulmonology, cardiology, obstetrics.")
    st.write(f"**Models:** extract `{config.EXTRACT_MODEL}`, answer `{config.ANSWER_MODEL}`, "
             f"judge `{config.JUDGE_MODEL}`.")
    st.write("Answers never use outside knowledge; out-of-scope questions are refused.")

question = st.text_input("Ask a clinical question", placeholder="e.g. What is the first-line management of hyperkalemia in AKI?")

if question:
    try:
        _warm()
        with st.spinner("Retrieving evidence and answering…"):
            result = retrieve(question, mode=mode)
            ans = answer_question(question, mode=mode, result=result)
    except FileNotFoundError:
        st.error("Graph not built. Run `make parse` then `make graph` first.")
    except Exception as exc:  # noqa: BLE001 - surface errors in the UI
        st.error(f"Pipeline error: {exc}")
    else:
        st.subheader("Answer")
        if ans.refused:
            st.warning(ans.answer)
        else:
            st.markdown(ans.answer)

        cols = st.columns(4)
        cols[0].metric("Confidence", f"{ans.confidence:.2f}")
        cols[1].metric("Mode", ans.retrieval_mode)
        cols[2].metric("Latency", f"{ans.latency_s:.2f}s")
        cols[3].metric("Linked nodes", len(result.linked_nodes))

        if ans.citations:
            st.markdown("**Citations**")
            for c in ans.citations:
                st.markdown(f"- [{c['doc']}, p.{c['page']}]")
        if ans.invalid_citations:
            st.error(f"Unmapped citations (not in retrieved evidence): {ans.invalid_citations}")
        if ans.uncited and not ans.refused:
            st.warning("Answer contains no mapped citations.")

        st.info(DISCLAIMER)

        with st.expander("Evidence: extracted triples with source spans"):
            if not result.triples:
                st.write("No graph triples retrieved in this mode.")
            for t in result.triples:
                st.markdown(f"**{t.subject}** —`{t.predicate}`→ **{t.object}**")
                st.caption(f"[{t.doc}, p.{t.page}] \"{t.evidence}\"")

        with st.expander("Evidence: retrieved source chunks"):
            for c in result.chunks:
                st.markdown(f"**[{c.doc}, p.{c.page}] {c.section}**")
                st.write(c.text)
                st.divider()

        if result.triples:
            with st.expander("Graph of evidence used"):
                html = _subgraph_html(result)
                if html:
                    st.components.v1.html(html, height=450)
                else:
                    st.write("No subgraph to display.")
else:
    st.info("Enter a question to get a cited answer from the ICMR STW corpus.")
