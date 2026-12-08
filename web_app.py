import re
from typing import Any

import streamlit as st

import app


def _pdf_signature() -> tuple[tuple[str, int, int], ...]:
    return tuple(
        (path.name, path.stat().st_mtime_ns, path.stat().st_size)
        for path in sorted(app.DATA_DIR.glob("*.pdf"))
    )


@st.cache_data(show_spinner="Indexing accreditation PDFs...")
def load_chunks(
    signature: tuple[tuple[str, int, int], ...],
) -> list[dict[str, Any]]:
    del signature
    return app.load_pdf_chunks()


@st.cache_resource(show_spinner=False)
def get_retriever(
    signature: tuple[tuple[str, int, int], ...],
    chunks: list[dict[str, Any]],
) -> app.HybridRetriever:
    del signature
    return app.HybridRetriever(chunks)


def show_source_chunks(chunks: list[dict[str, Any]]) -> None:
    with st.expander("Retrieved source chunks", expanded=False):
        if not chunks:
            st.caption("No PDF chunks were retrieved.")
        for chunk in chunks:
            st.markdown(f"**[{chunk['source']}, Page {chunk['page']}]**")
            st.write(chunk["text"])


def show_citations(chunks: list[dict[str, Any]]) -> None:
    if not chunks:
        st.caption("No source citations available.")
        return
    st.markdown("**Sources and relevance**")
    seen = set()
    for chunk in chunks:
        citation = f"[{chunk['source']}, Page {chunk['page']}]"
        if citation in seen:
            continue
        seen.add(citation)
        st.markdown(f"- `{citation}` — relevance {chunk['score']:.3f}")


def show_citation_labels(citations: list[str]) -> None:
    if citations:
        st.markdown("**Sources**")
        for citation in citations:
            st.markdown(f"- `{citation}`")
    else:
        st.caption("No source citations available.")


def show_audit_items(
    label: str, items: list[dict[str, Any]], *, warning: bool = False
) -> None:
    st.markdown(f"**{label}**")
    if not items:
        st.caption("None identified.")
    for item in items:
        text = item["item"]
        citations = " ".join(item["citations"])
        message = f"{text}{(' — ' + citations) if citations else ''}"
        if warning:
            st.warning(message)
        else:
            st.markdown(f"- {message}")


def run_question(
    query: str,
    chunks: list[dict[str, Any]],
    retriever: app.HybridRetriever,
) -> None:
    matches = retriever.retrieve(query, top_k=4)
    answer = app.answer_query(
        query,
        chunks,
        retriever=retriever,
        retrieved_chunks=matches,
    )
    st.session_state["qa_result"] = {
        "query": query,
        "answer": answer,
        "chunks": matches,
    }


st.set_page_config(page_title="NBA Accreditation Assistant")
st.title("NBA Accreditation Assistant")
st.caption("Grounded NBA policy Q&A, outcome mapping, and evidence readiness.")

signature = _pdf_signature()
chunks = load_chunks(signature)
retriever = get_retriever(signature, chunks)
metric_columns = st.columns(3)
metric_columns[0].metric("PDF chunks", len(chunks))
metric_columns[1].metric("LLM", "granite-4-h-small")
metric_columns[2].metric("Embeddings", "slate-125m")

matrix_tab, criterion_tab, qa_tab = st.tabs(
    [
        "Auto CO–PO Matrix & Red-Flag Auditor",
        "Criterion & Evidence Gap Auditor",
        "Grounded NBA Policy & SAR Q&A",
    ]
)

with matrix_tab:
    controls, results = st.columns([1, 1.35], gap="large")
    with controls:
        st.subheader("Matrix inputs")
        if st.button("Load sample CSE course"):
            st.session_state["course_title"] = (
                "Computer Science and Engineering"
            )
            st.session_state["course_definitions"] = (
                "CO1 | Explain core data structures and algorithmic concepts\n"
                "CO2 | Apply data structures and algorithms to solve computing problems\n"
                "CO3 | Analyze algorithm efficiency using appropriate complexity measures\n"
                "CO4 | Design and implement software solutions using suitable data structures"
            )
            st.session_state["program_definitions"] = (
                "PO1 | Apply knowledge of mathematics, science, and computing fundamentals to engineering problems\n"
                "PO2 | Analyze complex engineering problems and reach reasoned conclusions\n"
                "PO3 | Design solutions for engineering problems while considering appropriate constraints\n"
                "PO5 | Select and apply appropriate engineering tools and techniques\n"
                "PSO1 | Design and implement software systems using current computing technologies"
            )
            st.rerun()

        course_title = st.text_input(
            "Course title",
            key="course_title",
            placeholder="e.g. Computer Science and Engineering",
        )
        course_text = st.text_area(
            "Course outcomes (one per line: ID | description)",
            height=175,
            key="course_definitions",
            placeholder="CO1 | Apply engineering mathematics to solve problems",
        )
        program_text = st.text_area(
            "PO/PSO definitions (one per line: ID | description)",
            height=175,
            key="program_definitions",
            placeholder="PO1 | Apply engineering knowledge to solve problems",
        )
        generate_matrix = st.button(
            "Generate matrix and audit", type="primary", key="generate_matrix"
        )
        st.caption(
            "The generator evaluates every CO against every supplied PO/PSO. "
            "Review model suggestions before using them in accreditation records."
        )

        if generate_matrix:
            st.session_state["matrix_result"] = None
            with st.spinner("Generating mappings and assessor flags..."):
                st.session_state["matrix_result"] = (
                    app.generate_and_audit_copo_matrix(
                        course_title,
                        course_text,
                        program_text,
                        chunks,
                    )
                )

    with results:
        st.subheader("Matrix and assessor flags")
        report = st.session_state.get("matrix_result")
        if report:
            st.caption(report["summary"])
            st.dataframe(report["matrix"], hide_index=True, use_container_width=True)
            st.markdown("**Red-flag audit**")
            if report["flags"]:
                for flag in report["flags"]:
                    st.warning(f"{flag['code']}: {flag['message']}")
            else:
                st.success("No deterministic red flags detected.")

            with st.expander("Mapping rationale", expanded=False):
                for mapping in report["mappings"]:
                    st.markdown(
                        f"**{mapping['course_outcome_id']} → "
                        f"{mapping['program_outcome_id']}** — "
                        f"{mapping['strength'] or '-'}: {mapping['justification']}"
                    )
                    show_citation_labels(mapping["citations"])
            download_columns = st.columns(2)
            download_columns[0].download_button(
                "Download CSV",
                app.mapping_matrix_csv(report),
                file_name="co_po_matrix.csv",
                mime="text/csv",
            )
            download_columns[1].download_button(
                "Download Markdown",
                app.mapping_matrix_markdown(report),
                file_name="co_po_matrix_report.md",
                mime="text/markdown",
            )
            show_source_chunks(report["context_chunks"])
        else:
            st.info("Load a sample course or enter outcomes, then generate the matrix.")

with criterion_tab:
    controls, results = st.columns([1, 1.35], gap="large")
    with controls:
        st.subheader("Criterion and records")
        criterion_choice = st.selectbox(
            "Criterion",
            [f"Criterion {number}" for number in range(1, 11)]
            + ["Custom criterion"],
        )
        if criterion_choice == "Custom criterion":
            criterion = st.text_input(
                "Criterion description", placeholder="Describe the criterion"
            )
        else:
            criterion = criterion_choice

        if st.button("Load sample available records"):
            st.session_state["available_records"] = (
                "Course files with course outcomes and assessment plans\n"
                "CO–PO mapping sheets and attainment summaries\n"
                "Minutes of curriculum and department review meetings\n"
                "Student feedback summaries and action-taken records"
            )
        available_records = st.text_area(
            "Department records currently available (one per line)",
            height=190,
            key="available_records",
            placeholder="List records available for the selected criterion",
        )
        run_criterion_audit = st.button(
            "Audit readiness and gaps",
            type="primary",
            key="run_criterion_audit",
        )
        st.caption(
            "The auditor compares the records you list with relevant indexed "
            "PDF evidence; treat its findings as a review aid."
        )
        if run_criterion_audit:
            st.session_state["criterion_result"] = None
            with st.spinner("Reviewing evidence and identifying gaps..."):
                st.session_state["criterion_result"] = (
                    app.audit_criterion_readiness(
                        criterion,
                        available_records,
                        retriever=retriever,
                    )
                )

    with results:
        st.subheader("Readiness and evidence gaps")
        report = st.session_state.get("criterion_result")
        if report:
            st.metric(
                "Readiness score",
                f"{report.get('readiness_percentage', report['readiness_score'])}%",
            )
            show_audit_items(
                "Verified evidence", report["verified_items"]
            )
            show_audit_items(
                "Missing evidence", report["missing_items"], warning=True
            )
            show_audit_items(
                "Weak evidence", report["weak_items"], warning=True
            )
            st.markdown("**Corrective actions**")
            if report["corrective_actions"]:
                for action in report["corrective_actions"]:
                    st.markdown(f"- {action}")
            else:
                st.caption("No corrective actions were returned.")
            st.download_button(
                "Download audit report",
                app.criterion_audit_markdown(report),
                file_name=(
                    f"{re.sub(r'[^A-Za-z0-9_-]+', '_', report['criterion'])}"
                    "_readiness_audit.md"
                ),
                mime="text/markdown",
            )
            show_source_chunks(report["context_chunks"])
        else:
            st.info("Select a criterion, list available records, and run the audit.")

with qa_tab:
    controls, results = st.columns([1, 1.35], gap="large")
    with controls:
        st.subheader("Grounded policy and SAR questions")
        st.caption(
            "Answers use only retrieved PDF excerpts, cite `[source, Page X]`, "
            f"and say `{app.NOT_FOUND}` when the answer is not supported."
        )
        query = st.text_input(
            "Question",
            placeholder="Ask about an NBA accreditation document",
            key="policy_question",
        )
        if st.button("Ask question", type="primary", key="ask_policy"):
            if not query.strip():
                st.info("Enter a question before submitting.")
            else:
                st.session_state["qa_result"] = None
                with st.spinner("Searching with BM25 and Slate embeddings..."):
                    run_question(query, chunks, retriever)

        st.markdown("**Sample prompts**")
        samples = [
            ("Evaluation file requirements", "Which evaluation files are required?"),
            ("Pre-qualifier items", "What items are listed for pre-qualifiers?"),
            ("Out-of-context check", "What is the boiling point of ethanol?"),
        ]
        for label, sample_query in samples:
            if st.button(label, key=f"qa_{label}"):
                st.session_state["qa_result"] = None
                with st.spinner("Searching with BM25 and Slate embeddings..."):
                    run_question(sample_query, chunks, retriever)

    with results:
        st.subheader("Grounded answer")
        result = st.session_state.get("qa_result")
        if result:
            st.markdown(result["answer"])
            show_citations(result["chunks"])
            show_source_chunks(result["chunks"])
        else:
            st.info("Submit a question or choose a sample prompt.")
