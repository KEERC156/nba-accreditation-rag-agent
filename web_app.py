import re
from collections import Counter
from typing import Any

import streamlit as st

import app


st.set_page_config(
    page_title="NBA Accreditation & OBE Automation Studio",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_COURSE_TITLE = "CSE — Database Management Systems"
SAMPLE_COURSE_OUTCOMES = """CO1 | Explain relational database concepts and normalization
CO2 | Apply SQL queries and transaction concepts to solve data-management problems
CO3 | Analyze database schemas and query performance for given workloads
CO4 | Design a database solution that satisfies stated application requirements"""
SAMPLE_PROGRAM_OUTCOMES = """PO1 | Apply knowledge of mathematics, science, engineering fundamentals, and computing to solve complex engineering problems
PO2 | Identify, formulate, review research literature, and analyze complex engineering problems reaching substantiated conclusions
PO3 | Design solutions for complex engineering problems and design system components or processes that meet specified needs
PO4 | Use research-based knowledge and methods including design of experiments, analysis and interpretation of data, and synthesis of information
PO5 | Create, select, and apply appropriate techniques, resources, and modern engineering and IT tools
PO6 | Apply reasoning informed by contextual knowledge to assess societal, health, safety, legal, and cultural issues
PO7 | Understand the impact of professional engineering solutions in societal and environmental contexts
PO8 | Apply ethical principles and commit to professional ethics, responsibilities, and norms of engineering practice
PO9 | Function effectively as an individual, and as a member or leader in diverse teams and multidisciplinary settings
PO10 | Communicate effectively on complex engineering activities with the engineering community and society
PO11 | Demonstrate knowledge and understanding of engineering and management principles and apply these to one's own work
PSO1 | Apply computer science and engineering knowledge to analyze and develop software systems
PSO2 | Design secure, scalable, and data-driven applications using contemporary computing technologies"""
SAMPLE_RECORDS = """Course file with course outcomes, lesson plan, and assessment schedule
CO–PO/PSO mapping sheet with direct and indirect attainment summaries
Department and curriculum committee minutes with action-taken records
Student feedback summaries and documented improvement actions"""
SAMPLE_QUESTION = "Which evaluation files are required for accreditation?"
SAMPLE_QUESTIONS = [
    "Which evaluation files are required for accreditation?",
    "What items are listed for pre-qualifiers?",
    "What evidence supports course outcome attainment?",
]
PREVIEW_BLOOMS = [
    {"CO": "CO1", "Action verb": "Explain", "Bloom level": "Understand"},
    {"CO": "CO2", "Action verb": "Apply", "Bloom level": "Apply"},
    {"CO": "CO3", "Action verb": "Analyze", "Bloom level": "Analyze"},
    {"CO": "CO4", "Action verb": "Design", "Bloom level": "Create"},
]
PREVIEW_MATRIX = [
    {"Course Outcome": "CO1", "PO1": 2, "PO2": 1, "PO3": "-", "PO5": "-", "PSO1": 1, "PSO2": "-"},
    {"Course Outcome": "CO2", "PO1": 2, "PO2": 2, "PO3": 1, "PO5": 2, "PSO1": 2, "PSO2": 1},
    {"Course Outcome": "CO3", "PO1": 2, "PO2": 3, "PO3": 1, "PO5": 2, "PSO1": 2, "PSO2": 1},
    {"Course Outcome": "CO4", "PO1": 2, "PO2": 2, "PO3": 3, "PO5": 2, "PSO1": 3, "PSO2": 2},
]
FLAG_LABELS = {
    "all_3_inflation": "Potentially inflated high-strength scores",
    "blooms_verb_mismatch": "Bloom's verb / level mismatch",
    "blooms_correlation_mismatch": "Bloom's level / correlation mismatch",
    "unmapped_course_outcome": "Course outcome with no mapped PO/PSO",
    "unmapped_program_outcome": "PO/PSO with no mapped course outcome",
}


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


def set_sample_inputs(preset: str) -> None:
    if preset == "CSE DBMS Course":
        st.session_state["course_title"] = SAMPLE_COURSE_TITLE
        st.session_state["course_definitions"] = SAMPLE_COURSE_OUTCOMES
        st.session_state["program_definitions"] = SAMPLE_PROGRAM_OUTCOMES
    elif preset == "Criterion 3 & Annexure-6 Audit":
        st.session_state["criterion_choice"] = "Criterion 3"
        st.session_state["available_records"] = SAMPLE_RECORDS
    elif preset == "SAR & Evaluation Rules Q&A":
        st.session_state["policy_question"] = SAMPLE_QUESTION


def citation_label(chunk: dict[str, Any]) -> str:
    return f"[{chunk['source']}, Page {chunk['page']}]"


def render_source_chunks(chunks: list[dict[str, Any]]) -> None:
    with st.expander("Inspect Retrieved PDF Chunks", expanded=False):
        if not chunks:
            st.caption("No PDF excerpts were retrieved for this workflow.")
        for chunk in chunks:
            st.markdown(f"**`{citation_label(chunk)}`**")
            st.write(chunk["text"])


def render_citations(chunks: list[dict[str, Any]]) -> None:
    if not chunks:
        st.caption("No source citations are available.")
        return
    st.markdown("**Source citations & relevance**")
    seen: set[str] = set()
    for chunk in chunks:
        label = citation_label(chunk)
        if label in seen:
            continue
        seen.add(label)
        st.markdown(f"- `{label}` · relevance `{chunk['score']:.3f}`")


def render_evidence_items(
    items: list[dict[str, Any]], *, warning: bool = False
) -> None:
    if not items:
        st.success("No items identified in this category.")
        return
    for item in items:
        citations = " · ".join(f"`{label}`" for label in item["citations"])
        message = item["item"]
        if citations:
            message = f"{message}  \nSources: {citations}"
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


def render_blooms_breakdown(course_outcomes: list[dict[str, Any]]) -> None:
    counts = Counter(
        outcome.get("blooms_level", "Not returned") for outcome in course_outcomes
    )
    order = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
    levels = [level for level in order if counts[level]]
    levels.extend(level for level in counts if level not in order)
    rows = [
        {
            "Bloom level": level,
            "CO count": counts[level],
            "Course outcomes": ", ".join(
                outcome["id"]
                for outcome in course_outcomes
                if outcome.get("blooms_level", "Not returned") == level
            ),
        }
        for level in levels
    ]
    st.dataframe(rows, hide_index=True, width="stretch")


def matrix_display_rows(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{key: str(value) for key, value in row.items()} for row in rows]


def render_matrix_preview() -> None:
    st.markdown("#### Sample preview")
    st.caption(
        "Illustrative layout only. Run the model-backed audit to replace these "
        "preview values with generated mappings and assessor findings."
    )
    st.success(
        "CSE DBMS sample · 4 course outcomes · 13 supplied PO/PSO definitions"
    )
    kpis = st.columns(3)
    kpis[0].metric("Course outcomes", "4")
    kpis[1].metric("Mapped PO/PSO targets", "6 / 13")
    kpis[2].metric("Red flags", "2", delta="Preview only", delta_color="off")
    st.markdown("**Bloom's Taxonomy Breakdown**")
    st.dataframe(PREVIEW_BLOOMS, hide_index=True, width="stretch")
    st.markdown("**CO–PO / CO–PSO Correlation Matrix · sample**")
    st.dataframe(
        matrix_display_rows(PREVIEW_MATRIX),
        hide_index=True,
        width="stretch",
    )
    with st.container(border=True):
        st.markdown("**Assessor red-flag preview**")
        st.warning("Review any high-strength scores against the stated CO verbs.")
        st.warning("Confirm all COs and PO/PSOs have defensible mapped pairs.")


def render_matrix_report(report: dict[str, Any]) -> None:
    st.success(report["summary"])
    program_ids = [item["id"] for item in report["program_outcomes"]]
    mapped_targets = sum(
        any(row.get(program_id) != "-" for row in report["matrix"])
        for program_id in program_ids
    )
    kpis = st.columns(3)
    kpis[0].metric("Course outcomes", len(report["course_outcomes"]))
    kpis[1].metric("Mapped PO/PSO targets", f"{mapped_targets} / {len(program_ids)}")
    kpis[2].metric("Red flags", len(report["flags"]))

    st.markdown("#### Bloom's Taxonomy Breakdown")
    render_blooms_breakdown(report["course_outcomes"])
    st.markdown("#### CO–PO / CO–PSO Correlation Matrix")
    st.caption("Correlation strength: 1 = low · 2 = moderate · 3 = high · – = unmapped")
    st.dataframe(
        matrix_display_rows(report["matrix"]),
        hide_index=True,
        width="stretch",
    )

    st.markdown("#### Assessor Red-Flag Audit")
    if report["flags"]:
        for flag in report["flags"]:
            label = FLAG_LABELS.get(flag["code"], flag["code"].replace("_", " ").title())
            text = f"**{label}** — {flag['message']}"
            if flag["severity"] == "error":
                st.error(text)
            else:
                st.warning(text)
    else:
        st.success("No deterministic assessor red flags detected.")

    with st.expander("Mapping rationale & source citations", expanded=False):
        for mapping in report["mappings"]:
            st.markdown(
                f"**{mapping['course_outcome_id']} → "
                f"{mapping['program_outcome_id']}** · "
                f"strength `{mapping['strength'] or '–'}`  \n"
                f"{mapping['justification']}"
            )
            labels = " · ".join(f"`{label}`" for label in mapping["citations"])
            if labels:
                st.caption(f"Sources: {labels}")
    downloads = st.columns(2)
    downloads[0].download_button(
        "Download CSV",
        app.mapping_matrix_csv(report),
        file_name="co_po_pso_matrix.csv",
        mime="text/csv",
        width="stretch",
    )
    downloads[1].download_button(
        "Download Markdown Report",
        app.mapping_matrix_markdown(report),
        file_name="co_po_pso_matrix_report.md",
        mime="text/markdown",
        width="stretch",
    )
    render_source_chunks(report["context_chunks"])


def render_criterion_preview() -> None:
    st.markdown("#### Sample preview")
    st.caption(
        "Illustrative only—not a generated readiness score. Run the gap audit "
        "for evidence-backed findings and citations."
    )
    st.metric("Readiness score · sample", "72%")
    st.progress(72, text="Evidence coverage preview · 72%")
    evidence_tabs = st.tabs(
        ["Verified Evidence", "Weak / Incomplete", "Missing Evidence", "Remediation"]
    )
    with evidence_tabs[0]:
        st.markdown("- Course outcomes and assessment schedule are listed.")
        st.caption("Source citations are attached after the model-backed audit.")
    with evidence_tabs[1]:
        st.warning("Attainment summary is listed; calculation method needs review.")
    with evidence_tabs[2]:
        st.error("No documented action-taken evidence was supplied in this preview.")
    with evidence_tabs[3]:
        st.markdown("1. Add the current attainment calculation and review record.")
        st.markdown("2. Link improvement actions to documented evidence.")


def render_criterion_report(report: dict[str, Any]) -> None:
    score = report["readiness_score"]
    status_text = "Strong evidence coverage" if score >= 80 else (
        "Evidence gaps need attention" if score < 60 else "Review incomplete evidence"
    )
    st.markdown(f"### {report['criterion']} · {status_text}")
    score_column, progress_column = st.columns([1, 3])
    score_column.metric("Readiness score", f"{score}%")
    progress_column.progress(score, text=f"Readiness · {score}%")

    evidence_tabs = st.tabs(
        ["Verified Evidence", "Weak / Incomplete Items", "Missing Evidence", "Actionable Remediation Plan"]
    )
    with evidence_tabs[0]:
        render_evidence_items(report["verified_items"])
    with evidence_tabs[1]:
        render_evidence_items(report["weak_items"], warning=True)
    with evidence_tabs[2]:
        render_evidence_items(report["missing_items"], warning=True)
    with evidence_tabs[3]:
        if report["corrective_actions"]:
            for index, action in enumerate(report["corrective_actions"], start=1):
                st.markdown(f"{index}. {action}")
        else:
            st.success("No corrective actions were returned.")

    st.download_button(
        "Download Gap Report (.md)",
        app.criterion_audit_markdown(report),
        file_name=(
            f"{re.sub(r'[^A-Za-z0-9_-]+', '_', report['criterion'])}"
            "_readiness_audit.md"
        ),
        mime="text/markdown",
        width="stretch",
    )
    render_source_chunks(report["context_chunks"])


def render_qa_preview() -> None:
    st.markdown("#### Ready-to-run sample")
    st.caption("Question: " + SAMPLE_QUESTION)
    with st.container(border=True):
        st.markdown("**Grounded answer preview**")
        st.write(
            "The assistant will retrieve relevant accreditation PDF excerpts, "
            "summarize only what those excerpts support, and identify each "
            "source as `[source, Page X]`. Unsupported answers are reported as "
            f"`{app.NOT_FOUND}`."
        )
        st.markdown("**Citation format**")
        st.code("[source.pdf, Page X] · relevance [score]", language=None)
    st.info("Ask the sample question to view the generated answer and retrieved excerpts.")


def render_qa_result(result: dict[str, Any]) -> None:
    with st.container(border=True):
        st.markdown("#### Grounded answer")
        st.caption(f"Question · {result['query']}")
        st.markdown(result["answer"])
    render_citations(result["chunks"])
    render_source_chunks(result["chunks"])


def initialize_form_values() -> None:
    defaults = {
        "course_title": SAMPLE_COURSE_TITLE,
        "course_definitions": SAMPLE_COURSE_OUTCOMES,
        "program_definitions": SAMPLE_PROGRAM_OUTCOMES,
        "criterion_choice": "Criterion 3",
        "available_records": SAMPLE_RECORDS,
        "policy_question": SAMPLE_QUESTION,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_form_values()
signature = _pdf_signature()
chunks = load_chunks(signature)
retriever = get_retriever(signature, chunks)

st.markdown(
    """
    <style>
    .studio-metric-label {
      color: #52637d;
      font-size: 0.88rem;
      font-weight: 600;
      margin-bottom: 0.35rem;
    }
    .studio-metric-value {
      color: #172b4d;
      display: flex;
      align-items: center;
      font-size: clamp(1rem, 1.45vw, 1.45rem);
      font-weight: 700;
      line-height: 1.25;
      min-height: 2.5rem;
      overflow-wrap: anywhere;
      white-space: normal;
    }
    .studio-metric-detail {
      color: #66758b;
      font-size: 0.8rem;
      margin-top: 0.4rem;
    }
    </style>
    <div class="studio-eyebrow">ENGINEERING ACCREDITATION · OUTCOME-BASED EDUCATION</div>
    <h1 class="studio-title">NBA Accreditation &amp; OBE Automation Studio</h1>
    <p class="studio-subtitle">
      A focused CSE workflow studio for NBA GAPC v4.0 mapping, evidence readiness,
      and source-grounded SAR review.
    </p>
    """,
    unsafe_allow_html=True,
)

metric_columns = st.columns(4)
metrics = [
    ("Indexed chunks", str(len(chunks)), "Hybrid retrieval corpus"),
    ("NBA PDFs", str(len(signature)), "Local accreditation references"),
    ("LLM", "granite-4-h-small", "IBM watsonx.ai"),
    ("Embeddings", "slate-125m", "IBM Slate retriever"),
]
for column, (label, value, detail) in zip(metric_columns, metrics):
    with column:
        with st.container(border=True):
            st.markdown(
                f'<div class="studio-metric-label">{label}</div>'
                f'<div class="studio-metric-value">{value}</div>'
                f'<div class="studio-metric-detail">{detail}</div>',
                unsafe_allow_html=True,
            )

with st.sidebar:
    st.markdown("## Studio controls")
    st.caption("NBA · GAPC v4.0 · CSE accreditation workflows")
    with st.container(border=True):
        st.markdown("**Workflow status**")
        st.markdown(f"🟢 {len(signature)} accreditation PDFs indexed")
        st.markdown(f"🟢 {len(chunks)} source-aware chunks available")
        st.caption("watsonx calls run only when you submit an audit or question.")

    st.markdown("### Sample dataset presets")
    selected_preset = st.selectbox(
        "Choose a workflow preset",
        [
            "CSE DBMS Course",
            "Criterion 3 & Annexure-6 Audit",
            "SAR & Evaluation Rules Q&A",
        ],
        label_visibility="collapsed",
        key="workflow_preset",
    )
    if st.button("Load selected preset", width="stretch"):
        set_sample_inputs(selected_preset)
        st.toast(f"{selected_preset} loaded.")

    st.markdown("### Quick guide")
    st.markdown(
        """
        **01 · Outcome matrix**

        Review CO-to-PO/PSO correlations, Bloom levels, and assessor flags.

        **02 · Evidence readiness**

        Compare available department records with criterion references and
        capture source-backed gaps.

        **03 · Policy & SAR Q&A**

        Ask a policy question and inspect the exact PDF excerpts behind the answer.
        """
    )
    with st.expander("About the sample previews"):
        st.caption(
            "Preview values are illustrative. Run a workflow to replace them "
            "with output from the configured IBM watsonx.ai models."
        )

matrix_tab, criterion_tab, qa_tab = st.tabs(
    [
        "01 · CO–PO / CO–PSO Matrix",
        "02 · Readiness & Evidence Gaps",
        "03 · Policy & SAR Q&A",
    ]
)

with matrix_tab:
    st.markdown("## CO–PO / CO–PSO Matrix & Assessor Red-Flag Auditor")
    st.caption(
        "Generate a complete outcome-correlation matrix and review deterministic "
        "assessor signals before accreditation submission."
    )
    controls, results = st.columns([0.88, 1.5], gap="large")
    with controls:
        with st.container(border=True):
            st.markdown("### Matrix inputs")
            load_col, run_col = st.columns(2)
            load_sample = load_col.button(
                "Load CSE DBMS Sample",
                key="load_matrix_sample",
                width="stretch",
            )
            run_sample = run_col.button(
                "Generate & Audit Matrix",
                key="run_matrix_sample",
                type="primary",
                width="stretch",
            )
            if load_sample:
                set_sample_inputs("CSE DBMS Course")

            course_title = st.text_input(
                "Course title",
                key="course_title",
                placeholder="e.g. CSE — Database Management Systems",
            )
            course_text = st.text_area(
                "Course outcomes · one per line: ID | statement",
                key="course_definitions",
                height=170,
                help="Use action-oriented, measurable course outcome statements.",
            )
            program_text = st.text_area(
                "NBA PO1–PO11 + PSO1–PSO2 definitions",
                key="program_definitions",
                height=270,
                help="Standard PO definitions and editable sample PSOs are prefilled.",
            )
            st.caption(
                "All supplied outcomes are evaluated; review model suggestions "
                "with your accreditation team."
            )
            if run_sample:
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
        with st.container(border=True):
            st.markdown("### Matrix report")
            report = st.session_state.get("matrix_result")
            if report:
                render_matrix_report(report)
            else:
                render_matrix_preview()

with criterion_tab:
    st.markdown("## Criterion Readiness & Evidence Gap Auditor")
    st.caption(
        "Review criterion evidence coverage, cite indexed references, and turn "
        "gaps into a practical remediation plan."
    )
    controls, results = st.columns([0.88, 1.5], gap="large")
    with controls:
        with st.container(border=True):
            st.markdown("### Criterion & department records")
            load_col, run_col = st.columns(2)
            load_records = load_col.button(
                "Load Sample Records",
                key="load_criterion_sample",
                width="stretch",
            )
            run_audit = run_col.button(
                "Run Gap Audit",
                key="run_criterion_sample",
                type="primary",
                width="stretch",
            )
            if load_records:
                st.session_state["criterion_choice"] = "Criterion 3"
                st.session_state["available_records"] = SAMPLE_RECORDS

            criterion_choice = st.selectbox(
                "Criterion preset",
                [
                    "Criterion 3",
                    "Criterion 5",
                    "Evaluation / Annexure files",
                    "Custom criterion",
                ],
                key="criterion_choice",
            )
            if criterion_choice == "Custom criterion":
                criterion = st.text_input(
                    "Custom criterion description",
                    placeholder="Describe the criterion to audit",
                    key="custom_criterion",
                )
            else:
                criterion = criterion_choice
            available_records = st.text_area(
                "Department records currently available · one per line",
                key="available_records",
                height=250,
                placeholder="List the records available for review",
            )
            st.caption(
                "Verified and weak findings must carry citations from retrieved "
                "PDF excerpts; missing items remain explicitly uncited."
            )
            if run_audit:
                with st.spinner("Reviewing evidence and identifying gaps..."):
                    st.session_state["criterion_result"] = (
                        app.audit_criterion_readiness(
                            criterion,
                            available_records,
                            retriever=retriever,
                        )
                    )

    with results:
        with st.container(border=True):
            st.markdown("### Readiness & evidence report")
            report = st.session_state.get("criterion_result")
            if report:
                render_criterion_report(report)
            else:
                render_criterion_preview()

with qa_tab:
    st.markdown("## Grounded NBA Policy & SAR Q&A")
    st.caption(
        "Search the indexed accreditation PDFs with BM25 + Slate semantic "
        "retrieval, then answer only from retrieved context."
    )
    controls, results = st.columns([0.88, 1.5], gap="large")
    with controls:
        with st.container(border=True):
            st.markdown("### Ask an accreditation question")
            load_col, ask_col = st.columns(2)
            load_question = load_col.button(
                "Load Sample",
                key="load_qa_sample",
                width="stretch",
            )
            ask_sample = ask_col.button(
                "Ask Grounded Question",
                key="ask_qa_sample",
                type="primary",
                width="stretch",
            )
            if load_question:
                st.session_state["policy_question"] = SAMPLE_QUESTION

            st.markdown("**Curated sample questions**")
            for index, sample_question in enumerate(SAMPLE_QUESTIONS):
                if st.button(
                    sample_question,
                    key=f"sample_question_{index}",
                    width="stretch",
                ):
                    st.session_state["policy_question"] = sample_question

            question = st.text_input(
                "Question",
                key="policy_question",
                placeholder="Ask about an NBA accreditation or SAR requirement",
            )
            if ask_sample:
                if not question.strip():
                    st.error("Enter a question before submitting.")
                else:
                    with st.spinner("Searching and composing a grounded answer..."):
                        run_question(question, chunks, retriever)

            st.caption(
                f"Unsupported answers return `{app.NOT_FOUND}`. "
                "Open retrieved chunks to inspect source context."
            )

    with results:
        with st.container(border=True):
            result = st.session_state.get("qa_result")
            if result:
                render_qa_result(result)
            else:
                render_qa_preview()
