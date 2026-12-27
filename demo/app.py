from pathlib import Path

import streamlit as st

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bsv.inference import load_artifacts, verify
from bsv.nli import NLIVerifier
from bsv.routing import BUDGETS
from bsv.risk_control import ALPHAS
from bsv.data import TASKS


ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(
    page_title="Budgeted Semantic Verification",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Budgeted Semantic Verification")

st.caption(
    "Risk-Controlled Hallucination Detection in RAG"
)


@st.cache_resource
def load_models():
    return load_artifacts(ROOT)


@st.cache_resource
def get_nli(revision):
    return NLIVerifier(revision)


try:
    artifacts = load_models()

except Exception as exc:
    st.error(f"Model loading failed: {exc}")
    st.stop()


with st.sidebar:

    st.header("Verification Settings")

    task = st.selectbox(
        "Task Type",
        TASKS,
    )

    budget = st.select_slider(
        "NLI Budget (%)",
        options=BUDGETS,
        value=0,
    )

    alpha = st.selectbox(
        "Target Risk",
        ALPHAS,
        index=2,
        format_func=lambda x: f"{x:.0%}",
    )

    st.info(
        "Choose 0% budget for CPU-only verification."
    )


with st.form("verification"):

    left, right = st.columns(2)

    context = left.text_area(
        "Retrieved Context",
        height=250,
        placeholder="Enter source evidence...",
    )

    response = right.text_area(
        "Generated Response",
        height=250,
        placeholder="Enter LLM response...",
    )

    submitted = st.form_submit_button(
        "Verify Response",
        type="primary",
        use_container_width=True,
    )


def fmt(value):
    return "Unavailable" if value is None else f"{value:.4f}"


if submitted:

    if not context.strip() or not response.strip():
        st.warning("Enter both context and response.")
        st.stop()

    with st.spinner("Verifying response..."):

        try:

            result = verify(
                context,
                response,
                task,
                budget,
                alpha,
                artifacts,
                get_nli,
            )

        except Exception as exc:

            st.error(f"Send to human review: {exc}")
            st.stop()

    st.divider()
    st.subheader("Verification Results")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Cheap Score",
        fmt(result["cheap_score"]),
    )

    c2.metric(
        "NLI Triggered",
        "Yes" if result["nli_triggered"] else "No",
    )

    c3.metric(
        "NLI Risk",
        fmt(result["nli_risk"]),
    )

    c4.metric(
        "Final Score",
        fmt(result["final_score"]),
    )

    if result["accepted"]:
        st.success("✅ ACCEPT")

    else:
        st.warning("⚠️ SEND TO HUMAN REVIEW")

    st.write(result["reason"])

    with st.expander("Risk Calibration Details"):

        st.write(
            "Uncertainty:",
            fmt(result["uncertainty"]),
        )

        st.write(
            "Acceptance Threshold:",
            fmt(result["threshold"]),
        )

        st.write(
            "Clopper-Pearson Upper Bound:",
            fmt(result["upper_bound"]),
        )

        st.caption(
            "The calibration bound is an aggregate "
            "statistical result. It is not an "
            "unconditional guarantee for an individual response."
        )