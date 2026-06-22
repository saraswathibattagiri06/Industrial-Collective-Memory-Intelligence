import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

from intelligence.evidence_fusion_engine import EvidenceFusionEngine
from intelligence.hypothesis_ranker import HypothesisRanker
from collective.memory_retrieval_engine import MemoryRetrievalEngine

st.set_page_config(page_title="Root Cause Explorer", page_icon="🧠", layout="wide")

DATA_PATH = Path("data/processed/hydraulic_processed.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_engines():
    return EvidenceFusionEngine(), HypothesisRanker(), MemoryRetrievalEngine()

df = load_data()
fusion_engine, ranker, memory_engine = load_engines()

st.title("🧠 Root Cause Discovery Engine")
st.caption("Live evidence-based analysis using sensor similarity, manual RAG, and validated memory.")

risk_df = df.sort_values("hydraulic_risk_score", ascending=False).head(50)

selected_cycle = st.selectbox(
    "Select high-risk hydraulic event",
    risk_df["cycle_id"].tolist()
)

event = df[df["cycle_id"] == selected_cycle].iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Machine", event["machine_id"])
c2.metric("Cycle", int(event["cycle_id"]))
c3.metric("Risk Score", round(float(event["hydraulic_risk_score"]), 2))
c4.metric("Health Score", round(float(event["health_score"]), 2))

st.divider()

query = st.text_input(
    "Analysis query",
    "hydraulic pressure instability vibration temperature flow"
)

if st.button("Run Live Root Cause Analysis"):
    with st.spinner("Retrieving evidence from sensors, manuals, and memory..."):

        evidence_package = fusion_engine.build_evidence_package(
            event,
            query=query,
            top_k_events=5,
            top_k_manuals=5
        )

        ranked = ranker.rank(evidence_package)

        memory_matches = memory_engine.retrieve_similar_memories(
            evidence_package["sensor_signature"],
            top_k=5
        )

    st.subheader("Sensor Evidence")

    signature = evidence_package["sensor_signature"]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=list(signature.keys()),
        y=list(signature.values()),
        text=[round(float(v), 3) for v in signature.values()],
        textposition="auto"
    ))

    fig.update_layout(
        template="plotly_dark",
        title="Current Event Sensor Signature",
        height=420,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Evidence-Ranked Hypotheses")

    hypotheses = ranked.get("hypotheses", [])

    if hypotheses:
        hyp_df = pd.DataFrame([
            {
                "Candidate": h["candidate"],
                "Evidence Score": h["score"],
                "Sources": ", ".join(h["sources"]),
                "Similar Events": h["supporting_similar_events"],
                "Status": h["certainty"]
            }
            for h in hypotheses
        ])

        st.dataframe(hyp_df, use_container_width=True)
    else:
        st.warning("No hypothesis candidates found from retrieved evidence.")

    st.subheader("Similar Historical Sensor Events")

    st.dataframe(
        pd.DataFrame(evidence_package["similar_sensor_events"]),
        use_container_width=True
    )

    st.subheader("Manual Evidence Retrieved by RAG")

    for i, chunk in enumerate(evidence_package["manual_evidence"], start=1):
        with st.expander(
            f"Manual Evidence {i}: {chunk['source']} | score {chunk['score']}"
        ):
            st.write(chunk["text"])

    st.subheader("Validated Memory Matches")

    if memory_matches:
        st.dataframe(pd.DataFrame(memory_matches), use_container_width=True)
    else:
        st.warning("No technician-validated memory found for this pattern yet.")

    st.info("""
    This page does not hardcode the root cause.
    It retrieves evidence, ranks candidate hypotheses, and leaves final validation to the technician.
    """)
else:
    st.info("Select an event and click **Run Live Root Cause Analysis**.")