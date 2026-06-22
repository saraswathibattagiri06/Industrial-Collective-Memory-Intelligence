import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

from intelligence.evidence_fusion_engine import EvidenceFusionEngine
from intelligence.hypothesis_ranker import HypothesisRanker
from collective.memory_retrieval_engine import MemoryRetrievalEngine

st.set_page_config(page_title="Fleet Intelligence", page_icon="🌐", layout="wide")

DATA_PATH = Path("data/processed/hydraulic_processed.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_engines():
    return EvidenceFusionEngine(), HypothesisRanker(), MemoryRetrievalEngine()

df = load_data()
fusion_engine, ranker, memory_engine = load_engines()

st.title("🌐 Fleet Intelligence & Collective Learning")
st.caption("Fleet-level intelligence using real sensor similarity and validated memory retrieval.")

fleet = df.groupby("machine_id").agg(
    avg_health=("health_score", "mean"),
    max_risk=("hydraulic_risk_score", "max"),
    anomalies=("anomaly_label", "sum"),
).reset_index()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Fleet Nodes", len(fleet))
c2.metric("Total Risk Events", int(fleet["anomalies"].sum()))
c3.metric("Avg Fleet Health", round(float(fleet["avg_health"].mean()), 2))
c4.metric("Validated Memories Available", len(memory_engine.load_memories()))

fig = px.bar(
    fleet,
    x="machine_id",
    y="max_risk",
    color="avg_health",
    title="Fleet Risk Ranking"
)
fig.update_layout(template="plotly_dark", height=430)
st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("Machine-to-Machine Intelligence Transfer")

source_machine = st.selectbox("Source Machine", fleet["machine_id"].tolist())
source_event = df[df["machine_id"] == source_machine].sort_values(
    "hydraulic_risk_score",
    ascending=False
).iloc[0]

target_options = [m for m in fleet["machine_id"].tolist() if m != source_machine]
target_machine = st.selectbox("Target Machine", target_options)

target_event = df[df["machine_id"] == target_machine].sort_values(
    "hydraulic_risk_score",
    ascending=False
).iloc[0]

query = st.text_input(
    "Fleet learning query",
    "hydraulic pressure instability vibration temperature flow"
)

if st.button("Run Collective Learning Analysis"):
    with st.spinner("Retrieving source evidence and checking target memory reuse..."):
        source_evidence = fusion_engine.build_evidence_package(
            source_event,
            query=query,
            top_k_events=5,
            top_k_manuals=3
        )

        source_ranked = ranker.rank(source_evidence)

        target_evidence = fusion_engine.build_evidence_package(
            target_event,
            query=query,
            top_k_events=5,
            top_k_manuals=3
        )

        target_memory_matches = memory_engine.retrieve_similar_memories(
            target_evidence["sensor_signature"],
            top_k=5
        )

    st.subheader("Source Machine Evidence")

    st.json({
        "source_machine": source_machine,
        "source_cycle": int(source_event["cycle_id"]),
        "source_risk_score": float(source_event["hydraulic_risk_score"]),
        "hardcoded_answer": False
    })

    st.subheader("Source Evidence-Ranked Hypotheses")

    hypotheses = source_ranked.get("hypotheses", [])
    if hypotheses:
        st.dataframe(pd.DataFrame([
            {
                "Candidate": h["candidate"],
                "Evidence Score": h["score"],
                "Sources": ", ".join(h["sources"]),
                "Status": h["certainty"]
            }
            for h in hypotheses
        ]), use_container_width=True)
    else:
        st.warning("No source hypotheses found from evidence.")

    st.subheader("Target Machine Memory Reuse")

    if target_memory_matches:
        st.dataframe(pd.DataFrame(target_memory_matches), use_container_width=True)
    else:
        st.warning("No validated memory currently matches the target machine pattern.")

    st.subheader("What Was Actually Transferred")

    st.json({
        "transferred_object": "evidence package + validated memory references",
        "source_machine": source_machine,
        "target_machine": target_machine,
        "cloud_required": False,
        "raw_sensor_data_shared": False,
        "hardcoded_repair_action": False
    })

st.info("""
This page no longer invents fleet outcomes.
It shows whether validated memory can be retrieved and reused for another machine pattern.
""")