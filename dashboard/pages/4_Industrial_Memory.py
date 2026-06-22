import streamlit as st
import pandas as pd
from pathlib import Path

from intelligence.evidence_fusion_engine import EvidenceFusionEngine
from intelligence.hypothesis_ranker import HypothesisRanker
from intelligence.feedback_learning_engine import FeedbackLearningEngine
from collective.memory_retrieval_engine import MemoryRetrievalEngine

st.set_page_config(page_title="Industrial Memory", page_icon="🧬", layout="wide")

DATA_PATH = Path("data/processed/hydraulic_processed.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_engines():
    return (
        EvidenceFusionEngine(),
        HypothesisRanker(),
        FeedbackLearningEngine(),
        MemoryRetrievalEngine()
    )

df = load_data()
fusion_engine, ranker, learner, memory_engine = load_engines()

st.title("🧬 Industrial Memory System")
st.caption("Stores technician-validated knowledge. No hardcoded root causes or repair answers.")

risk_df = df.sort_values("hydraulic_risk_score", ascending=False).head(50)

selected_cycle = st.selectbox(
    "Select event to convert into memory",
    risk_df["cycle_id"].tolist()
)

event = df[df["cycle_id"] == selected_cycle].iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Machine", event["machine_id"])
c2.metric("Cycle", int(event["cycle_id"]))
c3.metric("Risk", round(float(event["hydraulic_risk_score"]), 2))
c4.metric("Health", round(float(event["health_score"]), 2))

query = st.text_input(
    "Evidence retrieval query",
    "hydraulic pressure instability vibration temperature flow"
)

if st.button("Retrieve Evidence for Memory"):
    evidence_package = fusion_engine.build_evidence_package(
        event,
        query=query,
        top_k_events=5,
        top_k_manuals=5
    )

    ranked = ranker.rank(evidence_package)

    st.session_state["memory_evidence"] = evidence_package
    st.session_state["memory_ranked"] = ranked

if "memory_evidence" in st.session_state:
    evidence_package = st.session_state["memory_evidence"]
    ranked = st.session_state["memory_ranked"]

    st.subheader("Evidence-Ranked Hypotheses")

    hypotheses = ranked.get("hypotheses", [])

    if hypotheses:
        hyp_df = pd.DataFrame([
            {
                "Candidate": h["candidate"],
                "Evidence Score": h["score"],
                "Sources": ", ".join(h["sources"]),
                "Status": h["certainty"]
            }
            for h in hypotheses
        ])
        st.dataframe(hyp_df, use_container_width=True)

        selected_candidate_name = st.selectbox(
            "Technician-selected hypothesis after field inspection",
            [h["candidate"] for h in hypotheses]
        )

        selected_hypothesis = next(
            h for h in hypotheses
            if h["candidate"] == selected_candidate_name
        )

        technician_observation = st.text_area(
            "Technician observation",
            "Enter actual field observation"
        )

        repair_action = st.text_area(
            "Repair action performed",
            "Enter actual repair action after inspection"
        )

        repair_outcome = st.selectbox(
            "Repair outcome",
            ["Pending validation", "Successful", "Partially successful", "Failed"]
        )

        technician_id = st.text_input("Technician ID", "TECH-001")

        if st.button("Create Validated Memory Packet"):
            packet = learner.create_validated_memory(
                evidence_package=evidence_package,
                ranked_hypotheses=ranked,
                selected_hypothesis=selected_hypothesis,
                technician_observation=technician_observation,
                repair_action=repair_action,
                repair_outcome=repair_outcome,
                technician_id=technician_id
            )

            st.success("Validated industrial memory packet created.")
            st.json(packet)
    else:
        st.warning("No hypothesis candidates retrieved from evidence.")

st.divider()

st.subheader("Existing Validated Memories")

memories = learner.load_validated_memories()

if memories:
    memory_rows = []
    for m in memories:
        selected = m.get("technician_selected_hypothesis", {})
        event_data = m.get("event", {})

        memory_rows.append({
            "Memory ID": m.get("memory_id"),
            "Machine": event_data.get("machine_id"),
            "Cycle": event_data.get("cycle_id"),
            "Selected Hypothesis": selected.get("candidate"),
            "Repair Outcome": m.get("repair_outcome"),
            "Technician": m.get("technician_id"),
            "Validated": m.get("validated")
        })

    st.dataframe(pd.DataFrame(memory_rows), use_container_width=True)
else:
    st.info("No validated memory packets stored yet.")

st.subheader("Memory Retrieval Test")

if "memory_evidence" in st.session_state:
    matches = memory_engine.retrieve_similar_memories(
        st.session_state["memory_evidence"]["sensor_signature"],
        top_k=5
    )

    if matches:
        st.dataframe(pd.DataFrame(matches), use_container_width=True)
    else:
        st.warning("No similar memory found yet.")