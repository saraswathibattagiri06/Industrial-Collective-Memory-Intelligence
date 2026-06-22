import streamlit as st
import pandas as pd
from pathlib import Path

from intelligence.evidence_fusion_engine import EvidenceFusionEngine
from intelligence.hypothesis_ranker import HypothesisRanker
from collective.memory_retrieval_engine import MemoryRetrievalEngine
from intelligence.closed_loop_learning_engine import ClosedLoopLearningEngine
from dashboard.components.theme import apply_industrial_theme

st.set_page_config(page_title="Technician Copilot", page_icon="🤖", layout="wide")
apply_industrial_theme()

DATA_PATH = Path("data/processed/hydraulic_processed.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_engines():
    return (
        EvidenceFusionEngine(),
        HypothesisRanker(),
        MemoryRetrievalEngine(),
        ClosedLoopLearningEngine()
    )

df = load_data()
fusion_engine, ranker, memory_engine, learner = load_engines()

st.title("🤖 Offline Technician Copilot")
st.caption("Evidence-based assistant with closed-loop technician learning.")

risk_df = df.sort_values("hydraulic_risk_score", ascending=False).head(50)

selected_cycle = st.selectbox("Select machine event", risk_df["cycle_id"].tolist())
event = df[df["cycle_id"] == selected_cycle].iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Machine", event["machine_id"])
c2.metric("Cycle", int(event["cycle_id"]))
c3.metric("Health", round(float(event["health_score"]), 2))
c4.metric("Risk", round(float(event["hydraulic_risk_score"]), 2))

st.divider()

query = st.text_input(
    "Ask the copilot",
    "Analyze this hydraulic anomaly using sensor history, manuals, and memory"
)

if st.button("Run Offline Copilot Analysis"):
    with st.spinner("Running local evidence retrieval..."):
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

    st.session_state["copilot_evidence_package"] = evidence_package
    st.session_state["copilot_ranked"] = ranked
    st.session_state["copilot_memory_matches"] = memory_matches

if "copilot_evidence_package" in st.session_state:
    evidence_package = st.session_state["copilot_evidence_package"]
    ranked = st.session_state["copilot_ranked"]
    memory_matches = st.session_state["copilot_memory_matches"]

    hypotheses = ranked.get("hypotheses", [])

    st.subheader("Copilot Result: Evidence-Based Hypothesis Candidates")

    if hypotheses:
        top = hypotheses[0]

        a, b, c = st.columns(3)
        a.metric("Top Candidate", top["candidate"])
        b.metric("Evidence Score", top["score"])
        c.metric("Status", "Needs technician validation")

        st.warning(
            "The copilot does not claim a final root cause. "
            "It ranks candidates from retrieved evidence and waits for technician validation."
        )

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
        st.warning("No hypothesis candidates found.")

    st.subheader("Similar Historical Sensor Events")
    st.dataframe(
        pd.DataFrame(evidence_package["similar_sensor_events"]),
        use_container_width=True
    )

    st.subheader("Manual Evidence Retrieved by Local RAG")

    for i, chunk in enumerate(evidence_package["manual_evidence"], start=1):
        with st.expander(
            f"Manual Evidence {i}: {chunk['source']} | score {chunk['score']}"
        ):
            st.write(chunk["text"])

    st.subheader("Validated Industrial Memory Matches")

    if memory_matches:
        st.dataframe(pd.DataFrame(memory_matches), use_container_width=True)
    else:
        st.info("No validated memory packet matched this event yet.")

    st.divider()

    st.header("Technician Validation")

    if hypotheses:
        selected_candidate_name = st.selectbox(
            "Confirmed root-cause candidate after inspection",
            [h["candidate"] for h in hypotheses]
        )

        selected_hypothesis = next(
            h for h in hypotheses
            if h["candidate"] == selected_candidate_name
        )
    else:
        selected_candidate_name = st.text_input("Confirmed root cause")
        selected_hypothesis = {"candidate": selected_candidate_name}

    technician_agreed = st.radio(
        "Do you agree with the AI-ranked candidate?",
        ["Yes", "No"],
        horizontal=True
    )

    confirmed_root_cause = st.text_input(
        "Confirmed Root Cause",
        selected_candidate_name
    )

    repair_performed = st.text_area(
        "Repair Performed",
        "Enter actual repair action performed"
    )

    outcome_resolved = st.radio(
        "Was the issue resolved?",
        ["Yes", "No"],
        horizontal=True
    )

    technician_notes = st.text_area(
        "Technician Notes",
        "Enter technician observations and verification notes"
    )

    technician_id = st.text_input("Technician ID", "FIELD-TECH")

    if st.button("Save Verified Learning"):
        packet = learner.save_verified_learning(
            evidence_package=evidence_package,
            ranked_hypotheses=ranked,
            selected_hypothesis=selected_hypothesis,
            technician_agreed=(technician_agreed == "Yes"),
            confirmed_root_cause=confirmed_root_cause,
            repair_performed=repair_performed,
            outcome_resolved=(outcome_resolved == "Yes"),
            technician_notes=technician_notes,
            technician_id=technician_id
        )

        st.success("Verified learning saved into industrial memory.")

        st.json({
            "memory_id": packet["memory_id"],
            "confirmed_root_cause": packet["confirmed_root_cause"],
            "repair_outcome": packet["repair_outcome"],
            "confidence_adjustment": packet["confidence_adjustment"],
            "edge_sync_ready": packet["edge_sync_ready"]
        })

else:
    st.info("Run offline copilot analysis first to enable technician validation.")

st.divider()

st.subheader("Runtime Architecture")

st.json({
    "sensor_similarity": "74-feature hydraulic signature search",
    "manual_rag": "FAISS + local sentence-transformer embeddings",
    "memory_retrieval": "technician-validated memory packets",
    "closed_loop_learning": "technician feedback saved as verified industrial memory",
    "final_answer_hardcoded": False,
    "cloud_required": False
})