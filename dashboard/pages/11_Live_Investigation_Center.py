import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

from intelligence.evidence_fusion_engine import EvidenceFusionEngine
from intelligence.hypothesis_ranker import HypothesisRanker
from intelligence.confidence_explainer import ConfidenceExplainer
from intelligence.causal_chain_engine import CausalChainEngine
from intelligence.temporal_degradation_engine import TemporalDegradationEngine
from intelligence.maintenance_planner import MaintenancePlanner
from collective.memory_retrieval_engine import MemoryRetrievalEngine
from intelligence.evidence_voting_engine import EvidenceVotingEngine
from intelligence.risk_forecaster import RiskForecaster
from intelligence.business_impact_engine import BusinessImpactEngine
from intelligence.closed_loop_learning_engine import ClosedLoopLearningEngine
st.set_page_config(page_title="Live Investigation Center", page_icon="🧪", layout="wide")

DATA_PATH = Path("data/processed/hydraulic_processed.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_engines():
    return {
        "fusion": EvidenceFusionEngine(),
        "ranker": HypothesisRanker(),
        "explainer": ConfidenceExplainer(),
        "causal": CausalChainEngine(),
        "temporal": TemporalDegradationEngine(),
        "planner": MaintenancePlanner(),
        "memory": MemoryRetrievalEngine(),
        "voter": EvidenceVotingEngine(),
        "forecast": RiskForecaster(),
        "impact": BusinessImpactEngine(),
        "learner": ClosedLoopLearningEngine(),
    }

df = load_data()
engines = load_engines()

st.title("🧪 Live Investigation Center")
st.caption("End-to-end industrial investigation: detect → reason → explain → plan → learn → reuse.")

risk_df = df.sort_values("hydraulic_risk_score", ascending=False).head(100)

selected_cycle = st.selectbox("Select hydraulic event", risk_df["cycle_id"].tolist())
event = df[df["cycle_id"] == selected_cycle].iloc[0]
machine_id = event["machine_id"]

query = st.text_input(
    "Investigation query",
    "hydraulic pressure instability vibration temperature flow"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Machine", machine_id)
c2.metric("Cycle", int(event["cycle_id"]))
c3.metric("Risk", round(float(event["hydraulic_risk_score"]), 2))
c4.metric("Health", round(float(event["health_score"]), 2))

if st.button("Run Full Investigation"):
    with st.spinner("Running full investigation..."):
        temporal = engines["temporal"].analyze_machine(machine_id, window=120)

        evidence = engines["fusion"].build_evidence_package(
            event,
            query=query,
            top_k_events=5,
            top_k_manuals=5
        )

        ranked = engines["ranker"].rank(evidence)

        memory_matches = engines["memory"].retrieve_similar_memories(
            evidence["sensor_signature"],
            top_k=5
        )

        confidence = engines["explainer"].explain(
            evidence,
            ranked,
            memory_matches
        )

        votes = engines["voter"].vote(
            evidence,
            ranked,
            memory_matches
        )

        causal_chains = engines["causal"].build_chains(
            evidence,
            ranked,
            top_k=5
        )

        maintenance_plan = engines["planner"].plan_for_machine(
            machine_id,
            window=120
        )

        forecast = engines["forecast"].forecast(temporal)
    impact = engines["impact"].estimate(
    float(event["hydraulic_risk_score"])
     )
    hypotheses = ranked.get("hypotheses", [])
    top_hypothesis = hypotheses[0] if hypotheses else None
    top_vote = votes[0] if votes else None

    st.subheader("0. Executive Investigation Summary")

    if top_hypothesis:
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Top Candidate", top_hypothesis["candidate"])
        s2.metric("Risk", round(float(event["hydraulic_risk_score"]), 2))
        s3.metric(
            "Relative Confidence",
            f"{round(top_vote['relative_confidence_percent'], 1)}%" if top_vote else "N/A"
        )
        s4.metric("Maintenance Window", maintenance_plan["maintenance_window"])

        st.success(
            f"Machine {machine_id} shows a high-risk hydraulic event. "
            f"The leading evidence-ranked candidate is `{top_hypothesis['candidate']}`. "
            f"This is not a confirmed root cause; technician validation is required."
        )

    st.subheader("1. Temporal Degradation Intelligence")

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Stage", temporal["degradation_stage"])
    t2.metric("Risk Trend", temporal["trends"]["risk_slope_per_cycle"])
    t3.metric("Risk Acceleration", temporal["acceleration"]["risk_acceleration"])
    t4.metric("Warning Window", temporal["estimated_warning_window_cycles"])

    st.subheader("2. Current Sensor Signature")

    signature = evidence["sensor_signature"]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=list(signature.keys()),
        y=list(signature.values()),
        text=[round(float(v), 3) for v in signature.values()],
        textposition="auto"
    ))
    fig.update_layout(template="plotly_dark", height=420)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("3. Similar Historical Events")

    events_df = pd.DataFrame(evidence["similar_sensor_events"])
    if not events_df.empty:
        clean_events = events_df[
            ["cycle_id", "machine_id", "similarity_score", "hydraulic_risk_score", "health_score", "anomaly_label"]
        ]
        st.dataframe(clean_events, use_container_width=True)

        with st.expander("View full similar-event sensor signatures"):
            st.dataframe(events_df, use_container_width=True)
    else:
        st.warning("No similar events found.")

    st.subheader("4. Manual Evidence Retrieved by RAG")

    for i, chunk in enumerate(evidence["manual_evidence"], start=1):
        with st.expander(f"Manual Evidence {i}: {chunk['source']} | score {chunk['score']}"):
            st.write(chunk["text"])

    st.subheader("5. Evidence-Ranked Hypotheses")

    if hypotheses:
        st.dataframe(pd.DataFrame([
            {
                "Candidate": h["candidate"],
                "Evidence Score": h["score"],
                "Sources": ", ".join(h["sources"]),
                "Similar Events": h["supporting_similar_events"],
                "Status": h["certainty"]
            }
            for h in hypotheses
        ]), use_container_width=True)
    else:
        st.warning("No hypotheses found.")

    st.subheader("6A. Confidence Explanation")

    if confidence:
        st.dataframe(pd.DataFrame([
            {
                "Candidate": c["candidate"],
                "Rank Score": c["rank_score"],
                "Explainability Score": c["explainability_score"],
                "Manual Matches": c["manual_support"]["match_count"],
                "High Similarity Events": c["similar_event_support"]["high_similarity_events"],
                "Memory Matches": c["memory_support"]["validated_memory_matches"],
                "Why": c["why_ranked_here"]
            }
            for c in confidence
        ]), use_container_width=True)
    else:
        st.warning("No confidence explanation available.")

    st.subheader("6B. Evidence Voting Breakdown")

    if votes:
        vote_df = pd.DataFrame(votes)
        st.dataframe(
            vote_df[
                [
                    "candidate",
                    "sensor_vote",
                    "history_vote",
                    "manual_vote",
                    "memory_vote",
                    "weighted_score",
                    "relative_confidence_percent",
                ]
            ],
            use_container_width=True
        )
    else:
        st.warning("No evidence votes available.")

    st.subheader("7. Causal Chain Hypotheses")

    if causal_chains:
        for i, chain in enumerate(causal_chains, start=1):
            st.info(f"Chain {i}: " + " → ".join(chain["path"]))
    else:
        st.warning("No causal chains found from current evidence.")

    st.subheader("8. Maintenance Planning Recommendation")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Priority Score", round(maintenance_plan["priority_score"], 2))
    m2.metric("Maintenance Window", maintenance_plan["maintenance_window"])
    m3.metric("Memory Reuse", "YES" if maintenance_plan["validated_memory_matches"] > 0 else "NO")
    m4.metric("Risk Trend", round(maintenance_plan["planning_basis"]["risk_trend"], 4))

    st.subheader("9. Risk Forecast")

    f1, f2, f3 = st.columns(3)
    f1.metric("7 Day Risk", forecast["7_day"])
    f2.metric("14 Day Risk", forecast["14_day"])
    f3.metric("30 Day Risk", forecast["30_day"])

    st.subheader("10. Validated Memory Reuse")

    if memory_matches:
        st.dataframe(pd.DataFrame(memory_matches), use_container_width=True)
    else:
        st.info("No validated memory matched this pattern yet.")

    st.success(
        "This investigation used live evidence retrieval and reasoning engines. "
        "No final root-cause answer is hardcoded in the dashboard."
    )

else:
    st.info("Select an event and click **Run Full Investigation**.")
st.subheader("11. Closed-Loop Technician Validation")

if hypotheses:
    selected_candidate_name = st.selectbox(
        "Technician-confirmed root cause",
        [h["candidate"] for h in hypotheses],
        key="live_confirmed_candidate"
    )

    selected_hypothesis = next(
        h for h in hypotheses
        if h["candidate"] == selected_candidate_name
    )

    technician_agreed = st.radio(
        "Did technician agree with AI?",
        ["Yes", "No"],
        horizontal=True,
        key="live_agreed"
    )

    repair_performed = st.text_area(
        "Repair performed",
        "Enter actual repair performed",
        key="live_repair"
    )

    outcome_resolved = st.radio(
        "Was issue resolved?",
        ["Yes", "No"],
        horizontal=True,
        key="live_resolved"
    )

    technician_notes = st.text_area(
        "Technician notes",
        "Enter field notes",
        key="live_notes"
    )

    if st.button("Save Closed-Loop Learning"):
        packet = engines["learner"].save_verified_learning(
            evidence_package=evidence,
            ranked_hypotheses=ranked,
            selected_hypothesis=selected_hypothesis,
            technician_agreed=(technician_agreed == "Yes"),
            confirmed_root_cause=selected_candidate_name,
            repair_performed=repair_performed,
            outcome_resolved=(outcome_resolved == "Yes"),
            technician_notes=technician_notes,
            technician_id="LIVE-DEMO-TECH"
        )

        st.success("Closed-loop learning saved.")
        st.json({
            "memory_id": packet["memory_id"],
            "repair_outcome": packet["repair_outcome"],
            "confidence_adjustment": packet["confidence_adjustment"]
        })