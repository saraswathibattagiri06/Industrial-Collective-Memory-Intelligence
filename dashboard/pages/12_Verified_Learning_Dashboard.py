import streamlit as st
import pandas as pd

from intelligence.closed_loop_learning_engine import ClosedLoopLearningEngine
from dashboard.components.theme import apply_industrial_theme

st.set_page_config(page_title="Verified Learning", page_icon="✅", layout="wide")
apply_industrial_theme()

learner = ClosedLoopLearningEngine()

st.title("✅ Verified Learning Dashboard")
st.caption("Proof that INDUS-MEM improves from technician-confirmed outcomes.")

summary = learner.summarize_learning()
memories = learner.load_verified_learning()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Closed-Loop Memories", summary["closed_loop_memories"])
c2.metric("Resolved Cases", summary["resolved_cases"])
c3.metric("AI Agreement Rate", f"{summary['ai_agreement_rate'] * 100:.1f}%")
c4.metric("Resolution Rate", f"{summary['resolution_rate'] * 100:.1f}%")

st.divider()

if memories:
    rows = []

    for m in memories:
        event = m.get("event", {})
        ai = m.get("ai_selected_hypothesis", {})

        rows.append({
            "Memory ID": m.get("memory_id"),
            "Machine": event.get("machine_id"),
            "Cycle": event.get("cycle_id"),
            "AI Candidate": ai.get("candidate"),
            "Technician Agreed": m.get("technician_agreed_with_ai"),
            "Confirmed Root Cause": m.get("confirmed_root_cause"),
            "Repair Outcome": m.get("repair_outcome"),
            "Confidence Adjustment": m.get("confidence_adjustment"),
            "Edge Sync Ready": m.get("edge_sync_ready"),
        })

    learning_df = pd.DataFrame(rows)

    st.subheader("Verified Learning Records")
    st.dataframe(learning_df, use_container_width=True)

    st.subheader("Confirmed Root Causes")
    st.bar_chart(learning_df["Confirmed Root Cause"].value_counts())

    st.subheader("Repair Outcomes")
    st.bar_chart(learning_df["Repair Outcome"].value_counts())

else:
    st.warning("No closed-loop verified learning memories found yet.")

st.divider()

st.info("""
This page proves the closed-loop learning mechanism:
AI hypothesis → technician validation → repair outcome → verified memory → future confidence adjustment.
""")