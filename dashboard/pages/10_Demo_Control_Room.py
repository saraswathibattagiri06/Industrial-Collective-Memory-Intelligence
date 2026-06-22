import streamlit as st
from dashboard.components.theme import apply_industrial_theme

st.set_page_config(page_title="Demo Control Room", page_icon="🎬", layout="wide")
apply_industrial_theme()

st.title("🎬 INDUS-MEM Demo Control Room")
st.caption("5-minute judge-ready demo flow")

st.header("Opening Line")

st.success("""
Predictive maintenance tells you a machine may fail.

INDUS-MEM goes further: it investigates why, retrieves evidence, explains confidence,
creates technician-validated memory, and transfers that learning across machines offline at the edge.
""")

st.divider()

st.header("Recommended Demo Flow")

steps = [
    (
        "1. Executive Overview",
        "Show INDUS-MEM as an Industrial Memory Operating System, not a normal dashboard."
    ),
    (
        "2. Live Investigation Center",
        "Run one full investigation: temporal trend → similar events → manual RAG → hypotheses → confidence → causal chain → maintenance plan → memory reuse."
    ),
    (
        "3. Industrial Memory",
        "Show how technician validation converts an event into reusable organizational knowledge."
    ),
    (
        "4. Fleet Intelligence",
        "Show how another machine can retrieve and reuse that validated memory."
    ),
    (
        "5. Edge Sync Demo",
        "Show evidence packets transferred locally without cloud dependency."
    ),
    (
        "6. Technician Copilot",
        "Show that the copilot does not give hardcoded answers; it retrieves evidence and asks for validation."
    ),
    (
        "7. ROI Calculator",
        "Translate the system into downtime reduction, maintenance savings, and business value."
    ),
]

for title, message in steps:
    with st.expander(title, expanded=True):
        st.write(message)

st.divider()

st.header("60-Second Technical Story")

st.info("""
1. A hydraulic event is selected from real condition-monitoring data.
2. INDUS-MEM analyzes degradation over time, not just one instant.
3. It retrieves similar historical sensor patterns using 74 hydraulic features.
4. It retrieves relevant manual evidence using local FAISS-based RAG.
5. It ranks possible hypotheses using evidence, not hardcoded rules.
6. It explains confidence using sensor, history, manual, and memory votes.
7. It proposes causal chains for technician validation.
8. The technician validates the outcome.
9. The validated result becomes industrial memory.
10. Other machines reuse that memory through edge-to-edge synchronization.
""")

st.header("Judge Questions You Should Be Ready For")

questions = [
    (
        "Is the root cause hardcoded?",
        "No. The dashboard retrieves evidence, ranks candidate hypotheses, and requires technician validation."
    ),
    (
        "Does it work offline?",
        "Yes. The system uses local sensor data, local FAISS manual retrieval, local memory packets, and edge sync."
    ),
    (
        "How does it learn?",
        "Validated technician feedback becomes a memory packet, which future machines can retrieve by sensor-pattern similarity."
    ),
    (
        "What is different from predictive maintenance?",
        "Predictive maintenance predicts risk. INDUS-MEM preserves why it happened, what evidence supported it, what fixed it, and how the fleet can reuse it."
    ),
    (
        "Why is this valuable for heavy machinery?",
        "Heavy machinery operates across remote sites where downtime is expensive and expert knowledge is scarce. INDUS-MEM captures and transfers that knowledge."
    ),
]

for q, a in questions:
    with st.expander(q):
        st.write(a)

st.divider()

st.header("Closing Line")

st.success("""
Every failure becomes evidence.
Every repair becomes memory.
Every technician strengthens the fleet.
Every machine makes the industrial ecosystem smarter.

That is INDUS-MEM.
""")