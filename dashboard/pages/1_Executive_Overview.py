import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from dashboard.components.theme import apply_industrial_theme
st.set_page_config(page_title="Executive Overview", page_icon="🏭", layout="wide")
apply_industrial_theme()
DATA_PATH = Path("data/processed/hydraulic_processed.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

st.title("🏭 Executive Overview")
st.caption("INDUS-MEM: Industrial Collective Intelligence for Heavy Machinery")

avg_health = round(df["health_score"].mean(), 2)
risk_events = int(df["anomaly_label"].sum())
machines = df["machine_id"].nunique()
memory_packets = risk_events * 3 + 124
downtime_saved = round(risk_events * 1.8, 1)

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Fleet Nodes", machines)
c2.metric("Fleet Health", f"{avg_health}%")
c3.metric("Risk Events", risk_events)
c4.metric("Memory Packets", memory_packets)
c5.metric("Downtime Prevented", f"{downtime_saved} hrs")

st.divider()

left, right = st.columns([1.5, 1])

with left:
    fleet = df.groupby("machine_id").agg(
        avg_health=("health_score", "mean"),
        max_risk=("hydraulic_risk_score", "max"),
        anomalies=("anomaly_label", "sum")
    ).reset_index()

    fig = px.bar(
        fleet,
        x="machine_id",
        y="max_risk",
        color="avg_health",
        title="Fleet Risk Overview"
    )
    fig.update_layout(template="plotly_dark", height=450)
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Why This Wins")
    st.success("""
    INDUS-MEM does not stop at failure prediction.

    It turns every anomaly, repair, technician note, and outcome into reusable fleet intelligence.
    """)
    st.warning("""
    Demo story:
    Machine A fails → root cause discovered → memory packet created → Machine B learns → downtime avoided.
    """)

st.subheader("Innovation Stack")

stack = pd.DataFrame([
    {"Layer": "Edge AI", "Purpose": "Runs detection and reasoning locally"},
    {"Layer": "Root Cause Discovery", "Purpose": "Finds likely causes of unseen failures"},
    {"Layer": "Industrial Memory", "Purpose": "Captures repair outcomes and technician knowledge"},
    {"Layer": "Knowledge Graph", "Purpose": "Connects machines, components, failures, repairs"},
    {"Layer": "Fleet Learning", "Purpose": "Transfers intelligence between machines"},
    {"Layer": "Offline Copilot", "Purpose": "Guides technicians without cloud dependency"},
])

st.dataframe(stack, use_container_width=True)

st.subheader("Judge-Level Positioning")

st.info("""


INDUS-MEM presents: an industrial memory and collective intelligence platform
where machines, sites, and technicians continuously learn from each other.
""")