import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="INDUS-MEM Command Center",
    page_icon="⚙️",
    layout="wide"
)

DATA_PATH = Path("data/processed/hydraulic_processed.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #070A0F 0%, #111827 45%, #1F2937 100%);
    color: white;
}
.big-title {
    font-size: 52px;
    font-weight: 900;
    color: #F97316;
}
.subtitle {
    font-size: 21px;
    color: #D1D5DB;
}
.metric-card {
    background: rgba(17, 24, 39, 0.95);
    border: 1px solid rgba(249, 115, 22, 0.35);
    border-radius: 18px;
    padding: 22px;
    box-shadow: 0 0 25px rgba(249, 115, 22, 0.08);
}
.section-title {
    font-size: 30px;
    font-weight: 800;
    color: #F97316;
    margin-top: 25px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-title">INDUS-MEM Command Center</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Industrial Collective Intelligence Platform for Autonomous Heavy Machinery</div>',
    unsafe_allow_html=True
)

st.write("")

avg_health = round(df["health_score"].mean(), 2)
risk_machines = int(df["anomaly_label"].sum())
memory_packets = int(risk_machines * 3 + 124)
downtime_saved = round(risk_machines * 1.8, 1)

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Fleet Health Score", f"{avg_health}%")

with c2:
    st.metric("Detected Risk Events", risk_machines)

with c3:
    st.metric("Memory Packets Learned", memory_packets)

with c4:
    st.metric("Downtime Prevented", f"{downtime_saved} hrs")

st.markdown('<div class="section-title">Live Hydraulic Intelligence Layer</div>', unsafe_allow_html=True)

left, right = st.columns([2, 1])

with left:
    fig = px.line(
        df.head(400),
        x="cycle_id",
        y=["avg_pressure", "avg_temperature", "vibration_mean"],
        title="Hydraulic System Behavior - Pressure, Temperature, Vibration"
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=420
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    latest = df.iloc[-1]
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(latest["health_score"]),
        title={"text": "Machine Health"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#F97316"},
            "steps": [
                {"range": [0, 40], "color": "#7F1D1D"},
                {"range": [40, 70], "color": "#92400E"},
                {"range": [70, 100], "color": "#064E3B"}
            ]
        }
    ))
    gauge.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        height=420
    )
    st.plotly_chart(gauge, use_container_width=True)

st.markdown('<div class="section-title">Collective Intelligence Demo Story</div>', unsafe_allow_html=True)

s1, s2, s3, s4 = st.columns(4)

with s1:
    st.info("Machine A develops hydraulic instability.")

with s2:
    st.warning("Root Cause Engine discovers likely filter restriction.")

with s3:
    st.success("Repair outcome becomes Industrial Memory Packet.")

with s4:
    st.success("Machine B receives learning and prevents downtime.")

st.markdown('<div class="section-title">Root Cause Intelligence</div>', unsafe_allow_html=True)

top_risk = df.sort_values("hydraulic_risk_score", ascending=False).head(10)

fig2 = px.bar(
    top_risk,
    x="cycle_id",
    y="hydraulic_risk_score",
    color="root_cause_hint",
    title="Top Hydraulic Risk Events"
)
fig2.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    height=430
)
st.plotly_chart(fig2, use_container_width=True)

st.markdown('<div class="section-title">Industrial Memory Preview</div>', unsafe_allow_html=True)

memory_df = top_risk[[
    "cycle_id",
    "machine_id",
    "hydraulic_risk_score",
    "health_score",
    "root_cause_hint"
]].copy()

memory_df["recommended_action"] = memory_df["root_cause_hint"].apply(
    lambda x: "Inspect filter and check oil contamination"
    if "filter" in x.lower() or "contamination" in x.lower()
    else "Inspect pump vibration and bearing condition"
)

st.dataframe(memory_df, use_container_width=True)

st.markdown("---")

st.markdown("""
### Why INDUS-MEM is different

Predictive maintenance tells operators **a machine may fail**.

INDUS-MEM tells the fleet:

**why it failed, what fixed it, what should be remembered, and how another machine can avoid the same failure offline at the edge.**
""")