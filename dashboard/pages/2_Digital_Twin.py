import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="Digital Twin", page_icon="🛰️", layout="wide")

DATA_PATH = Path("data/processed/hydraulic_processed.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

st.title("🛰️ Hydraulic Digital Twin")
st.caption("Live virtual representation of machine health, hydraulic behavior, and degradation risk.")

machine = st.selectbox("Select Machine", sorted(df["machine_id"].unique()))
m = df[df["machine_id"] == machine].copy()

latest = m.iloc[-1]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Machine", machine)
c2.metric("Health Score", round(latest["health_score"], 2))
c3.metric("Risk Score", round(latest["hydraulic_risk_score"], 2))
c4.metric("Anomaly", "YES" if latest["anomaly_label"] == 1 else "NO")

left, right = st.columns([1, 1])

with left:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(latest["health_score"]),
        title={"text": "Digital Twin Health"},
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
    fig.update_layout(template="plotly_dark", height=420)
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Current Twin State")
    st.json({
        "machine_id": machine,
        "avg_pressure": round(float(latest["avg_pressure"]), 3),
        "avg_temperature": round(float(latest["avg_temperature"]), 3),
        "vibration": round(float(latest["vibration_mean"]), 3),
        "pressure_instability": round(float(latest["pressure_instability"]), 3),
        "temperature_instability": round(float(latest["temperature_instability"]), 3),
        "root_cause_hint": latest["root_cause_hint"]
    })

st.divider()

st.subheader("Sensor Timeline")

fig2 = px.line(
    m,
    x="cycle_id",
    y=["avg_pressure", "avg_temperature", "vibration_mean", "hydraulic_risk_score"],
    title=f"{machine} Hydraulic Sensor + Risk Timeline"
)
fig2.update_layout(template="plotly_dark", height=500)
st.plotly_chart(fig2, use_container_width=True)

st.subheader("Component-Level Risk Map")

component_risk = pd.DataFrame({
    "Component": [
        "Hydraulic Pump",
        "Filter",
        "Pressure Valve",
        "Cooling Circuit",
        "Accumulator",
        "Bearing Assembly"
    ],
    "Risk": [
        latest["vibration_mean"] * 10,
        latest["pressure_instability"] * 25,
        latest["pressure_instability"] * 18,
        latest["temperature_instability"] * 22,
        latest["avg_pressure"] / 10,
        latest["vibration_mean"] * 14
    ]
})

fig3 = px.bar(
    component_risk,
    x="Component",
    y="Risk",
    title="Component Risk Estimation"
)
fig3.update_layout(template="plotly_dark", height=420)
st.plotly_chart(fig3, use_container_width=True)

st.info("""
The digital twin is not just visualization. It maintains a live machine-state model
that feeds root-cause discovery, maintenance decisions, and fleet memory learning.
""")