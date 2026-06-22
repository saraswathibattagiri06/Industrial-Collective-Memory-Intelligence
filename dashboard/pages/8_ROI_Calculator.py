import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title="ROI Calculator", page_icon="💰", layout="wide")

DATA_PATH = Path("data/processed/hydraulic_processed.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

st.title("💰 ROI & Business Impact Calculator")
st.caption("Translate industrial intelligence into downtime reduction, cost savings, and commercial value.")

st.sidebar.header("Fleet Assumptions")

fleet_size = st.sidebar.slider("Fleet Size", 5, 500, 50)
downtime_cost_per_hour = st.sidebar.slider("Downtime Cost per Hour ₹", 1000, 100000, 25000)
avg_failure_hours = st.sidebar.slider("Average Downtime per Failure Hours", 1, 24, 6)
failure_reduction = st.sidebar.slider("Failure Reduction %", 5, 80, 35)
mttr_reduction = st.sidebar.slider("MTTR Reduction %", 5, 80, 40)

estimated_failures = int(df["anomaly_label"].sum() / len(df) * fleet_size * 12)

current_downtime_hours = estimated_failures * avg_failure_hours
reduced_failures = estimated_failures * (1 - failure_reduction / 100)
new_downtime_hours = reduced_failures * avg_failure_hours * (1 - mttr_reduction / 100)

hours_saved = current_downtime_hours - new_downtime_hours
cost_saved = hours_saved * downtime_cost_per_hour

c1, c2, c3, c4 = st.columns(4)
c1.metric("Estimated Annual Failures", estimated_failures)
c2.metric("Downtime Hours Saved", round(hours_saved, 1))
c3.metric("Annual Savings", f"₹{cost_saved:,.0f}")
c4.metric("Availability Gain", f"{round((hours_saved / max(current_downtime_hours,1))*100, 1)}%")

st.divider()

impact_df = pd.DataFrame({
    "Scenario": ["Before INDUS-MEM", "After INDUS-MEM"],
    "Downtime Hours": [current_downtime_hours, new_downtime_hours],
    "Failure Events": [estimated_failures, reduced_failures],
    "Annual Cost ₹": [
        current_downtime_hours * downtime_cost_per_hour,
        new_downtime_hours * downtime_cost_per_hour
    ]
})

fig = px.bar(
    impact_df,
    x="Scenario",
    y=["Downtime Hours", "Failure Events"],
    barmode="group",
    title="Operational Impact"
)
fig.update_layout(template="plotly_dark", height=450)
st.plotly_chart(fig, use_container_width=True)

fig2 = px.bar(
    impact_df,
    x="Scenario",
    y="Annual Cost ₹",
    title="Annual Downtime Cost Reduction"
)
fig2.update_layout(template="plotly_dark", height=450)
st.plotly_chart(fig2, use_container_width=True)

st.subheader("Commercial Potential")

st.success(f"""
For a fleet of **{fleet_size} heavy machines**, INDUS-MEM can potentially save around
**₹{cost_saved:,.0f} annually** by reducing repeated failures, improving repair speed,
and reusing maintenance intelligence across machines.
""")

st.info("""
Business model:
- Edge gateway deployment
- Annual software subscription per machine
- Fleet intelligence module
- Technician copilot add-on
- Enterprise knowledge graph integration
""")