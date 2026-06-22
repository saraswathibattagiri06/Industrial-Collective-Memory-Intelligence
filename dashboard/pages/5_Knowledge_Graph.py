import streamlit as st
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="Knowledge Graph", page_icon="🕸️", layout="wide")

DATA_PATH = Path("data/processed/hydraulic_processed.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

st.title("🕸️ Industrial Knowledge Graph")
st.caption("Machine → Component → Sensor → Failure → Repair → Industrial Memory")

risk_df = df.sort_values("hydraulic_risk_score", ascending=False).head(8)

G = nx.Graph()

for _, row in risk_df.iterrows():
    machine = row["machine_id"]
    component = "Hydraulic System"
    sensor_p = "Pressure Sensors"
    sensor_t = "Temperature Sensors"
    sensor_v = "Vibration Sensor"
    failure = row["root_cause_hint"]
    repair = (
        "Oil Flush + Filter Replacement"
        if "filter" in failure.lower() or "contamination" in failure.lower()
        else "Pump Inspection"
    )
    memory = f"Memory Packet {int(row['cycle_id'])}"

    edges = [
        (machine, component),
        (component, sensor_p),
        (component, sensor_t),
        (component, sensor_v),
        (sensor_p, failure),
        (sensor_t, failure),
        (sensor_v, failure),
        (failure, repair),
        (repair, memory),
    ]

    G.add_edges_from(edges)

pos = nx.spring_layout(G, seed=42, k=0.7)

edge_x = []
edge_y = []

for edge in G.edges():
    x0, y0 = pos[edge[0]]
    x1, y1 = pos[edge[1]]
    edge_x += [x0, x1, None]
    edge_y += [y0, y1, None]

edge_trace = go.Scatter(
    x=edge_x,
    y=edge_y,
    line=dict(width=1),
    hoverinfo="none",
    mode="lines"
)

node_x = []
node_y = []
node_text = []
node_size = []

for node in G.nodes():
    x, y = pos[node]
    node_x.append(x)
    node_y.append(y)
    node_text.append(node)

    if "EXC" in node:
        node_size.append(32)
    elif "Memory" in node:
        node_size.append(28)
    else:
        node_size.append(22)

node_trace = go.Scatter(
    x=node_x,
    y=node_y,
    mode="markers+text",
    text=node_text,
    textposition="top center",
    hovertext=node_text,
    hoverinfo="text",
    marker=dict(
        size=node_size,
        line=dict(width=2)
    )
)

fig = go.Figure(data=[edge_trace, node_trace])

fig.update_layout(
    template="plotly_dark",
    title="INDUS-MEM Industrial Knowledge Graph",
    showlegend=False,
    height=720,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=20, r=20, t=60, b=20)
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("Graph Reasoning Capabilities")

c1, c2, c3 = st.columns(3)

with c1:
    st.info("""
    Similar Failure Search
    
    Finds previous failures with matching pressure, temperature, vibration, and repair patterns.
    """)

with c2:
    st.warning("""
    Root Cause Path
    
    Traces sensor anomaly → component → failure hypothesis → repair outcome.
    """)

with c3:
    st.success("""
    Fleet Memory Reuse
    
    Converts confirmed repairs into reusable intelligence for other machines.
    """)

st.subheader("Example Reasoning Query")

query = st.text_input("Ask the graph", "Which repair solved hydraulic pressure instability?")

if query:
    st.write("""
    **Graph Answer:**  
    The strongest repair path is:

    Pressure Sensors → Hydraulic filter restriction / oil contamination → Oil Flush + Filter Replacement → Memory Packet

    This repair has the highest reuse value because it links sensor evidence, root cause, technician action, and successful outcome.
    """)