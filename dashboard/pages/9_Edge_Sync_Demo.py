import streamlit as st
import pandas as pd
from pathlib import Path
from datetime import datetime
import json

from intelligence.evidence_fusion_engine import EvidenceFusionEngine
from intelligence.hypothesis_ranker import HypothesisRanker
from collective.memory_retrieval_engine import MemoryRetrievalEngine

st.set_page_config(page_title="Edge Sync Demo", page_icon="📡", layout="wide")

DATA_PATH = Path("data/processed/hydraulic_processed.csv")
SYNC_DIR = Path("sync_bus")
SYNC_DIR.mkdir(exist_ok=True)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_engines():
    return EvidenceFusionEngine(), HypothesisRanker(), MemoryRetrievalEngine()

df = load_data()
fusion_engine, ranker, memory_engine = load_engines()

st.title("📡 Edge-to-Edge Collective Learning Demo")
st.caption("Offline transfer of evidence packets and validated memory references. No hardcoded repairs.")

risk_df = df.sort_values("hydraulic_risk_score", ascending=False).head(50)

source_cycle = st.selectbox("Select source machine event", risk_df["cycle_id"].tolist())
source_event = df[df["cycle_id"] == source_cycle].iloc[0]

source_machine = source_event["machine_id"]
target_options = [m for m in sorted(df["machine_id"].unique()) if m != source_machine]
target_machine = st.selectbox("Select target machine", target_options)

target_event = df[df["machine_id"] == target_machine].sort_values(
    "hydraulic_risk_score",
    ascending=False
).iloc[0]

query = st.text_input(
    "Edge analysis query",
    "hydraulic pressure instability vibration temperature flow"
)

if st.button("Create Edge Intelligence Packet"):
    source_evidence = fusion_engine.build_evidence_package(
        source_event,
        query=query,
        top_k_events=5,
        top_k_manuals=3
    )

    ranked = ranker.rank(source_evidence)

    target_evidence = fusion_engine.build_evidence_package(
        target_event,
        query=query,
        top_k_events=5,
        top_k_manuals=3
    )

    target_memory_matches = memory_engine.retrieve_similar_memories(
        target_evidence["sensor_signature"],
        top_k=5
    )

    packet = {
        "packet_id": f"EDGE-PACKET-{int(source_cycle)}-{datetime.now().strftime('%Y%m%d%H%M%S')}",
        "created_at": datetime.now().isoformat(),
        "source_machine": source_machine,
        "target_machine": target_machine,
        "source_cycle": int(source_event["cycle_id"]),
        "target_cycle": int(target_event["cycle_id"]),
        "source_sensor_signature": source_evidence["sensor_signature"],
        "evidence_ranked_hypotheses": ranked.get("hypotheses", []),
        "manual_sources_used": [
            {
                "source": chunk["source"],
                "chunk_id": chunk["chunk_id"],
                "score": chunk["score"]
            }
            for chunk in source_evidence["manual_evidence"]
        ],
        "similar_sensor_events": source_evidence["similar_sensor_events"],
        "target_memory_matches": target_memory_matches,
        "sync_mode": "local edge-to-edge",
        "cloud_required": False,
        "raw_sensor_data_shared": False,
        "hardcoded_answer": False
    }

    packet_path = SYNC_DIR / f"{packet['packet_id']}.json"

    with open(packet_path, "w", encoding="utf-8") as f:
        json.dump(packet, f, indent=2)

    st.success("Edge intelligence packet created.")
    st.code(str(packet_path))

    st.subheader("Packet Contents")
    st.json(packet)

    st.subheader("Target Machine Memory Reuse")

    if target_memory_matches:
        st.dataframe(pd.DataFrame(target_memory_matches), use_container_width=True)
    else:
        st.warning("No validated memory matched the target pattern yet.")

    st.info("""
    This packet transfers evidence and learning references.
    It does not transfer a hardcoded answer or raw sensitive machine data.
    """)
else:
    st.info("Select source/target machines and click **Create Edge Intelligence Packet**.")