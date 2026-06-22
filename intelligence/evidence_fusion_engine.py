import json
from pathlib import Path

import pandas as pd

from intelligence.event_similarity_engine import EventSimilarityEngine
from copilot.manual_rag_engine import ManualRAGEngine


class EvidenceFusionEngine:
    """
    Evidence-only engine.

    It does NOT decide final root cause.
    It does NOT hardcode repair actions.
    It only retrieves and combines evidence from:
    - similar sensor events
    - hydraulic manuals
    - existing memory packets if available
    """

    def __init__(self):
        self.similarity_engine = EventSimilarityEngine()
        self.rag_engine = ManualRAGEngine()
        self.memory_dir = Path("industrial_memory")

    def build_evidence_package(self, event, query=None, top_k_events=5, top_k_manuals=5):
        if isinstance(event, pd.Series):
            event = event.to_dict()

        if query is None:
            query = self._build_query_from_event(event)

        similar_events = self.similarity_engine.find_similar_events(
            event,
            top_k=top_k_events
        )

        manual_chunks = self.rag_engine.retrieve(
            query,
            top_k=top_k_manuals
        )

        memory_packets = self._load_memory_packets()

        evidence_package = {
            "query": query,
            "event": {
                "cycle_id": int(event.get("cycle_id", -1)),
                "machine_id": event.get("machine_id", "UNKNOWN"),
                "hydraulic_risk_score": float(event.get("hydraulic_risk_score", 0)),
                "health_score": float(event.get("health_score", 0)),
            },
            "sensor_signature": self._extract_sensor_signature(event),
            "similar_sensor_events": similar_events,
            "manual_evidence": manual_chunks,
            "memory_packets_found": memory_packets,
            "hardcoded_answer": False
        }

        return evidence_package

    def _build_query_from_event(self, event):
        parts = []

        numeric_fields = [
            "avg_pressure",
            "avg_temperature",
            "pressure_instability",
            "temperature_instability",
            "vibration_mean",
            "flow_1_mean",
            "flow_2_mean",
            "motor_power_eps_mean",
            "cooling_efficiency_mean",
            "system_efficiency_mean",
        ]

        for field in numeric_fields:
            if field in event:
                parts.append(field.replace("_", " "))

        return "hydraulic system " + " ".join(parts)

    def _extract_sensor_signature(self, event):
        keys = [
            "avg_pressure",
            "avg_temperature",
            "pressure_instability",
            "temperature_instability",
            "vibration_mean",
            "flow_1_mean",
            "flow_2_mean",
            "motor_power_eps_mean",
            "cooling_efficiency_mean",
            "system_efficiency_mean",
        ]

        return {
            key: float(event[key])
            for key in keys
            if key in event
        }

    def _load_memory_packets(self):
        packets = []

        if not self.memory_dir.exists():
            return packets

        for path in self.memory_dir.glob("*.json"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    packets.append(json.load(f))
            except Exception:
                continue

        return packets


if __name__ == "__main__":
    engine = EvidenceFusionEngine()

    df = pd.read_csv("data/processed/hydraulic_processed.csv")

    event = df.sort_values(
        "hydraulic_risk_score",
        ascending=False
    ).iloc[0]

    package = engine.build_evidence_package(
        event,
        query="hydraulic pressure instability vibration temperature flow"
    )

    print(json.dumps(package, indent=2)[:5000])