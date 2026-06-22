import json
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class MemoryRetrievalEngine:
    """
    Retrieve technician-validated memories.

    Purpose:
    - Search previously validated failures
    - Find reusable maintenance intelligence
    - Transfer knowledge across machines
    - No hardcoded answers
    """

    def __init__(self, memory_dir="industrial_memory"):
        self.memory_dir = Path(memory_dir)

    def load_memories(self):
        memories = []

        if not self.memory_dir.exists():
            return memories

        for file in self.memory_dir.glob("*.json"):
            try:
                with open(file, "r", encoding="utf-8") as f:
                    memories.append(json.load(f))
            except Exception:
                continue

        return memories

    def retrieve_similar_memories(
        self,
        sensor_signature,
        top_k=5
    ):
        memories = self.load_memories()

        if not memories:
            return []

        query_vector = self._signature_to_vector(sensor_signature)

        results = []

        for memory in memories:

            memory_signature = memory.get(
                "sensor_signature",
                {}
            )

            memory_vector = self._signature_to_vector(
                memory_signature
            )

            score = cosine_similarity(
                [query_vector],
                [memory_vector]
            )[0][0]

            results.append({
                "similarity_score": round(float(score), 4),
                "memory_id": memory.get("memory_id"),
                "machine_id": memory.get("event", {}).get(
                    "machine_id"
                ),
                "technician_selected_hypothesis":
                    memory.get(
                        "technician_selected_hypothesis",
                        {}
                    ),
                "repair_action":
                    memory.get("repair_action"),
                "repair_outcome":
                    memory.get("repair_outcome"),
                "validated":
                    memory.get("validated")
            })

        results = sorted(
            results,
            key=lambda x: x["similarity_score"],
            reverse=True
        )

        return results[:top_k]

    def _signature_to_vector(self, signature):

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
            "system_efficiency_mean"
        ]

        return np.array([
            float(signature.get(k, 0))
            for k in keys
        ])


if __name__ == "__main__":

    import pandas as pd

    engine = MemoryRetrievalEngine()

    df = pd.read_csv(
        "data/processed/hydraulic_processed.csv"
    )

    event = df.sort_values(
        "hydraulic_risk_score",
        ascending=False
    ).iloc[0]

    sensor_signature = {
        "avg_pressure": event["avg_pressure"],
        "avg_temperature": event["avg_temperature"],
        "pressure_instability": event["pressure_instability"],
        "temperature_instability": event["temperature_instability"],
        "vibration_mean": event["vibration_mean"],
        "flow_1_mean": event["flow_1_mean"],
        "flow_2_mean": event["flow_2_mean"],
        "motor_power_eps_mean": event["motor_power_eps_mean"],
        "cooling_efficiency_mean":
            event["cooling_efficiency_mean"],
        "system_efficiency_mean":
            event["system_efficiency_mean"]
    }

    matches = engine.retrieve_similar_memories(
        sensor_signature,
        top_k=5
    )

    print(json.dumps(matches, indent=2))