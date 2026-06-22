import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


class EventSimilarityEngine:
    def __init__(self, data_path="data/processed/hydraulic_processed.csv"):
        self.data_path = Path(data_path)
        self.df = pd.read_csv(self.data_path)

        ignore_cols = {
            "cycle_id",
            "machine_id",
            "anomaly_label",
            "root_cause_hint"
        }

        self.feature_cols = [
            col for col in self.df.columns
            if col not in ignore_cols
            and pd.api.types.is_numeric_dtype(self.df[col])
        ]

        self.scaler = StandardScaler()
        self.feature_matrix = self.scaler.fit_transform(
            self.df[self.feature_cols].fillna(0)
        )

    def get_event_by_cycle(self, cycle_id):
        match = self.df[self.df["cycle_id"] == cycle_id]
        if match.empty:
            raise ValueError(f"No event found for cycle_id={cycle_id}")
        return match.iloc[0].to_dict()

    def find_similar_events(self, event, top_k=10, exclude_same_cycle=True):
        if isinstance(event, dict):
            event_df = pd.DataFrame([event])
        elif isinstance(event, pd.Series):
            event_df = pd.DataFrame([event.to_dict()])
        else:
            raise TypeError("event must be dict or pandas Series")

        event_vector = event_df.reindex(columns=self.feature_cols).fillna(0)
        event_scaled = self.scaler.transform(event_vector)

        similarities = cosine_similarity(
            event_scaled,
            self.feature_matrix
        )[0]

        results_df = self.df.copy()
        results_df["similarity_score"] = similarities

        if exclude_same_cycle and "cycle_id" in event:
            results_df = results_df[
                results_df["cycle_id"] != int(event["cycle_id"])
            ]

        results_df = results_df.sort_values(
            "similarity_score",
            ascending=False
        ).head(top_k)

        results = []

        for _, row in results_df.iterrows():
            results.append({
                "cycle_id": int(row["cycle_id"]),
                "machine_id": row["machine_id"],
                "similarity_score": round(float(row["similarity_score"]), 4),
                "hydraulic_risk_score": round(float(row["hydraulic_risk_score"]), 4),
                "health_score": round(float(row["health_score"]), 4),
                "anomaly_label": int(row["anomaly_label"]),
                "sensor_signature": {
                    "avg_pressure": round(float(row["avg_pressure"]), 4),
                    "avg_temperature": round(float(row["avg_temperature"]), 4),
                    "pressure_instability": round(float(row["pressure_instability"]), 4),
                    "temperature_instability": round(float(row["temperature_instability"]), 4),
                    "vibration_mean": round(float(row["vibration_mean"]), 4),
                    "flow_1_mean": round(float(row["flow_1_mean"]), 4),
                    "flow_2_mean": round(float(row["flow_2_mean"]), 4),
                    "motor_power_eps_mean": round(float(row["motor_power_eps_mean"]), 4),
                    "system_efficiency_mean": round(float(row["system_efficiency_mean"]), 4),
                    "cooling_efficiency_mean": round(float(row["cooling_efficiency_mean"]), 4),
                    "cooling_power_mean": round(float(row["cooling_power_mean"]), 4)
                }
            })

        return results

    def explain_similarity_basis(self):
        return {
            "feature_count": len(self.feature_cols),
            "features_used": self.feature_cols,
            "method": "StandardScaler + cosine similarity over full hydraulic sensor signature",
            "hardcoded_answers": False
        }


if __name__ == "__main__":
    engine = EventSimilarityEngine()

    high_risk_event = engine.df.sort_values(
        "hydraulic_risk_score",
        ascending=False
    ).iloc[0]

    similar = engine.find_similar_events(high_risk_event, top_k=5)

    print("=== EVENT SIMILARITY ENGINE TEST ===")
    print(json.dumps(engine.explain_similarity_basis(), indent=2))

    print("\n=== QUERY EVENT ===")
    print("cycle_id:", int(high_risk_event["cycle_id"]))
    print("machine:", high_risk_event["machine_id"])
    print("risk:", round(float(high_risk_event["hydraulic_risk_score"]), 4))

    print("\n=== SIMILAR EVENTS ===")
    print(json.dumps(similar, indent=2))