import json
import pandas as pd
from pathlib import Path

from intelligence.temporal_degradation_engine import TemporalDegradationEngine
from collective.memory_retrieval_engine import MemoryRetrievalEngine


class MaintenancePlanner:
    """
    Converts risk + temporal degradation + memory reuse into maintenance priorities.

    It does NOT hardcode root causes.
    It plans inspection urgency based on evidence.
    """

    def __init__(self, data_path="data/processed/hydraulic_processed.csv"):
        self.data_path = Path(data_path)
        self.df = pd.read_csv(self.data_path)
        self.temporal_engine = TemporalDegradationEngine(data_path)
        self.memory_engine = MemoryRetrievalEngine()

    def plan_for_machine(self, machine_id, window=120):
        temporal = self.temporal_engine.analyze_machine(machine_id, window=window)

        machine_df = self.df[self.df["machine_id"] == machine_id].sort_values(
            "hydraulic_risk_score",
            ascending=False
        )

        top_event = machine_df.iloc[0]

        sensor_signature = {
            "avg_pressure": top_event["avg_pressure"],
            "avg_temperature": top_event["avg_temperature"],
            "pressure_instability": top_event["pressure_instability"],
            "temperature_instability": top_event["temperature_instability"],
            "vibration_mean": top_event["vibration_mean"],
            "flow_1_mean": top_event["flow_1_mean"],
            "flow_2_mean": top_event["flow_2_mean"],
            "motor_power_eps_mean": top_event["motor_power_eps_mean"],
            "cooling_efficiency_mean": top_event["cooling_efficiency_mean"],
            "system_efficiency_mean": top_event["system_efficiency_mean"],
        }

        memory_matches = self.memory_engine.retrieve_similar_memories(
            sensor_signature,
            top_k=3
        )

        priority_score = self._priority_score(temporal, memory_matches)

        plan = {
            "machine_id": machine_id,
            "current_cycle": temporal["current_cycle"],
            "current_health": temporal["current_health"],
            "current_risk": temporal["current_risk"],
            "degradation_stage": temporal["degradation_stage"],
            "estimated_warning_window_cycles": temporal["estimated_warning_window_cycles"],
            "validated_memory_matches": len(memory_matches),
            "priority_score": round(priority_score, 3),
            "maintenance_window": self._maintenance_window(priority_score),
            "planning_basis": {
                "risk_trend": temporal["trends"]["risk_slope_per_cycle"],
                "health_trend": temporal["trends"]["health_slope_per_cycle"],
                "risk_acceleration": temporal["acceleration"]["risk_acceleration"],
                "memory_reuse_available": len(memory_matches) > 0,
            },
            "hardcoded_root_cause": False
        }

        return plan

    def plan_for_fleet(self, window=120):
        plans = []

        for machine_id in sorted(self.df["machine_id"].unique()):
            plans.append(self.plan_for_machine(machine_id, window=window))

        return sorted(
            plans,
            key=lambda x: x["priority_score"],
            reverse=True
        )

    def _priority_score(self, temporal, memory_matches):
        risk = float(temporal["current_risk"])
        health = float(temporal["current_health"])
        risk_slope = float(temporal["trends"]["risk_slope_per_cycle"])
        risk_acceleration = float(temporal["acceleration"]["risk_acceleration"])

        memory_bonus = 10 if len(memory_matches) > 0 else 0

        score = (
            risk * 0.45
            + (100 - health) * 0.25
            + max(risk_slope, 0) * 100 * 0.15
            + max(risk_acceleration, 0) * 100 * 0.05
            + memory_bonus
        )

        return min(100, score)

    def _maintenance_window(self, priority_score):
        if priority_score >= 85:
            return "Immediate inspection"
        if priority_score >= 70:
            return "Inspect within 24 hours"
        if priority_score >= 50:
            return "Schedule this week"
        if priority_score >= 30:
            return "Monitor closely"
        return "Normal monitoring"


if __name__ == "__main__":
    planner = MaintenancePlanner()

    plans = planner.plan_for_fleet(window=120)

    print(json.dumps(plans, indent=2))