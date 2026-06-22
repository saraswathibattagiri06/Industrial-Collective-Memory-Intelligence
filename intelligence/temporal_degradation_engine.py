import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression


class TemporalDegradationEngine:
    """
    Analyzes machine behavior across time/cycles.

    It does NOT decide root cause.
    It calculates:
    - health trend
    - risk trend
    - degradation acceleration
    - warning window
    - degradation stage
    """

    def __init__(self, data_path="data/processed/hydraulic_processed.csv"):
        self.data_path = Path(data_path)
        self.df = pd.read_csv(self.data_path)

    def analyze_machine(self, machine_id, window=120):
        machine_df = self.df[self.df["machine_id"] == machine_id].copy()

        if machine_df.empty:
            raise ValueError(f"No data found for machine_id={machine_id}")

        machine_df = machine_df.sort_values("cycle_id")

        recent = machine_df.tail(window)

        health_trend = self._trend(
            recent["cycle_id"].values,
            recent["health_score"].values
        )

        risk_trend = self._trend(
            recent["cycle_id"].values,
            recent["hydraulic_risk_score"].values
        )

        pressure_trend = self._trend(
            recent["cycle_id"].values,
            recent["pressure_instability"].values
        )

        vibration_trend = self._trend(
            recent["cycle_id"].values,
            recent["vibration_mean"].values
        )

        temperature_trend = self._trend(
            recent["cycle_id"].values,
            recent["temperature_instability"].values
        )

        risk_acceleration = self._acceleration(
            recent["hydraulic_risk_score"].values
        )

        health_acceleration = self._acceleration(
            recent["health_score"].values
        )

        stage = self._classify_stage(
            recent["health_score"].mean(),
            recent["hydraulic_risk_score"].mean(),
            risk_trend,
            risk_acceleration
        )

        warning_window = self._estimate_warning_window(
            current_risk=recent["hydraulic_risk_score"].iloc[-1],
            risk_slope=risk_trend
        )

        return {
            "machine_id": machine_id,
            "window_cycles": window,
            "current_cycle": int(recent["cycle_id"].iloc[-1]),
            "current_health": round(float(recent["health_score"].iloc[-1]), 4),
            "current_risk": round(float(recent["hydraulic_risk_score"].iloc[-1]), 4),
            "trends": {
                "health_slope_per_cycle": round(float(health_trend), 6),
                "risk_slope_per_cycle": round(float(risk_trend), 6),
                "pressure_instability_slope": round(float(pressure_trend), 6),
                "vibration_slope": round(float(vibration_trend), 6),
                "temperature_instability_slope": round(float(temperature_trend), 6)
            },
            "acceleration": {
                "risk_acceleration": round(float(risk_acceleration), 6),
                "health_acceleration": round(float(health_acceleration), 6)
            },
            "degradation_stage": stage,
            "estimated_warning_window_cycles": warning_window,
            "hardcoded_root_cause": False
        }

    def analyze_fleet(self, window=120):
        results = []

        for machine_id in sorted(self.df["machine_id"].unique()):
            results.append(self.analyze_machine(machine_id, window=window))

        return results

    def _trend(self, x, y):
        x = np.array(x).reshape(-1, 1)
        y = np.array(y)

        model = LinearRegression()
        model.fit(x, y)

        return model.coef_[0]

    def _acceleration(self, values):
        values = np.array(values)

        if len(values) < 5:
            return 0.0

        first_derivative = np.diff(values)
        second_derivative = np.diff(first_derivative)

        return np.mean(second_derivative)

    def _classify_stage(self, avg_health, avg_risk, risk_slope, risk_acceleration):
        if avg_risk >= 85 or avg_health <= 20:
            return "critical_degradation"

        if avg_risk >= 70 or risk_slope > 0.05:
            return "active_degradation"

        if avg_risk >= 50 or risk_acceleration > 0.02:
            return "early_degradation"

        return "stable"

    def _estimate_warning_window(self, current_risk, risk_slope):
        if risk_slope <= 0:
            return "not_escalating"

        remaining = 90 - current_risk

        if remaining <= 0:
            return "immediate_attention"

        cycles = remaining / risk_slope

        return max(0, round(float(cycles), 2))


if __name__ == "__main__":
    engine = TemporalDegradationEngine()

    fleet = engine.analyze_fleet(window=120)

    print(json.dumps(fleet, indent=2))