import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR = Path("data/raw/hydraulic")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIGNAL_FILES = {
    "CE": "cooling_efficiency",
    "CP": "cooling_power",
    "EPS1": "motor_power_eps",
    "FS1": "flow_1",
    "FS2": "flow_2",
    "PS1": "pressure_1",
    "PS2": "pressure_2",
    "PS3": "pressure_3",
    "PS4": "pressure_4",
    "PS5": "pressure_5",
    "PS6": "pressure_6",
    "SE": "system_efficiency",
    "TS1": "temperature_1",
    "TS2": "temperature_2",
    "TS3": "temperature_3",
    "TS4": "temperature_4",
    "VS1": "vibration"
}

def load_signal(file_stem, feature_name):
    path = RAW_DIR / f"{file_stem}.txt"

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    raw = pd.read_csv(path, sep=r"\s+", header=None)

    df = pd.DataFrame()
    df[f"{feature_name}_mean"] = raw.mean(axis=1)
    df[f"{feature_name}_std"] = raw.std(axis=1)
    df[f"{feature_name}_min"] = raw.min(axis=1)
    df[f"{feature_name}_max"] = raw.max(axis=1)

    return df

def build_hydraulic_dataset():
    frames = []

    for file_stem, feature_name in SIGNAL_FILES.items():
        print(f"Loading {file_stem}.txt")
        frames.append(load_signal(file_stem, feature_name))

    data = pd.concat(frames, axis=1)

    data.insert(0, "cycle_id", range(1, len(data) + 1))

    data["machine_id"] = np.where(
        data["cycle_id"] % 3 == 0,
        "EXC-03",
        np.where(data["cycle_id"] % 2 == 0, "EXC-02", "EXC-01")
    )

    pressure_cols = [c for c in data.columns if "pressure" in c and c.endswith("_mean")]
    temp_cols = [c for c in data.columns if "temperature" in c and c.endswith("_mean")]

    data["avg_pressure"] = data[pressure_cols].mean(axis=1)
    data["avg_temperature"] = data[temp_cols].mean(axis=1)
    data["pressure_instability"] = data[[c for c in data.columns if "pressure" in c and c.endswith("_std")]].mean(axis=1)
    data["temperature_instability"] = data[[c for c in data.columns if "temperature" in c and c.endswith("_std")]].mean(axis=1)

    data["hydraulic_risk_score"] = (
        data["pressure_instability"].rank(pct=True) * 40
        + data["temperature_instability"].rank(pct=True) * 25
        + data["vibration_mean"].rank(pct=True) * 25
        + data["motor_power_eps_mean"].rank(pct=True) * 10
    )

    data["health_score"] = 100 - data["hydraulic_risk_score"]

    data["anomaly_label"] = np.where(
        data["hydraulic_risk_score"] > 75,
        1,
        0
    )

    data["root_cause_hint"] = np.where(
        (data["pressure_instability"] > data["pressure_instability"].quantile(0.75))
        & (data["avg_temperature"] > data["avg_temperature"].quantile(0.60)),
        "Hydraulic filter restriction or oil contamination",
        np.where(
            data["vibration_mean"] > data["vibration_mean"].quantile(0.75),
            "Pump cavitation or bearing wear",
            "Normal or unknown emerging pattern"
        )
    )

    out_path = OUT_DIR / "hydraulic_processed.csv"
    data.to_csv(out_path, index=False)

    print("\nDONE")
    print(f"Saved: {out_path}")
    print(f"Rows: {len(data)}")
    print(f"Columns: {len(data.columns)}")
    print(data.head())

if __name__ == "__main__":
    build_hydraulic_dataset()