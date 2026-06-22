# edge/anomaly_detector.py
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

class EdgeAnomalyDetector:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = IsolationForest(contamination=0.08, random_state=42)

    def train(self, df):
        features = df[["hydraulic_pressure", "vibration", "oil_temperature", "rpm"]]
        x = self.scaler.fit_transform(features)
        self.model.fit(x)

    def predict(self, df):
        features = df[["hydraulic_pressure", "vibration", "oil_temperature", "rpm"]]
        x = self.scaler.transform(features)
        scores = self.model.decision_function(x)
        preds = self.model.predict(x)
        result = df.copy()
        result["anomaly_score"] = scores
        result["is_anomaly"] = preds == -1
        return result

