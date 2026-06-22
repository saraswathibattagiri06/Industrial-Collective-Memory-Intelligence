import numpy as np

class RiskForecaster:

    def forecast(self, temporal):

        current_risk = temporal["current_risk"]

        slope = temporal["trends"]["risk_slope_per_cycle"]

        return {
            "7_day":
                round(current_risk + slope * 50,2),

            "14_day":
                round(current_risk + slope * 100,2),

            "30_day":
                round(current_risk + slope * 200,2)
        }