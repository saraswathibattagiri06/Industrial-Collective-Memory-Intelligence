class BusinessImpactEngine:

    def estimate(
        self,
        risk_score
    ):

        if risk_score > 90:

            return {
                "downtime_hours":"4-8",
                "repair_cost":"$2k-$5k",
                "production_loss":"$20k+",
                "business_risk":"HIGH"
            }

        if risk_score > 70:

            return {
                "downtime_hours":"2-4",
                "repair_cost":"$1k-$3k",
                "production_loss":"$10k+",
                "business_risk":"MEDIUM"
            }

        return {
            "downtime_hours":"<2",
            "repair_cost":"<$1k",
            "production_loss":"Low",
            "business_risk":"LOW"
        }