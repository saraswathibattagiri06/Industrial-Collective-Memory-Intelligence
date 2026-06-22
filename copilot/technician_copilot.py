# copilot/technician_copilot.py
class TechnicianCopilot:
    def __init__(self, knowledge_graph, root_cause_engine):
        self.kg = knowledge_graph
        self.rca = root_cause_engine

    def answer_pressure_drop(self, current_row):
        hypotheses = self.rca.generate_hypotheses(current_row)
        top = hypotheses[0]

        return f"""
Likely cause: {top[0]}
Confidence: {round(top[1] * 100, 1)}%

Evidence:
- Hydraulic pressure is {round(current_row['hydraulic_pressure'], 2)}
- Oil temperature is {round(current_row['oil_temperature'], 2)}
- Vibration is {round(current_row['vibration'], 2)}

Recommended action:
1. Inspect hydraulic filter.
2. Check oil contamination.
3. Inspect pump cavitation signs.
4. Compare with similar fleet failures.
"""

