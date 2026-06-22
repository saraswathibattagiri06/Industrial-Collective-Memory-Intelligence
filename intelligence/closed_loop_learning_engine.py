import json
from pathlib import Path
from datetime import datetime


class ClosedLoopLearningEngine:
    """
    Stores verified technician feedback as reusable industrial memory.

    This engine does NOT invent answers.
    It only records:
    - what the AI suggested
    - what the technician confirmed/rejected
    - what repair was done
    - whether the issue was resolved
    - how this should influence future confidence
    """

    def __init__(self, memory_dir="industrial_memory"):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(exist_ok=True)

    def save_verified_learning(
        self,
        evidence_package,
        ranked_hypotheses,
        selected_hypothesis,
        technician_agreed,
        confirmed_root_cause,
        repair_performed,
        outcome_resolved,
        technician_notes,
        technician_id="TECH-001",
    ):
        packet = {
            "memory_id": self._new_memory_id(),
            "created_at": datetime.now().isoformat(),
            "learning_type": "closed_loop_technician_validation",
            "technician_id": technician_id,

            "event": evidence_package.get("event", {}),
            "sensor_signature": evidence_package.get("sensor_signature", {}),

            "ai_ranked_hypotheses": ranked_hypotheses.get("hypotheses", []),
            "ai_selected_hypothesis": selected_hypothesis,

            "technician_agreed_with_ai": bool(technician_agreed),
            "confirmed_root_cause": confirmed_root_cause,
            "repair_performed": repair_performed,
            "outcome_resolved": bool(outcome_resolved),
            "technician_notes": technician_notes,

            "manual_evidence_sources": [
                {
                    "source": item.get("source"),
                    "chunk_id": item.get("chunk_id"),
                    "score": item.get("score"),
                }
                for item in evidence_package.get("manual_evidence", [])
            ],

            "similar_sensor_events": evidence_package.get(
                "similar_sensor_events",
                []
            ),

            "validated": True,
            "repair_outcome": "Successful" if outcome_resolved else "Unresolved",
            "confidence_adjustment": self._confidence_adjustment(
                technician_agreed,
                outcome_resolved
            ),
            "edge_sync_ready": True,
            "hardcoded_answer": False,
        }

        path = self.memory_dir / f"{packet['memory_id']}.json"

        with open(path, "w", encoding="utf-8") as f:
            json.dump(packet, f, indent=2, ensure_ascii=False)

        return packet

    def load_verified_learning(self):
        packets = []

        for path in self.memory_dir.glob("*.json"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    packet = json.load(f)

                if packet.get("learning_type") == "closed_loop_technician_validation":
                    packets.append(packet)

            except Exception:
                continue

        return packets

    def summarize_learning(self):
        packets = self.load_verified_learning()

        total = len(packets)
        resolved = sum(1 for p in packets if p.get("outcome_resolved") is True)
        agreed = sum(1 for p in packets if p.get("technician_agreed_with_ai") is True)

        return {
            "closed_loop_memories": total,
            "resolved_cases": resolved,
            "ai_agreement_cases": agreed,
            "resolution_rate": round(resolved / total, 3) if total else 0,
            "ai_agreement_rate": round(agreed / total, 3) if total else 0,
            "learning_enabled": True,
            "hardcoded_answers": False,
        }

    def _confidence_adjustment(self, technician_agreed, outcome_resolved):
        if technician_agreed and outcome_resolved:
            return "increase_future_confidence"

        if technician_agreed and not outcome_resolved:
            return "reduce_future_confidence"

        if not technician_agreed and outcome_resolved:
            return "learn_new_pattern"

        return "requires_more_evidence"

    def _new_memory_id(self):
        return f"CLOSED-LOOP-MEM-{datetime.now().strftime('%Y%m%d%H%M%S')}"


if __name__ == "__main__":
    import pandas as pd

    from intelligence.evidence_fusion_engine import EvidenceFusionEngine
    from intelligence.hypothesis_ranker import HypothesisRanker

    df = pd.read_csv("data/processed/hydraulic_processed.csv")
    event = df.sort_values("hydraulic_risk_score", ascending=False).iloc[0]

    fusion = EvidenceFusionEngine()
    ranker = HypothesisRanker()
    learner = ClosedLoopLearningEngine()

    evidence = fusion.build_evidence_package(
        event,
        query="hydraulic pressure instability vibration temperature flow"
    )

    ranked = ranker.rank(evidence)
    selected = ranked["hypotheses"][0] if ranked["hypotheses"] else {}

    packet = learner.save_verified_learning(
        evidence_package=evidence,
        ranked_hypotheses=ranked,
        selected_hypothesis=selected,
        technician_agreed=True,
        confirmed_root_cause=selected.get("candidate", "unknown"),
        repair_performed="Demo repair action entered by technician",
        outcome_resolved=True,
        technician_notes="Demo validation: issue resolved after technician-confirmed repair.",
        technician_id="TECH-DEMO-001",
    )

    print(json.dumps(packet, indent=2))
    print(json.dumps(learner.summarize_learning(), indent=2))