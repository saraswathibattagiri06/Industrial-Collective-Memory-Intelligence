import json
import math


class EvidenceVotingEngine:
    """
    Converts raw evidence into explainable voting scores.

    It does NOT create final root-cause answers.
    It explains how much each evidence source supports each hypothesis.
    """

    def vote(self, evidence_package, ranked_hypotheses, memory_matches=None):
        memory_matches = memory_matches or []
        results = []

        hypotheses = ranked_hypotheses.get("hypotheses", [])

        if not hypotheses:
            return []

        raw_scores = []

        for h in hypotheses:
            candidate = h["candidate"]

            sensor_vote = self._sensor_vote(evidence_package)
            history_vote = self._history_vote(evidence_package)
            manual_vote = self._manual_vote(candidate, evidence_package)
            memory_vote = self._memory_vote(candidate, memory_matches)

            final_score = (
                sensor_vote * 0.25
                + history_vote * 0.30
                + manual_vote * 0.25
                + memory_vote * 0.20
            )

            raw_scores.append(final_score)

            results.append({
                "candidate": candidate,
                "sensor_vote": round(sensor_vote, 4),
                "history_vote": round(history_vote, 4),
                "manual_vote": round(manual_vote, 4),
                "memory_vote": round(memory_vote, 4),
                "weighted_score": round(final_score, 4),
                "requires_validation": True,
                "hardcoded_answer": False
            })

        probabilities = self._softmax(raw_scores)

        for i, p in enumerate(probabilities):
            results[i]["relative_confidence_percent"] = round(p * 100, 2)

        results = sorted(
            results,
            key=lambda x: x["weighted_score"],
            reverse=True
        )

        return results

    def _sensor_vote(self, evidence_package):
        signature = evidence_package.get("sensor_signature", {})

        values = [
            abs(float(signature.get("pressure_instability", 0))),
            abs(float(signature.get("temperature_instability", 0))) * 10,
            abs(float(signature.get("vibration_mean", 0))) * 10,
        ]

        score = min(1.0, sum(values) / 25)
        return score

    def _history_vote(self, evidence_package):
        events = evidence_package.get("similar_sensor_events", [])

        if not events:
            return 0.0

        similarities = [
            float(e.get("similarity_score", 0))
            for e in events
        ]

        anomaly_count = sum(
            int(e.get("anomaly_label", 0))
            for e in events
        )

        avg_similarity = sum(similarities) / len(similarities)
        anomaly_ratio = anomaly_count / len(events)

        return min(1.0, avg_similarity * 0.7 + anomaly_ratio * 0.3)

    def _manual_vote(self, candidate, evidence_package):
        candidate = candidate.lower()
        chunks = evidence_package.get("manual_evidence", [])

        if not chunks:
            return 0.0

        score = 0.0

        for chunk in chunks:
            text = chunk.get("text", "").lower()
            retrieval_score = float(chunk.get("score", 0))

            if candidate in text:
                score += retrieval_score

        return min(1.0, score)

    def _memory_vote(self, candidate, memory_matches):
        candidate = candidate.lower()

        if not memory_matches:
            return 0.0

        score = 0.0

        for memory in memory_matches:
            text = json.dumps(memory).lower()

            if candidate in text:
                score += float(memory.get("similarity_score", 0))

        return min(1.0, score)

    def _softmax(self, scores):
        if not scores:
            return []

        exp_scores = [math.exp(s) for s in scores]
        total = sum(exp_scores)

        return [s / total for s in exp_scores]


if __name__ == "__main__":
    import pandas as pd

    from intelligence.evidence_fusion_engine import EvidenceFusionEngine
    from intelligence.hypothesis_ranker import HypothesisRanker
    from collective.memory_retrieval_engine import MemoryRetrievalEngine

    df = pd.read_csv("data/processed/hydraulic_processed.csv")
    event = df.sort_values("hydraulic_risk_score", ascending=False).iloc[0]

    fusion = EvidenceFusionEngine()
    ranker = HypothesisRanker()
    memory = MemoryRetrievalEngine()
    voter = EvidenceVotingEngine()

    evidence = fusion.build_evidence_package(
        event,
        query="hydraulic pressure instability vibration temperature flow"
    )

    ranked = ranker.rank(evidence)

    memory_matches = memory.retrieve_similar_memories(
        evidence["sensor_signature"],
        top_k=5
    )

    votes = voter.vote(
        evidence,
        ranked,
        memory_matches
    )

    print(json.dumps(votes, indent=2))