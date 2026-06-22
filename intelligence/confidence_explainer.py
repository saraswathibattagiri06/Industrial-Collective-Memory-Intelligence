import json
from collections import defaultdict


class ConfidenceExplainer:
    """
    Explains why hypotheses were ranked.

    It does NOT create root causes.
    It explains evidence contribution.
    """

    def explain(self, evidence_package, ranked_hypotheses, memory_matches=None):
        memory_matches = memory_matches or []

        explanations = []

        for hypothesis in ranked_hypotheses.get("hypotheses", []):
            candidate = hypothesis["candidate"]

            manual_support = self._manual_support(candidate, evidence_package)
            similar_event_support = self._similar_event_support(evidence_package)
            memory_support = self._memory_support(candidate, memory_matches)

            total_support = (
                manual_support["score"]
                + similar_event_support["score"]
                + memory_support["score"]
            )

            explanations.append({
                "candidate": candidate,
                "rank_score": hypothesis["score"],
                "explainability_score": round(total_support, 4),
                "manual_support": manual_support,
                "similar_event_support": similar_event_support,
                "memory_support": memory_support,
                "why_ranked_here": self._summary(
                    candidate,
                    manual_support,
                    similar_event_support,
                    memory_support
                ),
                "certainty": "requires_technician_validation",
                "hardcoded_answer": False
            })

        return explanations

    def _manual_support(self, candidate, evidence_package):
        candidate = candidate.lower()
        matches = []

        for chunk in evidence_package.get("manual_evidence", []):
            text = chunk.get("text", "").lower()

            if candidate in text:
                matches.append({
                    "source": chunk.get("source"),
                    "chunk_id": chunk.get("chunk_id"),
                    "retrieval_score": chunk.get("score")
                })

        return {
            "score": round(sum(float(m["retrieval_score"]) for m in matches), 4),
            "matches": matches,
            "match_count": len(matches)
        }

    def _similar_event_support(self, evidence_package):
        events = evidence_package.get("similar_sensor_events", [])

        high_similarity = [
            e for e in events
            if float(e.get("similarity_score", 0)) >= 0.90
        ]

        anomaly_count = sum(
            int(e.get("anomaly_label", 0))
            for e in events
        )

        score = len(high_similarity) * 0.2 + anomaly_count * 0.1

        return {
            "score": round(score, 4),
            "high_similarity_events": len(high_similarity),
            "anomalous_events": anomaly_count,
            "top_similarity": max(
                [float(e.get("similarity_score", 0)) for e in events],
                default=0
            )
        }

    def _memory_support(self, candidate, memory_matches):
        candidate = candidate.lower()
        matches = []

        for memory in memory_matches:
            text = json.dumps(memory).lower()

            if candidate in text:
                matches.append(memory)

        score = sum(
            float(m.get("similarity_score", 0))
            for m in matches
        )

        return {
            "score": round(score, 4),
            "validated_memory_matches": len(matches),
            "matches": matches
        }

    def _summary(self, candidate, manual_support, similar_event_support, memory_support):
        reasons = []

        if manual_support["match_count"] > 0:
            reasons.append(
                f"manual evidence matched {manual_support['match_count']} retrieved chunks"
            )

        if similar_event_support["high_similarity_events"] > 0:
            reasons.append(
                f"{similar_event_support['high_similarity_events']} high-similarity historical events were found"
            )

        if memory_support["validated_memory_matches"] > 0:
            reasons.append(
                f"{memory_support['validated_memory_matches']} validated memories support this candidate"
            )

        if not reasons:
            reasons.append("candidate appeared in ranked evidence but has limited direct support")

        return f"{candidate} ranked based on " + ", ".join(reasons)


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
    explainer = ConfidenceExplainer()

    evidence = fusion.build_evidence_package(
        event,
        query="hydraulic pressure instability vibration temperature flow"
    )

    ranked = ranker.rank(evidence)

    memory_matches = memory.retrieve_similar_memories(
        evidence["sensor_signature"],
        top_k=5
    )

    explanation = explainer.explain(
        evidence,
        ranked,
        memory_matches
    )

    print(json.dumps(explanation, indent=2))