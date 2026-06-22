import json
import re
from collections import Counter, defaultdict


class HypothesisRanker:
    """
    Evidence-based hypothesis ranker.

    Important:
    - Does NOT hardcode final answers.
    - Does NOT claim certainty.
    - Extracts candidate hypotheses from retrieved manual text and evidence.
    - Scores candidates by evidence frequency and retrieval strength.
    """

    def __init__(self):
        self.stopwords = {
            "the", "and", "for", "with", "from", "that", "this", "are", "was",
            "were", "into", "over", "under", "during", "system", "hydraulic",
            "pressure", "temperature", "flow", "vibration", "oil", "fluid",
            "check", "inspect", "measurement", "page", "chapter"
        }

    def rank(self, evidence_package, top_k=8):
        manual_evidence = evidence_package.get("manual_evidence", [])
        similar_events = evidence_package.get("similar_sensor_events", [])
        sensor_signature = evidence_package.get("sensor_signature", {})

        candidate_scores = defaultdict(float)
        candidate_sources = defaultdict(list)

        for chunk in manual_evidence:
            text = chunk.get("text", "")
            source = chunk.get("source", "")
            score = float(chunk.get("score", 0))

            candidates = self._extract_candidates_from_text(text)

            for candidate in candidates:
                candidate_scores[candidate] += score
                candidate_sources[candidate].append(source)

        pattern_weight = self._derive_pattern_weight(similar_events)

        for candidate in candidate_scores:
            candidate_scores[candidate] += pattern_weight

        ranked = sorted(
            candidate_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]

        hypotheses = []

        for candidate, score in ranked:
            hypotheses.append({
                "candidate": candidate,
                "score": round(float(score), 4),
                "sources": list(set(candidate_sources[candidate])),
                "supporting_similar_events": len(similar_events),
                "sensor_context": sensor_signature,
                "certainty": "hypothesis_not_confirmed"
            })

        return {
            "hypotheses": hypotheses,
            "hardcoded_answer": False,
            "requires_technician_validation": True
        }

    def _extract_candidates_from_text(self, text):
        text = text.lower()

        phrases = []

        patterns = [
            r"possible causes?:\s*(.*?)(recommended|actions?|steps?|$)",
            r"causes?:\s*(.*?)(recommended|actions?|steps?|$)",
            r"due to\s+([a-zA-Z0-9 \-]{4,80})",
            r"caused by\s+([a-zA-Z0-9 \-]{4,80})",
            r"fault\s+([a-zA-Z0-9 \-]{4,80})",
            r"malfunction\s+([a-zA-Z0-9 \-]{4,80})",
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text, flags=re.IGNORECASE)

            for match in matches:
                if isinstance(match, tuple):
                    match = match[0]

                phrases.extend(self._split_candidate_text(match))

        technical_terms = [
            "filter",
            "contamination",
            "cavitation",
            "relief valve",
            "internal leakage",
            "pump",
            "valve",
            "cooling",
            "accumulator",
            "bearing",
            "restriction",
            "blockage",
            "leakage",
            "viscosity",
            "compressibility",
            "orifice",
            "pipe flow",
            "heat exchanger",
        ]

        for term in technical_terms:
            if term in text:
                phrases.append(term)

        cleaned = []

        for phrase in phrases:
            phrase = self._clean_phrase(phrase)

            if len(phrase) < 3:
                continue

            if phrase not in cleaned:
                cleaned.append(phrase)

        return cleaned

    def _split_candidate_text(self, text):
        parts = re.split(r"[-•\n;,\.]", text)

        return [
            p.strip()
            for p in parts
            if len(p.strip()) > 3
        ]

    def _clean_phrase(self, phrase):
        phrase = phrase.lower()
        phrase = re.sub(r"[^a-z0-9 \-]", " ", phrase)
        phrase = re.sub(r"\s+", " ", phrase).strip()

        words = [
            w for w in phrase.split()
            if w not in self.stopwords
        ]

        return " ".join(words[:8])

    def _derive_pattern_weight(self, similar_events):
        if not similar_events:
            return 0.0

        high_similarity = [
            e for e in similar_events
            if float(e.get("similarity_score", 0)) > 0.90
        ]

        anomaly_count = sum(
            int(e.get("anomaly_label", 0))
            for e in similar_events
        )

        return min(
            1.0,
            0.1 * len(high_similarity) + 0.05 * anomaly_count
        )


if __name__ == "__main__":
    from intelligence.evidence_fusion_engine import EvidenceFusionEngine
    import pandas as pd

    fusion = EvidenceFusionEngine()
    ranker = HypothesisRanker()

    df = pd.read_csv("data/processed/hydraulic_processed.csv")
    event = df.sort_values("hydraulic_risk_score", ascending=False).iloc[0]

    evidence = fusion.build_evidence_package(
        event,
        query="pressure instability vibration temperature hydraulic fault"
    )

    ranked = ranker.rank(evidence)

    print(json.dumps(ranked, indent=2))