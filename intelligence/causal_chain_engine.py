import json
import networkx as nx


class CausalChainEngine:
    """
    Builds possible hydraulic failure chains from evidence.

    It does NOT claim final truth.
    It creates explainable causal paths that require technician validation.
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self._build_base_graph()

    def _build_base_graph(self):
        relationships = [
            ("contamination", "filter restriction"),
            ("filter restriction", "flow instability"),
            ("flow instability", "pressure instability"),
            ("pressure instability", "pump stress"),
            ("pump stress", "vibration increase"),
            ("pump stress", "cavitation"),
            ("cavitation", "pressure instability"),

            ("valve sticking", "flow instability"),
            ("valve sticking", "pressure instability"),
            ("relief valve malfunction", "pressure instability"),

            ("cooling degradation", "temperature instability"),
            ("temperature instability", "viscosity change"),
            ("viscosity change", "pressure instability"),

            ("internal leakage", "pressure drop"),
            ("pressure drop", "pump stress"),
            ("bearing wear", "vibration increase"),
            ("vibration increase", "mechanical degradation"),
        ]

        for source, target in relationships:
            self.graph.add_edge(source, target)

    def build_chains(self, evidence_package, ranked_hypotheses, top_k=5):
        sensor_terms = self._sensor_terms(evidence_package)
        candidates = [
            h["candidate"]
            for h in ranked_hypotheses.get("hypotheses", [])
        ]

        chains = []

        for candidate in candidates:
            candidate_node = self._match_node(candidate)

            if candidate_node is None:
                continue

            for sensor_term in sensor_terms:
                sensor_node = self._match_node(sensor_term)

                if sensor_node is None:
                    continue

                paths = self._safe_paths(candidate_node, sensor_node)

                for path in paths:
                    chains.append({
                        "candidate": candidate,
                        "path": path,
                        "path_length": len(path),
                        "evidence_basis": {
                            "candidate_from_ranker": True,
                            "sensor_term": sensor_term,
                            "manual_evidence_count": len(
                                evidence_package.get("manual_evidence", [])
                            ),
                            "similar_events_count": len(
                                evidence_package.get("similar_sensor_events", [])
                            )
                        },
                        "certainty": "causal_hypothesis_requires_validation",
                        "hardcoded_final_answer": False
                    })

        chains = sorted(
            chains,
            key=lambda x: x["path_length"]
        )

        return chains[:top_k]

    def _sensor_terms(self, evidence_package):
        signature = evidence_package.get("sensor_signature", {})

        terms = []

        if "pressure_instability" in signature:
            terms.append("pressure instability")

        if "temperature_instability" in signature:
            terms.append("temperature instability")

        if "vibration_mean" in signature:
            terms.append("vibration increase")

        if "flow_1_mean" in signature or "flow_2_mean" in signature:
            terms.append("flow instability")

        return terms

    def _match_node(self, phrase):
        phrase = phrase.lower()

        for node in self.graph.nodes:
            if node in phrase or phrase in node:
                return node

        return None

    def _safe_paths(self, source, target):
        try:
            return list(nx.all_simple_paths(
                self.graph,
                source=source,
                target=target,
                cutoff=5
            ))
        except Exception:
            return []


if __name__ == "__main__":
    import pandas as pd

    from intelligence.evidence_fusion_engine import EvidenceFusionEngine
    from intelligence.hypothesis_ranker import HypothesisRanker

    df = pd.read_csv("data/processed/hydraulic_processed.csv")

    event = df.sort_values(
        "hydraulic_risk_score",
        ascending=False
    ).iloc[0]

    fusion = EvidenceFusionEngine()
    ranker = HypothesisRanker()
    causal = CausalChainEngine()

    evidence = fusion.build_evidence_package(
        event,
        query="hydraulic pressure instability vibration temperature flow"
    )

    ranked = ranker.rank(evidence)

    chains = causal.build_chains(
        evidence,
        ranked,
        top_k=10
    )

    print(json.dumps(chains, indent=2))