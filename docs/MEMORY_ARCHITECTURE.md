# INDUS-MEM Memory Architecture

## Goal

INDUS-MEM must not give hardcoded answers.

It must learn from:
- sensor anomalies
- similar historical events
- technician observations
- repair actions
- repair outcomes
- manuals
- knowledge graph relationships

## Memory Packet Schema

```json
{
  "packet_id": "MEM-0001",
  "created_at": "timestamp",
  "machine_id": "EXC-01",
  "site_id": "SITE-A",
  "component": "unknown_until_confirmed",
  "sensor_signature": {
    "avg_pressure": 0,
    "avg_temperature": 0,
    "pressure_instability": 0,
    "temperature_instability": 0,
    "vibration": 0,
    "flow": 0,
    "risk_score": 0,
    "health_score": 0
  },
  "retrieved_evidence": {
    "similar_events": [],
    "manual_chunks": [],
    "graph_paths": []
  },
  "technician_observation": "",
  "hypotheses": [],
  "repair_action": "",
  "repair_outcome": "pending",
  "confidence": 0.0,
  "validated": false,
  "edge_sync_ready": true
}