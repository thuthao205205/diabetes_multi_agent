from pathlib import Path
from typing import Any

from config.config import PROCESSED_DIR
from knowledge_graph.neo4j_connection import Neo4jConnection
from utils.helpers import save_json


def export_graph_snapshot(output_path: Path = PROCESSED_DIR / "neo4j_snapshot.json") -> dict[str, Any]:
    """Export entities, relationships, and sources currently stored in Neo4j."""
    with Neo4jConnection() as conn:
        entities = conn.execute_query(
            """
            MATCH (e)
            WHERE e:Disease OR e:Symptom OR e:RiskFactor OR e:Test OR e:Treatment
            OPTIONAL MATCH (e)-[:SUPPORTED_BY]->(m:MedicalSource)
            RETURN labels(e)[0] AS label, e.name AS name, e.description AS description,
                   collect(DISTINCT m.source_id) AS source_ids
            ORDER BY label, name
            """
        )
        relationships = conn.execute_query(
            """
            MATCH (a)-[r:HAS_SYMPTOM|HAS_RISK_FACTOR|ASSESSED_BY|TREATED_BY]->(b)
            RETURN labels(a)[0] AS source_label, a.name AS source_name,
                   type(r) AS relation,
                   labels(b)[0] AS target_label, b.name AS target_name,
                   r.source_ids AS source_ids
            """
        )

    snapshot = {"entities": entities, "relationships": relationships}
    save_json(snapshot, output_path)
    return snapshot


if __name__ == "__main__":
    snap = export_graph_snapshot()
    print(f"Exported {len(snap['entities'])} entities and {len(snap['relationships'])} relationships.")
