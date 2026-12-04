from typing import Any

from knowledge_graph.neo4j_connection import Neo4jConnection
from utils.logger import get_logger

logger = get_logger(__name__)


def query_graph_for_keywords(keywords: list[str], limit: int = 15) -> list[dict[str, Any]]:
    """Find matching medical entities and their connected facts with source provenance."""
    cleaned = [kw.strip().lower() for kw in keywords if kw and kw.strip()]
    if not cleaned:
        return []

    cypher = """
    MATCH (e)
    WHERE (e:Disease OR e:Symptom OR e:RiskFactor OR e:Test OR e:Treatment)
      AND any(kw IN $keywords WHERE toLower(e.name) CONTAINS kw OR toLower(coalesce(e.description, '')) CONTAINS kw)
    OPTIONAL MATCH (e)-[r:HAS_SYMPTOM|HAS_RISK_FACTOR|ASSESSED_BY|TREATED_BY]-(other)
    OPTIONAL MATCH (e)-[:SUPPORTED_BY]->(m:MedicalSource)
    RETURN labels(e)[0] AS entity_label,
           e.name AS entity_name,
           e.description AS description,
           type(r) AS relation,
           labels(other)[0] AS related_label,
           other.name AS related_name,
           collect(DISTINCT {
               source_id: m.source_id,
               source_type: m.source_type,
               title: m.title,
               url: m.url,
               file_name: m.file_name
           }) AS sources
    LIMIT $limit
    """
    try:
        with Neo4jConnection() as conn:
            return conn.execute_query(cypher, {"keywords": cleaned, "limit": limit})
    except Exception as exc:
        logger.warning("Neo4j query failed, returning empty graph context: %s", exc)
        return []


def get_graph_statistics() -> dict[str, Any]:
    """Return node and relationship counts from Neo4j."""
    with Neo4jConnection() as conn:
        nodes = conn.execute_query(
            "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS count ORDER BY count DESC"
        )
        rels = conn.execute_query(
            "MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS count ORDER BY count DESC"
        )
    return {"nodes": nodes, "relationships": rels}
