from pathlib import Path
from typing import Any

from config.config import CYPHER_DIR, PROCESSED_DIR
from knowledge_graph.entity_extractor import VALID_LABELS, VALID_REL_TYPES
from knowledge_graph.neo4j_connection import Neo4jConnection
from utils.helpers import load_json
from utils.logger import get_logger

logger = get_logger(__name__)


def _cypher_str(val: Any) -> str:
    if val is None:
        return "null"
    escaped = str(val).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _apply_constraints(conn: Neo4jConnection, cypher_dir: Path = CYPHER_DIR) -> None:
    constraints_file = cypher_dir / "02_constraints_indexes.cypher"
    if not constraints_file.exists():
        return
    raw = constraints_file.read_text(encoding="utf-8")
    statements = [s.strip() for s in raw.split(";") if s.strip() and not s.strip().startswith("//")]
    for stmt in statements:
        conn.execute_query(stmt)
    logger.info("Applied %d Neo4j constraints/indexes.", len(statements))


def generate_cypher_scripts(
    documents: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    graph_data: dict[str, Any],
    cypher_dir: Path = CYPHER_DIR,
) -> dict[str, str]:
    """Generate .cypher script files for nodes, relationships, and full graph."""
    cypher_dir.mkdir(parents=True, exist_ok=True)
    node_lines: list[str] = ["// 03_create_nodes.cypher (auto-generated)"]
    rel_lines: list[str] = ["// 04_create_relationships.cypher (auto-generated)"]

    for doc in documents:
        if doc.get("status") != "success":
            continue
        node_lines.append(
            f"MERGE (m:MedicalSource {{source_id: {_cypher_str(doc['source_id'])}}}) "
            f"SET m.source_type = {_cypher_str(doc.get('source_type'))}, "
            f"m.title = {_cypher_str(doc.get('title'))}, "
            f"m.url = {_cypher_str(doc.get('url'))}, "
            f"m.file_name = {_cypher_str(doc.get('file_name'))}, "
            f"m.author = {_cypher_str(doc.get('author'))}, "
            f"m.published_date = {_cypher_str(doc.get('published_date'))}, "
            f"m.collected_at = {_cypher_str(doc.get('collected_at'))};"
        )

    for chk in chunks:
        node_lines.append(
            f"MERGE (c:Chunk {{chunk_id: {_cypher_str(chk['chunk_id'])}}}) "
            f"SET c.source_id = {_cypher_str(chk.get('source_id'))}, "
            f"c.source_type = {_cypher_str(chk.get('source_type'))}, "
            f"c.source_url = {_cypher_str(chk.get('source_url'))}, "
            f"c.file_name = {_cypher_str(chk.get('file_name'))}, "
            f"c.title = {_cypher_str(chk.get('title'))}, "
            f"c.page_number = {chk['page_number'] if chk.get('page_number') is not None else 'null'}, "
            f"c.chunk_index = {chk.get('chunk_index', 0)}, "
            f"c.text = {_cypher_str(chk.get('text'))};"
        )
        rel_lines.append(
            f"MATCH (m:MedicalSource {{source_id: {_cypher_str(chk['source_id'])}}}), "
            f"(c:Chunk {{chunk_id: {_cypher_str(chk['chunk_id'])}}}) "
            f"MERGE (m)-[:HAS_CHUNK]->(c);"
        )

    for ent in graph_data.get("entities", []):
        label = ent["label"]
        if label not in VALID_LABELS:
            continue
        node_lines.append(
            f"MERGE (e:{label} {{name: {_cypher_str(ent['name'])}}}) "
            f"SET e.description = {_cypher_str(ent.get('description', ''))};"
        )
        for src_id in ent.get("source_ids", []):
            rel_lines.append(
                f"MATCH (e:{label} {{name: {_cypher_str(ent['name'])}}}), "
                f"(m:MedicalSource {{source_id: {_cypher_str(src_id)}}}) "
                f"MERGE (e)-[:SUPPORTED_BY]->(m);"
            )
        for chk_id in ent.get("chunk_ids", []):
            rel_lines.append(
                f"MATCH (e:{label} {{name: {_cypher_str(ent['name'])}}}), "
                f"(c:Chunk {{chunk_id: {_cypher_str(chk_id)}}}) "
                f"MERGE (e)-[:EXTRACTED_FROM]->(c);"
            )

    for rel in graph_data.get("relationships", []):
        s_lbl = rel["source_label"]
        t_lbl = rel["target_label"]
        r_type = rel["relation"]
        if s_lbl not in VALID_LABELS or t_lbl not in VALID_LABELS or r_type not in VALID_REL_TYPES:
            continue
        rel_lines.append(
            f"MATCH (a:{s_lbl} {{name: {_cypher_str(rel['source_name'])}}}), "
            f"(b:{t_lbl} {{name: {_cypher_str(rel['target_name'])}}}) "
            f"MERGE (a)-[r:{r_type}]->(b) "
            f"SET r.source_ids = [{', '.join(_cypher_str(s) for s in rel.get('source_ids', []))}];"
        )

    nodes_path = cypher_dir / "03_create_nodes.cypher"
    rels_path = cypher_dir / "04_create_relationships.cypher"
    full_path = cypher_dir / "diabetes_knowledge_graph.cypher"

    nodes_path.write_text("\n".join(node_lines) + "\n", encoding="utf-8")
    rels_path.write_text("\n".join(rel_lines) + "\n", encoding="utf-8")

    constraints_text = ""
    constraints_file = cypher_dir / "02_constraints_indexes.cypher"
    if constraints_file.exists():
        constraints_text = constraints_file.read_text(encoding="utf-8")

    full_path.write_text(
        "\n\n".join([constraints_text.strip(), "\n".join(node_lines), "\n".join(rel_lines)]) + "\n",
        encoding="utf-8",
    )
    logger.info("Generated Cypher scripts in %s", cypher_dir)
    return {
        "nodes_cypher": str(nodes_path),
        "relationships_cypher": str(rels_path),
        "full_cypher": str(full_path),
    }


def build_knowledge_graph(
    processed_dir: Path = PROCESSED_DIR,
    cypher_dir: Path = CYPHER_DIR,
) -> dict[str, Any]:
    """Load processed documents, chunks, and graph_data into Neo4j and generate Cypher scripts."""
    documents = load_json(processed_dir / "documents.json")
    chunks = load_json(processed_dir / "chunks.json")
    graph_data = load_json(processed_dir / "graph_data.json")

    script_paths = generate_cypher_scripts(documents, chunks, graph_data, cypher_dir=cypher_dir)

    with Neo4jConnection() as conn:
        _apply_constraints(conn, cypher_dir=cypher_dir)

        valid_docs = [d for d in documents if d.get("status") == "success"]
        if valid_docs:
            conn.execute_query(
                """
                UNWIND $docs AS doc
                MERGE (m:MedicalSource {source_id: doc.source_id})
                SET m.source_type = doc.source_type,
                    m.title = doc.title,
                    m.url = doc.url,
                    m.file_name = doc.file_name,
                    m.author = doc.author,
                    m.published_date = doc.published_date,
                    m.collected_at = doc.collected_at
                """,
                {"docs": valid_docs},
            )

        if chunks:
            conn.execute_query(
                """
                UNWIND $chunks AS chk
                MERGE (c:Chunk {chunk_id: chk.chunk_id})
                SET c.source_id = chk.source_id,
                    c.source_type = chk.source_type,
                    c.source_url = chk.source_url,
                    c.file_name = chk.file_name,
                    c.title = chk.title,
                    c.page_number = chk.page_number,
                    c.chunk_index = chk.chunk_index,
                    c.text = chk.text
                WITH c, chk
                MATCH (m:MedicalSource {source_id: chk.source_id})
                MERGE (m)-[:HAS_CHUNK]->(c)
                """,
                {"chunks": chunks},
            )

        entities = graph_data.get("entities", [])
        for label in VALID_LABELS:
            label_entities = [e for e in entities if e.get("label") == label]
            if not label_entities:
                continue
            conn.execute_query(
                f"""
                UNWIND $items AS item
                MERGE (e:{label} {{name: item.name}})
                SET e.description = CASE
                    WHEN item.description IS NOT NULL AND item.description <> '' THEN item.description
                    ELSE coalesce(e.description, '')
                END
                WITH e, item
                UNWIND item.source_ids AS sid
                MATCH (m:MedicalSource {{source_id: sid}})
                MERGE (e)-[:SUPPORTED_BY]->(m)
                """,
                {"items": label_entities},
            )
            conn.execute_query(
                f"""
                UNWIND $items AS item
                MATCH (e:{label} {{name: item.name}})
                UNWIND item.chunk_ids AS cid
                MATCH (c:Chunk {{chunk_id: cid}})
                MERGE (e)-[:EXTRACTED_FROM]->(c)
                """,
                {"items": label_entities},
            )

        relationships = graph_data.get("relationships", [])
        for rel_type in VALID_REL_TYPES:
            for s_lbl in VALID_LABELS:
                for t_lbl in VALID_LABELS:
                    subset = [
                        r
                        for r in relationships
                        if r.get("relation") == rel_type
                        and r.get("source_label") == s_lbl
                        and r.get("target_label") == t_lbl
                    ]
                    if not subset:
                        continue
                    conn.execute_query(
                        f"""
                        UNWIND $rels AS rel
                        MATCH (a:{s_lbl} {{name: rel.source_name}})
                        MATCH (b:{t_lbl} {{name: rel.target_name}})
                        MERGE (a)-[r:{rel_type}]->(b)
                        SET r.source_ids = rel.source_ids,
                            r.chunk_ids = rel.chunk_ids
                        """,
                        {"rels": subset},
                    )

        counts = conn.execute_query(
            "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS total ORDER BY total DESC"
        )
        rel_counts = conn.execute_query(
            "MATCH ()-[r]->() RETURN type(r) AS relation, count(r) AS total ORDER BY total DESC"
        )

    summary = {
        "node_counts": counts,
        "relationship_counts": rel_counts,
        "cypher_scripts": script_paths,
    }
    logger.info("Knowledge Graph build complete: %s", summary)
    return summary


if __name__ == "__main__":
    print(build_knowledge_graph())
