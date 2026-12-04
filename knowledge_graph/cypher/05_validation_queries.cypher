// 05_validation_queries.cypher
// Dem so node theo label
MATCH (n)
RETURN labels(n) AS labels, count(n) AS total
ORDER BY total DESC;

// Dem so relationship theo loai
MATCH ()-[r]->()
RETURN type(r) AS rel_type, count(r) AS total
ORDER BY total DESC;

// Kiem tra truy nguoc nguon tu thuc the
MATCH (d:Disease)-[r]->(e)-[:SUPPORTED_BY]->(m:MedicalSource)
RETURN d.name AS disease, type(r) AS relation, e.name AS entity, m.source_id AS source_id, m.title AS title
LIMIT 50;
