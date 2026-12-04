// 01_schema.cypher
// Quy uoc schema Knowledge Graph cho he thong ho tro thong tin tieu duong
// Node labels:
//   - Disease {name, description}
//   - Symptom {name, description}
//   - RiskFactor {name, description}
//   - Test {name, description}
//   - Treatment {name, description}
//   - MedicalSource {source_id, source_type, title, url, file_name, author, published_date, collected_at}
//   - Chunk {chunk_id, text, source_id, source_type, source_url, file_name, page_number, title, chunk_index}
//
// Relationship types:
//   - (Disease)-[:HAS_SYMPTOM {source_id, chunk_id}]->(Symptom)
//   - (Disease)-[:HAS_RISK_FACTOR {source_id, chunk_id}]->(RiskFactor)
//   - (Disease)-[:ASSESSED_BY {source_id, chunk_id}]->(Test)
//   - (Disease)-[:TREATED_BY {source_id, chunk_id}]->(Treatment)
//   - (MedicalSource)-[:HAS_CHUNK]->(Chunk)
//   - (Disease|Symptom|RiskFactor|Test|Treatment)-[:EXTRACTED_FROM]->(Chunk)
//   - (Disease|Symptom|RiskFactor|Test|Treatment)-[:SUPPORTED_BY]->(MedicalSource)
