// 02_constraints_indexes.cypher
CREATE CONSTRAINT disease_name_unique IF NOT EXISTS
FOR (d:Disease) REQUIRE d.name IS UNIQUE;

CREATE CONSTRAINT symptom_name_unique IF NOT EXISTS
FOR (s:Symptom) REQUIRE s.name IS UNIQUE;

CREATE CONSTRAINT risk_factor_name_unique IF NOT EXISTS
FOR (r:RiskFactor) REQUIRE r.name IS UNIQUE;

CREATE CONSTRAINT test_name_unique IF NOT EXISTS
FOR (t:Test) REQUIRE t.name IS UNIQUE;

CREATE CONSTRAINT treatment_name_unique IF NOT EXISTS
FOR (tr:Treatment) REQUIRE tr.name IS UNIQUE;

CREATE CONSTRAINT medical_source_id_unique IF NOT EXISTS
FOR (m:MedicalSource) REQUIRE m.source_id IS UNIQUE;

CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS
FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE;
