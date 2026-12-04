from knowledge_graph.entity_extractor import _deduplicate_graph_data


def test_deduplicate_graph_data_merges_sources():
    entities = [
        {"name": "Đái tháo đường típ 2", "label": "Disease", "description": "Bệnh mạn tính", "chunk_id": "c1", "source_id": "s1"},
        {"name": "Đái tháo đường típ 2", "label": "Disease", "description": "", "chunk_id": "c2", "source_id": "s2"},
        {"name": "Invalid", "label": "UnknownLabel", "description": "", "chunk_id": "c1", "source_id": "s1"},
    ]
    rels = [
        {
            "source_name": "Đái tháo đường típ 2",
            "source_label": "Disease",
            "relation": "HAS_SYMPTOM",
            "target_name": "Khát nhiều",
            "target_label": "Symptom",
            "chunk_id": "c1",
            "source_id": "s1",
        }
    ]
    result = _deduplicate_graph_data(entities, rels)
    assert len(result["entities"]) == 1
    assert result["entities"][0]["source_ids"] == ["s1", "s2"]
    assert len(result["relationships"]) == 1
