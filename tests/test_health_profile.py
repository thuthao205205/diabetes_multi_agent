from pathlib import Path

from utils.health_profile import HealthProfile
from utils.history_db import HistoryDB


def test_health_profile_computes_bmi_and_systolic_bp():
    profile = HealthProfile(
        gender="Male",
        age=50,
        height_cm=170,
        weight_kg=75,
        systolic_bp=145,
        HbA1c_level=6.4,
        blood_glucose_level=150,
    )
    assert profile.bmi == 25.95
    assert profile.hypertension == 1

    features = profile.to_model_features()
    assert set(features.keys()) == {
        "gender", "age", "hypertension", "heart_disease",
        "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level",
    }
    assert features["bmi"] == 25.95
    assert features["hypertension"] == 1


def test_history_db_roundtrip(tmp_path: Path):
    db = HistoryDB(db_path=tmp_path / "test_history.db")
    profile = HealthProfile(profile_id="user1", age=42, bmi=23.5)
    db.save_health_profile(profile)

    loaded = db.get_health_profile("user1")
    assert loaded is not None
    assert loaded.age == 42
    assert loaded.bmi == 23.5

    db.save_prediction(profile.to_model_features(), {"prediction": 0, "probability": 0.12, "model_version": "v1"}, "user1")
    preds = db.get_prediction_history("user1")
    assert len(preds) == 1
    assert preds[0]["result"]["probability"] == 0.12

    db.save_chat_message("sess1", "user", "Xin chào")
    msgs = db.get_chat_history("sess1")
    assert len(msgs) == 1
    assert msgs[0]["content"] == "Xin chào"

    sessions = db.list_chat_sessions()
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == "sess1"
    assert sessions[0]["message_count"] == 1

    db.delete_prediction(preds[0]["id"])
    assert db.get_prediction_history("user1") == []
