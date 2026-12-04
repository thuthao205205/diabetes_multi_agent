from agents.lifestyle_agent import LifestyleAgent
from utils.health_profile import HealthProfile


def test_lifestyle_agent_flags_risks_and_gives_recommendations():
    profile = HealthProfile(
        age=52,
        bmi=27.5,
        activity_level="low",
        smoking_history="current",
        family_history=True,
        HbA1c_level=6.5,
        blood_glucose_level=160,
    )
    agent = LifestyleAgent(rag_agent=None)
    res = agent.analyze(profile)

    assert res["status"] == "success"
    assert len(res["factors_to_watch"]) >= 4
    assert len(res["recommendations"]["physical_activity"]) >= 1
    assert len(res["recommendations"]["nutrition"]) >= 1
    assert len(res["recommendations"]["habits_and_monitoring"]) >= 1
