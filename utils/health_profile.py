from typing import Literal

from pydantic import BaseModel, Field, model_validator

from utils.helpers import utc_now_iso


class HealthProfile(BaseModel):
    """Centralized, validated health profile shared across UI and Multi-Agent system."""

    profile_id: str = "default"
    display_name: str = "Người dùng"
    gender: Literal["Female", "Male", "Other"] = "Female"
    age: float = Field(default=45.0, gt=0, le=120)
    height_cm: float | None = Field(default=None, ge=50.0, le=250.0)
    weight_kg: float | None = Field(default=None, ge=15.0, le=300.0)
    bmi: float = Field(default=24.0, ge=10.0, le=100.0)
    blood_glucose_level: int = Field(default=120, ge=30, le=600)
    HbA1c_level: float = Field(default=5.7, ge=2.0, le=20.0)
    systolic_bp: int | None = Field(default=None, ge=60, le=260)
    hypertension: Literal[0, 1] = 0
    heart_disease: Literal[0, 1] = 0
    smoking_history: Literal[
        "never", "No Info", "former", "current", "ever", "not current"
    ] = "never"
    family_history: bool = False
    activity_level: Literal["low", "moderate", "high"] = "moderate"
    updated_at: str = Field(default_factory=utc_now_iso)

    @model_validator(mode="after")
    def _compute_derived_fields(self) -> "HealthProfile":
        if self.height_cm is not None and self.weight_kg is not None:
            height_m = self.height_cm / 100.0
            computed_bmi = round(self.weight_kg / (height_m * height_m), 2)
            if not (10.0 <= computed_bmi <= 100.0):
                raise ValueError(
                    f"Chỉ số BMI tính được ({computed_bmi}) nằm ngoài phạm vi hợp lệ (10 - 100)."
                )
            self.bmi = computed_bmi

        if self.systolic_bp is not None and self.systolic_bp >= 140:
            self.hypertension = 1

        return self

    def to_model_features(self) -> dict[str, object]:
        """Return the exact 8 features required by the trained Deep Learning model."""
        return {
            "gender": self.gender,
            "age": float(self.age),
            "hypertension": int(self.hypertension),
            "heart_disease": int(self.heart_disease),
            "smoking_history": self.smoking_history,
            "bmi": float(self.bmi),
            "HbA1c_level": float(self.HbA1c_level),
            "blood_glucose_level": int(self.blood_glucose_level),
        }

    def to_lifestyle_context(self) -> dict[str, object]:
        """Return health & lifestyle fields for LifestyleAgent analysis."""
        return {
            "age": float(self.age),
            "bmi": float(self.bmi),
            "height_cm": self.height_cm,
            "weight_kg": self.weight_kg,
            "blood_glucose_level": int(self.blood_glucose_level),
            "HbA1c_level": float(self.HbA1c_level),
            "systolic_bp": self.systolic_bp,
            "hypertension": int(self.hypertension),
            "heart_disease": int(self.heart_disease),
            "smoking_history": self.smoking_history,
            "family_history": bool(self.family_history),
            "activity_level": self.activity_level,
        }
