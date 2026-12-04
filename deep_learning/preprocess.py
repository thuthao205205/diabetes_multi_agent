from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.config import MODELS_DIR, TRAINING_DATA_PATH
from utils.logger import get_logger

logger = get_logger(__name__)

NUMERIC_FEATURES = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
]
CATEGORICAL_FEATURES = ["gender", "smoking_history"]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "diabetes"


def load_and_validate_dataset(csv_path: Path = TRAINING_DATA_PATH) -> pd.DataFrame:
    """Load the training CSV and verify required columns exist."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    expected = set(ALL_FEATURES + [TARGET_COLUMN])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    df = df.dropna(subset=ALL_FEATURES + [TARGET_COLUMN]).copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    return df


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer for numeric scaling and categorical one-hot encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def prepare_splits(
    csv_path: Path = TRAINING_DATA_PATH,
    preprocessor_path: Path = MODELS_DIR / "preprocessor.pkl",
    random_state: int = 42,
) -> dict[str, Any]:
    """Split dataset into train/val/test, fit preprocessor on train only, and save it."""
    df = load_and_validate_dataset(csv_path)
    X = df[ALL_FEATURES]
    y = df[TARGET_COLUMN].to_numpy()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train).astype(np.float32)
    X_val_proc = preprocessor.transform(X_val).astype(np.float32)
    X_test_proc = preprocessor.transform(X_test).astype(np.float32)

    preprocessor_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, preprocessor_path)

    categories = {
        col: sorted(df[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
    }

    logger.info(
        "Prepared splits: train=%d, val=%d, test=%d, features_out=%d",
        len(X_train),
        len(X_val),
        len(X_test),
        X_train_proc.shape[1],
    )
    return {
        "X_train": X_train_proc,
        "y_train": y_train,
        "X_val": X_val_proc,
        "y_val": y_val,
        "X_test": X_test_proc,
        "y_test": y_test,
        "categories": categories,
        "preprocessor_path": str(preprocessor_path),
    }
