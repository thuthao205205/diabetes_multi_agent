import os
from pathlib import Path
from typing import Any

os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parent.parent / ".keras_cache"))

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from config.config import MODELS_DIR, TRAINING_DATA_PATH
from deep_learning.evaluate import evaluate_predictions, find_optimal_threshold
from deep_learning.preprocess import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, prepare_splits
from utils.helpers import save_json, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)


def build_mlp_model(input_dim: int) -> tf.keras.Model:
    """Create a tabular MLP binary classifier with regularization."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def train_and_save_model(
    csv_path: Path = TRAINING_DATA_PATH,
    models_dir: Path = MODELS_DIR,
    epochs: int = 25,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Run preprocessing, train MLP with class weights, evaluate on test set, and save artifacts."""
    tf.keras.utils.set_random_seed(42)

    preprocessor_path = models_dir / "preprocessor.pkl"
    model_path = models_dir / "diabetes_model.keras"
    metadata_path = models_dir / "model_metadata.json"

    splits = prepare_splits(csv_path=csv_path, preprocessor_path=preprocessor_path)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]

    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}

    model = build_mlp_model(X_train.shape[1])
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=5,
        restore_best_weights=True,
    )

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=2,
    )

    val_probs = model.predict(X_val, batch_size=1024, verbose=0).ravel()
    optimal_threshold = find_optimal_threshold(y_val, val_probs)

    test_probs = model.predict(X_test, batch_size=1024, verbose=0).ravel()
    test_metrics_default = evaluate_predictions(y_test, test_probs, threshold=0.5)
    test_metrics_optimal = evaluate_predictions(y_test, test_probs, threshold=optimal_threshold)

    models_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    metadata = {
        "model_version": "v1",
        "trained_at": utc_now_iso(),
        "dataset": csv_path.name,
        "features": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categories": splits["categories"],
        "class_weight": class_weight,
        "recommended_threshold": optimal_threshold,
        "test_metrics_at_0_5": test_metrics_default,
        "test_metrics_at_recommended": test_metrics_optimal,
        "limitations": [
            "Mô hình được huấn luyện trên dữ liệu bảng thống kê, chỉ mang tính hỗ trợ ước tính nguy cơ.",
            "Không thay thế chẩn đoán lâm sàng, xét nghiệm chuyên sâu hoặc tư vấn của bác sĩ.",
        ],
    }
    save_json(metadata, metadata_path)
    logger.info("Saved model to %s | Test ROC-AUC=%.4f | F1@%.2f=%.4f",
                model_path,
                test_metrics_optimal["roc_auc"],
                optimal_threshold,
                test_metrics_optimal["f1_score"])
    return metadata


if __name__ == "__main__":
    print(train_and_save_model())
