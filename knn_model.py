from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from hu_preprocessing import signed_log_hu


FEATURE_COLUMNS = [f"hu_{index}" for index in range(1, 8)]
ID_COLUMN = "sample_id"
LABEL_COLUMN = "label"
K_NEIGHBORS = 5
CV_FOLDS = 5
RANDOM_STATE = 42



def load_dataset(data_path: Path, split_path: Path) -> pd.DataFrame:
    """Load raw Hu features and attach the predefined data splits."""
    dataset = pd.read_csv(data_path)
    split_data = pd.read_csv(split_path)

    required_data = [ID_COLUMN, LABEL_COLUMN] + FEATURE_COLUMNS
    missing_data = sorted(set(required_data) - set(dataset.columns))
    missing_split = sorted({ID_COLUMN, "split"} - set(split_data.columns))

    if missing_data:
        raise ValueError(f"Dataset is missing columns: {missing_data}")
    if missing_split:
        raise ValueError(f"Split file is missing columns: {missing_split}")
    if dataset[ID_COLUMN].duplicated().any():
        raise ValueError("sample_id must be unique in the feature dataset.")
    if split_data[ID_COLUMN].duplicated().any():
        raise ValueError("sample_id must be unique in the split file.")

    dataset = dataset.merge(
        split_data[[ID_COLUMN, "split"]],
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
    )

    if dataset["split"].isna().any():
        raise ValueError("Some samples do not have a split assignment.")
    if not set(dataset["split"].unique()).issubset({"train", "validation", "test"}):
        raise ValueError("Unknown split name found in split file.")

    dataset[FEATURE_COLUMNS] = dataset[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    feature_values = dataset[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(feature_values).all():
        raise ValueError("Hu features contain missing or non-finite values.")

    return dataset


def build_knn_model(k_neighbors: int = K_NEIGHBORS) -> Pipeline:
    """Create the Hu preprocessing and KNN classification pipeline."""
    return Pipeline(
        steps=[
            ("hu_log", FunctionTransformer(signed_log_hu, validate=False)),
            ("scaler", StandardScaler()),
            (
                "knn",
                KNeighborsClassifier(
                    n_neighbors=k_neighbors,
                    weights="distance",
                    metric="minkowski",
                    p=2,
                ),
            ),
        ]
    )


def calculate_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict:
    """Calculate accuracy, precision, recall, and F1 metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def save_evaluation(
    output_dir: Path,
    split_name: str,
    y_true: Sequence[str],
    y_pred: Sequence[str],
    class_labels: Sequence[str],
    sample_ids: Sequence[str] | None = None,
) -> dict:
    """Save aggregate metrics, per-class results, and confusion matrix."""
    metrics = calculate_metrics(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(class_labels),
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(
        output_dir / f"classification_report_{split_name}.csv",
        encoding="utf-8-sig",
    )

    matrix = confusion_matrix(y_true, y_pred, labels=list(class_labels))
    pd.DataFrame(
        matrix,
        index=[f"actual_{label}" for label in class_labels],
        columns=[f"predicted_{label}" for label in class_labels],
    ).to_csv(
        output_dir / f"confusion_matrix_{split_name}.csv",
        encoding="utf-8-sig",
    )

    if sample_ids is not None:
        pd.DataFrame(
            {
                ID_COLUMN: list(sample_ids),
                "true_label": list(y_true),
                "predicted_label": list(y_pred),
            }
        ).to_csv(
            output_dir / f"predictions_{split_name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    return metrics


def train_knn(
    data_path: Path,
    split_path: Path,
    output_dir: Path,
    k_neighbors: int = K_NEIGHBORS,
    cv_folds: int = CV_FOLDS,
) -> Pipeline:
    """Train KNN, evaluate train folds and test data, and save the fitted pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(data_path, split_path)

    train_data = dataset.loc[dataset["split"] == "train"].copy()
    test_data = dataset.loc[dataset["split"] == "test"].copy()
    validation_count = int((dataset["split"] == "validation").sum())

    if train_data.empty or test_data.empty:
        raise ValueError("Both train and test splits must contain samples.")

    X_train = train_data[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_train = train_data[LABEL_COLUMN].astype(str).to_numpy()
    X_test = test_data[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = test_data[LABEL_COLUMN].astype(str).to_numpy()
    class_labels = sorted(dataset[LABEL_COLUMN].astype(str).unique())

    smallest_class_count = int(train_data[LABEL_COLUMN].value_counts().min())
    if not 2 <= cv_folds <= smallest_class_count:
        raise ValueError(f"cv_folds must be between 2 and {smallest_class_count}.")
    if not 1 <= k_neighbors < len(train_data):
        raise ValueError("k must be positive and smaller than the training set.")

    cross_validation = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    cross_validation_model = build_knn_model(k_neighbors)
    train_predictions = cross_val_predict(
        cross_validation_model,
        X_train,
        y_train,
        cv=cross_validation,
    )

    train_metrics = save_evaluation(
        output_dir=output_dir,
        split_name="train_cv",
        y_true=y_train,
        y_pred=train_predictions,
        class_labels=class_labels,
        sample_ids=train_data[ID_COLUMN].astype(str).to_numpy(),
    )

    final_model = build_knn_model(k_neighbors)
    final_model.fit(X_train, y_train)
    test_predictions = final_model.predict(X_test)

    test_metrics = save_evaluation(
        output_dir=output_dir,
        split_name="test",
        y_true=y_test,
        y_pred=test_predictions,
        class_labels=class_labels,
        sample_ids=test_data[ID_COLUMN].astype(str).to_numpy(),
    )

    model_path = output_dir / "knn_model.joblib"
    joblib.dump(final_model, model_path)

    metrics_report = {
        "model": {
            "algorithm": "KNeighborsClassifier",
            "k_neighbors": k_neighbors,
            "distance_metric": "euclidean",
            "weights": "distance",
            "preprocessing": ["signed_log_hu", "StandardScaler"],
            "train_metric_method": f"{cv_folds}-fold stratified cross-validation",
        },
        "dataset": {
            "total_samples": int(len(dataset)),
            "train_samples": int(len(train_data)),
            "test_samples": int(len(test_data)),
            "validation_samples_not_used": validation_count,
            "feature_columns": FEATURE_COLUMNS,
            "class_labels": class_labels,
        },
        "train_cross_validation": train_metrics,
        "test": test_metrics,
        "saved_model": str(model_path),
        "note": (
            "Train metrics are out-of-fold cross-validation scores. The validation split "
            "is retained but not used in this initial train/test evaluation."
        ),
    }
    (output_dir / "evaluation_metrics.json").write_text(
        json.dumps(metrics_report, indent=2),
        encoding="utf-8",
    )

    print("\nTRAIN METRICS (5-FOLD CROSS-VALIDATION)")
    for metric_name, value in train_metrics.items():
        print(f"{metric_name:>20}: {value:.4f}")

    print("\nTEST METRICS (HELD-OUT TEST SPLIT)")
    for metric_name, value in test_metrics.items():
        print(f"{metric_name:>20}: {value:.4f}")

    print("\nDATASET")
    print(f"{'total_samples':>20}: {len(dataset)}")
    print(f"{'train_samples':>20}: {len(train_data)}")
    print(f"{'test_samples':>20}: {len(test_data)}")
    print(f"{'validation_unused':>20}: {validation_count}")
    print(f"\nModel and reports saved to: {output_dir.resolve()}")

    return final_model


def load_knn_model(model_path: Path) -> Pipeline:
    """Load the previously trained KNN pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return joblib.load(model_path)


def predict_shape(
    shape_id: str | int,
    hu_moments: Sequence[float],
    model: Pipeline,
) -> dict:
    """Predict one shape from its ID and seven raw Hu moments."""
    hu_values = np.asarray(hu_moments, dtype=np.float64)
    if hu_values.shape != (7,):
        raise ValueError(f"Expected seven Hu moments, received shape {hu_values.shape}.")
    if not np.isfinite(hu_values).all():
        raise ValueError("Hu moments must contain only finite numeric values.")

    predicted_label = str(model.predict(hu_values.reshape(1, -1))[0])
    return {
        "shape_id": shape_id,
        "predicted_label": predicted_label,
    }


def predict_shapes(
    hu_features: list[dict],
    model: Pipeline,
) -> list[dict]:
    """Predict labels for all shapes received from the Hu feature extractor."""
    predictions = []
    for shape in hu_features:
        if "shape_id" not in shape or "hu_moments" not in shape:
            raise ValueError("Each item must contain shape_id and hu_moments.")
        predictions.append(
            predict_shape(
                shape_id=shape["shape_id"],
                hu_moments=shape["hu_moments"],
                model=model,
            )
        )
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a KNN model using seven Hu moments."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "shape_features.csv",
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "dataset_split.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
    )
    parser.add_argument("--k", type=int, default=K_NEIGHBORS)
    parser.add_argument("--cv-folds", type=int, default=CV_FOLDS)
    args = parser.parse_args()

    train_knn(
        data_path=args.data,
        split_path=args.split,
        output_dir=args.output,
        k_neighbors=args.k,
        cv_folds=args.cv_folds,
    )


if __name__ == "__main__":
    main()
