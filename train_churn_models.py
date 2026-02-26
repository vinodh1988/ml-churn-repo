from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
TARGET_COLUMN = "churn_flag"
DROP_COLUMNS = ["customer_id", "signup_date"]


def prepare_features(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = dataframe.copy()
    y = df[TARGET_COLUMN].astype(int)
    X = df.drop(columns=[TARGET_COLUMN] + [c for c in DROP_COLUMNS if c in df.columns])
    return X, y


def get_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )

    return preprocessor, numeric_cols, categorical_cols


def build_models() -> dict[str, object]:
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(
            n_estimators=350,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    preprocessor: ColumnTransformer,
    out_dir: Path,
) -> tuple[dict[str, Pipeline], pd.DataFrame, str]:
    models = build_models()
    trained_pipelines: dict[str, Pipeline] = {}
    metric_rows: list[dict[str, float | str]] = []

    plt.figure(figsize=(8, 6))

    for model_name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "model": model_name,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob),
        }
        metric_rows.append(metrics)

        RocCurveDisplay.from_predictions(y_test, y_prob, name=model_name)
        trained_pipelines[model_name] = pipeline

    plt.title("ROC Curve Comparison")
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curve_comparison.png", dpi=150)
    plt.close()

    metrics_df = pd.DataFrame(metric_rows).sort_values(by="roc_auc", ascending=False).reset_index(drop=True)
    best_model_name = metrics_df.iloc[0]["model"]

    return trained_pipelines, metrics_df, best_model_name


def make_feature_schema(X: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]) -> dict[str, dict]:
    schema: dict[str, dict] = {}

    for col in numeric_cols:
        series = pd.to_numeric(X[col], errors="coerce")
        schema[col] = {
            "type": "number",
            "default": float(series.median()),
            "min": float(series.min()),
            "max": float(series.max()),
        }

    for col in categorical_cols:
        values = X[col].dropna().astype(str)
        counts = values.value_counts()
        schema[col] = {
            "type": "category",
            "default": str(counts.index[0]) if not counts.empty else "",
            "options": sorted(values.unique().tolist()),
        }

    return schema


def extract_feature_importance(best_pipeline: Pipeline, out_dir: Path) -> None:
    model = best_pipeline.named_steps["model"]
    preprocess = best_pipeline.named_steps["preprocess"]

    if not hasattr(preprocess, "get_feature_names_out"):
        return

    feature_names = preprocess.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return

    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    importance_df = importance_df.sort_values("importance", ascending=False).head(20)

    plt.figure(figsize=(10, 7))
    plt.barh(importance_df["feature"][::-1], importance_df["importance"][::-1])
    plt.title("Top 20 Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(out_dir / "feature_importance_top20.png", dpi=150)
    plt.close()


def create_analysis_report(df: pd.DataFrame, y: pd.Series, metrics_df: pd.DataFrame, out_dir: Path) -> None:
    report = {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "churn_rate": float(y.mean()),
        "missing_values": df.isna().sum().to_dict(),
        "class_distribution": {
            "non_churn": int((y == 0).sum()),
            "churn": int((y == 1).sum()),
        },
        "model_metrics": metrics_df.to_dict(orient="records"),
        "concepts_covered": [
            "binary classification",
            "stratified train-test split",
            "numeric and categorical preprocessing",
            "one-hot encoding",
            "model comparison",
            "ROC AUC analysis",
            "precision-recall tradeoff",
            "confusion matrix",
            "artifact packaging for deployment",
        ],
    }

    with (out_dir / "analysis_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def main() -> None:
    project_root = Path(__file__).resolve().parent
    artifacts_dir = project_root / "artifacts"
    visuals_dir = artifacts_dir / "visuals"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(project_root / "realistic_churn_100k.csv")
    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    preprocessor, numeric_cols, categorical_cols = get_preprocessor(X)
    trained_pipelines, metrics_df, best_model_name = evaluate_models(
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
        visuals_dir,
    )

    best_pipeline = trained_pipelines[best_model_name]
    y_pred_best = best_pipeline.predict(X_test)
    y_prob_best = best_pipeline.predict_proba(X_test)[:, 1]

    metrics_df.to_csv(artifacts_dir / "model_metrics.csv", index=False)

    class_report = classification_report(y_test, y_pred_best, output_dict=True)
    with (artifacts_dir / "best_model_classification_report.json").open("w", encoding="utf-8") as f:
        json.dump(class_report, f, indent=2)

    plt.figure(figsize=(6, 4))
    class_counts = y.value_counts().sort_index()
    plt.bar(["Non-Churn", "Churn"], [class_counts.get(0, 0), class_counts.get(1, 0)])
    plt.title("Class Distribution")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(visuals_dir / "class_distribution.png", dpi=150)
    plt.close()

    cm_display = ConfusionMatrixDisplay.from_predictions(y_test, y_pred_best, display_labels=["Non-Churn", "Churn"])
    cm_display.ax_.set_title(f"Confusion Matrix - {best_model_name}")
    plt.tight_layout()
    plt.savefig(visuals_dir / "best_model_confusion_matrix.png", dpi=150)
    plt.close()

    pr_display = PrecisionRecallDisplay.from_predictions(y_test, y_prob_best)
    pr_display.ax_.set_title(f"Precision-Recall Curve - {best_model_name}")
    plt.tight_layout()
    plt.savefig(visuals_dir / "best_model_precision_recall.png", dpi=150)
    plt.close()

    corr_df = X[numeric_cols].corr(numeric_only=True)
    plt.figure(figsize=(10, 8))
    plt.imshow(corr_df, cmap="coolwarm", aspect="auto")
    plt.xticks(range(len(corr_df.columns)), corr_df.columns, rotation=90)
    plt.yticks(range(len(corr_df.index)), corr_df.index)
    plt.colorbar(label="Correlation")
    plt.title("Numeric Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(visuals_dir / "numeric_correlation_heatmap.png", dpi=150)
    plt.close()

    extract_feature_importance(best_pipeline, visuals_dir)

    feature_schema = make_feature_schema(X, numeric_cols, categorical_cols)
    model_metadata = {
        "target_column": TARGET_COLUMN,
        "drop_columns": DROP_COLUMNS,
        "feature_columns": X.columns.tolist(),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "feature_schema": feature_schema,
        "best_model": best_model_name,
        "best_model_roc_auc": float(metrics_df.iloc[0]["roc_auc"]),
    }

    with (artifacts_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(model_metadata, f, indent=2)

    sample_payload = X.iloc[0].to_dict()
    with (artifacts_dir / "sample_request.json").open("w", encoding="utf-8") as f:
        json.dump(sample_payload, f, indent=2)

    joblib.dump(best_pipeline, artifacts_dir / "churn_model.joblib")
    create_analysis_report(df, y, metrics_df, artifacts_dir)

    print("Training complete")
    print(f"Best model: {best_model_name}")
    print(f"Best ROC AUC: {metrics_df.iloc[0]['roc_auc']:.4f}")
    print(f"Artifacts saved in: {artifacts_dir}")


if __name__ == "__main__":
    main()
