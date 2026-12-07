from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    mean_squared_error,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
LOCAL_DATA = DATA_DIR / "titanic_selected.csv"
FEATURES = ["pclass", "sex", "age", "fare"]
TARGET = "survived"


def load_titanic(input_csv=None, refresh=False):
    """Load Titanic data, select the five guide columns, clean and encode sex.

    Default source is Seaborn's public titanic example dataset. The selected,
    cleaned data is cached locally after the first successful download.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if input_csv:
        source_path = Path(input_csv).expanduser()
        if not source_path.exists():
            raise FileNotFoundError(f"CSV file not found: {source_path}")
        raw = pd.read_csv(source_path)
    elif LOCAL_DATA.exists() and not refresh:
        raw = pd.read_csv(LOCAL_DATA)
    else:
        try:
            raw = sns.load_dataset("titanic")
        except Exception as exc:
            raise RuntimeError(
                "Could not retrieve Seaborn's Titanic dataset. Connect to the internet "
                "for the first run, then run again. The cleaned dataset will be saved "
                f"locally at {LOCAL_DATA}. You can also pass your own CSV with --input."
            ) from exc

    required = [TARGET, "pclass", "sex", "age", "fare"]
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = raw[required].copy()
    rows_before = len(df)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["fare"] = pd.to_numeric(df["fare"], errors="coerce")
    df["pclass"] = pd.to_numeric(df["pclass"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df["sex"] = df["sex"].astype("string").str.lower().str.strip()
    df = df.dropna(subset=required)
    df = df[df[TARGET].isin([0, 1]) & df["sex"].isin(["female", "male"])].copy()
    # Cache the cleaned, human-readable sex values before encoding so the local
    # cache can be loaded and processed again on later runs.
    cache_df = df.copy()
    df["sex"] = (df["sex"] == "female").astype(int)
    df[TARGET] = df[TARGET].astype(int)
    df["pclass"] = df["pclass"].astype(int)
    df = df.reset_index(drop=True)

    if df.empty:
        raise ValueError("No usable rows remain after cleaning the selected columns.")
    if df[TARGET].nunique() != 2:
        raise ValueError("The target column 'survived' must contain both classes 0 and 1.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_df.to_csv(LOCAL_DATA, index=False)
    print(f"Rows loaded: {rows_before:,}; rows retained after cleaning: {len(df):,}.")
    print("Sex encoding: female = 1, male = 0.")
    return df


def split_data(df):
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    return train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )


def train_and_evaluate(df):
    X_train, X_test, y_train, y_test = split_data(df)

    # Majority-class baseline: always predict the most common class in the test set.
    majority_class = int(y_test.mode().iloc[0])
    baseline_predictions = np.full(len(y_test), majority_class, dtype=int)
    baseline_accuracy = accuracy_score(y_test, baseline_predictions)

    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    model_accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    # MSE is calculated on predicted survival probabilities, not class labels.
    probability_mse = mean_squared_error(y_test, probabilities)

    metrics = {
        "rows_after_cleaning": int(len(df)),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "baseline_majority_class": majority_class,
        "baseline_accuracy": float(baseline_accuracy),
        "model_accuracy": float(model_accuracy),
        "model_beats_baseline": bool(model_accuracy > baseline_accuracy),
        "probability_mean_squared_error": float(probability_mse),
        "confusion_matrix": cm.tolist(),
        "feature_importances": {
            name: float(value)
            for name, value in zip(FEATURES, model.feature_importances_)
        },
    }
    return model, (X_train, X_test, y_train, y_test), predictions, probabilities, cm, metrics


def evaluate_tree_depths(X_train, X_test, y_train, y_test):
    depths = list(range(1, 13))
    train_scores, test_scores = [], []
    for depth in depths:
        candidate = DecisionTreeClassifier(max_depth=depth, random_state=42)
        candidate.fit(X_train, y_train)
        train_scores.append(accuracy_score(y_train, candidate.predict(X_train)))
        test_scores.append(accuracy_score(y_test, candidate.predict(X_test)))
    return pd.DataFrame({
        "max_depth": depths,
        "training_accuracy": train_scores,
        "test_accuracy": test_scores,
    })


def make_visualizations(model, cm, depth_results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="colorblind")

    # 1. Confusion matrix
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Predicted: Did not survive", "Predicted: Survived"],
                yticklabels=["Actual: Did not survive", "Actual: Survived"], ax=ax)
    ax.set_title("Decision Tree — Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Training vs test accuracy for depths 1 to 12
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(depth_results["max_depth"], depth_results["training_accuracy"],
            marker="o", label="Training accuracy")
    ax.plot(depth_results["max_depth"], depth_results["test_accuracy"],
            marker="o", label="Test accuracy")
    ax.axvline(4, linestyle="--", label="Main model depth = 4")
    ax.set(title="Tree depth and overfitting", xlabel="Maximum tree depth",
           ylabel="Accuracy", xticks=list(range(1, 13)), ylim=(0, 1.05))
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_depth_vs_accuracy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Feature importance
    importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    importance.plot(kind="barh", ax=ax)
    ax.set(title="Decision Tree Feature Importances", xlabel="Importance score", ylabel="Feature")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_results(df, model, split, predictions, probabilities, cm, metrics, depth_results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = split
    depth_results.to_csv(OUTPUT_DIR / "tree_depth_results.csv", index=False)
    pd.DataFrame(cm, index=["Actual 0", "Actual 1"],
                 columns=["Predicted 0", "Predicted 1"]).to_csv(OUTPUT_DIR / "confusion_matrix.csv")
    pd.Series(metrics["feature_importances"], name="importance").to_csv(
        OUTPUT_DIR / "feature_importances.csv", header=True
    )
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    report = classification_report(y_test, predictions, labels=[0, 1],
                                   target_names=["Did not survive", "Survived"], zero_division=0)
    most_important = max(metrics["feature_importances"], key=metrics["feature_importances"].get)
    best_test_depth_row = depth_results.loc[depth_results["test_accuracy"].idxmax()]
    baseline_status = "higher than" if metrics["model_beats_baseline"] else "not higher than"

    summary = f"""# Project 04 — First Machine Learning Classifier\n\n## Prediction task\nPredict whether a Titanic passenger survived using passenger class, sex, age and fare.\nThe target is `survived` (0 = did not survive, 1 = survived). The features are `pclass`,\n`sex`, `age` and `fare`. Sex is encoded as female = 1 and male = 0.\n\n## Data preparation and split\n- Rows retained after dropping missing values in the selected columns: {len(df)}\n- Training rows: {len(X_train)}\n- Test rows: {len(X_test)}\n- Split: 80% train / 20% test, `random_state=42`, `stratify=y`.\n\n## Baseline and model results\n- Majority-class baseline accuracy: **{metrics['baseline_accuracy']:.3f}**\n- Decision Tree test accuracy (max_depth=4): **{metrics['model_accuracy']:.3f}**\n- Did the model beat the baseline? **{metrics['model_beats_baseline']}** (the model is {baseline_status} the baseline).\n- Mean squared error of predicted survival probabilities: **{metrics['probability_mean_squared_error']:.3f}**.\n  This is calculated from `predict_proba` and the true 0/1 labels.\n\n## Confusion matrix explanation\n| Cell | Count | Meaning |\n|---|---:|---|\n| True Negative (TN) | {tn} | Actual non-survivor correctly predicted as non-survivor. |\n| False Positive (FP) | {fp} | Actual non-survivor incorrectly predicted as survivor. |\n| False Negative (FN) | {fn} | Actual survivor incorrectly predicted as non-survivor. |\n| True Positive (TP) | {tp} | Actual survivor correctly predicted as survivor. |\n\n## Classification report\n```text\n{report}```\n\n## Feature importance\nThe largest feature-importance score in this fitted tree belongs to **{most_important}**.\nThese scores describe how the fitted tree used the features; they do not show cause and effect.\n\n## Tree depth and overfitting\nThe depth experiment trains trees with maximum depths 1 through 12 and records both training\nand test accuracy. The highest test accuracy in this run occurs at depth\n**{int(best_test_depth_row['max_depth'])}** ({best_test_depth_row['test_accuracy']:.3f}).\nA very deep tree can fit details and noise in the training data, raising training accuracy\nwithout improving performance on unseen passengers.\n\n## Limitation\nThis model uses only four input features and drops rows with missing values, which reduces\nthe available dataset. The Titanic dataset is a small historical example; its patterns\nshould not be generalised to other populations. Accuracy alone does not describe all types\nof error, so the confusion matrix and class-level precision/recall should also be reviewed.\n\n## Reproducibility\nThe split and model use `random_state=42`. The cleaned selected columns are saved in\n`data/titanic_selected.csv` after the first successful dataset retrieval.\n"""
    (OUTPUT_DIR / "project_results.md").write_text(summary, encoding="utf-8")


def run(input_csv=None, refresh=False):
    df = load_titanic(input_csv=input_csv, refresh=refresh)
    model, split, predictions, probabilities, cm, metrics = train_and_evaluate(df)
    depth_results = evaluate_tree_depths(*split)
    make_visualizations(model, cm, depth_results)
    write_results(df, model, split, predictions, probabilities, cm, metrics, depth_results)

    print("\nMODEL EVALUATION")
    print(f"Baseline accuracy: {metrics['baseline_accuracy']:.3f}")
    print(f"Decision Tree accuracy: {metrics['model_accuracy']:.3f}")
    print(f"Probability MSE: {metrics['probability_mean_squared_error']:.3f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(np.array(metrics["confusion_matrix"]))
    print("Feature importances:", {k: round(v, 3) for k, v in metrics["feature_importances"].items()})
    print(f"\nFinished. See the outputs folder: {OUTPUT_DIR}")
    return model, metrics


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a Titanic survival decision tree.")
    parser.add_argument("--input", help="Optional CSV with survived, pclass, sex, age, fare columns.")
    parser.add_argument("--refresh", action="store_true", help="Refresh the cached Seaborn Titanic dataset.")
    args = parser.parse_args()
    try:
        run(input_csv=args.input, refresh=args.refresh)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
