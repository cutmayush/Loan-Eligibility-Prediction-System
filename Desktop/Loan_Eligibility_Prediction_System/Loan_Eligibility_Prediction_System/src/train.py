import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

import matplotlib.pyplot as plt
import seaborn as sns

from src.config import RAW_DATA_PATH, MODEL_DIR, OUTPUT_DIR, TARGET_COL
from src.data_preprocessing import build_preprocessor


def map_target(y: pd.Series) -> pd.Series:
    # Common Kaggle loan dataset uses Y/N
    uniques = set(y.dropna().unique())
    if uniques.issubset({"Y", "N"}):
        return y.map({"Y": 1, "N": 0})
    return y


def train_and_evaluate():
    df = pd.read_csv(RAW_DATA_PATH)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found. Columns: {list(df.columns)}")

    y = map_target(df[TARGET_COL])
    X = df.drop(columns=[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "random_forest": RandomForestClassifier(random_state=42, n_estimators=200),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # reset metrics file each run
    (OUTPUT_DIR / "metrics.txt").write_text("", encoding="utf-8")

    best_name, best_acc, best_pipe = None, -1, None

    for name, model in candidates.items():
        pipe = Pipeline(steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ])

        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)

        if acc > best_acc:
            best_acc, best_name, best_pipe = acc, name, pipe

        report = classification_report(y_test, preds)
        cm = confusion_matrix(y_test, preds)

        with open(OUTPUT_DIR / "metrics.txt", "a", encoding="utf-8") as f:
            f.write(f"\n=== {name} ===\n")
            f.write(f"Accuracy: {acc:.4f}\n")
            f.write(report + "\n")

        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"confusion_matrix_{name}.png")
        plt.close()

    joblib.dump(best_pipe, MODEL_DIR / "best_model_pipeline.joblib")

    print(f"Best model: {best_name} | Accuracy: {best_acc:.4f}")
    print(f"Saved: {MODEL_DIR / 'best_model_pipeline.joblib'}")


if __name__ == "__main__":
    train_and_evaluate()
