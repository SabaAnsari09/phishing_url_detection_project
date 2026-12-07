import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from feature_extraction import FEATURE_NAMES, extract_features

ROOT = Path(__file__).parent
DATASET = ROOT / "dataset.csv"
MODELS = ROOT / "models"
GRAPHS = ROOT / "graphs"
REPORTS = ROOT / "reports"

# keep your SAMPLE_ROWS list here, same as before
SAMPLE_ROWS = [
    # ("https://www.google.com", 0),
    # ("http://198.51.100.12/verify/account", 1),
]


def ensure_dataset():
    """Create the sample CSV if missing, then load and clean it."""
    if not DATASET.exists():
        pd.DataFrame(SAMPLE_ROWS, columns=["url", "label"]).to_csv(DATASET, index=False)
        print("Sample dataset created.")

    data = pd.read_csv(DATASET)
    if not {"url", "label"}.issubset(data.columns):
        raise ValueError("CSV must have 'url' and 'label' columns.")

    data = data.dropna(subset=["url", "label"])
    data["url"] = data["url"].astype(str).str.strip()
    data["label"] = data["label"].astype(int)
    data = data.drop_duplicates(subset=["url"]).reset_index(drop=True)

    if data["label"].value_counts().min() < 4:
        raise ValueError("Need at least 4 URLs of each class.")
    return data


def get_metrics(model, x_test, y_test):
    """Accuracy, precision, recall, F1 and ROC-AUC on the test set."""
    pred = model.predict(x_test)
    prob = model.predict_proba(x_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, prob), 4),
    }


def build_models():
    """Four ML classifiers. Scaling is inside the pipeline so the test
    data never leaks into the scaler."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(probability=True, random_state=42)),
        ]),
    }


# Parameters GridSearchCV will try (only for the two models worth tuning)
PARAM_GRIDS = {
    "Random Forest": {
        "n_estimators": [50, 100, 150],
        "max_depth": [4, 8, None],
    },
    "SVM": {
        "model__C": [0.1, 1, 10],
        "model__kernel": ["linear", "rbf"],
    },
}


def train_models():
    data = ensure_dataset()
    print("Dataset loaded:", len(data), "rows")

    x = pd.DataFrame([extract_features(u) for u in data["url"]])[FEATURE_NAMES]
    y = data["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )

    for folder in (MODELS, GRAPHS, REPORTS):
        folder.mkdir(exist_ok=True)

    # Number of folds can't be bigger than the smallest class size
    cv_all = StratifiedKFold(min(5, y.value_counts().min()), shuffle=True, random_state=42)
    cv_train = min(5, y_train.value_counts().min())

    models = build_models()
    neural_net = Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=1000, random_state=42)),
    ])

    results, cv_results, best_params, fitted = {}, {}, {}, {}

    # ---- 1. Cross-validation on the full dataset (more reliable than one split)
    print("\nCross-validation (F1):")
    for name, model in {**models, "Neural Network": neural_net}.items():
        scores = cross_val_score(model, x, y, cv=cv_all, scoring="f1")
        cv_results[name] = {"cv_f1_mean": round(scores.mean(), 4),
                            "cv_f1_std": round(scores.std(), 4)}
        print(f"  {name}: {scores.mean():.3f} +/- {scores.std():.3f}")

    # ---- 2. Train each model (tuned with GridSearchCV where a grid exists)
    print("\nTraining:")
    for name, model in models.items():
        if name in PARAM_GRIDS:
            search = GridSearchCV(model, PARAM_GRIDS[name], cv=cv_train, scoring="f1")
            search.fit(x_train, y_train)
            model = search.best_estimator_
            best_params[name] = search.best_params_
            print(f"  {name} best params: {search.best_params_}")
        else:
            model.fit(x_train, y_train)

        fitted[name] = model
        results[name] = get_metrics(model, x_test, y_test)
        print(f"  {name}: {results[name]}")
        joblib.dump(model, MODELS / (name.lower().replace(" ", "_") + ".joblib"))

    # ---- 3. Neural network (the deep learning part)
    neural_net.fit(x_train, y_train)
    nn_result = get_metrics(neural_net, x_test, y_test)
    joblib.dump(neural_net, MODELS / "neural_network.joblib")
    print("  Neural Network:", nn_result)

    # ---- 4. Pick the best ML model (by F1) and save it for the app
    best_name = max(results, key=lambda n: results[n]["f1"])
    best_model = fitted[best_name]
    joblib.dump(best_model, MODELS / "best_model.joblib")

    # ---- 5. Classification report saved as text
    pred = best_model.predict(x_test)
    report = classification_report(y_test, pred, target_names=["Legitimate", "Phishing"],
                                   zero_division=0)
    (REPORTS / "classification_report.txt").write_text(
        f"Model: {best_name}\n\n{report}", encoding="utf-8"
    )

    # ---- 6. Misclassified URLs (useful for the discussion part of the report)
    wrong = data.loc[x_test.index][pred != y_test.values].copy()
    wrong["predicted"] = pred[pred != y_test.values]
    wrong.to_csv(REPORTS / "misclassified_urls.csv", index=False)
    print(f"\nMisclassified test URLs: {len(wrong)} (saved to reports/)")

    metadata = {
        "dataset_rows": len(data),
        "legitimate": int((y == 0).sum()),
        "phishing": int((y == 1).sum()),
        "best_model": best_name,
        "best_params": best_params,
        "models": results,
        "neural_network": nn_result,
        "cross_validation": cv_results,
    }
    with open(MODELS / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    make_graphs(y, x_test, y_test, fitted, results, nn_result)
    print("\nTraining done. Best model:", best_name)


def make_graphs(y, x_test, y_test, fitted, results, nn_result):
    # dataset distribution
    plt.figure(figsize=(5, 4))
    counts = y.value_counts().sort_index()
    plt.bar(["Legitimate", "Phishing"], [counts.get(0, 0), counts.get(1, 0)],
            color=["green", "red"])
    plt.title("Dataset Distribution")
    plt.ylabel("Number of URLs")
    plt.savefig(GRAPHS / "dataset_distribution.png", bbox_inches="tight")
    plt.close()

    # model comparison (ML models + neural network)
    all_results = {**results, "Neural Network": nn_result}
    df = pd.DataFrame(all_results).T[["accuracy", "precision", "recall", "f1"]]
    df.plot(kind="bar", figsize=(9, 5))
    plt.title("Model Comparison")
    plt.ylim(0, 1.1)
    plt.xticks(rotation=20)
    plt.savefig(GRAPHS / "model_comparison.png", bbox_inches="tight")
    plt.close()

    # confusion matrices
    fig, axes = plt.subplots(2, 2, figsize=(8, 7))
    for ax, (name, model) in zip(axes.ravel(), fitted.items()):
        cm = confusion_matrix(y_test, model.predict(x_test), labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1], ["Legit", "Phish"])
        ax.set_yticks([0, 1], ["Legit", "Phish"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.tight_layout()
    fig.savefig(GRAPHS / "confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)

    # ROC curves
    plt.figure(figsize=(7, 5))
    for name, model in fitted.items():
        fpr, tpr, _ = roc_curve(y_test, model.predict_proba(x_test)[:, 1])
        plt.plot(fpr, tpr, label=name)
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.savefig(GRAPHS / "roc_curves.png", bbox_inches="tight")
    plt.close()

    # feature importance (Random Forest, after tuning)
    importance = pd.Series(fitted["Random Forest"].feature_importances_,
                           index=FEATURE_NAMES).sort_values()
    importance.plot(kind="barh", figsize=(7, 6))
    plt.title("Random Forest Feature Importance")
    plt.savefig(GRAPHS / "feature_importance.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    train_models()