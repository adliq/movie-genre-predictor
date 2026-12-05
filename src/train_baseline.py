# trains a tf-idf logistic regression baseline for genre prediction
# tunes the threshold on validation data and exports test metrics

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# baseline imports
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier


def load_split(path):
    movies = pd.read_csv(path)

    descriptions = movies["overview_clean"]
    targets = np.array(movies["targets"].map(json.loads).tolist(), dtype=int)

    return descriptions, targets


def report_test_metrics(targets, predictions, labels, output_dir):
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, average=None, zero_division=0
    )
    per_genre = pd.DataFrame({
        "genre": labels,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "predicted": predictions.sum(axis=0),
    })
    per_genre.to_csv(output_dir / "per_genre_metrics.csv", index=False)

    summary = {}
    for average in ("micro", "macro"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets, predictions, average=average, zero_division=0
        )
        summary[f"test_{average}_precision"] = float(precision)
        summary[f"test_{average}_recall"] = float(recall)
        summary[f"test_{average}_f1"] = float(f1)
        print(f"Test {average} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
    pd.DataFrame([summary]).to_csv(output_dir / "summary_metrics.csv", index=False)
    return summary


def train(modeling_dir):
    train_text, y_train = load_split(modeling_dir / "train.csv")
    validation_text, y_validation = load_split(modeling_dir / "validation.csv")

    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(train_text)
    X_validation = vectorizer.transform(validation_text)

    print("Training features:", X_train.shape)
    print("Training targets:", y_train.shape)
    print("Validation features:", X_validation.shape)
    print("Validation targets:", y_validation.shape)


    model = OneVsRestClassifier(LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)

    validation_predictions = model.predict(X_validation)

    macro_f1 = f1_score(y_validation, validation_predictions, average="macro", zero_division=0)

    print("prediction shape", validation_predictions.shape)
    print("macro f1 score:", macro_f1)

    with (modeling_dir / "label_mapping.json").open(encoding="utf-8") as file:
        mapping = json.load(file)
    labels = sorted(mapping, key=mapping.get) if isinstance(mapping, dict) else mapping

    genre_f1 = f1_score(
        y_validation,
        validation_predictions,
        average=None,
        zero_division=0,
    )
    genre_results = pd.DataFrame({
        "genre": labels,
        "actual": y_validation.sum(axis=0),
        "predicted": validation_predictions.sum(axis=0),
        "f1": genre_f1.round(4),
    })
    #print(genre_results.sort_values("f1").to_string(index=False))

    validation_probabilities = model.predict_proba(X_validation)

    best_threshold = 0.50

    best_macro_f1 = macro_f1

    # Choose the cutoff using validation data.
    for threshold in (0.40, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05):
        predictions = (validation_probabilities >= threshold).astype(int)
        score = f1_score(
            y_validation, predictions, average="macro", zero_division=0
        )
        if score > best_macro_f1:
            best_threshold = threshold
            best_macro_f1 = score

    print(f"Best validation threshold: {best_threshold:.2f}")
    print(f"Best validation macro-F1: {best_macro_f1:.4f}")
    return vectorizer, model, labels, best_threshold


def evaluate_baseline(modeling_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    vectorizer, model, labels, threshold = train(modeling_dir)

    test_text, y_test = load_split(modeling_dir / "test.csv")
    test_scores = model.predict_proba(vectorizer.transform(test_text))
    test_predictions = (test_scores >= threshold).astype(int)

    report_test_metrics(y_test, test_predictions, labels, output_dir)
    print(f"Saved baseline metrics to {output_dir}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    evaluate_baseline(project_root / "data" / "modeling", project_root / "outputs" / "baseline")
