import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# baseline imports
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier


def load_split(path):
    movies = pd.read_csv(path)

    descriptions = movies["overview_clean"]
    targets = np.array(movies["targets"].map(json.loads).tolist(), dtype=int)

    return descriptions, targets

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    modeling_dir = project_root / "data" / "modeling"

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
        labels = json.load(file)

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
    best_predictions = validation_predictions


    ##Try different thresholds to see if we can improve the macro-F1 score.
    for threshold in [0.40, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05]:
        predictions = (validation_probabilities >= threshold).astype(int)
        score = f1_score(
            y_validation, predictions, average="macro", zero_division=0
        )

        print(f"Threshold {threshold:.2f} | Macro-F1 {score:.4f}")

        if score > best_macro_f1:
            best_threshold = threshold
            best_macro_f1 = score
            best_predictions = predictions

    print(f"Best validation threshold: {best_threshold:.2f}")
    print(f"Best validation macro-F1: {best_macro_f1:.4f}")
    print("Genres with zero predictions:", (best_predictions.sum(axis=0) == 0).sum())


    # run model on test set

    test_text, y_test = load_split(modeling_dir / "test.csv")
    X_test = vectorizer.transform(test_text)

    test_probabilities = model.predict_proba(X_test)
    test_predictions = (test_probabilities >= best_threshold).astype(int)

    test_macro_f1 = f1_score(
        y_test, test_predictions, average="macro", zero_division=0
    )

    print(f"Test macro-F1 at threshold {best_threshold:.2f}: {test_macro_f1:.4f}")
