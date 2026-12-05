# fine-tunes distilbert and selects a checkpoint and threshold by validation macro f1
# exports overall and per genre test metrics

import argparse
import json
from functools import partial
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed


MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 8
NUM_EPOCHS = 10
EARLY_STOPPING_PATIENCE = 3


LEARNING_RATE = 2e-5
THRESHOLDS = [0.50, 0.40, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05]


def load_examples(path, tokenizer):
    movies = pd.read_csv(path)
    plots = movies["overview_clean"].tolist()

    targets = movies["targets"].map(json.loads).tolist()
    encoded = tokenizer(plots, truncation=True, max_length=MAX_LENGTH)
    examples = []
    for i, target in enumerate(targets):
        examples.append({
            "input_ids": encoded["input_ids"][i],
            "attention_mask": encoded["attention_mask"][i],
            "labels": [float(value) for value in target],
        })

    return examples

def collate_movies(examples, tokenizer):
    token_inputs = [
        {
            "input_ids": example["input_ids"],
            "attention_mask": example["attention_mask"],
        }
        for example in examples
    ]

    batch = tokenizer.pad(token_inputs, padding=True, return_tensors="pt")
    batch["labels"] = torch.tensor(
        [example["labels"] for example in examples],
        dtype=torch.float32,
    )
    return batch


def make_loader(path, tokenizer, shuffle=False):
    return DataLoader(load_examples(path, tokenizer),batch_size=BATCH_SIZE,shuffle=shuffle,
                      collate_fn=partial(collate_movies, tokenizer=tokenizer),)


@torch.no_grad()
def predict_scores(model, loader, device):
    model.eval()
    all_scores = []
    all_targets = []

    for batch in loader:
        targets = batch.pop("labels")
        inputs = {name: tensor.to(device) for name, tensor in batch.items()}
        logits = model(**inputs).logits

        all_scores.append(torch.sigmoid(logits).cpu())
        all_targets.append(targets.to(torch.int64))

    return torch.cat(all_scores).numpy(), torch.cat(all_targets).numpy()


def macro_f1_at_threshold(scores, targets, threshold):
    predictions = (scores >= threshold).astype(int)
    return f1_score(targets, predictions, average="macro", zero_division=0)


def train(modeling_dir, checkpoint_dir, device):
    set_seed(42)

    with (modeling_dir / "label_mapping.json").open(encoding="utf-8") as file:
        mapping = json.load(file)
    labels = sorted(mapping, key=mapping.get) if isinstance(mapping, dict) else mapping

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader = make_loader(modeling_dir / "train.csv", tokenizer, shuffle=True)
    validation_loader = make_loader(modeling_dir / "validation.csv", tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        problem_type="multi_label_classification",
        id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)},
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = checkpoint_dir / "metrics.json"

    best_run = None
    epochs_without_improvement = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        num_movies = 0

        for step, batch in enumerate(train_loader, start=1):
            batch = {name: tensor.to(device) for name, tensor in batch.items()}

            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()

            batch_size = batch["labels"].shape[0]
            total_loss += loss.item() * batch_size
            num_movies += batch_size

            if step % 100 == 0 or step == len(train_loader):
                print(
                    f"Epoch {epoch} | Batch {step}/{len(train_loader)} "
                    f"| Average training loss: {total_loss / num_movies:.4f}"
                )

        scores, targets = predict_scores(model, validation_loader, device)
        threshold_scores = {
            threshold: macro_f1_at_threshold(scores, targets, threshold)
            for threshold in THRESHOLDS
        }
        best_threshold = max(threshold_scores, key=threshold_scores.get)
        validation_f1 = threshold_scores[best_threshold]

        print(
            f"Epoch {epoch} | Validation macro-F1: {validation_f1:.4f} "
            f"| Threshold: {best_threshold:.2f}"
        )

        if best_run is None or validation_f1 > best_run["validation_macro_f1"]:
            epochs_without_improvement = 0
            best_run = {
                "epoch": epoch,
                "threshold": best_threshold,
                "validation_macro_f1": float(validation_f1),
            }

            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
            metrics_path.write_text(
                json.dumps(best_run, indent=2) + "\n", encoding="utf-8"
            )
            print(f"Saved best checkpoint to {checkpoint_dir}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping after epoch {epoch}.")
                break

    print(f"Best epoch: {best_run['epoch']}")
    print(f"Best threshold: {best_run['threshold']:.2f}")
    print(f"Best validation macro-F1: {best_run['validation_macro_f1']:.4f}")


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


def evaluate_test(modeling_dir, checkpoint_dir, device):
    metrics_path = checkpoint_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).to(device)
    test_loader = make_loader(modeling_dir / "test.csv", tokenizer)

    scores, targets = predict_scores(model, test_loader, device)
    predictions = (scores >= metrics["threshold"]).astype(int)
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    metrics.update(report_test_metrics(targets, predictions, labels, checkpoint_dir))
    metrics["test_movies"] = len(test_loader.dataset)
    metrics_path.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Evaluated {metrics['test_movies']} held-out movies.")


if __name__ == "__main__":
    # Train and evaluate: python -u src/train_distillbert.py
    # Test the saved checkpoint: python -u src/train_distillbert.py --test-only
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    modeling_dir = project_root / "data" / "modeling"
    checkpoint_dir = project_root / "outputs" / "distilbert_10epoch_best"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    if not args.test_only:
        train(modeling_dir, checkpoint_dir, device)
    evaluate_test(modeling_dir, checkpoint_dir, device)
