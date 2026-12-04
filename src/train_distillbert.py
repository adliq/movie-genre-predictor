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
    return DataLoader(
        load_examples(path, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=partial(collate_movies, tokenizer=tokenizer),
    )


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