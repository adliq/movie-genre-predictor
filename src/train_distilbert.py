from pathlib import Path

import pandas as pd

from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

import json
import torch
from torch.utils.data import DataLoader

def load_examples(path, tokenizer):
    movies = pd.read_csv(path)
    plots = movies["overview_clean"].tolist()
    targets = movies["targets"].map(json.loads).tolist()

    encoded = tokenizer(plots, truncation=True, max_length=256)

    examples = []
    for i, target in enumerate(targets):
        examples.append({
            "input_ids": encoded["input_ids"][i],
            "attention_mask": encoded["attention_mask"][i],
            "labels": [float(value) for value in target],
        })

    return examples

#create batches of movies for training and validation
def collate_movies(examples, tokenizer):
    token_inputs = [
        {
            "input_ids": example["input_ids"],
            "attention_mask": example["attention_mask"],
        } for example in examples
    ]

    batch = tokenizer.pad(token_inputs, padding=True, return_tensors="pt")
    batch["labels"] = torch.tensor(
        [example["labels"] for example in examples],
        dtype=torch.float32,
    )

    return batch


if __name__ == "__main__":


    project_root = Path(__file__).resolve().parent.parent
    modeling_dir = project_root/ "data" / "modeling"

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    train_examples = load_examples(modeling_dir / "train.csv", tokenizer)
    validation_examples = load_examples(modeling_dir / "validation.csv", tokenizer)

    print("Training examples:", len(train_examples))
    print("Validation examples:", len(validation_examples))
    print("Labels per example:", len(train_examples[0]["labels"]))
    

    # create batches 8 movies per batch

    train_loader = DataLoader(
        train_examples,
        batch_size=8,
        shuffle=True,
        collate_fn=lambda examples: collate_movies(examples, tokenizer),
    )

    validation_loader = DataLoader(
        validation_examples,
        batch_size=8,
        shuffle=False,
        collate_fn=lambda examples: collate_movies(examples, tokenizer),
    )

    #batch = next(iter(train_loader))

    # print("Training batches:", len(train_loader))
    # print("Validation batches:", len(validation_loader))
    # print("Input IDs:", batch["input_ids"].shape)
    # print("Attention mask:", batch["attention_mask"].shape)
    # print("Labels:", batch["labels"].shape)
    # print("CUDA available:", torch.cuda.is_available())

    num_labels=19
    
    # run model for single batch
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=num_labels,
        problem_type="multi_label_classification",
    )

    #   train the model on a single batch to see if the weights are updated
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print("Training device:", device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    num_epochs = 1

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        num_movies = 0

        for batch in train_loader:
            batch = {name: tensor.to(device) for name, tensor in batch.items()}

            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()

            batch_size = batch["labels"].shape[0]
            total_loss += loss.item() * batch_size
            num_movies += batch_size

        print(f"Epoch {epoch + 1} | Training loss: {total_loss / num_movies:.4f}")



