

# test the trained model on a single plot description input a short description of a movie plot and return the 
# predicted genres with their associated score

import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


project_root = Path(__file__).resolve().parent.parent
model_dir = project_root / "outputs" / "distilbert_10epoch_best"

metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
threshold = metrics["threshold"]

tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(
    model_dir, local_files_only=True
)
model.eval()


@torch.inference_mode()
def predict_genres(plot):
    inputs = tokenizer(
        plot, truncation=True, max_length=256, return_tensors="pt"
    )
    scores = model(**inputs).logits[0].sigmoid().tolist()

    predictions = [
        (model.config.id2label[index], score)
        for index, score in enumerate(scores)
        if score >= threshold
    ]
    return sorted(predictions, key=lambda prediction: prediction[1], reverse=True)


if __name__ == "__main__":
    plot = input("Enter a movie plot: ").strip()

    if not plot:
        raise SystemExit("Please enter a plot description.")

    predictions = predict_genres(plot)
    print(f"Threshold: {threshold:.2f}")

    for genre, score in predictions:
        print(f"{genre}: {score:.3f}")

    if not predictions:
        print("No genres met the threshold.")