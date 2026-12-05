# summarizes genres and overview lengths in the cleaned movie data
# exports charts and a genre frequency csv

from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Load both cleaned files.
train = pd.read_csv(PROCESSED_DIR / "train_clean.csv")
test = pd.read_csv(PROCESSED_DIR / "test_clean.csv")

movies = pd.concat([train, test], ignore_index=True)

# Convert saved JSON text back into Python lists.
movies["genre_names"] = movies["genre_names"].apply(json.loads)

# Give each genre assignment its own row, then count movies per genre.
genre_counts = (
    movies["genre_names"]
    .explode()
    .value_counts()
)

print(f"Cleaned movies: {len(movies):,}")
print(f"Unique genres: {len(genre_counts)}")
print("\nMovies per genre:")
print(genre_counts.to_string())

# Save the frequency table.
genre_counts.rename_axis("genre").reset_index(
    name="movie_count"
).to_csv(
    FIGURES_DIR.parent / "genre_frequency.csv",
    index=False,
)

# Plot smallest to largest so the largest appears at the top.
fig, ax = plt.subplots(figsize=(10, 8))

genre_counts.sort_values().plot.barh(
    ax=ax,
    color="#4472C4",
)

ax.set_title("Genre frequency across 7,353 cleaned movies")
ax.set_xlabel("Number of movies")
ax.set_ylabel("Genre")

fig.tight_layout()

output_path = FIGURES_DIR / "genre_frequency.png"
fig.savefig(output_path, dpi=200)
plt.close(fig)

print(f"\nChart saved to: {output_path}")
# Count the genres assigned to each movie.
movies["genre_count"] = movies["genre_names"].apply(len)

# Measure overview length using whitespace-separated words.
movies["overview_word_count"] = (
    movies["overview_clean"].str.split().str.len()
)

print("\nGenres per movie:")
print(movies["genre_count"].value_counts().sort_index().to_string())

print("\nOverview length in words:")
print(
    movies["overview_word_count"]
    .describe(percentiles=[0.25, 0.5, 0.75, 0.95])
    .round(1)
    .to_string()
)

multilabel_count = movies["genre_count"].gt(1).sum()
print(
    f"\nMovies with multiple genres: {multilabel_count:,} "
    f"({multilabel_count / len(movies):.1%})"
)

# Chart 2: Number of genres assigned to each movie.
fig, ax = plt.subplots(figsize=(8, 5))

movies["genre_count"].value_counts().sort_index().plot.bar(
    ax=ax,
    color="#4472C4",
    rot=0,
)

ax.set_title("Number of genres per movie")
ax.set_xlabel("Genres assigned")
ax.set_ylabel("Number of movies")

fig.tight_layout()
fig.savefig(FIGURES_DIR / "genres_per_movie.png", dpi=200)
plt.close(fig)

# Chart 3: Distribution of overview lengths.
fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(
    movies["overview_word_count"],
    bins=30,
    color="#4472C4",
    edgecolor="white",
)

ax.set_title("Movie overview lengths")
ax.set_xlabel("Overview length (words)")
ax.set_ylabel("Number of movies")

fig.tight_layout()
fig.savefig(FIGURES_DIR / "overview_lengths.png", dpi=200)
plt.close(fig)

print("\nSaved genres_per_movie.png and overview_lengths.png")