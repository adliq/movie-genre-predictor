# cleans local tmdb plots and genre labels
# writes accepted and rejected movies to separate csv files

from pathlib import Path
import pandas as pd
import ast
import json
import re
import unicodedata


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REJECTED_DIR = PROJECT_ROOT / "data" / "rejected"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REJECTED_DIR.mkdir(parents=True, exist_ok=True)

def parse_genres(value):
    """Return genre names and a parsing status."""
    if pd.isna(value) or not str(value).strip():
        return [], "missing"

    try:
        items = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return [], "invalid"

    if not isinstance(items, list):
        return [], "invalid"

    if not items:
        return [], "empty"

    names = []
    for item in items:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), int)
            or not isinstance(item.get("name"), str)
            or not item["name"].strip()
        ):
            return [], "invalid"

        names.append(item["name"].strip())

    return sorted(set(names)), "valid"

for filename in ["train.csv", "test.csv"]:
    path = RAW_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    df = pd.read_csv(path)

    required = {"id", "overview", "genres"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"{filename} is missing required columns: {missing_columns}"
        )

    print(f"\nFILE: {filename}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Column names: {df.columns.tolist()}")

    # Count both missing values and whitespace-only text.
    missing_overview = (
        df["overview"].fillna("").str.strip().eq("")
    )
    missing_genres = (
        df["genres"].fillna("").str.strip().eq("")
    )

    print(f"Missing overview: {missing_overview.sum()}")
    print(f"Missing genres: {missing_genres.sum()}")
    print(f"Duplicate IDs: {df['id'].duplicated().sum()}")

    print("\nExample genre value:")
    print(df["genres"].dropna().iloc[0])


    # apply parse genres to genres column and create new columns for genre names and status
    parsed = df["genres"].apply(parse_genres)

    df["genre_names"] = parsed.apply(lambda result: result[0])
    df["genre_status"] = parsed.apply(lambda result: result[1])

    print("\nGenre parsing results:")
    print(df["genre_status"].value_counts().to_string())

    usable = (
        ~missing_overview
        & df["genre_status"].eq("valid")
    )
    print(f"\nRows with overview and valid genres: {usable.sum():,}")

    print("\nParsed genre examples:")
    print(df[["id", "genre_names"]].head().to_string(index=False))

        # Preserve the original overview and create a clean text field.
    df["overview_clean"] = df["overview"].fillna("").apply(
        lambda text: re.sub(
            r"\s+", " ", unicodedata.normalize("NFKC", text)
        ).strip()
    )

    df["source_file"] = filename

    placeholder = df["overview_clean"].str.casefold().isin(
        {"no overview found.", "no overview found"}
    )

    # A row can have more than one rejection reason.
    reasons = [[] for _ in range(len(df))]

    for position in range(len(df)):
        if missing_overview.iloc[position]:
            reasons[position].append("missing_overview")

        if placeholder.iloc[position]:
            reasons[position].append("placeholder_overview")

        status = df["genre_status"].iloc[position]
        if status != "valid":
            reasons[position].append(f"genres_{status}")

    df["rejection_reason"] = [
        ";".join(row_reasons) for row_reasons in reasons
    ]

    # Store lists as JSON text so they can be read back reliably.
    df["genre_names"] = df["genre_names"].apply(json.dumps)

    accepted = df["rejection_reason"].eq("")

    cleaned = df.loc[accepted].drop(columns="rejection_reason")
    rejected = df.loc[~accepted].copy()

    assert len(cleaned) + len(rejected) == len(df)

    stem = Path(filename).stem

    cleaned.to_csv(
        PROCESSED_DIR / f"{stem}_clean.csv",
        index=False,
        encoding="utf-8",
    )
    rejected.to_csv(
        REJECTED_DIR / f"{stem}_rejected.csv",
        index=False,
        encoding="utf-8",
    )

    print(f"\nSaved cleaned rows: {len(cleaned):,}")
    print(f"Saved rejected rows: {len(rejected):,}")

