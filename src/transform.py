# cleans movie plots and genre labels from the s3 ingest folder
# writes accepted and rejected records back to s3

import ast
import json
import re
import unicodedata

import pandas as pd
from s3fs import S3FileSystem


BASE = "adliq-s3/Project"


def parse_genres(value):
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


def transform_movie_data():
    s3 = S3FileSystem()
    total_cleaned = 0
    total_rejected = 0

    for filename in ["train.csv", "test.csv"]:
        source = f"{BASE}/ingested/{filename}"

        with s3.open(source, "rb") as file:
            df = pd.read_csv(file)

        required = {"id", "overview", "genres"}
        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"{filename}: missing columns {sorted(missing)}"
            )

        missing_overview = (
            df["overview"].fillna("").str.strip().eq("")
        )

        parsed = df["genres"].apply(parse_genres)
        df["genre_names"] = parsed.apply(lambda result: result[0])
        df["genre_status"] = parsed.apply(lambda result: result[1])

        df["overview_clean"] = df["overview"].fillna("").apply(
            lambda text: re.sub(
                r"\s+", " ", unicodedata.normalize("NFKC", text)
            ).strip()
        )

        df["source_file"] = filename

        placeholder = df["overview_clean"].str.casefold().isin(
            {"no overview found.", "no overview found"}
        )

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

        df["genre_names"] = df["genre_names"].apply(json.dumps)

        accepted = df["rejection_reason"].eq("")
        cleaned = df.loc[accepted].drop(columns="rejection_reason")
        rejected = df.loc[~accepted].copy()

        if len(cleaned) + len(rejected) != len(df):
            raise ValueError(f"{filename}: row counts do not reconcile")

        stem = filename.rsplit(".", 1)[0]
        clean_path = f"{BASE}/processed/{stem}_clean.csv"
        rejected_path = f"{BASE}/rejected/{stem}_rejected.csv"

        with s3.open(clean_path, "w", encoding="utf-8") as file:
            cleaned.to_csv(file, index=False)

        with s3.open(rejected_path, "w", encoding="utf-8") as file:
            rejected.to_csv(file, index=False)

        total_cleaned += len(cleaned)
        total_rejected += len(rejected)

        print(
            f"{filename}: input={len(df):,}, "
            f"cleaned={len(cleaned):,}, rejected={len(rejected):,}"
        )
        print(f"Saved s3://{clean_path}")
        print(f"Saved s3://{rejected_path}")

    print(
        f"TOTAL: cleaned={total_cleaned:,}, "
        f"rejected={total_rejected:,}"
    )