# validates required columns in the raw tmdb csv files
# copies both validated batches to the s3 ingest folder

import pandas as pd
from s3fs import S3FileSystem

SOURCE = "adliq-s3/Project/raw"
DESTINATION = "adliq-s3/Project/ingested"


def ingest_movie_data():
    s3 = S3FileSystem()
    required_columns = {"id", "overview", "genres"}

    # Validate both files before publishing either batch output.
    inputs = []

    for filename in ["train.csv", "test.csv"]:
        source_path = f"{SOURCE}/{filename}"

        with s3.open(source_path, "rb") as file:
            data = pd.read_csv(file)

        missing = required_columns - set(data.columns)

        if missing:
            raise ValueError(
                f"{filename}: missing required columns {sorted(missing)}"
            )

        if data.empty:
            raise ValueError(f"{filename}: dataset is empty")

        if data["id"].isna().any() or data["id"].duplicated().any():
            raise ValueError(f"{filename}: missing or duplicate IDs")

        inputs.append((filename, source_path, len(data)))
        print(f"Validated {filename}: {len(data):,} rows")

    for filename, source_path, row_count in inputs:
        destination_path = f"{DESTINATION}/{filename}"

        # Copy the original bytes without changing CSV formatting.
        s3.copy(source_path, destination_path)

        print(
            f"Ingested {row_count:,} rows: "
            f"s3://{source_path} -> s3://{destination_path}"
        )