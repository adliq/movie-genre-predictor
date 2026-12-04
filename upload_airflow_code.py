"""Upload the DAG and its source modules to a designated S3 code prefix."""

import argparse
from pathlib import Path

from s3fs import S3FileSystem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, help="S3 code prefix, e.g. s3://bucket/Project/code")
    args = parser.parse_args()
    destination = args.destination.rstrip("/")
    if not destination.startswith("s3://") or "/" not in destination[5:]:
        parser.error("Provide s3://bucket/prefix.")

    root = Path(__file__).resolve().parent
    files = (
        "src/movie_batch_ingest.py",
        "src/transform.py",
        "src/prepare_model_data.py",
        "src/train_baseline.py",
        "dags/movie_dag.py",
    )
    for filename in files:
        if not (root / filename).is_file():
            parser.error(f"Missing {filename}")
    s3 = S3FileSystem()
    for filename in files:
        target = f"{destination}/{filename}"
        s3.put(str(root / filename), target)
        print(f"Uploaded {target}")


if __name__ == "__main__":
    main()
