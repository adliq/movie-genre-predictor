# writes a provenance json with file hashes and dataset dimensions
# records inputs and outputs from local data processing

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROVENANCE_DIR = PROJECT_ROOT / "provenance"
PROVENANCE_DIR.mkdir(parents=True, exist_ok=True)


def file_metadata(path):
    """Record a file fingerprint and its table dimensions."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    df = pd.read_csv(path)

    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
        "rows": len(df),
        "columns": df.columns.tolist(),
    }


files = []

for stem in ["train", "test"]:
    raw = file_metadata(PROJECT_ROOT / "data/raw" / f"{stem}.csv")
    cleaned = file_metadata(
        PROJECT_ROOT / "data/processed" / f"{stem}_clean.csv"
    )
    rejected = file_metadata(
        PROJECT_ROOT / "data/rejected" / f"{stem}_rejected.csv"
    )

    assert raw["rows"] == cleaned["rows"] + rejected["rows"], (
        f"Row counts do not reconcile for {stem}"
    )

    files.append({
        "raw": raw,
        "cleaned": cleaned,
        "rejected": rejected,
    })

record = {
    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    "source": {
        "dataset": "TMDB Box Office Prediction",
        "reported_distributor": "Kaggle",
        "original_download_date": None,
        "note": (
            "Source identified in project context. Original download "
            "date, collection details, and license remain to be verified."
        ),
    },
    "transformation_script": file_metadata(
        PROJECT_ROOT / "data/raw/train.csv"
    )["path"],
    "cleaning_rules": [
        "Parse genres using ast.literal_eval and validate their structure.",
        "Extract, deduplicate, and sort genre names.",
        "Normalize overview Unicode with NFKC and collapse whitespace.",
        "Reject missing overviews.",
        "Reject the recognized 'No overview found' placeholder.",
        "Reject missing, empty, or invalid genre lists.",
        "Preserve original columns and add source_file.",
        "Save rejected rows with rejection reasons.",
        "Preserve all original genre categories, including TV Movie.",
    ],
    "files": files,
}

# Fingerprint the actual transformation code separately.
script = PROJECT_ROOT / "src/inspect_data.py"
record["transformation_script"] = {
    "path": script.relative_to(PROJECT_ROOT).as_posix(),
    "sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
}

output_path = PROVENANCE_DIR / "data_provenance.json"
output_path.write_text(
    json.dumps(record, indent=2),
    encoding="utf-8",
)

print("All row counts reconcile.")
print(f"Provenance saved to: {output_path}")