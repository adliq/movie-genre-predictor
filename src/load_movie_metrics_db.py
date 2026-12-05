# reads baseline and distilbert test metrics from s3
# refreshes mysql tables for tableau

"""Load movie model evaluation results from S3 into MySQL for Tableau."""

import csv
from math import isfinite

S3_OUTPUTS = "s3://adliq-s3/Project/outputs"
MODEL_FOLDERS = {"Baseline": "baseline", "DistilBERT": "distilbert_10epoch_best"}
# Fill in the current password only in the deployed EC2 copy.
MYSQL_HOST = "database-1.cwgvgleixj0c.us-east-1.rds.amazonaws.com" # add hostname
MYSQL_PORT = 3306 # add port
MYSQL_DATABASE = "adliq" # add database name
MYSQL_USER = "admin" # add username
MYSQL_PASSWORD = ""  # Set this in the EC2 copy of load_movie_metrics_db.py

CREATE_SUMMARY = """
CREATE TABLE IF NOT EXISTS movie_model_summary (
    model VARCHAR(32) NOT NULL,
    averaging VARCHAR(8) NOT NULL,
    metric VARCHAR(16) NOT NULL,
    score DOUBLE NOT NULL,
    PRIMARY KEY (model, averaging, metric)
) ENGINE=InnoDB
"""

CREATE_BY_GENRE = """
CREATE TABLE IF NOT EXISTS movie_model_by_genre (
    model VARCHAR(32) NOT NULL,
    genre VARCHAR(128) NOT NULL,
    precision_score DOUBLE NOT NULL,
    recall DOUBLE NOT NULL,
    f1 DOUBLE NOT NULL,
    support INT NOT NULL,
    predicted INT NOT NULL,
    PRIMARY KEY (model, genre)
) ENGINE=InnoDB
"""


def read_csv(s3, path):
    with s3.open(path, "rt", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def read_score(value):
    score = float(value)
    if not isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Invalid evaluation score: {value!r}")
    return score


def read_model_metrics(s3):
    summary, by_genre = [], []
    support_by_model = {}
    for model, folder in MODEL_FOLDERS.items():
        prefix = f"{S3_OUTPUTS}/{folder}"
        rows = read_csv(s3, f"{prefix}/summary_metrics.csv")
        if len(rows) != 1:
            raise ValueError(f"{model} summary must contain exactly one row")
        for averaging in ("micro", "macro"):
            for metric in ("precision", "recall", "f1"):
                summary.append({
                    "model": model,
                    "averaging": averaging,
                    "metric": metric,
                    "score": read_score(rows[0][f"test_{averaging}_{metric}"]),
                })

        rows = read_csv(s3, f"{prefix}/per_genre_metrics.csv")
        support_by_genre = {}
        for row in rows:
            genre = row["genre"].strip()
            support, predicted = int(row["support"]), int(row["predicted"])
            if not genre or genre in support_by_genre or min(support, predicted) < 0:
                raise ValueError(f"Invalid genre or counts in {model}: {genre!r}")
            support_by_genre[genre] = support
            by_genre.append({
                "model": model,
                "genre": genre,
                "precision_score": read_score(row["precision"]),
                "recall": read_score(row["recall"]),
                "f1": read_score(row["f1"]),
                "support": support,
                "predicted": predicted,
            })
        if not support_by_genre:
            raise ValueError(f"{model} has no per-genre metrics")
        support_by_model[model] = support_by_genre

    if support_by_model["Baseline"] != support_by_model["DistilBERT"]:
        raise ValueError("The models have different test support by genre")
    return summary, by_genre


def refresh_tables(engine, summary, by_genre):
    from sqlalchemy import text

    # MySQL DDL commits implicitly. Create the tables before refreshing their data.
    with engine.begin() as connection:
        connection.execute(text(CREATE_SUMMARY))
        connection.execute(text(CREATE_BY_GENRE))

    with engine.begin() as connection:
        connection.execute(text("DELETE FROM movie_model_summary"))
        connection.execute(text("""
            INSERT INTO movie_model_summary (model, averaging, metric, score)
            VALUES (:model, :averaging, :metric, :score)
        """), summary)
        connection.execute(text("DELETE FROM movie_model_by_genre"))
        connection.execute(text("""
            INSERT INTO movie_model_by_genre
                (model, genre, precision_score, recall, f1, support, predicted)
            VALUES (:model, :genre, :precision_score, :recall, :f1, :support, :predicted)
        """), by_genre)


def load_model_metrics():
    if not MYSQL_PASSWORD:
        raise ValueError("Set MYSQL_PASSWORD in the EC2 copy of load_movie_metrics_db.py")

    from s3fs import S3FileSystem
    from sqlalchemy import create_engine
    from sqlalchemy.engine import URL

    summary, by_genre = read_model_metrics(S3FileSystem())
    url = URL.create(
        "mysql+pymysql",
        username=MYSQL_USER,
        password=MYSQL_PASSWORD,
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        database=MYSQL_DATABASE,
    )
    engine = create_engine(url)
    try:
        refresh_tables(engine, summary, by_genre)
    finally:
        engine.dispose()

    print(f"Loaded {len(summary)} summary rows and {len(by_genre)} genre rows.")
