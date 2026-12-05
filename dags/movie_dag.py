# runs the airflow pipeline from s3 ingest through baseline training
# loads model metrics into mysql for tableau

"""Run the movie pipeline and publish model metrics to MySQL."""

import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    from airflow.sdk import DAG
except ImportError:
    from airflow import DAG

try:
    from airflow.providers.standard.operators.python import PythonOperator
except ImportError:
    from airflow.operators.python import PythonOperator

DAGS_DIR = Path(__file__).resolve().parent
SOURCE_DIR = DAGS_DIR / "src"
if not (SOURCE_DIR / "movie_batch_ingest.py").is_file():
    SOURCE_DIR = DAGS_DIR.parent / "src"


def ingest():
    sys.path.insert(0, str(SOURCE_DIR))
    from movie_batch_ingest import ingest_movie_data

    ingest_movie_data()


def clean():
    sys.path.insert(0, str(SOURCE_DIR))
    from transform import transform_movie_data

    transform_movie_data()


def prepare_model_data():
    sys.path.insert(0, str(SOURCE_DIR))
    from s3fs import S3FileSystem
    from prepare_model_data import prepare_splits
    from transform import BASE

    s3 = S3FileSystem()
    with TemporaryDirectory() as directory:
        output = Path(directory)
        prepare_splits(f"s3://{BASE}/processed", output)
        for file in ("train.csv", "validation.csv", "test.csv", "label_mapping.json"):
            destination = f"{BASE}/modeling/{file}"
            s3.put(str(output / file), destination)
            print(f"Saved s3://{destination}")


def train_baseline():
    sys.path.insert(0, str(SOURCE_DIR))
    from s3fs import S3FileSystem
    from train_baseline import evaluate_baseline
    from transform import BASE

    s3 = S3FileSystem()
    with TemporaryDirectory() as directory:
        working_dir = Path(directory)
        for file in ("train.csv", "validation.csv", "test.csv", "label_mapping.json"):
            s3.get(f"{BASE}/modeling/{file}", str(working_dir / file))
        output = working_dir / "baseline"
        evaluate_baseline(working_dir, output)
        for file in ("summary_metrics.csv", "per_genre_metrics.csv"):
            destination = f"{BASE}/outputs/baseline/{file}"
            s3.put(str(output / file), destination)
            print(f"Saved s3://{destination}")


def push_to_db():
    sys.path.insert(0, str(SOURCE_DIR))
    from load_movie_metrics_db import load_model_metrics

    load_model_metrics()


default_args = {
    "start_date": datetime(2026, 1, 1, tzinfo=timezone.utc),
}

dag = DAG(
    dag_id="movie_genre_pipeline",
    default_args=default_args,
    description=__doc__,
    schedule=None,
    catchup=False,
    max_active_runs=1,
)

ingest_etl = PythonOperator(
    task_id="ingest",
    python_callable=ingest,
    dag=dag,
)

clean_etl = PythonOperator(
    task_id="clean",
    python_callable=clean,
    dag=dag,
)

prepare_etl = PythonOperator(
    task_id="prepare_model_data",
    python_callable=prepare_model_data,
    dag=dag,
)

baseline_etl = PythonOperator(
    task_id="train_baseline",
    python_callable=train_baseline,
    dag=dag,
)

load_metrics_etl = PythonOperator(
    task_id="push_to_db",
    python_callable=push_to_db,
    dag=dag,
)

ingest_etl >> clean_etl >> prepare_etl >> baseline_etl >> load_metrics_etl
