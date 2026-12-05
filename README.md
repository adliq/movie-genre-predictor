# Movie Genre Predictor

**Adli Qanadilo · Virginia Tech · ECE 5874 Data Engineering Project username: adliq** 

## Project Function

This project predicts one or more movie genres from a plot overview. It compares a TF-IDF logistic regression baseline with DistilBERT on the same held-out test set.

## Dataset

The Kaggle TMDB Box Office Prediction dataset contains movie metadata attributed to The Movie Database. The two source CSVs contain 7,398 records. Plot overviews are the inputs, and the recorded genres are the labels.

## Pipeline / Architecture

The project uses a batch pipeline. Apache Airflow on EC2 ingests and processes data in Amazon S3 and trains the baseline. Virginia Tech ARC trains DistilBERT on a GPU. MySQL used on Amazon RDS and Tablaeau, or using the text file export in Tableau if the MySQL login fails.

## Data Quality Assessment

We checked for required columns, missing or duplicate IDs, missing or placeholder overviews, and invalid genre lists. Genre frequencies were imbalanced.

required columns, missing/duplicate IDs, missing or placeholder plot overviews and invalid genre lists were all checked. Genre frequencies turned out to be imbalanced

Initial cleaning kept 7,353 records and saved the 45 rejected records separately in train_rejected.csv (15 from train.csv) and test_rejected.csv (30 from test.csv). Of the rejected records, 20 were missing only the overview, 21 were missing only genre labels, 2 were missing both, and 2 had placeholder overviews
## Data Transformation and Models Used

Overview text was normalized, genre labels were paresed and movies were grouped by collection before creating the training and validation splits to avoid leakage. TF-IDF was trained as the baseline and was compared to DistilBERT. Thresholds were selected for validation data and held out test was applied. The results show that DistilBERT improved the micro f1 from 52.85% to 63% and macro f1 from 35.59% to 55.52% showing a good improvement from baseline.

### Execution

1. Upload the raw CSVs to the S3 project prefix and trigger [the DAG](dags/movie_dag.py) on EC2. The container needs S3 access and the Python dependencies imported by the [source scripts](src/).
2. Copy the four modeling files from S3 to `data/modeling/` on ARC. In an environment with PyTorch and Transformers, run `python -u src/train_distillbert.py` from the repo root.
3. For the RDS route, publish the evaluation CSVs to S3 and configure the MySQL credentials in the deployed EC2 loader. For the submitted Tableau charts, use the CSVs linked below as text-file data sources.
4. You can also run the Streamlit application to test the model. Run python -m streamlit run app.py to open the application, enter a plot description for your favourite movie, and click Predict Scores to see which genres the model predicts for the movie.

TABLEAU DATA SOURCES: [Overall metrics CSV](reports/tableau_model_summary.csv) · [Per-genre metrics CSV](reports/tableau_model_by_genre.csv)



## Pipeline architecture

```mermaid
flowchart TD
    A["TMDB movie CSVs"] -->|"Manual upload"| B["S3 raw CSVs"]
    B --> C["Airflow on EC2: ingest and validate"]
    C --> D["Airflow: clean and transform"]
    D --> E["S3 cleaned CSVs"]
    D --> F["S3 rejected rows and reasons"]
    E --> G["Airflow: prepare grouped data splits"]
    G --> H["S3 train, validation, test, and label mapping"]
    H --> I["Airflow: train and evaluate baseline"]
    H -->|"Copy modeling files to ARC"| J["ARC: train and evaluate DistilBERT"]
    I --> K["S3 baseline metrics"]
    J -->|"Manual upload"| L["S3 DistilBERT metrics"]
    K --> M["Airflow: push_to_db"]
    L --> M
    M --> N["Amazon RDS for MySQL"]
    N --> O["Tableau model comparison"]
    J --> P["DistilBERT checkpoint"]
    P --> Q["Streamlit genre prediction"]
```

SUBMISSION NOTE: The diagram shows the intended RDS reporting path. MySQL rejected the login with error 1045, so the submitted Tableau charts use the exported metrics CSVs.

### Held-out test results

DistilBERT evaluated 736 test movies. It had higher micro and macro F1, while the baseline had higher micro recall.

| Metric | TF-IDF + logistic regression | DistilBERT |
|---|---:|---:|
| Micro precision | 39.95% | 56.89% |
| Micro recall | 78.04% | 71.44% |
| Micro F1 | 52.85% | 63.34% |
| Macro precision | 38.47% | 50.77% |
| Macro recall | 47.45% | 62.23% |
| Macro F1 | 35.59% | 55.52% |


![Overall test performance for Baseline and DistilBERT](reports/figures/overall%20test%20performance.png)

![Test F1 by genre for Baseline and DistilBERT](reports/figures/test%20f1%20by%20genre.png)

![Number of test movies labeled with each genre](reports/figures/test%20movies%20by%20genre.png)

## Code

[GitHub repository](https://github.com/adliq/movie-genre-predictor)

## Thorough Investigation

The project is worth continuing because DistilBERT improved both micro-F1 and macro-F1 on the same test split. Grouping movies by collection helps reduce data leakage, and shared S3 files let EC2 and ARC work from the same inputs. Rare genres, container dependencies, the manual ARC handoff, and RDS authentication remain limitations. Updating the password may resolve the MySQL connection issue and allow us to automate more of the pipeline. If the dataset grows, we can use incremental processing and partitioned Parquet files.