# Data Provenance

## Origin
The project uses train.csv and test.csv from the Kaggle TMDB
Box Office Prediction dataset, containing movie metadata attributed
to The Movie Database (TMDB).

The original download date, upstream collection process, and
applicable license still need verification.

## Processing history
The original files are preserved in data/raw/.

The local Python pipeline:
1. Loads and validates the CSV files.
2. Parses and validates serialized genre labels.
3. Extracts, deduplicates, and sorts genre names.
4. Normalizes overview Unicode and whitespace.
5. Excludes missing or placeholder overviews and unusable genres.
6. Saves accepted and rejected records separately.
7. Generates EDA charts and a genre-frequency table.

## Responsibility
Adli ran the Python scripts locally.
The transformation script is src/inspect_data.py.

## When processing occurred
The provenance JSON records when file metadata was captured.
This timestamp is not the original download time or the exact
cleaning execution time, which were not recorded separately.

## Why the data changed
These transformations prepare movie descriptions and genre labels
for multilabel classification while preserving the raw source data.

## Results
Original records: 7,398
Cleaned records: 7,353
Rejected records: 45

Rejected records retain their rejection reasons.
All original genre categories remain in the cleaned data.

## Trustworthiness and limitations
Validation confirmed the required columns and successful parsing
of all nonblank genre cells.

Known limitations include missing descriptions and labels,
placeholder descriptions, severe genre imbalance, and potential
similarity between movies in the same franchise.

These checks do not independently verify every movie annotation.

## File identity
data_provenance.json records file sizes, column names, row counts,
and SHA-256 fingerprints.

The fingerprints allow later checks for changes to the recorded
files. They do not independently establish upstream authenticity.

## Other data used
No external enrichment dataset has been added.
Python libraries were used for processing and visualization.

## Lineage
Raw CSVs → validation and transformation → cleaned/rejected CSVs
Cleaned CSVs → EDA summaries and charts
Raw/processed files and transformation script → provenance record

S3 storage, Airflow orchestration, and model training remain planned.