# Data Provenance

The source files, `train.csv` and `test.csv`, came from Kaggle’s TMDB Box Office Prediction dataset. Preprocessing retained 7,353 of 7,398 records and saved the 45 rejected records separately with their rejection reasons. The raw files were preserved, and all original genre categories remain in the cleaned data.

[`data_provenance.json`](data_provenance.json) records the cleaning rules, file sizes, columns, row counts, and SHA-256 hashes. Its `recorded_at_utc` field indicates when the file metadata was captured.