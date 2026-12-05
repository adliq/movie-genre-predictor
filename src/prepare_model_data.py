# encodes movie genres as multilabel targets
# exports train validation and test splits that keep collections together

import pandas as pd
from pathlib import Path
import json
import ast
from sklearn.model_selection import GroupShuffleSplit

def load_movies(train_path, test_path):

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    print ("original train shape: ", train.shape)
    print ("original test shape: ", test.shape)
    print ("train columns: ", train.columns.tolist())
    print ("test columns: ", test.columns.tolist())


    movies = pd.concat([train, test], ignore_index=True)
    print("combined rows: ", len(movies))
    return movies



def get_group_id(row):

    collection_text = row["belongs_to_collection"]

    if pd.isna(collection_text):
        return f"movie:{row['id']}"

    collections = ast.literal_eval(collection_text)
    if not collections:
        return f"movie:{row['id']}"

    collection = collections[0]

    return f"collection:{collection['id']}"


#turn each genre list into a binary vector of labels

def encode_genres(genres, labels):
    target = []

    for label in labels:
        target.append(int(label in genres))

    return target


def prepare_splits(processed_dir, output_dir):
    processed_dir = str(processed_dir).rstrip("/")

    movies = load_movies(
        f"{processed_dir}/train_clean.csv",
        f"{processed_dir}/test_clean.csv",
    )

    for column in ["genre_names", "belongs_to_collection"]:
        example = movies[column].dropna().iloc[0]
        print(column, type(example).__name__, repr(example))

    movies["genre_list"] = movies["genre_names"].map(json.loads)

    movies["group_id"] = movies.apply(get_group_id, axis=1)


    first_split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)

    train_idx, holdout_idx = next(
        first_split.split(movies, groups=movies["group_id"])
    )

    train = movies.iloc[train_idx]
    holdout = movies.iloc[holdout_idx]


    second_split = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)

    val_idx, test_idx = next(
        second_split.split(holdout, groups=holdout["group_id"])
    )

    validation = holdout.iloc[val_idx]
    test = holdout.iloc[test_idx]




    for name, split in [("Train", train), ("Validation", validation), ("Test", test)]:
        print(name, "movies:", len(split), "groups:", split["group_id"].nunique())

    train_groups = set(train["group_id"])
    val_groups = set(validation["group_id"])
    test_groups = set(test["group_id"])

    # print("Train/validation overlap:", len(train_groups & val_groups))
    # print("Train/test overlap:", len(train_groups & test_groups))
    # print("Validation/test overlap:", len(val_groups & test_groups))

    genre_counts = pd.DataFrame({
        "train": train["genre_list"].explode().value_counts(),
        "validation": validation["genre_list"].explode().value_counts(),
        "test": test["genre_list"].explode().value_counts(),
    }).fillna(0).astype(int)

    # print(genre_counts.sort_values("train"))

    labels = sorted(
        genre for genre in genre_counts.index
        if genre != "TV Movie"
    )

    print("Number of labels:", len(labels))
    print("Label order:", labels)



    for name, split in [("Train", train), ("Validation", validation), ("Test", test)]:
        split["targets"] = split["genre_list"].map(
            lambda genres: encode_genres(genres, labels)
        )
        print("Movies with zero target genres:", split["targets"].map(sum).eq(0).sum())



    output_dir.mkdir(parents=True, exist_ok=True)

    columns = ["id", "overview_clean", "group_id", "targets"]

    for filename, split in [
        ("train.csv", train),
        ("validation.csv", validation),
        ("test.csv", test),
    ]:
        export = split[columns].copy()
        export["targets"] = export["targets"].map(json.dumps)

        output_path = output_dir / filename
        export.to_csv(output_path, index=False)
        print(f"Saved {len(export)} movies to {output_path}")

    label_path = output_dir / "label_mapping.json"
    with label_path.open("w", encoding="utf-8") as file:
        json.dump(labels, file, indent=2)

    print(f"Saved {len(labels)} labels to {label_path}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    prepare_splits(project_root / "data" / "processed", project_root / "data" / "modeling")
