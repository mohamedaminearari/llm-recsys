import json

import pandas as pd
import yaml

from llmrec.data.candidates import build_candidates
from llmrec.data.split import split_interactions


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


# load the config and the saved files once, for all tests
with open("configs/data/ml1m.yaml") as file:
    config = yaml.safe_load(file)

folder = config["processed_dir"]
interactions = pd.read_parquet(f"{folder}/interactions.parquet")
train = pd.read_parquet(f"{folder}/train.parquet")
items = pd.read_parquet(f"{folder}/items.parquet")
val_records = read_jsonl(f"{folder}/val.jsonl")
test_records = read_jsonl(f"{folder}/test.jsonl")

# each user's full list of movies, in time order
full = interactions.groupby("user_id")["item_id"].apply(list).to_dict()


def test_train_excludes_last_two():
    train_lists = train.groupby("user_id")["item_id"].apply(list).to_dict()
    for user, movies in full.items():
        assert train_lists.get(user, []) == movies[:-2]


def test_history_ends_right_before_target():
    n = config["history_len"]
    for record in val_records:
        movies = full[record["user_id"]]
        assert record["target"] == movies[-2]
        assert record["history"] == movies[:-2][-n:]

    for record in test_records:
        movies = full[record["user_id"]]
        assert record["target"] == movies[-1]
        assert record["history"] == movies[:-1][-n:]


def test_candidates_are_unique_and_contain_target():
    for record in val_records + test_records:
        candidates = record["candidates"]
        assert len(candidates) == config["n_candidates"]
        assert len(set(candidates)) == len(candidates)
        assert record["target"] in candidates
        assert record["target"] not in record["history"]


def test_negatives_were_never_seen():
    for record in val_records + test_records:
        negatives = set(record["candidates"]) - {record["target"]}
        assert negatives.isdisjoint(full[record["user_id"]])


def test_same_seed_gives_same_records():
    rebuilt = build_candidates(
        *split_interactions(interactions), items,
        n_users=config["n_users"],
        n_candidates=config["n_candidates"],
        history_len=config["history_len"],
        seed=config["seed"],
    )
    assert rebuilt == (val_records, test_records)