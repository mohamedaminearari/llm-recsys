import json
from pathlib import Path

import yaml

from llmrec.data.candidates import build_candidates
from llmrec.data.cleaning import clean_interactions, clean_items
from llmrec.data.ml1m import load_items, load_ratings
from llmrec.data.split import split_interactions


# save a list of records, one JSON object per line
def write_jsonl(records, path):
    with open(path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")


# settings
with open("configs/data/ml1m.yaml") as file:
    config = yaml.safe_load(file)

# load and clean
items = clean_items(load_items(config["raw_dir"]))
interactions = clean_interactions(load_ratings(config["raw_dir"]), items)

# split and build the test questions
train, val, test = split_interactions(interactions)
val_records, test_records = build_candidates(
    train, val, test, items,
    n_users=config["n_users"],
    n_candidates=config["n_candidates"],
    history_len=config["history_len"],
    seed=config["seed"],
)

# save everything
out = Path(config["processed_dir"])
out.mkdir(parents=True, exist_ok=True)

interactions.to_parquet(out / "interactions.parquet", index=False)
train.to_parquet(out / "train.parquet", index=False)
items.to_parquet(out / "items.parquet", index=False)
write_jsonl(val_records, out / "val.jsonl")
write_jsonl(test_records, out / "test.jsonl")

print("saved to", out)