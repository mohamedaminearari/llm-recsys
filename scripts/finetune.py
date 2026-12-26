import argparse

import pandas as pd
import yaml

from llmrec.training.examples import build_examples
from llmrec.training.finetune import finetune

parser = argparse.ArgumentParser()
parser.add_argument("model")  # name of a file in configs/models
args = parser.parse_args()

# settings
with open("configs/data/ml1m.yaml") as file:
    data_config = yaml.safe_load(file)
with open("configs/experiments/finetuned.yaml") as file:
    train_config = yaml.safe_load(file)
with open(f"configs/models/{args.model}.yaml") as file:
    model_config = yaml.safe_load(file)

# training data only
folder = data_config["processed_dir"]
train = pd.read_parquet(f"{folder}/train.parquet")
items = pd.read_parquet(f"{folder}/items.parquet")
titles = items.set_index("item_id")["title"].to_dict()

per_user = train_config.pop("examples_per_user")
examples = build_examples(train, titles, data_config["history_len"], per_user)

# ** passes each line of the YAML as an argument
finetune(
    model_config["model_name"],
    examples,
    model_config["adapter_dir"],
    model_config.get("load_in_4bit", False),
    **train_config,
)