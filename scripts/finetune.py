import pandas as pd
import yaml

from llmrec.training.examples import build_examples
from llmrec.training.finetune import finetune

# settings
with open("configs/data/ml1m.yaml") as file:
    data_config = yaml.safe_load(file)
with open("configs/experiments/finetuned.yaml") as file:
    train_config = yaml.safe_load(file)

# training data only
folder = data_config["processed_dir"]
train = pd.read_parquet(f"{folder}/train.parquet")
items = pd.read_parquet(f"{folder}/items.parquet")
titles = items.set_index("item_id")["title"].to_dict()

per_user = train_config.pop("examples_per_user")
examples = build_examples(train, titles, data_config["history_len"], per_user)

# ** passes each line of the YAML as an argument
finetune("Qwen/Qwen2.5-0.5B-Instruct", examples, "checkpoints/qwen0.5b_lora_5", **train_config)