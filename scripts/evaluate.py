import argparse
import json

import pandas as pd
import yaml

from llmrec.evaluation.evaluator import evaluate, save_results
from llmrec.recommenders.llm import FinetunedRecommender, LLMRecommender
from llmrec.recommenders.popularity import PopularityRecommender
from llmrec.recommenders.random_rec import RandomRecommender

# what to run, typed on the command line
parser = argparse.ArgumentParser()
parser.add_argument("model")  # name of a file in configs/models
parser.add_argument("--split", choices=["val", "val_shuffled", "test"], default="val")
args = parser.parse_args()

# settings
with open("configs/data/ml1m.yaml") as file:
    config = yaml.safe_load(file)
with open(f"configs/models/{args.model}.yaml") as file:
    model_config = yaml.safe_load(file)

# data
folder = config["processed_dir"]
train = pd.read_parquet(f"{folder}/train.parquet")
items = pd.read_parquet(f"{folder}/items.parquet")
titles = items.set_index("item_id")["title"].to_dict()
with open(f"{folder}/{args.split}.jsonl") as file:
    records = [json.loads(line) for line in file]

# how to build each type of model (c = the model's config)
builders = {
    "random": lambda c: RandomRecommender(config["seed"]),
    "popularity": lambda c: PopularityRecommender(),
    "llm": lambda c: LLMRecommender(
        c["model_name"], titles, config["alpha"], c.get("load_in_4bit", False)),
    "finetuned": lambda c: FinetunedRecommender(
        c["model_name"], titles, config["alpha"], c["adapter_dir"], c.get("load_in_4bit", False)),
}
model = builders[model_config["type"]](model_config)
model.fit(train)

# run and save
rows, summary = evaluate(model, records)
out = f"results/{args.model}_{args.split}"
saved = {**config, **model_config, "model": args.model, "split": args.split}
save_results(out, saved, rows, summary)

print(args.model, args.split)
print(summary)