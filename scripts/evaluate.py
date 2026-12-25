import argparse
import json

import pandas as pd
import yaml

from llmrec.prompts.templates import build_hint_prompt
from llmrec.evaluation.evaluator import evaluate, save_results
from llmrec.recommenders.llm import LLMRecommender
from llmrec.recommenders.popularity import PopularityRecommender
from llmrec.recommenders.random_rec import RandomRecommender

# what to run, typed on the command line
parser = argparse.ArgumentParser()
parser.add_argument("model", choices=["random", "popularity", "qwen0.5b", "qwen0.5b_hint"])
parser.add_argument("--split", choices=["val", "val_shuffled", "test"], default="val")
args = parser.parse_args()

# settings and data
with open("configs/data/ml1m.yaml") as file:
    config = yaml.safe_load(file)

folder = config["processed_dir"]
train = pd.read_parquet(f"{folder}/train.parquet")
items = pd.read_parquet(f"{folder}/items.parquet")
titles = items.set_index("item_id")["title"].to_dict()
with open(f"{folder}/{args.split}.jsonl") as file:
    records = [json.loads(line) for line in file]

# pick the model (lambda = only build the one we asked for)
models = {
    "random": lambda: RandomRecommender(config["seed"]),
    "popularity": lambda: PopularityRecommender(),
    "qwen0.5b": lambda: LLMRecommender("Qwen/Qwen2.5-0.5B-Instruct", titles, config["alpha"]),
    "qwen0.5b_hint": lambda: LLMRecommender("Qwen/Qwen2.5-0.5B-Instruct", titles, config["alpha"], build_hint_prompt),
}
model = models[args.model]()
model.fit(train)

# run and save
rows, summary = evaluate(model, records)
out = f"results/{args.model}_{args.split}"
save_results(out, {**config, "model": args.model, "split": args.split}, rows, summary)

print(args.model, args.split)
print(summary)