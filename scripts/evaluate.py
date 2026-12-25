import argparse
import json

import pandas as pd
import yaml

from llmrec.evaluation.evaluator import evaluate, save_results
from llmrec.recommenders.popularity import PopularityRecommender
from llmrec.recommenders.random_rec import RandomRecommender

# what to run, typed on the command line
parser = argparse.ArgumentParser()
parser.add_argument("model", choices=["random", "popularity"])
parser.add_argument("--split", choices=["val", "test"], default="val")
args = parser.parse_args()

# settings and data
with open("configs/data/ml1m.yaml") as file:
    config = yaml.safe_load(file)

folder = config["processed_dir"]
train = pd.read_parquet(f"{folder}/train.parquet")
with open(f"{folder}/{args.split}.jsonl") as file:
    records = [json.loads(line) for line in file]

# pick the model
models = {
    "random": RandomRecommender(config["seed"]),
    "popularity": PopularityRecommender(),
}
model = models[args.model]
model.fit(train)

# run and save
rows, summary = evaluate(model, records)
out = f"results/{args.model}_{args.split}"
save_results(out, {**config, "model": args.model, "split": args.split}, rows, summary)

print(args.model, args.split)
print(summary)