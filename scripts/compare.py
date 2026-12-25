import argparse

import pandas as pd

from llmrec.evaluation.compare import paired_bootstrap

# the two result folders to compare
parser = argparse.ArgumentParser()
parser.add_argument("run_a")
parser.add_argument("run_b")
args = parser.parse_args()

a = pd.read_json(f"results/{args.run_a}/scores.jsonl", lines=True)
b = pd.read_json(f"results/{args.run_b}/scores.jsonl", lines=True)

# put the same user's results on the same row
both = a.merge(b, on="user_id", suffixes=("_a", "_b"))

for metric in ["HR@1", "HR@10", "NDCG@10", "MRR"]:
    mean, low, high = paired_bootstrap(
        both[f"{metric}_a"], both[f"{metric}_b"], n_resamples=10000, seed=42)
    print(f"{metric:8} diff {mean:+.3f}   95% interval [{low:+.3f}, {high:+.3f}]")