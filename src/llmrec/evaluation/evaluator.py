from tqdm import tqdm
import json
from pathlib import Path

import yaml

from llmrec.evaluation.metrics import target_rank, user_metrics


# run one model on all the test questions
def evaluate(model, records):
    rows = []
    for record in tqdm(records):
        scores = model.score(record["history"], record["candidates"])
        rank = target_rank(scores, record["candidates"], record["target"])
        rows.append({
            **record,
            "scores": scores,
            "rank": rank,
            **user_metrics(rank),
        })

    # average each metric over the users
    names = user_metrics(1).keys()
    summary = {name: sum(row[name] for row in rows) / len(rows) for name in names}
    return rows, summary


# keep the settings, every score and the averages of one run
def save_results(folder, config, rows, summary):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    with open(folder / "config.yaml", "w") as file:
        yaml.safe_dump(config, file)

    with open(folder / "scores.jsonl", "w") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")

    with open(folder / "metrics.json", "w") as file:
        json.dump(summary, file, indent=2)
