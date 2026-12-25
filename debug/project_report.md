# LLM Recommender: Project Report

## 1. Goal

Test whether small language models can predict what a user will watch (or buy) next.

1. **Zero-shot:** evaluate the models without any training.
2. **Fine-tuning:** train them on user histories.
3. **Re-evaluation:** run the identical test again and see whether each model got better, worse or stayed the same.

Later, several models will be compared on two datasets.

## 2. The task

Each test question gives a model:

- the user's last 10 items, oldest first
- 20 candidates: the true next item plus 19 items the user never interacted with

The model scores all 20. A good model ranks the true item near the top.

## 3. Datasets

| Dataset | Role | Notes |
|---|---|---|
| MovieLens 1M | First | 6,040 users, 3,883 movies (3,706 rated), 1,000,209 ratings, at least 20 ratings per user |
| Amazon Reviews 2023 | Later | Split by product category and much larger. Start with one category and a sample of users. Titles can be long or missing. |

MovieLens files (`ratings.dat`, `movies.dat`) use `::` as separator, `latin-1` encoding and no header row. They go in `data/raw/ml-1m/`.

## 4. Hardware

RTX 4060 laptop GPU with 8 GB VRAM. Small models fit comfortably. Larger ones will likely need quantization, and fine-tuning should use LoRA or QLoRA.

## 5. Findings from the first notebook

Model: `Qwen/Qwen2.5-0.5B-Instruct`, 100 test users. HR@1 is the share of users whose true item was ranked first.

| Method | HR@1 |
|---|---|
| Random (expected) | 0.05 |
| LLM, pick one | 0.04 |
| LLM, rank (sequential, recency, shuffled history) | 0.09 |
| Popularity (100 users) | 0.26 |
| Popularity (1,000 users) | 0.27 |

- When picking one item, the model only answered 11, 13 or 14.
- When ranking, the sampled outputs counted 1, 2, 3, ... and the first pick was 1 for all 100 users. The 0.09 is only how often the true item sat in position 1.
- The shuffled-history test was therefore uninformative.
- Popularity is the baseline to beat.

## 6. Architecture

### Data flow

```
raw files -> dataset adapter -> cleaning -> split -> candidates -> val/test files (frozen)
                                              |                          |
                                        train history                    v
                                              |--> popularity ---> recommender.score()
                                              |--> fine-tuning --> adapter --^
                                                                         v
                                                  evaluator -> results -> comparison
```

### Components

| Component | Responsibility |
|---|---|
| Dataset adapter | Read one dataset into the common format |
| Cleaning | Remove bad rows, sort by time, remove repeats |
| Split | Separate train, validation and test items |
| Candidates | Build the fixed test questions |
| Recommender | Score candidates for a history |
| Prompts | Turn a history and candidates into model text |
| Evaluator | Compute metrics and save every score |
| Comparison | Check whether differences exceed chance |
| Fine-tuning | Train an adapter on training data only |

### Common data format

- Interactions: `user_id, item_id, timestamp, rating`
- Items: `item_id, title`

Only the adapters know about dataset-specific formats.

### Recommender interface

```python
class Recommender:
    def fit(self, train): ...
    def score(self, history, candidates) -> list[float]: ...  # one score per candidate
```

Random, popularity, zero-shot LLM and fine-tuned LLM all follow it.

## 7. Folder structure

```
llm-recsys/
├── configs/
│   ├── data/            ml1m.yaml, amazon.yaml
│   ├── models/          one YAML per model
│   └── experiments/     zero_shot.yaml, finetuned.yaml, shuffle.yaml
├── data/
│   ├── raw/             downloaded files, never edited
│   └── processed/<dataset>/
│       ├── interactions.parquet
│       ├── train.parquet
│       ├── items.parquet
│       ├── val.jsonl
│       └── test.jsonl
├── src/llmrec/
│   ├── data/            base.py, ml1m.py, amazon.py, split.py, candidates.py
│   ├── recommenders/    base.py, random.py, popularity.py, llm.py
│   ├── prompts/         templates.py
│   ├── training/        examples.py, finetune.py
│   ├── evaluation/      metrics.py, evaluator.py, compare.py
│   └── utils/           config.py, seed.py, io.py
├── scripts/             prepare_data.py, evaluate.py, finetune.py, compare.py
├── tests/               test_pipeline.py, test_leakage.py, later metric tests
├── checkpoints/         fine-tuned adapters
├── results/<run_id>/    config.yaml, scores.jsonl, metrics.json
├── pyproject.toml
├── .gitignore
└── README.md
```

## 8. Data pipeline rules

**Cleaning:** strip titles, drop empty titles and interactions with unknown items, sort by user then time (stable sort), keep the first occurrence of each user-item pair.

**Split (leave-last-out):** for a user who watched `A B C D E`:

| Use | History | Target |
|---|---|---|
| Training | A B C | none held out for evaluation |
| Validation | A B C | D |
| Test | A B C D | E |

Users with fewer than 3 items are skipped.

**Candidates:** 1,000 evaluation users, the same for validation and test. Negatives are drawn uniformly from items the user never interacted with. Candidate order is shuffled. Everything is seeded (42), generated once and saved, so all models answer the same questions.

**Record format** (one JSON object per line):

```json
{"user_id": 1, "history": [10, 20], "candidates": [55, 30, 72], "target": 30}
```

(Shortened example: real records have 20 candidates and up to 10 history items.)

**Leakage tests:**

- training data excludes each user's validation and test items
- the history ends immediately before the target
- the target appears once among unique candidates and not in the history
- negatives were never seen by the user
- the same seed gives the same records

## 9. Evaluation

With one correct item at position `rank`:

| Metric | Definition | Random, 20 candidates |
|---|---|---|
| HR@k | 1 if rank ≤ k, else 0 | 0.05 (k=1), 0.25 (k=5), 0.50 (k=10) |
| NDCG@k | 1 / log2(rank + 1) if rank ≤ k, else 0 | depends on k |
| MRR | 1 / rank | about 0.18 |

All are averaged over users. Tied scores need an explicit rule, so list order never decides silently. Models are compared per user (for example with a paired bootstrap). Use 1,000 users for reported results, since 100 is too noisy.

## 10. LLM scoring and fine-tuning (planned)

- **Scoring:** compute how likely the model finds each candidate title after the prompt, instead of parsing generated numbers. This always gives a full ranking. It may favour short or common titles, so choose any length normalisation on validation.
- **Fairness:** same prompt and scoring method before and after fine-tuning.
- **Training data:** built only from `train.parquet`.
- **Tuning choices:** made on validation. Test is for final results only.
- **Experiments:** plain ranking, a hint naming the most recent item, and shuffled history.

## 11. Known limitations

- MovieLens timestamps record when an item was rated, not watched, and many are identical, so "next" is approximate.
- The split is per user. Popularity counts can include other users' interactions made after a given test moment.
- Uniformly sampled negatives tend to be obscure, which favours popularity. Results with 20 candidates do not show performance over the full catalogue.
- A pretrained model may already know these movies from its training text.

## 12. Status and roadmap

| Step | Content | Status |
|---|---|---|
| 1 | MovieLens pipeline and leakage tests | Draft written (`llm-recsys.zip`), passed 7 tests on fake data, not yet run on real data |
| 2 | Metrics, random and popularity | Not started |
| 3 | Zero-shot LLM | Not started |
| 4 | Fine-tuning | Not started |
| 5 | More models, then Amazon Reviews 2023 | Not started |

The folder structure in section 7 is the target design. The step 1 draft contains only the data pipeline parts of it.

## 13. Open decisions

- Which models to compare besides Qwen2.5-0.5B-Instruct
- Format of the fine-tuning examples
- Which Amazon category to use, and how to filter and sample it
- Rule for tied scores
- Title length normalisation in LLM scoring
