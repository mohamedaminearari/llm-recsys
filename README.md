# llm-recsys

## TODO:

- [x] data pipeline for movielens, with leakage tests
- [x] metrics, random and popularity
- [x] llm zero shot (title scoring)
- [x] fine tuning (title scoring)
- [ ] more models and amazon dataset
  - [x] Qwen3-4B on movielens (title scoring)
  - [ ] Llama-3.2-3B-Instruct on movielens
  - [ ] Amazon Video_Games with both models
- [ ] numbered-candidate prompt, answer parsing and ValidRatio
- [ ] sequential and recency-focused prompts
- [ ] fine tuning with number answers, learning curve (1,000 / 2,500 / 5,000 examples)
- [ ] SASRec baseline (RecBole)
- [ ] shuffled-history test (SASRec, zero-shot, fine-tuned)
- [ ] report (6 to 8 pages)