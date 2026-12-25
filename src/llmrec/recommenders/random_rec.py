import random

from llmrec.recommenders.base import Recommender


class RandomRecommender(Recommender):
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def score(self, history, candidates):
        return [self.rng.random() for _ in candidates]