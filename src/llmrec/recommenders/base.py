class Recommender:
    # learn from the training data (some models don't need to)
    def fit(self, train):
        pass

    # one score per candidate, higher = more likely
    def score(self, history, candidates):
        raise NotImplementedError