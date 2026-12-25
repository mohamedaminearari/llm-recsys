from llmrec.recommenders.base import Recommender


class PopularityRecommender(Recommender):
    # count how many times each movie appears in training
    def fit(self, train):
        self.counts = train["item_id"].value_counts().to_dict()

    def score(self, history, candidates):
        return [self.counts.get(item, 0) for item in candidates]
