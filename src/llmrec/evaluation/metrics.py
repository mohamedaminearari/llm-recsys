import math


# position of the true movie (1 = best), ties count against the model
def target_rank(scores, candidates, target):
    target_score = scores[candidates.index(target)]
    return len(scores) - sum(score < target_score for score in scores)


# 1 if the true movie is in the top k
def hit_rate(rank, k):
    return 1.0 if rank <= k else 0.0


# like hit rate, but a higher position is worth more
def ndcg(rank, k):
    return 1 / math.log2(rank + 1) if rank <= k else 0.0


# all metrics for one user
def user_metrics(rank):
    return {
        "HR@1": hit_rate(rank, 1),
        "HR@5": hit_rate(rank, 5),
        "HR@10": hit_rate(rank, 10),
        "NDCG@5": ndcg(rank, 5),
        "NDCG@10": ndcg(rank, 10),
        "MRR": 1 / rank,
    }
