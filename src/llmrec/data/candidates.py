import random

import pandas as pd


# one test question: recent history + the true movie hidden among unseen ones
def make_record(user, history, target, unseen, n_candidates, history_len, rng):
    candidates = rng.sample(unseen, n_candidates - 1) + [target]
    rng.shuffle(candidates)
    return {
        "user_id": user,
        "history": history[-history_len:],
        "candidates": candidates,
        "target": target,
    }


# build the validation and test questions for the same users
def build_candidates(train, val, test, items, n_users, n_candidates, history_len, seed):
    rng = random.Random(seed)

    # lookups by user
    everything = pd.concat([train, val, test])
    seen = everything.groupby("user_id")["item_id"].apply(set).to_dict()
    histories = train.groupby("user_id")["item_id"].apply(list).to_dict()
    val_targets = val.set_index("user_id")["item_id"].to_dict()
    test_targets = test.set_index("user_id")["item_id"].to_dict()

    all_items = items["item_id"].tolist()
    users = rng.sample(list(val_targets), n_users)

    val_records = []
    test_records = []
    for user in users:
        unseen = [item for item in all_items if item not in seen[user]]
        history = histories[user]

        val_records.append(make_record(
            user, history, val_targets[user],
            unseen, n_candidates, history_len, rng))

        # for test, the validation movie is now part of the history
        test_records.append(make_record(
            user, history + [val_targets[user]], test_targets[user],
            unseen, n_candidates, history_len, rng))

    return val_records, test_records
