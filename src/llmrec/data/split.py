# leave-last-out split: last movie for test, the one before for validation
def split_interactions(interactions):
    # skip users with fewer than 3 movies
    sizes = interactions.groupby("user_id")["item_id"].transform("size")
    interactions = interactions[sizes >= 3]

    # position counted from each user's end: 0 = last, 1 = second to last
    from_end = interactions.groupby("user_id").cumcount(ascending=False)

    train = interactions[from_end >= 2]
    val = interactions[from_end == 1]
    test = interactions[from_end == 0]
    return train, val, test
