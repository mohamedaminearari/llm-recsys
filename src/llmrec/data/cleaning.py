# drop missing or empty titles, and strip the spaces around the others
def clean_items(items):
    items = items.dropna(subset=["title"])
    items = items.assign(title=items["title"].str.strip())
    return items[items["title"] != ""]


# keep known items, sort by user then time, remove repeats
def clean_interactions(interactions, items):
    known = interactions["item_id"].isin(items["item_id"])
    interactions = interactions[known]

    # sorting on two columns keeps the file order when timestamps are equal
    interactions = interactions.sort_values(["user_id", "timestamp"])

    # after sorting, "first" means the earliest one
    return interactions.drop_duplicates(["user_id", "item_id"], keep="first")
