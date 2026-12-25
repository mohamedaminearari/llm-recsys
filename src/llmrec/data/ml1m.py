import pandas as pd


# read ratings.dat into our common column names
def load_ratings(folder):
    return pd.read_csv(
        f"{folder}/ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "item_id", "rating", "timestamp"],
    )


# read movies.dat, keeping only the columns of the common format
def load_items(folder):
    movies = pd.read_csv(
        f"{folder}/movies.dat",
        sep="::",
        engine="python",
        encoding="latin-1",  # some titles have accented letters
        names=["item_id", "title", "genres"],
    )
    return movies[["item_id", "title"]]
