import numpy as np


# average difference (a - b) and its 95% interval
def paired_bootstrap(a, b, n_resamples, seed):
    diff = np.array(a) - np.array(b)  # one difference per user

    # redraw the users many times, with repeats, and average each draw
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, size=(n_resamples, len(diff))).mean(axis=1)

    low, high = np.percentile(means, [2.5, 97.5])
    return diff.mean(), low, high