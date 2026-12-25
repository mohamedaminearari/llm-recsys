from llmrec.prompts.templates import build_prompt


# several examples per user: each of their last movies, predicted from the ones before
def build_examples(train, titles, history_len, per_user):
    histories = train.groupby("user_id")["item_id"].apply(list)

    examples = []
    for movies in histories:
        first = max(len(movies) - per_user, 1)  # a target needs some history
        for i in range(first, len(movies)):
            history = movies[max(i - history_len, 0):i]
            examples.append({
                "prompt": build_prompt([titles[item] for item in history]),
                "completion": titles[movies[i]],
            })
    return examples