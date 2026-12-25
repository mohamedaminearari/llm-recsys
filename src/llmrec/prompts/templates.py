# turn a list of watched titles (oldest first) into the model's question
def build_prompt(titles, hint=""):
    numbered = "\n".join(f"{i}. {title}" for i, title in enumerate(titles, start=1))
    return (
        "A user watched these movies, listed from oldest to newest:\n"
        f"{numbered}\n\n"
        f"{hint}"
        "Which movie will this user watch next? Answer with the title only."
    )


# same question, pointing at the most recent movie
def build_hint_prompt(titles):
    return build_prompt(titles, hint=f"The most recently watched movie is {titles[-1]}.\n")