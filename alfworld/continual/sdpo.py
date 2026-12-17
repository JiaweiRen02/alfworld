"""Single-rollout SDPO (arXiv:2601.20802, Eq. 1 and Table 2) for ALFWorld."""


def teacher_records(episode):
    """One shared solution on success, otherwise only each turn's own feedback."""
    instruction = "Correctly solve the original task.\n\n"
    if episode.outcome["success"]:
        solution = "\n".join(step["raw_output"] for step in episode.steps)
        return [{"teacher_record": f"Correct solution:\n{solution}\n{instruction}"}]
    return [
        {"turn": step["step"],
         "teacher_record": (
             "Feedback from your unsuccessful earlier attempt:\n"
             f"{step['feedback']}\nEpisode failed ({episode.outcome['end_reason']}).\n{instruction}")}
        for step in episode.steps
    ]


def distill_sdpo(episode, tokenizer, trainer, context_limit):
    records = teacher_records(episode)
    prefixes = [tokenizer.encode(r["teacher_record"], add_special_tokens=False) for r in records]
    if episode.outcome["success"]:
        prefixes *= len(episode.steps)
    # train_turns averages each turn internally. Weight by length for a token mean.
    lengths = [len(step["output_token_ids"]) for step in episode.steps]
    total = sum(lengths)
    weights = [length / total for length in lengths] if total else None
    result = trainer.train_turns(episode.steps, prefixes, context_limit, turn_weights=weights)
    result.update(kind="sdpo", teacher_records=records,
                  privileged_scope="own_solution" if episode.outcome["success"] else "turn_feedback",
                  loss_reduction="mean_of_response_tokens")
    return result
