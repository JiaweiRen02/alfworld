"""Online DMPO, Shi et al. (arXiv:2406.14868), equations 16–17."""
import math
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def turn_weight(t, length, gamma):
    if gamma == 1:
        return (length - t) / length
    if gamma == 0:
        return float(t == 0)
    log_gamma = math.log(gamma)
    return gamma ** t * math.expm1((length - t) * log_gamma) / math.expm1(length * log_gamma)


def response_logp(trainer, step):
    prompt, response = step["input_token_ids"], step["output_token_ids"]
    if not prompt:
        raise ValueError("DMPO requires the recorded rollout prefix")
    hidden = trainer._response_hidden(prompt + response[:-1], len(response))[0]
    targets = torch.tensor(response, device=hidden.device)
    head = trainer.model.get_base_model().get_output_embeddings()

    def logp(block, labels):
        return -F.cross_entropy(head(block).float(), labels, reduction="sum")

    size = trainer.config.logits_chunk_tokens
    total = hidden.new_zeros((), dtype=torch.float32)
    for block, labels in zip(hidden.split(size), targets.split(size)):
        total = total + (checkpoint(logp, block, labels, use_reentrant=False)
                         if torch.is_grad_enabled() else logp(block, labels))
    return total


def train_preferences(trainer, pairs, beta, gamma):
    """Accumulate the exact full-bucket gradient with at most one turn's graph."""
    from transformers.modeling_layers import GradientCheckpointingLayer

    if not pairs:
        raise ValueError("DMPO requires at least one preference pair")
    start = time.perf_counter()
    model = trainer.model
    model.eval()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Checkpoint decoder layers while keeping the distilled rollout policy in eval mode.
    for layer in model.modules():
        if isinstance(layer, GradientCheckpointingLayer):
            layer.training = True
    trainer.optimizer.zero_grad(set_to_none=True)
    try:
        # The reference is a frozen snapshot of the active post-ASCENT LoRA.
        # At the only evaluation point (before the sole optimizer step), every
        # log-ratio is zero. The loss is log(2) and its margin derivative is
        # -1/2. Only the active policy contributes a gradient (Eq. 17).
        slope = -0.5 / len(pairs)
        for chosen, rejected in pairs:
            for steps, sign in ((chosen, 1), (rejected, -1)):
                for t, step in enumerate(steps):
                    weight = sign * beta * turn_weight(t, len(steps), gamma)
                    if weight and step["output_token_ids"]:
                        logp = response_logp(trainer, step)
                        if not torch.isfinite(logp):
                            raise RuntimeError("Non-finite DMPO response log probability")
                        (logp * (slope * weight)).backward()
        norm = torch.nn.utils.clip_grad_norm_(trainer.parameters, trainer.config.max_grad_norm,
                                              error_if_nonfinite=True)
        trainer.optimizer.step()
        trainer.steps += 1
    finally:
        trainer.optimizer.zero_grad(set_to_none=True)
        model.gradient_checkpointing_disable()
        model.eval()
    return {"optimizer_steps": 1, "total_optimizer_steps": trainer.steps,
            "loss": math.log(2.0), "gradient_norm": norm.item(),
            "beta": beta, "gamma": gamma, "seconds": time.perf_counter() - start}
