"""One on-policy group per task, with terminal reward and no reference KL."""
import math
import time

from .training import TurnTrainer


def standardize(rewards, eps):
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    return [(r - mean) / (std + eps) for r in rewards]


def clipped_loss(logp, old_logp, advantage, epsilon):
    import torch
    ratio = (logp - old_logp).exp()
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    return -torch.minimum(ratio * advantage, clipped * advantage), ratio


class GRPOTrainer(TurnTrainer):
    def __init__(self, model, training, grpo):
        super().__init__(model, training)
        self.config = grpo
        self.max_grad_norm = training.max_grad_norm

    def _logp(self, hidden, targets):
        import torch.nn.functional as F
        logits = self.model.get_base_model().get_output_embeddings()(hidden)
        return -F.cross_entropy(logits.float() / self.config.temperature, targets, reduction="none")

    def _score(self, batch):
        import torch
        from torch.utils.checkpoint import checkpoint
        lengths = [len(response) for _, response, _ in batch]
        states = self.response_batch([prefix for prefix, _, _ in batch], lengths)
        size = self.config.logits_chunk_tokens
        rows = []
        for hidden, (_, response, _) in zip(states, batch):
            targets = torch.tensor(response, device=hidden.device)
            rows.append(torch.cat([
                checkpoint(self._logp, block, labels, use_reentrant=False)
                if torch.is_grad_enabled() else self._logp(block, labels)
                for block, labels in zip(hidden.split(size), targets.split(size))
            ]))
        return rows

    def train_group(self, episodes, advantages):
        import torch
        start = time.perf_counter()
        turns = []
        counts = []
        for index, episode in enumerate(episodes):
            counts.append(sum(len(s["output_token_ids"]) for s in episode.steps))
            if not counts[-1]:
                raise ValueError("GRPO requires generated tokens in every rollout")
            for step in episode.steps:
                prompt, response = step["input_token_ids"], step["output_token_ids"]
                if not prompt or not response:
                    raise ValueError("GRPO requires exact nonempty rollout tokens")
                turns.append((prompt + response[:-1], response, index))
        batches = [[turns[i] for i in indices] for indices in
                   self.turn_batches([len(prefix) for prefix, _, _ in turns])]
        # Re-score the same sampled tokens before any optimizer step. Only
        # selected token log probabilities survive across optimization passes.
        self.model.eval()
        with torch.no_grad():
            old = [self._score(batch) for batch in batches]
        records = []
        self.model.train()
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.config.use_cache = False
        try:
            for _ in range(self.config.optimizer_steps):
                self.optimizer.zero_grad(set_to_none=True)
                total, clipped, deviation = 0.0, 0, 0.0
                for batch, reference in zip(batches, old):
                    loss = 0
                    for (_, _, i), current, previous in zip(batch, self._score(batch), reference):
                        losses, ratio = clipped_loss(current, previous, advantages[i], self.config.clip_epsilon)
                        loss = loss + losses.sum() / (len(episodes) * counts[i])
                        eps = self.config.clip_epsilon
                        clipped += ((ratio < 1 - eps) | (ratio > 1 + eps)).sum().item()
                        deviation = max(deviation, (ratio.detach() - 1).abs().max().item())
                    if not torch.isfinite(loss) or not math.isfinite(deviation):
                        raise RuntimeError("Non-finite GRPO loss or ratio")
                    loss.backward()
                    total += loss.item()
                norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.max_grad_norm,
                                                      error_if_nonfinite=True)
                self.optimizer.step()
                self.steps += 1
                records.append(dict(optimizer_step=self.steps, loss=total, gradient_norm=norm.item(),
                                    clip_fraction=clipped / sum(counts), max_ratio_deviation=deviation))
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            self.model.gradient_checkpointing_disable()
            self.model.config.use_cache = True
            self.model.eval()
        return dict(skipped=False, optimizer_steps=len(records), total_optimizer_steps=self.steps,
                    loss=sum(r["loss"] for r in records) / len(records), records=records,
                    clip_fraction=sum(r["clip_fraction"] for r in records) / len(records),
                    rollout_tokens=counts, seconds=time.perf_counter() - start)
