"""Full-transcript or assistant-masked NTP with exactly-once next-token targets."""
import time


def token_chunks(token_ids, size):
    if size < 2:
        raise ValueError("A training chunk needs a context token and a target")
    # The final token of the previous chunk is context, not a repeated target.
    for start in range(0, len(token_ids) - 1, size - 1):
        yield token_ids[start:start + size]


class NTPTrainer:
    def __init__(self, model, config):
        import torch
        self.model = model
        self.config = config
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            self.parameters, lr=config.learning_rate, weight_decay=config.weight_decay,
        )
        self.steps = 0

    def train(self, token_ids, labels=None):
        import torch
        labels = list(token_ids) if labels is None else labels
        if len(labels) != len(token_ids):
            raise ValueError("Labels must align with input tokens")
        start = time.perf_counter()
        device = next(self.model.parameters()).device
        self.model.train()
        self.model.gradient_checkpointing_enable()
        self.model.enable_input_require_grads()
        self.model.config.use_cache = False
        records = []
        try:
            for chunk, targets in zip(token_chunks(token_ids, self.config.chunk_tokens),
                                      token_chunks(labels, self.config.chunk_tokens)):
                target_count = sum(label != -100 for label in targets[1:])
                if not target_count:
                    continue
                target_tensor = torch.tensor([targets], device=device)
                target_tensor[:, 0] = -100
                inputs = torch.tensor([chunk], device=device)
                self.optimizer.zero_grad(set_to_none=True)
                result = self.model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                    labels=target_tensor, use_cache=False)
                if not torch.isfinite(result.loss):
                    raise RuntimeError("Non-finite NTP loss; episode update not committed")
                result.loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.config.max_grad_norm,
                                                      error_if_nonfinite=True)
                self.optimizer.step()
                self.steps += 1
                records.append({"loss": result.loss.item(), "gradient_norm": norm.item(),
                                "target_tokens": target_count, "optimizer_step": self.steps})
                del result, inputs, target_tensor
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            self.model.gradient_checkpointing_disable()
            self.model.config.use_cache = True
            self.model.eval()
        targets = sum(r["target_tokens"] for r in records)
        return {"tokens": len(token_ids), "target_tokens": targets, "chunks": records,
                "optimizer_steps": len(records), "total_optimizer_steps": self.steps,
                "loss": sum(r["loss"] * r["target_tokens"] for r in records) / targets if targets else None,
                "skipped": not bool(targets),
                "seconds": time.perf_counter() - start}

    def state_dict(self):
        return {"optimizer": self.optimizer.state_dict(), "steps": self.steps}

    def load_state_dict(self, state):
        # PyTorch may retain CPU tensor references from the supplied state.
        # Loading must not let later steps mutate a reusable checkpoint snapshot.
        import copy
        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        self.steps = state["steps"]


class TurnTrainer(NTPTrainer):
    """Score generated tokens in length-batched complete causal contexts."""

    def _response_hidden(self, ids, response_length):
        import torch
        device = next(self.model.parameters()).device
        inputs = torch.tensor([ids], device=device)
        # Bypass only the LM head, not the LoRA-instrumented decoder modules.
        decoder = self.model.get_base_model().model
        hidden = decoder(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                         use_cache=False, return_dict=True).last_hidden_state
        # Input is prompt + response[:-1]. The last L states predict all L tokens.
        # Only transfer response states to the output-head device. Tensor.to keeps
        # the student's gradient path across devices and checkpoint recomputation.
        head_device = self.model.get_base_model().get_output_embeddings().weight.device
        return hidden[:, -response_length:, :].to(head_device)

    def turn_batches(self, lengths):
        """Group similar lengths while bounding padded decoder activations."""
        if self.config.turn_batch_size == 1:
            yield from ([i] for i in range(len(lengths)))
            return
        batch = []
        for index in sorted(range(len(lengths)), key=lengths.__getitem__):
            if batch and (len(batch) >= self.config.turn_batch_size or
                          (len(batch) + 1) * lengths[index] > self.config.turn_batch_tokens):
                yield batch
                batch = []
            batch.append(index)
        if batch:
            yield batch

    def response_batch(self, prefixes, lengths):
        """Right pad causal inputs; take each row's original response positions."""
        import torch
        if len(prefixes) == 1:
            return [self._response_hidden(prefixes[0], lengths[0])[0]]
        width = max(map(len, prefixes))
        device = next(self.model.parameters()).device
        ids = torch.tensor([row + [0] * (width - len(row)) for row in prefixes], device=device)
        # Real tokens precede padding. Causality prevents the padding from
        # influencing any selected state (including in the recurrent layers).
        decoder = self.model.get_base_model().model
        hidden = decoder(input_ids=ids, attention_mask=torch.ones_like(ids),
                         use_cache=False, return_dict=True).last_hidden_state
        head_device = self.model.get_base_model().get_output_embeddings().weight.device
        return [hidden[i, len(row) - length:len(row)].to(head_device)
                for i, (row, length) in enumerate(zip(prefixes, lengths))]
