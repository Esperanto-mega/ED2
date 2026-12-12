import math

import torch
import torch.distributed as dist
from transformers import DynamicCache


def build_sid_constraints(indices, tokenizer, device):
    """Keep ED2's per-position vocabulary, including combinations absent from the catalog."""
    vocab = tokenizer.get_vocab()
    items = {tuple(vocab[token] for token in code): "".join(code) for code in indices.values()}
    codes = torch.tensor(list(items), dtype=torch.long)
    blocked = torch.ones(codes.size(1) + 1, len(tokenizer), dtype=torch.bool)
    blocked[:-1].scatter_(1, codes.t(), False)
    blocked[-1, tokenizer.eos_token_id] = False
    return blocked.to(device), items


class _SharedPrefixCache(DynamicCache):
    """Keep one immutable prompt per example. Only the suffix follows beam reordering."""

    def __init__(self, prefix, num_beams):
        super().__init__()
        self.prefix = prefix
        self.num_beams = num_beams

    def __bool__(self):
        # LLaMA slices position_ids only for a nonempty cache, even on step zero.
        return bool(self.prefix)

    def get_seq_length(self, layer_idx=0):
        return self.prefix.get_seq_length(layer_idx) + super().get_seq_length(layer_idx)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        suffix = super().update(key_states, value_states, layer_idx, cache_kwargs)

        # Attention needs dense K/V for this layer only. Broadcast before concatenating
        # so there is no separate copy of the expanded prefix.
        def combine(prompt, tail):
            prompt = prompt[:, None].expand(-1, self.num_beams, -1, -1, -1)
            tail = tail.unflatten(0, (-1, self.num_beams))
            return torch.cat((prompt, tail), dim=-2).flatten(0, 1)

        return tuple(combine(p, t) for p, t in zip(self.prefix[layer_idx], suffix))


@torch.no_grad()
def generate_sids(model, inputs, num_beams, blocked, filter_items):
    # Every prompt ends at the response boundary, including left padding.
    width = inputs["input_ids"].size(1)
    cache = None
    if num_beams > 1 and width > 1:
        # Leave the last prompt token for generate() to predict the first SID token.
        mask = inputs["attention_mask"][:, :-1]
        positions = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)
        prefix = DynamicCache()
        model.get_decoder()(input_ids=inputs["input_ids"][:, :-1], attention_mask=mask,
                            position_ids=positions, past_key_values=prefix, use_cache=True)
        cache = _SharedPrefixCache(prefix, num_beams)

    def mask_scores(input_ids, scores):
        step = input_ids.size(1) - width
        return scores.masked_fill(blocked[step], -torch.inf)

    # Standard beam search already returns hypotheses in descending score order.
    need_scores = filter_items and num_beams > 1
    output = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        past_key_values=cache,
        use_cache=True,
        max_new_tokens=blocked.size(0),
        logits_processor=[mask_scores],
        num_beams=num_beams,
        num_return_sequences=num_beams,
        output_scores=need_scores,
        return_dict_in_generate=need_scores,
        early_stopping=num_beams > 1,
        synced_gpus=False,
    )
    sequences = output.sequences if need_scores else output
    codes = sequences[:, width:width + blocked.size(0) - 1]
    return codes, output.sequences_scores if need_scores else None


def generate_topk(model, inputs, targets, num_beams, blocked, items, filter_items):
    codes, scores = generate_sids(model, inputs, num_beams, blocked, filter_items)
    predictions = [items.get(tuple(code), "") for code in codes.tolist()]
    return get_topk_results(predictions, None if scores is None else scores.tolist(), targets, num_beams)


def reduce_metrics(sums, count, dataset_size, device):
    totals = torch.tensor([count, *sums.values()], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(totals)
    total, *values = totals.tolist()
    if total != dataset_size:
        raise RuntimeError(f"Evaluated {int(total)} of {dataset_size} examples")
    return {metric: value / total for metric, value in zip(sums, values)}


def get_topk_results(predictions, scores, targets, k, all_items=None):
    if scores is not None:
        predictions = [p.split("Response:")[-1].strip().replace(" ", "") for p in predictions]
        for i, seq in enumerate(predictions):
            if not seq or (all_items is not None and seq not in all_items):
                scores[i] = -1000

    results = []
    for b, target in enumerate(targets):
        batch = predictions[b * k: (b + 1) * k]
        if scores is not None:
            batch_scores = scores[b * k: (b + 1) * k]
            batch = [p for p, _ in sorted(zip(batch, batch_scores), key=lambda x: x[1], reverse=True)]
        results.append([int(p == target) for p in batch])
    return results


def get_metrics_results(topk_results, metrics):
    res = {}
    for m in metrics:
        if m.lower().startswith("hit"):
            k = int(m.split("@")[1])
            res[m] = hit_k(topk_results, k)
        elif m.lower().startswith("ndcg"):
            k = int(m.split("@")[1])
            res[m] = ndcg_k(topk_results, k)
        else:
            raise NotImplementedError

    return res


def ndcg_k(topk_results, k):

    ndcg = 0.0
    for row in topk_results:
        res = row[:k]
        one_ndcg = 0.0
        for i in range(len(res)):
            one_ndcg += res[i] / math.log(i + 2, 2)
        ndcg += one_ndcg
    return ndcg


def hit_k(topk_results, k):
    hit = 0.0
    for row in topk_results:
        res = row[:k]
        if sum(res) > 0:
            hit += 1
    return hit

