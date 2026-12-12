import math

import torch
import torch.distributed as dist


def build_sid_constraints(indices, tokenizer, device):
    """Keep ED2's per-position vocabulary, including combinations absent from the catalog."""
    vocab = tokenizer.get_vocab()
    items = {tuple(vocab[token] for token in code): "".join(code) for code in indices.values()}
    codes = torch.tensor(list(items), dtype=torch.long)
    blocked = torch.ones(codes.size(1) + 1, len(tokenizer), dtype=torch.bool)
    blocked[:-1].scatter_(1, codes.t(), False)
    blocked[-1, tokenizer.eos_token_id] = False
    return blocked.to(device), items


def generate_topk(model, inputs, targets, num_beams, blocked, items, filter_items):
    # Every prompt ends at the response boundary, including left padding.
    width = inputs["input_ids"].size(1)

    def mask_scores(input_ids, scores):
        step = input_ids.size(1) - width
        return scores.masked_fill(blocked[step], -torch.inf)

    # Standard beam search already returns hypotheses in descending score order.
    need_scores = filter_items and num_beams > 1
    output = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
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
    codes = sequences[:, width:width + blocked.size(0) - 1].tolist()
    predictions = [items.get(tuple(code), "") for code in codes]
    scores = output.sequences_scores.tolist() if need_scores else None
    return get_topk_results(predictions, scores, targets, num_beams)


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

