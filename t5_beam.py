from itertools import groupby

import torch


class CatalogBeam:
    """Beam search over complete item SIDs, including the collision suffix and EOS."""

    def __init__(self, item_codes, device):
        items = {tuple(code) + (1,): item for item, code in item_codes.items()}
        if not items or len(items) != len(item_codes) or len(set(map(len, items))) != 1:
            raise ValueError("Expected a nonempty catalog with unique, fixed-length item SIDs")

        # In lexicographic order each prefix owns a contiguous range of children.
        # The child index at one level is the prefix index at the next level.
        codes = sorted(items)
        self.items = [items[code] for code in codes]
        self.levels = []
        for depth in range(len(codes[0])):
            tokens, offsets = [], [0]
            for _, group in groupby(codes, key=lambda code: code[:depth]):
                tokens.extend(dict.fromkeys(code[depth] for code in group))
                offsets.append(len(tokens))
            fanout = max(b - a for a, b in zip(offsets, offsets[1:]))
            self.levels.append((torch.tensor(tokens, device=device),
                                torch.tensor(offsets, device=device),
                                torch.arange(fanout, device=device)))

    @torch.no_grad()
    def recommend(self, model, input_ids, num_beams):
        """Return ranked item IDs for a batch of padded encoder inputs."""
        if num_beams < 1:
            raise ValueError("num_beams must be positive")
        mask = input_ids.ne(0)
        hidden = model.get_encoder()(input_ids=input_ids, attention_mask=mask).last_hidden_state
        batch = len(input_ids)
        rows = torch.arange(batch, device=input_ids.device)[:, None]
        nodes = input_ids.new_zeros((batch, 1))
        decoder_ids = nodes
        scores = hidden.new_zeros((batch, 1), dtype=torch.float32)
        cache = None
        for step, (tokens, offsets, slots) in enumerate(self.levels):
            width = nodes.size(1)
            output = model(encoder_outputs=(hidden,), attention_mask=mask,
                           decoder_input_ids=decoder_ids, past_key_values=cache, use_cache=True)
            # Normalize over the full vocabulary before restricting to catalog edges.
            logp = output.logits[:, -1].float().log_softmax(-1).view(batch, width, -1)
            edges = offsets[nodes].unsqueeze(-1) + slots
            valid = edges < offsets[nodes + 1].unsqueeze(-1)
            choices = tokens[edges.clamp_max(len(tokens) - 1)]
            candidates = scores.unsqueeze(-1) + logp.gather(-1, choices)
            candidates.masked_fill_(~valid, -torch.inf)
            scores, best = candidates.flatten(1).topk(min(num_beams, len(tokens)))
            nodes = edges.flatten(1).gather(1, best)
            if step == len(self.levels) - 1:
                break

            parent = (rows * width + best // len(slots)).flatten()
            decoder_ids = tokens[nodes].reshape(-1, 1)
            # T5 caches self-attention K/V followed by cross-attention K/V.
            # All beams for one example share the same encoder and cross-attention.
            growing = nodes.size(1) != width
            if growing:
                hidden = hidden.index_select(0, parent)
                mask = mask.index_select(0, parent)
            cache = tuple(tuple(t.index_select(0, parent) if growing or i < 2 else t
                                for i, t in enumerate(layer)) for layer in output.past_key_values)
        return [[self.items[i] for i in row] for row in nodes.tolist()]
