"""Train added ED2 vocabulary rows and retain standard LLaMA / PEFT checkpoints."""

import torch
from torch import nn
from torch.nn import functional as F


class _SidRows(nn.Module):
    def __init__(self, module, start):
        super().__init__()
        weight = module.weight.detach()
        self.frozen = nn.Parameter(weight[:start], requires_grad=False)
        self.sid = nn.Parameter(weight[start:].clone())
        self.embedding = isinstance(module, nn.Embedding)

    def requires_grad_(self, requires_grad=True):
        # PEFT re-enables the active module when selecting an adapter.
        self.sid.requires_grad_(requires_grad)
        return self

    @property
    def weight(self):
        # Materialize a full table only for export, never during a training forward.
        return torch.cat((self.frozen, self.sid))

    def forward(self, x):
        if self.embedding:
            start = self.frozen.size(0)
            old = F.embedding(x.clamp_max(start - 1), self.frozen)
            new = F.embedding((x - start).clamp_min(0), self.sid)
            return torch.where((x < start).unsqueeze(-1), old, new)
        # Old tokens still contribute to the full-vocabulary normalization and
        # to the gradient flowing back through the hidden states.
        return torch.cat((F.linear(x, self.frozen), F.linear(x, self.sid)), dim=-1)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        weight = self.weight
        destination[prefix + "weight"] = weight if keep_vars else weight.detach()

    def _load_from_state_dict(self, state_dict, prefix, *args):
        weight = state_dict.pop(prefix + "weight", None)
        if weight is not None:
            start = self.frozen.size(0)
            state_dict[prefix + "frozen"] = weight[:start]
            state_dict[prefix + "sid"] = weight[start:]
        super()._load_from_state_dict(state_dict, prefix, *args)


def train_sid_rows_only(model, base_vocab_size):
    """Split ED2's active PEFT tables before Trainer creates its optimizer."""
    for table in (model.get_input_embeddings(), model.get_output_embeddings()):
        if not hasattr(table, "modules_to_save"):
            raise ValueError("--train_sid_rows_only requires embed_tokens and lm_head in modules_to_save")
        active = table.active_adapter
        table.modules_to_save[active] = _SidRows(table.modules_to_save[active], base_vocab_size)
