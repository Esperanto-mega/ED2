from functools import wraps

import torch.nn.functional as F
from transformers import LlamaForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast


def response_loss(model, input_ids, attention_mask, labels, **kwargs):
    """Project only the hidden states predicting non-ignored response tokens."""
    kwargs["use_cache"] = False
    kwargs.pop("num_logits_to_keep", None)
    hidden = model.get_decoder()(input_ids=input_ids, attention_mask=attention_mask, **kwargs)[0]
    targets = labels[:, 1:].to(hidden.device)
    rows, positions = targets.ne(-100).nonzero(as_tuple=True)
    logits = model.get_output_embeddings()(hidden[rows, positions]).float()
    selected = targets[rows, positions].to(logits.device)
    # A fully truncated batch has no targets. Keep a differentiable zero loss.
    return F.cross_entropy(logits, selected, reduction="sum") / max(selected.numel(), 1)


class ResponseLlamaForCausalLM(LlamaForCausalLM):
    only_train_response = False

    @wraps(LlamaForCausalLM.forward)
    def forward(self, input_ids=None, attention_mask=None, *args, **kwargs):
        if not self.only_train_response or args or kwargs.get("labels") is None:
            return super().forward(input_ids, attention_mask, *args, **kwargs)
        loss = response_loss(self, input_ids, attention_mask, **kwargs)
        if kwargs.get("return_dict") is False:
            return (loss,)
        return CausalLMOutputWithPast(loss=loss)
