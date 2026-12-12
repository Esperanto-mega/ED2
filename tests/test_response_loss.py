import unittest

import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig

from response_loss import ResponseLlamaForCausalLM


class ResponseLossTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2)
        self.base = ResponseLlamaForCausalLM(config)
        self.model = get_peft_model(self.base, LoraConfig(
            task_type="CAUSAL_LM", r=2, target_modules=["q_proj", "v_proj"],
            modules_to_save=["embed_tokens", "lm_head"],
        ))
        self.ids = torch.tensor([[1, 2, 3, 4, 0], [1, 5, 6, 7, 8]])
        self.mask = self.ids.ne(0).long()
        self.labels = torch.tensor([[-100, -100, 3, 4, -100], [-100, -100, -100, -100, 8]])

    def test_loss_and_gradients_match_full_logits(self):
        def run(only_response):
            self.base.only_train_response = only_response
            self.model.zero_grad(set_to_none=True)
            output = self.model(input_ids=self.ids, attention_mask=self.mask, labels=self.labels)
            output.loss.backward()
            grads = {name: p.grad for name, p in self.model.named_parameters() if p.requires_grad}
            return output, grads

        full, reference = run(False)
        rows = []
        hook = self.base.lm_head.register_forward_pre_hook(
            lambda _, args: rows.append(args[0].shape[0])
        )
        selected, grads = run(True)
        hook.remove()
        self.assertEqual(rows, [3])
        self.assertIsNone(selected.logits)
        torch.testing.assert_close(selected.loss, full.loss)
        for name, grad in reference.items():
            self.assertIsNotNone(grad, name)
            torch.testing.assert_close(grads[name], grad)

    def test_truncated_batch_has_finite_zero_loss(self):
        self.base.only_train_response = True
        loss = self.model(input_ids=self.ids, attention_mask=self.mask,
                          labels=torch.full_like(self.labels, -100)).loss
        loss.backward()
        self.assertEqual(loss.item(), 0)

    def test_inference_still_returns_logits(self):
        self.base.only_train_response = True
        out = self.model(input_ids=self.ids, attention_mask=self.mask, num_logits_to_keep=1)
        self.assertEqual(out.logits.shape, (2, 1, 32))
