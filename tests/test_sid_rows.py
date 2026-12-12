import tempfile
import unittest
from pathlib import Path

import torch
from peft import PeftModel
from transformers import LlamaForCausalLM

from tests.test_joint_training import tiny_batch
from rq_llama import LlamaWithRQ
from sid_rows import train_sid_rows_only


class SidRowsTest(unittest.TestCase):
    def test_sid_gradients_match_full_tables(self):
        torch.manual_seed(9)
        with tempfile.TemporaryDirectory() as folder:
            joint, _ = tiny_batch(Path(folder))
        model = joint.model.eval()
        start = joint.base_vocab_size
        tokens = torch.tensor([[1, start, 5, start + 2, 3]])
        labels = torch.tensor([[-100, -100, 5, start + 2, 3]])
        tables = (model.get_input_embeddings(), model.get_output_embeddings())
        ref = model(input_ids=tokens, labels=labels).loss
        ref.backward()
        expected = [table.weight.grad[start:].clone() for table in tables]
        model.zero_grad()
        train_sid_rows_only(model, start)
        model.set_adapter("default")
        loss = model(input_ids=tokens, labels=labels).loss
        torch.testing.assert_close(loss, ref)
        loss.backward()
        for table, grad in zip(tables, expected):
            rows = table.modules_to_save.default
            self.assertFalse(rows.frozen.requires_grad)
            torch.testing.assert_close(rows.sid.grad, grad)

    def test_frozen_prefix_and_checkpoint_compatibility(self):
        torch.manual_seed(4)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            joint, batch = tiny_batch(root)
            model = joint.model.eval()
            start = joint.base_vocab_size
            tables = (model.get_input_embeddings(), model.get_output_embeddings())
            before = [table.weight.detach().clone() for table in tables]
            tokens = torch.tensor([[1, start, 5, start + 2, len(joint.tokenizer) - 1]])
            reference = model(input_ids=tokens).logits.detach()
            train_sid_rows_only(model, start)
            torch.testing.assert_close(model(input_ids=tokens).logits, reference)
            for table in tables:
                n = sum(p.numel() for p in table.parameters() if p.requires_grad)
                self.assertEqual(n, (len(joint.tokenizer) - start) * model.config.hidden_size)

            optimizer = torch.optim.AdamW(joint.parameters(), lr=0.01, weight_decay=0.1)
            joint.train()(**batch).loss.backward()
            optimizer.step()
            joint.eval()
            for table, original in zip(tables, before):
                self.assertTrue(torch.equal(original[:start], table.weight[:start]))
                self.assertFalse(torch.equal(original[start:], table.weight[start:]))

            # Both the joint checkpoint and PEFT adapter must load without split modules.
            expected = model(input_ids=tokens).logits.detach()
            joint.save_pretrained(root / 'joint')
            loaded = LlamaWithRQ.from_pretrained(root / 'joint')
            torch.testing.assert_close(loaded.model(input_ids=tokens).logits, expected)
            model.save_pretrained(root / 'adapter')
            base = LlamaForCausalLM.from_pretrained(root)
            base.resize_token_embeddings(len(joint.tokenizer))
            peft = PeftModel.from_pretrained(base, root / 'adapter')
            torch.testing.assert_close(peft(input_ids=tokens).logits, expected)

            # Trainer can restore the best full-table checkpoint into a split model.
            train_sid_rows_only(loaded.model, start)
            loaded.load_state_dict(joint.state_dict())
            torch.testing.assert_close(loaded.model(input_ids=tokens).logits, expected)
