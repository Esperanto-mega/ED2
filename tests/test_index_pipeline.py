import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch

from generate_embeddings import embedding_batches, write_embeddings
from generate_indices import load_quantizer, tsv_batches, write_indices
from tests.test_joint_training import tiny_batch


class IndexPipelineTest(unittest.TestCase):
    def test_order_and_suffixes_across_batches(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model, _ = tiny_batch(root)
            model.eval()
            model.item_texts = {str(700 - i): model.item_texts[str(i % 5)] for i in range(65)}
            quantizer = Mock()
            quantizer.get_indices.side_effect = lambda x, use_sk: torch.zeros(len(x), 2, dtype=torch.long)
            write_indices(root, 'item', quantizer, embedding_batches(model, 'item'))
            self.assertEqual([len(c.args[0]) for c in quantizer.get_indices.call_args_list], [64, 1])
            self.assertFalse(model._text_tokens)
            items = json.loads((root / 'indices.item.json').read_text())
            self.assertEqual(list(items), list(model.item_texts))
            self.assertEqual(items['700'], ['<a-0>', '<b-0>', '<p-0>'])
            self.assertEqual(items['636'][-1], '<p-64>')
            self.assertEqual(json.loads((root / 'reindex.item.json').read_text()), {'reindex': 65})

            write_indices(root, 'user', quantizer, embedding_batches(model, 'user'))
            users = json.loads((root / 'indices.user.json').read_text())
            self.assertEqual(users['0'], ['<z-0>', '<y-0>'])

    def test_legacy_tsv_matches_direct_quantization(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model, _ = tiny_batch(root)
            model.eval().half()
            model.save_pretrained(root / 'checkpoint', max_shard_size='4KB')
            for kind in ['item', 'user']:
                rqvae = load_quantizer(root / 'checkpoint', kind, 'cpu')
                self.assertFalse(hasattr(rqvae, 'decoder'))
                path = root / f'{kind}.tsv'
                ids, vectors = next(embedding_batches(model, kind))
                write_embeddings(path, [(ids, vectors)])
                keys, restored = next(tsv_batches(path, 'cpu'))
                self.assertEqual(list(keys), ids)
                self.assertTrue(torch.equal(vectors, restored))

                torch.manual_seed(42)
                direct = getattr(model, f'{kind}_rqvae').get_indices(vectors)
                torch.manual_seed(42)
                self.assertTrue(torch.equal(direct, rqvae.get_indices(restored)))
