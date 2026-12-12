import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import LlamaConfig

from generate_embeddings import BATCH_SIZE, embedding_batches, load_model, parse_device
from rq_llama import ITEM_PREFIX, USER_PREFIX, build_rqvae


def tsv_batches(path, device):
    with open(path, encoding="utf-8") as source:
        while lines := list(islice(source, BATCH_SIZE)):
            ids, rows = zip(*(line.split("\t", 1) for line in lines))
            vectors = np.stack([np.fromstring(row, dtype=np.float16, sep=" ") for row in rows])
            yield ids, torch.from_numpy(vectors).to(device)


def load_quantizer(ckpt_path, kind, device):
    """Read just one encoder and codebooks for a precomputed embedding file."""
    root = Path(ckpt_path)
    model = build_rqvae(LlamaConfig.from_pretrained(root))
    del model.decoder
    prefix = f"{kind}_rqvae."
    keys = {prefix + key: key for key in model.state_dict()}
    for filename in ("model.safetensors", "pytorch_model.bin"):
        index = root / (filename + ".index.json")
        if index.exists():
            mapping = json.loads(index.read_text())["weight_map"]
            shards = {mapping[key] for key in keys}
            break
        if (root / filename).exists():
            shards = {filename}
            break
    else:
        raise FileNotFoundError(f"No ED2 model weights in {root}")

    weights = {}
    for shard in shards:
        if shard.endswith(".safetensors"):
            with safe_open(root / shard, framework="pt") as f:
                weights.update({keys[k]: f.get_tensor(k) for k in f.keys() if k in keys})
        else:
            state = torch.load(root / shard, map_location="cpu", weights_only=True, mmap=True)
            weights.update({keys[k]: state[k] for k in keys if k in state})
    model.load_state_dict(weights)
    return model.to(device=device, dtype=torch.float16).eval()


@torch.no_grad()
def write_indices(save_path, kind, rqvae, batches):
    prefix = ITEM_PREFIX if kind == "item" else USER_PREFIX
    counts = Counter()
    indices = {}
    for ids, vectors in batches:
        codes = rqvae.get_indices(vectors, use_sk=False)
        for key, row in zip(ids, codes.tolist()):
            sid = [prefix[level].format(code) for level, code in enumerate(row)]
            if kind == "item":
                sid.append(f"<p-{counts[tuple(row)]}>")
            counts[tuple(row)] += 1
            indices[key] = sid

    with open(save_path / f"indices.{kind}.json", "w", encoding="utf-8") as output:
        json.dump(indices, output)
    print(f"{kind}: {len(indices)} IDs, maximum code multiplicity {max(counts.values())}")
    if kind == "item":
        # Suffixes are zero-based. Fine-tuning needs the number of distinct tokens.
        with open(save_path / "reindex.item.json", "w") as output:
            json.dump({"reindex": max(counts.values())}, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index ED2 texts directly or use existing TSV embeddings")
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--item_data_path")
    parser.add_argument("--user_data_path")
    parser.add_argument("--save_path", type=Path, required=True)
    parser.add_argument("--device_map", type=parse_device, default="1", help="GPU index or cpu")
    args = parser.parse_args()
    if bool(args.item_data_path) != bool(args.user_data_path):
        parser.error("Provide both embedding files or neither")
    args.save_path.mkdir(parents=True, exist_ok=True)

    if not args.item_data_path:
        model = load_model(args.ckpt_path, args.device_map)
    for kind, path in [("item", args.item_data_path), ("user", args.user_data_path)]:
        if path:
            rqvae = load_quantizer(args.ckpt_path, kind, args.device_map)
            batches = tsv_batches(path, args.device_map)
        else:
            rqvae = getattr(model, f"{kind}_rqvae")
            batches = embedding_batches(model, kind)
        write_indices(args.save_path, kind, rqvae, batches)
