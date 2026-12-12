import argparse
from itertools import islice

import torch
from tqdm import tqdm

from rq_llama import LlamaWithRQ


# Keep the quantizer's original batch boundaries, including the final partial batch.
BATCH_SIZE = 64


def parse_device(value):
    return torch.device(f"cuda:{value}" if value.isdecimal() else value)


def load_model(ckpt_path, device):
    return LlamaWithRQ.from_pretrained(
        ckpt_path, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map={"": device}
    ).eval()


def embedding_batches(model, kind):
    texts = model.item_texts if kind == "item" else model.user_texts
    keys = iter(tqdm(texts, desc=f"Encoding {kind}"))
    while ids := list(islice(keys, BATCH_SIZE)):
        # The token-budget encoder restores input order after length bucketing.
        yield ids, model._encode_texts([(kind, key) for key in ids], cache=False)


def write_embeddings(path, batches):
    """Stream legacy TSV exports when explicitly requested."""
    with open(path, "w", encoding="utf-8") as output:
        for ids, embeddings in batches:
            for key, row in zip(ids, embeddings.cpu().tolist()):
                output.write(key + "\t" + " ".join(map(str, row)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export ED2 embeddings as TSV")
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--item_save_path", required=True)
    parser.add_argument("--user_save_path", required=True)
    parser.add_argument("--device_map", type=parse_device, default="1", help="GPU index or cpu")
    args = parser.parse_args()

    model = load_model(args.ckpt_path, args.device_map)
    write_embeddings(args.item_save_path, embedding_batches(model, "item"))
    write_embeddings(args.user_save_path, embedding_batches(model, "user"))
