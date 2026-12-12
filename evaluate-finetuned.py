import argparse
import json
import os
import sys

import torch
import transformers
import torch.distributed as dist
from peft import PeftModel
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import LlamaForCausalLM, LlamaTokenizer, LlamaConfig

from utils import *
from collator import TestCollator
from evaluate import build_sid_constraints, generate_topk, get_metrics_results, reduce_metrics

parser = argparse.ArgumentParser(description = 'rqllama-evaluate')
parser = parse_evaluate_args(parser)
args = parser.parse_args()

set_seed(args.seed)
world_size = int(os.environ.get("WORLD_SIZE", 1))
rank = int(os.environ.get("RANK", 0))
local_rank = int(os.environ.get("LOCAL_RANK", args.gpu_id))
torch.cuda.set_device(local_rank)
if rank == 0:
    print(vars(args))

if world_size > 1:
    dist.init_process_group(backend = "nccl")

device_map = {"": local_rank}
device = torch.device("cuda",local_rank)

tokenizer = LlamaTokenizer.from_pretrained(args.ckpt_path)
base_model = LlamaForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.float16, low_cpu_mem_usage = True, device_map = device_map)
base_model.resize_token_embeddings(len(tokenizer))
model = PeftModel.from_pretrained(base_model, args.ckpt_path, torch_dtype = torch.float16, device_map = device_map)

test_data = load_test_dataset(args)
if args.test_prompt_ids == "all":
    prompt_ids = range(len(test_data.prompts))
else:
    prompt_ids = [int(_) for _ in args.test_prompt_ids.split(",")]

if rank == 0:
    print("evaluate data num:", len(test_data))
collator = TestCollator(args, tokenizer)
blocked, items = build_sid_constraints(test_data.indices, tokenizer, device)
test_loader = DataLoader(
    test_data, 
    batch_size = args.test_batch_size, 
    collate_fn = collator,
    sampler = range(rank, len(test_data), world_size),
    num_workers = 4, 
    pin_memory = True
)

model.eval()

metrics = args.metrics.split(",")
all_prompt_results = []

print('prompts:', len(prompt_ids))

with torch.no_grad():
    for prompt_id in prompt_ids:
        if rank == 0:
            print("Start prompt: ",prompt_id)
        test_loader.dataset.set_prompt(prompt_id)
        sums = {m: 0.0 for m in metrics}
        count = 0

        for inputs, targets in tqdm(test_loader, disable=rank != 0):
            # Keep the requested beam width fixed for every example, even under memory pressure.
            topk = generate_topk(model, inputs.to(device), targets, args.num_beams,
                                 blocked, items, args.filter_items)
            count += len(targets)
            for metric, value in get_metrics_results(topk, metrics).items():
                sums[metric] += value

        metrics_results = reduce_metrics(sums, count, len(test_data), device)
        if rank == 0:
            all_prompt_results.append(metrics_results)
            print("======================================================")
            print("Prompt {} results: ".format(prompt_id), metrics_results)
            print("======================================================")
            print("")

if world_size > 1:
    dist.destroy_process_group()

if rank == 0:
    mean_results = {}
    min_results = {}
    max_results = {}

    for m in metrics:
        all_res = [_[m] for _ in all_prompt_results]
        mean_results[m] = sum(all_res)/len(all_res)
        min_results[m] = min(all_res)
        max_results[m] = max(all_res)

    print("======================================================")
    print("Mean results: ", mean_results)
    print("Min results: ", min_results)
    print("Max results: ", max_results)
    print("======================================================")

    save_data={}
    save_data["test_prompt_ids"] = args.test_prompt_ids
    save_data["mean_results"] = mean_results
    save_data["min_results"] = min_results
    save_data["max_results"] = max_results
    save_data["all_prompt_results"] = all_prompt_results

    with open(args.results_file, "w") as f:
        json.dump(save_data, f, indent = 4)
    print("Save file: ", args.results_file)
