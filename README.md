# ED2

**Unleash LLMs Potential for Sequential Recommendation by Coordinating Dual Dynamic Index Mechanism**

The Web Conference 2025 · Oral presentation

ED2 learns semantic IDs (SIDs) for both items and users. Two residual quantizers turn text embeddings into token sequences. A language model then predicts the next item's SID from a user's interaction history.

[Dataset](https://drive.google.com/drive/folders/1RcJ2M1l5zWPHYuGd9l5Gibcs5w5aI3y6) · [ED2-Single](https://huggingface.co/JayceAnova/Benchmark-Single/tree/main) · [ED2-Dual](https://huggingface.co/JayceAnova/Benchmark-Dual/tree/main) · [Citation](#citation)

<img width="2272" height="780" alt="ED2 architecture for joint user and item indexing" src="https://github.com/user-attachments/assets/ed9aeda2-c7ed-47bf-95ed-fb1622353931" />

This branch includes the P0 and P1 optimizations. The [Instruments pipeline](main.sh) uses the dual setup. ED2-Single omits user attributes and user-related fine-tuning tasks.

## Setup and CPU tests

The offline tests use a tiny, locally initialized LLaMA and synthetic data. You can run them without pretrained weights or a GPU.

```bash
git clone --branch codex/ed2-p1-performance https://github.com/Esperanto-mega/ED2.git
cd ED2
```

The CPU tests were run with Python 3.10 and PyTorch 2.5.1. Install PyTorch for your hardware, then run these commands from the repository root.

```bash
python -m pip install transformers==4.45.2 peft==0.13.2 accelerate==1.0.1 \
    wandb==0.21.0 sentencepiece protobuf safetensors numpy pandas scikit-learn tqdm
python -m unittest discover -s tests -v
```

For GPU training, also install DeepSpeed (`python -m pip install deepspeed`) in your CUDA environment. The launcher uses [ZeRO stage 2 with FP16](config/ds_z2_fp16.json). Distributed evaluation uses NCCL.

## Run the Instruments pipeline

### 1. Prepare the data and weights

Place the downloaded JSON files under `data/Instruments/`. Copy the reverse interaction history included in this repository into the same directory.

```bash
mkdir -p data/Instruments
cp -n Instruments.inter.user.json data/Instruments/
```

| File | Expected contents |
| --- | --- |
| `Instruments.item.json` | Item ID → `title` and `description` |
| `Instruments.user.json` | `user_explicit_preference[uid]` holds a list of strings. Each `user_vague_intention.train[uid]` entry needs `item`, `inters` and `querys` (at least two strings) |
| `Instruments.inter.json` | User ID → chronological list of item IDs |
| [`Instruments.inter.user.json`](Instruments.inter.user.json) | Item ID → ordered list of user IDs for UserSearch |

Set the paths in [`main.sh`](main.sh). `BASE_MODEL` defaults to `./llama-7b` and must contain a Hugging Face LLaMA checkpoint and tokenizer. Keep the base model and data accessible at the paths recorded during training. Reloading a joint checkpoint also reads them.

`ITEM_MODEL` and `USER_MODEL` each point to an initial RQ-VAE checkpoint containing a `state_dict`. The example uses `./best_collision_model.pth` for both. The input width must match the backbone's hidden size. The [default configuration](utils.py) uses four codebooks of 256 entries each and a code dimension of 32.

<details>
<summary>Preparing RQ-VAE checkpoints from embeddings</summary>

The standalone [RQ-VAE training example](index/run.sh) needs two adjustments before running it from `index/`.

1. Replace the example `.npy` path with a headerless TSV. [The loader](index/datasets.py) expects an ID, a tab and a space-separated embedding per line.
2. The loader returns FP16 tensors while the standalone model starts in FP32. In both the training and validation loops in [`index/trainer.py`](index/trainer.py), use `data = data.to(self.device, dtype=torch.float32)`.

The trainer writes `best_collision_model.pth` under a timestamped directory.

</details>

### 2. Train, index, fine-tune and evaluate

The launcher uses eight GPUs for training and evaluation and GPU 0 for indexing. Adjust each `--nproc_per_node` value for your machine. If you change datasets or base models, update the repeated assignments in later stages too. Each task in `--tasks` needs a corresponding entry in both `--train_prompt_sample_num` and `--train_data_sample_num`.

```bash
bash -e main.sh
```

| Stage | What runs | Default output |
| --- | --- | --- |
| Joint training | [`pre-train.py`](pre-train.py) trains the language model adapters and both RQ-VAEs on 12 tasks | Joint checkpoint and tokenizer in `./Instruments/` |
| Indexing | [`generate_indices.py`](generate_indices.py) encodes texts in batches and sends pooled vectors directly to the quantizers | `indices.item.json`, `indices.user.json` and `reindex.item.json` in `./Instruments/` |
| Supervised fine-tuning | [`fine-tune.py`](fine-tune.py) adds item collision suffixes and trains on nine tasks | PEFT adapter and tokenizer in `./Instruments/finetune/` |
| Sequential recommendation | [`evaluate-finetuned.py`](evaluate-finetuned.py) runs 10 beams across all 17 SeqRec prompts | `./Instruments/finetune/eval_result.json` |

The ZeRO-2 pipeline reads the Trainer outputs directly. The background `convert.sh` calls are optional. They may fail on a fresh checkout because the script lacks execute permission and resolves relative paths from `convert/`.

**Keep the generated indices with the fine-tuned adapter.** The [quantizer](index/models/vq.py) samples codes, so regenerating indices can change the IDs.

If three items share a code, their suffixes are `<p-0>`, `<p-1>` and `<p-2>`. When this is the largest group, `reindex.item.json` stores the count `3` and the launcher passes `--reindex 3`. Older files stored the largest suffix number, which is one less than the count.

## Evaluate an existing adapter on one GPU

Use the original base model, the fine-tuned directory and the indices from the same run. This example evaluates prompt 0 and writes a separate results file.

```bash
RUN=./Instruments
python evaluate-finetuned.py \
    --base_model ./llama-7b --ckpt_path "$RUN/finetune" \
    --data_path ./data --dataset Instruments --test_task seqrec \
    --index_file "$RUN/indices.item.json" --user_index_file "$RUN/indices.user.json" \
    --test_batch_size 1 --num_beams 10 --test_prompt_ids 0 \
    --results_file "$RUN/finetune/eval_prompt0.json"
```

Use `--test_prompt_ids all` to match the launcher's prompt coverage. The results include Hit@1/5/10 and NDCG@5/10 for each prompt, plus the mean, minimum and maximum across prompts.

## Build indices separately

For a joint checkpoint, run the following before fine-tuning. A separate output directory keeps existing indices intact.

```bash
python generate_indices.py --ckpt_path ./Instruments --save_path ./new-indices --device_map 0
```

To use this output for a new fine-tuning run, point `--index_file` and `--user_index_file` at the new JSON files and pass the `reindex` count from `./new-indices/reindex.item.json`.

To reuse existing embeddings, add both `--item_data_path` and `--user_data_path` to the indexing command with paths to headerless TSV files. This loads the RQ encoders and quantizers directly, skipping LLaMA. [`generate_embeddings.py`](generate_embeddings.py) supports TSV export with `--item_save_path` and `--user_save_path`.

## Training and inference costs

| Area | Behavior in this branch |
| --- | --- |
| Joint training | [Text encoding](rq_llama.py) groups similar lengths under a token budget and caches token IDs. Each forward pass recomputes embeddings with the current model. SID tokens are inserted on device. |
| Language modeling | Both training commands in `main.sh` enable [`--only_train_response`](response_loss.py). The decoder sees the full prompt. Only positions predicting supervised tokens pass through the full vocabulary projection. |
| Dataset memory | Tasks in each process [share source tables](dataset_utils.py). SeqRec, FusionSeqRec and UserSearch build training histories on demand, trading some per-example CPU work for lower memory use. |
| Indexing | The default path loads the joint model once and skips intermediate embedding files. |
| Beam search | [Evaluation](evaluate.py) shares the prompt KV cache through the penultimate token. Only the suffix follows beam reordering. Attention still creates temporary dense tensors for each layer. |
| Distributed metrics | Each rank processes a disjoint shard. One reduction per prompt combines counts and metric sums, including uneven final shards. |

**Optional vocabulary freezing.** Add [`--train_sid_rows_only`](sid_rows.py) to either training command to freeze the original rows of `embed_tokens` and `lm_head`. Within those tables, only the added rows need gradients and optimizer state. LoRA training continues. For a hidden size of 4,096 with 32,000 original tokens and 2,048 SID tokens, this reduces the trainable parameter count in the two tables from 278.9 million to 16.8 million before adding collision suffixes.

The option defaults to off because freezing the vocabulary can affect text generation. Checkpoints still contain full tables. Keep the same setting when restoring optimizer state.

**Comparing runs.** The `usersearch`, `user2pref` and `pref2user` fine-tuning tasks now insert each example's actual IDs and preferences into the templates. The CPU tests cover gradients, checkpoint reloads, index generation and ordered beam results. End-to-end LLaMA-7B throughput, peak GPU memory and recommendation quality still require a GPU run.

## Backbone experiments

| LLM Backbone | Scale | Hidden Dim | Vocab Size |
|--------------|-------|------------|------------|
| GPT-2        | 124M  | 768        | 50257      |
| Ministral    | 3B    | 4096       | 32000      |
| LLaMA-3      | 8B    | 4096       | 128256     |

<img width="835" alt="Backbone experiment results" src="https://github.com/user-attachments/assets/db633259-4187-4e0e-9447-f60f93596c2e" />

## Citation

```bibtex
@inproceedings{ed22025,
  title={{Unleash LLMs Potential for Sequential Recommendation by Coordinating Dual Dynamic Index Mechanism}},
  author={Jun Yin and Zhengxin Zeng and Mingzheng Li and Hao Yan and Chaozhuo Li and Weihao Han and Jianjin Zhang and Ruochen Liu and Hao Sun and Weiwei Deng and Feng Sun and Qi Zhang and Shirui Pan and Senzhang Wang},
  journal={Proceedings of the ACM on Web Conference},
  year={2025}
}
```
