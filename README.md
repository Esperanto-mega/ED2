<div align="center">

# ED2

**Unleash LLMs Potential for Sequential Recommendation**<br>
**by Coordinating Dual Dynamic Index Mechanism**

*The Web Conference 2025 &nbsp;·&nbsp; Oral Presentation*

[**Dataset**](https://drive.google.com/drive/folders/1RcJ2M1l5zWPHYuGd9l5Gibcs5w5aI3y6) &nbsp;·&nbsp; [**ED2-Single**](https://huggingface.co/JayceAnova/Benchmark-Single/tree/main) &nbsp;·&nbsp; [**ED2-Dual**](https://huggingface.co/JayceAnova/Benchmark-Dual/tree/main)

</div>

ED2 learns semantic IDs (SIDs) for **both users and items**. Two residual quantizers turn text embeddings into token sequences. A language model uses the user's interaction history to predict the next item's SID.

<p align="center">
  <img width="100%" alt="ED2 architecture for joint user and item indexing" src="https://github.com/user-attachments/assets/ed9aeda2-c7ed-47bf-95ed-fb1622353931" />
</p>

<div align="center">

[ED2-T5-Single](#ed2-t5-single) · [ED2-T5-Dual](#ed2-t5-dual) · [Results](#backbone-experiments) · [Quick start](#quick-start) · [Training](#training) · [Indexing](#indexing) · [Evaluation](#evaluation) · [Performance](#performance) · [Citation](#citation)

</div>

## ED2-T5

[ED2-T5](ed2_t5.py) trains a compact encoder-decoder from scratch using the [TIGER backbone settings](https://arxiv.org/pdf/2305.05065#page=6). The `ed2-t5-single` branch supports two variants. Both keep indexer warm-up, four-level HVQAE, independent m-GTR weights and catalog-constrained decoding. The backbone experiments below describe the original LLM runs.

| Variant | Dynamic index | Training tasks · joint / fixed | Recommendation input |
| --- | --- | --- | --- |
| **ED2-T5-Single** · `--variant single` | Items | 9 / 6 with complete metadata | Chronological item history |
| **ED2-T5-Dual** · `--variant dual` (default) | Items and users | Up to 5 / 5 | User ID and chronological item history |

The shared T5 has four encoder and four decoder layers, hidden size 128, FFN size 1,024 and six 64-dimensional attention heads. On Instruments with 4,096 text tokens, Single has about **5.12M** T5 parameters and Dual about **5.25M** before collision suffixes. Each indexer adds about 132K parameters during joint training.

### ED2-T5-Single

Single follows the task lists in the [Benchmark-Single joint training script](https://huggingface.co/JayceAnova/Benchmark-Single/blob/main/instruments_pretrain.sh) and [fixed-index fine-tuning script](https://huggingface.co/JayceAnova/Benchmark-Single/blob/main/instruments_finetune.sh). It uses short task markers in place of natural-language instructions. User keys group histories and link search queries and profiles to training examples. **Only items receive SIDs.** Search and profile text supervise training, while recommendation works for an unseen user with a known item history.

Install PyTorch for your device, then run the following from the repository root. Place `Instruments.inter.json`, `Instruments.item.json` and `Instruments.user.json` from the [dataset](https://drive.google.com/drive/folders/1RcJ2M1l5zWPHYuGd9l5Gibcs5w5aI3y6) in `data/Instruments/`. Use profiles derived only from training interactions. Single ignores the reverse buyer file.

```bash
python -m pip install transformers==4.45.2 numpy scikit-learn
RUN=./runs/t5-single
python ed2_t5.py train --variant single --dataset Instruments --data_path ./data \
    --output_dir "$RUN" --batch_size 128 --warmup_epochs 1 --warmup_lr 1e-3 \
    --joint_epochs 1 --lr 5e-4 --beta1 0.5 --beta2 1.0 --epochs 20
python ed2_t5.py evaluate --checkpoint "$RUN" --data_path ./data --split test --num_beams 20
python ed2_t5.py recommend --checkpoint "$RUN" --history 0 1 2 --top_k 10
```

The example uses 20 fixed epochs and 20 evaluation beams to match the reference scripts. The CLI defaults to 10 for each. For a short check, set `--epochs 1`. If GPU memory is limited, reduce `--batch_size`. The longer text targets make the multi-task batches more expensive than SID-only prediction.

| [Single task](t5_single.py) | Encoder input → decoder target | Joint | Fixed |
| --- | --- | :---: | :---: |
| `seqrec` | Item SID history → next item SID | ✓ | ✓ |
| `itemsearch` | Query, profile or both + item SID history → matching item SID | ✓ | ✓ |
| `preferenceobtain` | Item SID history → profile summary | ✓ | ✓ |
| `item2index` | Title or description → item SID | ✓ | ✓ |
| `index2item` | Item SID with field marker → requested title or description | ✓ | ✓ |
| `query2item` | Search query alone → matching item SID | ✓ | |
| `inters2title` | Item SID history → next title | ✓ | |
| `inters2description` | Item SID history → next description | ✓ | |
| `intertitles2item` | Historical titles → next item SID | ✓ | |
| `fusionseqrec` | One of the preceding three directions per batch | | ✓ |

Single shares the same lazy training windows across the three history tasks. The fixed stage visits each window once for `fusionseqrec`. Empty descriptions are skipped for description targets and fall back to titles in mixed batches. A local byte-level BPE tokenizer uses catalog text and training-only queries and profiles. It encodes at most 64 tokens per field and keeps the most recent 128 tokens for title histories.

Before fitting BPE, the loader requires the nonempty search history plus its target to match an exact prefix of the training sequence. It excludes validation and test interactions. The profile source has no split label, so its provenance must be verified separately. Missing metadata disables the corresponding auxiliary tasks. Check `joint_tasks` and `fixed_tasks` in `run.json` for actual counts.

To train on fixed IDs, add `--index_dir DIR`. Single accepts `indices.item.json` or the original `indices.json` with unique, equal-length token lists. Histories alone suffice for SeqRec when metadata is absent. A Single run saves the model, `indices.item.json`, `sid_vocab.json`, `run.json` and, when text is used, `text_tokenizer.json`. Evaluation and recommendation detect the variant from the checkpoint. Older checkpoints load as Dual.

### ED2-T5-Dual

Install PyTorch for your device, then run the following from the repository root.

```bash
python -m pip install transformers==4.45.2 numpy scikit-learn
```

Download the [data](https://drive.google.com/drive/folders/1RcJ2M1l5zWPHYuGd9l5Gibcs5w5aI3y6) and place the following files in `data/Instruments/`. Use `cp -n Instruments.inter.user.json data/Instruments/` to copy the bundled reverse mapping.

| File | Contents |
| --- | --- |
| `Instruments.inter.json` | User ID → chronological item IDs. Use at least three events per user. The final two are held out for validation and test. |
| `Instruments.inter.user.json` | Optional item → buyer order. Missing entries use forward-file order, which cannot recover cross-user timestamps. |
| `Instruments.item.json` | Item ID → `title` and `description` for the item indexer. |
| `Instruments.user.json` | `user_explicit_preference[user]` lists for the user indexer and profile task. Optional `user_vague_intention.train[user]` records provide `inters`, `item` and `querys` for the implicit tasks. |

**Use profiles derived only from training events.** The profile strings contain no split information, so their provenance cannot be checked by the loader.

```bash
python ed2_t5.py train --dataset Instruments --data_path ./data \
    --output_dir ./runs/t5 --batch_size 128 \
    --warmup_epochs 1 --warmup_lr 1e-3 \
    --joint_epochs 1 --lr 5e-4 --beta1 0.5 --beta2 1.0 --epochs 10
```

Choose an empty output directory. Training uses CUDA when available, with BF16 for T5 prediction on supported GPUs. Pass `--device cpu` to force CPU execution.

| Stage | Default | What gets trained |
| --- | --- | --- |
| Indexer warm-up | 1 epoch · AdamW at 1e-3 | Both HVQAEs visit each entity once per epoch using reconstruction, codebook and commitment losses. T5 is created afterwards. Set `--warmup_epochs 0` to skip this stage. |
| Joint training | 1 epoch · AdamW at 5e-4 | Both indexers and T5 train together with generation, HVQAE and m-GTR losses. |
| Fixed SID training | 10 epochs · AdamW at 5e-4 | T5 trains with generation loss on exported indices. Each item receives a collision suffix. The lowest SeqRec validation loss selects the checkpoint. |

**Reuse existing indices.** Point `--index_dir` at a directory containing `indices.item.json` and `indices.user.json`. Keep the item suffixes. This skips warm-up, joint training and m-GTR. Only the forward histories and indices are required. Available preference tasks run automatically when the user file is present.

```bash
python ed2_t5.py train --dataset Instruments --data_path ./data \
    --index_dir ./Instruments --output_dir ./runs/t5-fixed --epochs 10
```

### Dual training tasks

Joint and fixed SID epochs shuffle batches across all available tasks. Each row is visited once per epoch. Histories keep the most recent `--max_history` entries (default 20). Each target ends with EOS.

| Task | Encoder input | Decoder target |
| --- | --- | --- |
| SeqRec | User SID + chronological item SIDs | Next item SID |
| [User Co-Purchase](t5_copurchase.py) | Item SID + previous distinct training buyer SIDs | Another buyer SID |
| Implicit · `history2query` | Task marker + item history before a search | Search query |
| Implicit · `query2item` | Task marker + user SID + search query | Matching item SID |
| Explicit · `preferenceobtain` | Task marker + item history | Preference summary |

[Preference examples](t5_preferences.py) use the query variant of the paper's implicit task. The loader checks that the **entire** search history followed by the target item is a prefix of the user's training sequence before truncation or tokenizer fitting. It ignores test records. Empty search histories contribute only to `query2item`. The profile task follows ED2's `sequence[:-3]` convention, falling back to the sole training event for three-event users. Both history-to-text tasks omit the profile-derived user SID.

When alternatives exist, each task samples one query or profile per row per epoch. A local byte-level BPE tokenizer learns up to 4,096 tokens from the retained texts, with a 64-token limit per text. `preference_tokenizer.json` stores it alongside the checkpoint. Local text ID `i` maps to `<text-i>` in `sid_vocab.json`. Training logs and `run.json` report active task counts and training settings.

### HVQAE and m-GTR in both variants

[Each indexer](t5_index.py) projects fixed 128-dimensional TF-IDF/SVD features to 64 dimensions. [HVQAE](t5_hvqae.py) initializes four residual codebooks with K-means, each with up to 256 entries. Following Eqs. (3)–(5), each level predicts a unit mean direction and a positive concentration, samples a [von Mises–Fisher direction](t5_vmf.py), draws a categorical code and subtracts its codeword from the residual. Export uses the mean direction and argmax at every level for repeatable SIDs.

The sampler rescales the direction by the current residual norm `r` so the categorical logits use the same geometry as residual K-means. Each logit is proportional to negative squared Euclidean distance with scale `8 / max(r², 1e-4)`. At `r ≤ 1e-5`, both training and export choose the minimum-norm codeword. This avoids injecting a large codeword after exact reconstruction. Training uses straight-through Gumbel-softmax for the hard draw. Gradients through the accepted vMF proposal omit the rejection correction and are approximate. The discrete SIDs sent to T5 carry no gradients. The indexers retain reconstruction and quantization losses alongside the paper's generation and m-GTR terms.

$$
L = L_{\mathrm{generation}} + \sum_{b\in\mathrm{active}} L_{\mathrm{HVQAE},b} + \beta_1 L_{\mathrm{ID}} + \beta_2 L_{\mathrm{Token}}
$$

| Setting | Default | Supervision during joint training |
| --- | ---: | --- |
| `--beta1` | 0.5 | Eq. (8) pairs each mean-pooled T5 SID representation with the entity's original text features. |
| `--beta2` | 1.0 | Eqs. (9)–(10) pair each residual with its selected codeword at every level, weighting the denominator by inverse residual similarity. |

Each branch uses all distinct entities of its type in the batch, including targets. Both m-GTR terms average over the active branches. Single always applies the full weights to items. Dual history-to-text batches also use only the item branch. Each term is a negative mean probability. Set either coefficient to zero to disable its term.

The implementation uses shifted cosine similarity `(1 + cosine) / 2` for m-GTR. It treats vectors with norm at most `1e-5` as having no direction, floors the weights at `1e-6` before taking reciprocals and sets each self-weight to 1.

### Evaluate and recommend with Dual

```bash
RUN=./runs/t5
python ed2_t5.py evaluate --checkpoint "$RUN" --data_path ./data --split test
python ed2_t5.py recommend --checkpoint "$RUN" --user_id 0 --history 0 1 2 --top_k 10
```

For Dual, keep the T5 checkpoint, both exported indices, `sid_vocab.json` and `run.json` together. Use IDs from your catalog and pass the history from oldest to newest. [Beam search](t5_beam.py) follows valid catalog prefixes through the collision suffix and scores EOS. It returns distinct item IDs and allows repeat purchases. Evaluation writes Hit@1/5/10 and NDCG@5/10 to `test_metrics.json`. Use `--split valid` for validation. The recommendation command needs only the saved run directory.

Run the offline T5 tests with `python -m unittest discover -s tests -p 'test_*t5*.py' -v`. The following sections document the original LLaMA pipeline.

## Backbone experiments

ED2 scores higher than LC-Rec on **all five metrics** for each backbone. LLaMA-3 achieves the highest scores, while Ministral shows the largest relative gain at **+68.49% on Hit@1**.

<div align="center">

| <sub>Metric</sub> | <sub>GPT-2 (124M)</sub> | <sub>Ministral (4B)</sub> | <sub>LLaMA-3 (8B)</sub> |
| :--- | :---: | :---: | :---: |
| <sub>**Hit@1**</sub> | **0.0178** <sup>+44.74%</sup> | **0.0661** <sup>+68.49%</sup> | **0.0715** <sup>+45.08%</sup> |
| <sub>**Hit@5**</sub> | **0.0568** <sup>+11.32%</sup> | **0.0907** <sup>+24.43%</sup> | **0.1004** <sup>+27.41%</sup> |
| <sub>**Hit@10**</sub> | **0.1006** <sup>+54.59%</sup> | **0.1093** <sup>+5.70%</sup> | **0.1181** <sup>+17.24%</sup> |
| <sub>**NDCG<wbr>@5**</sub> | **0.0367** <sup>+18.94%</sup> | **0.0787** <sup>+42.16%</sup> | **0.0861** <sup>+33.70%</sup> |
| <sub>**NDCG<wbr>@10**</sub> | **0.0506** <sup>+42.74%</sup> | **0.0833** <sup>+27.89%</sup> | **0.0919** <sup>+28.64%</sup> |

<sub>Each cell shows the <b>ED2 score</b> and the reported relative gain over LC-Rec.</sub>

</div>

<details>
<summary><strong>Baseline scores and model details</strong></summary>

<div align="center">

**LC-Rec baseline**

| <sub>Metric</sub> | <sub>GPT-2 (124M)</sub> | <sub>Ministral (4B)</sub> | <sub>LLaMA-3 (8B)</sub> |
| :--- | ---: | ---: | ---: |
| <sub>**Hit@1**</sub> | 0.0123 | 0.0392 | 0.0493 |
| <sub>**Hit@5**</sub> | 0.0510 | 0.0729 | 0.0788 |
| <sub>**Hit@10**</sub> | 0.0651 | 0.1034 | 0.1007 |
| <sub>**NDCG<wbr>@5**</sub> | 0.0309 | 0.0554 | 0.0644 |
| <sub>**NDCG<wbr>@10**</sub> | 0.0354 | 0.0652 | 0.0714 |

**Model configurations**

| <sub>Backbone</sub> | <sub>Scale</sub> | <sub>Hidden size</sub> | <sub>Vocab size</sub> |
| :--- | ---: | ---: | ---: |
| **GPT-2** | 124M | 768 | 50,257 |
| **Ministral** | 4B | 4,096 | 32,000 |
| **LLaMA-3** | 8B | 4,096 | 128,256 |

</div>

Scores are shown to four decimal places. Recomputing gains from these rounded values can give slightly different percentages from the [original results table](https://github.com/user-attachments/assets/db633259-4187-4e0e-9447-f60f93596c2e).

</details>

## Quick start

The offline tests build a tiny LLaMA locally and use synthetic data. You can run them without pretrained weights or a GPU.

```bash
git clone --branch ed2-t5_p0 https://github.com/Esperanto-mega/ED2.git
cd ED2
```

Install PyTorch for your hardware, then run the following from the repository root. We tested this setup with **Python 3.10** and **PyTorch 2.5.1**.

```bash
python -m pip install transformers==4.45.2 peft==0.13.2 accelerate==1.0.1 \
    wandb==0.21.0 sentencepiece protobuf safetensors numpy pandas scikit-learn tqdm
python -m unittest discover -s tests -v
```

For GPU training, install DeepSpeed (`python -m pip install deepspeed`) in your CUDA environment. The launcher uses [ZeRO stage 2 with FP16](config/ds_z2_fp16.json). Distributed evaluation uses NCCL.

## Training

The [Instruments pipeline](main.sh) uses **ED2-Dual**. ED2-Single omits the user index and buyer prediction. Its published training scripts include search and profile text supervision.

### 1. Prepare the data

Place the downloaded JSON files under `data/Instruments/`. Copy the reverse interaction history from this repository into the same directory.

```bash
mkdir -p data/Instruments
cp -n Instruments.inter.user.json data/Instruments/
```

| File | Expected contents |
| :--- | :--- |
| `Instruments.item.json` | Item ID → `title` and `description` |
| `Instruments.user.json` | `user_explicit_preference[uid]` holds a list of strings. Each `user_vague_intention.train[uid]` entry needs `item`, `inters` and `querys` (at least two strings) |
| `Instruments.inter.json` | User ID → chronological list of item IDs |
| [`Instruments.inter.user.json`](Instruments.inter.user.json) | Item ID → ordered list of user IDs for UserSearch |

### 2. Set the model paths

Configure these variables in [`main.sh`](main.sh). Keep the base model and dataset at their recorded paths so the joint checkpoint can reload them.

| Variable | Default | Required input |
| :--- | :--- | :--- |
| `BASE_MODEL` | `./llama-7b` | Hugging Face LLaMA checkpoint and tokenizer |
| `ITEM_MODEL` | `./best_collision_model.pth` | Item RQ-VAE checkpoint with a `state_dict` |
| `USER_MODEL` | `./best_collision_model.pth` | User RQ-VAE checkpoint with a `state_dict` |

Each RQ-VAE's input width must match the backbone's hidden size. The [default configuration](utils.py) uses four codebooks of 256 entries each and a code dimension of 32.

<details>
<summary><strong>Prepare RQ-VAE checkpoints from embeddings</strong></summary>

The standalone [RQ-VAE training example](index/run.sh) needs two adjustments before running it from `index/`.

1. Replace the example `.npy` path with a headerless TSV. [The loader](index/datasets.py) expects an ID, a tab and a space-separated embedding per line.
2. The loader returns FP16 tensors while the standalone model starts in FP32. In both the training and validation loops in [`index/trainer.py`](index/trainer.py), use `data = data.to(self.device, dtype=torch.float32)`.

The trainer writes `best_collision_model.pth` under a timestamped directory.

</details>

### 3. Run the pipeline

The launcher uses **eight GPUs** for training and evaluation and **GPU 0** for indexing. Adjust each `--nproc_per_node` value for your machine.

```bash
bash -e main.sh
```

All paths in the output column are relative to `./Instruments/`.

| Stage | Entry point | Output |
| :--- | :--- | :--- |
| **Joint training** · 12 tasks | [`pre-train.py`](pre-train.py) | Joint checkpoint and tokenizer |
| **Indexing** · users and items | [`generate_indices.py`](generate_indices.py) | `indices.item.json`, `indices.user.json`, `reindex.item.json` |
| **Fine-tuning** · 9 tasks | [`fine-tune.py`](fine-tune.py) | PEFT adapter and tokenizer in `finetune/` |
| **Evaluation** · 17 prompts | [`evaluate-finetuned.py`](evaluate-finetuned.py) | `finetune/eval_result.json` |

<details>
<summary><strong>Customize the launcher and check intermediate outputs</strong></summary>

- If you change datasets or base models, update the repeated assignments in later stages too.
- Each task in `--tasks` needs a corresponding entry in both `--train_prompt_sample_num` and `--train_data_sample_num`.
- The ZeRO-2 pipeline reads the Trainer outputs directly. The background `convert.sh` calls are optional. They may fail on a fresh checkout because the script lacks execute permission and resolves relative paths from `convert/`.

</details>

## Indexing

> [!IMPORTANT]
> **Keep both index files with the fine-tuned adapter.** The [quantizer](index/models/vq.py) samples codes. Rebuilding the indices can change which IDs the adapter sees.

The pipeline builds both indices automatically. To index a joint checkpoint separately before fine-tuning, choose a fresh output directory.

```bash
python generate_indices.py --ckpt_path ./Instruments --save_path ./new-indices --device_map 0
```

For a new fine-tuning run, use the files in `./new-indices/`.

| Fine-tuning argument | Value |
| :--- | :--- |
| `--index_file` | `./new-indices/indices.item.json` |
| `--user_index_file` | `./new-indices/indices.user.json` |
| `--reindex` | The `reindex` count in `./new-indices/reindex.item.json` |

<details>
<summary><strong>Collision suffixes and existing TSV embeddings</strong></summary>

**Collision suffixes.** If three items share a code, their suffixes are `<p-0>`, `<p-1>` and `<p-2>`. When this is the largest group, `reindex.item.json` stores the count `3` and the launcher passes `--reindex 3`. Older files stored the largest suffix number, which is one less than the count.

**TSV support.** To reuse existing embeddings, add both `--item_data_path` and `--user_data_path` to the indexing command with paths to headerless TSV files. This loads the RQ encoders and quantizers directly, skipping LLaMA. [`generate_embeddings.py`](generate_embeddings.py) supports TSV export with `--item_save_path` and `--user_save_path`.

</details>

## Evaluation

To evaluate an existing adapter on **one GPU**, use the original base model, fine-tuned directory and indices from the same run. This example evaluates prompt 0 and writes a separate results file.

```bash
RUN=./Instruments
python evaluate-finetuned.py \
    --base_model ./llama-7b --ckpt_path "$RUN/finetune" \
    --data_path ./data --dataset Instruments --test_task seqrec \
    --index_file "$RUN/indices.item.json" --user_index_file "$RUN/indices.user.json" \
    --test_batch_size 1 --num_beams 10 --test_prompt_ids 0 \
    --results_file "$RUN/finetune/eval_prompt0.json"
```

Use `--test_prompt_ids all` to match the launcher's **17 SeqRec prompts** and keep `--num_beams 10`. The output contains Hit@1/5/10 and NDCG@5/10 for each prompt, plus the mean, minimum and maximum across prompts.

## Performance

This branch includes the P0 and P1 optimizations.

| Area | How it works |
| :--- | :--- |
| **Joint training** | [Text encoding](rq_llama.py) groups similar lengths under a token budget and caches token IDs. Each forward pass recomputes embeddings with the current model. SID tokens are inserted on device. |
| **Language modeling** | Both training commands enable [`--only_train_response`](response_loss.py). The decoder sees the full prompt. Only positions predicting supervised tokens pass through the full vocabulary projection. |
| **Dataset memory** | Tasks in each process [share source tables](dataset_utils.py). SeqRec, FusionSeqRec and UserSearch build training histories on demand, trading some per-example CPU work for lower memory use. |
| **Indexing** | The default path loads the joint model once and sends pooled vectors directly to the quantizers, skipping intermediate embedding files. |
| **Beam search** | [Evaluation](evaluate.py) shares the prompt KV cache through the penultimate token. Only the suffix follows beam reordering. Attention still creates temporary dense tensors for each layer. |
| **Distributed metrics** | Each rank processes a disjoint shard. One reduction per prompt combines counts and metric sums, including uneven final shards. |

### Optional vocabulary freezing

Add [`--train_sid_rows_only`](sid_rows.py) to either training command to freeze the original rows of `embed_tokens` and `lm_head`. Within those tables, only the added rows need gradients and optimizer state. LoRA training continues.

For a hidden size of 4,096 with 32,000 original tokens and 2,048 SID tokens, the two tables go from **278.9 million to 16.8 million trainable parameters** before adding collision suffixes.

The option defaults to off because freezing the vocabulary can affect text generation. Checkpoints still contain full tables. Keep the same setting when restoring optimizer state.

### Comparing runs

The `usersearch`, `user2pref` and `pref2user` fine-tuning tasks now insert each example's actual IDs and preferences into the templates. The CPU tests cover gradients, checkpoint reloads, index generation and ordered beam results. Measuring end-to-end LLaMA-7B throughput, peak GPU memory and recommendation quality on this branch still requires a GPU run.

## Citation

```bibtex
@inproceedings{ed22025,
  title={{Unleash LLMs Potential for Sequential Recommendation by Coordinating Dual Dynamic Index Mechanism}},
  author={Jun Yin and Zhengxin Zeng and Mingzheng Li and Hao Yan and Chaozhuo Li and Weihao Han and Jianjin Zhang and Ruochen Liu and Hao Sun and Weiwei Deng and Feng Sun and Qi Zhang and Shirui Pan and Senzhang Wang},
  journal={Proceedings of the ACM on Web Conference},
  year={2025}
}
```

---

<div align="center">

If you find **ED2** useful, please [give the repository a star](https://github.com/Esperanto-mega/ED2) ⭐<br>
For questions or suggestions, [open an issue](https://github.com/Esperanto-mega/ED2/issues) or email the authors at [Junmay.yin@connect.polyu.hk](mailto:Junmay.yin@connect.polyu.hk).

</div>
