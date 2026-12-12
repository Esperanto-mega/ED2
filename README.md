Unleash LLMs Potential for Sequential Recommendation by Coordinating Dual Dynamic Index Mechanism. WebConf 2025 (Oral).
<img width="2272" height="780" alt="" src="https://github.com/user-attachments/assets/ed9aeda2-c7ed-47bf-95ed-fb1622353931" />

- --

**Environment setup**: pip install scikit-learn; pip install pandas; pip install deepgnn-torch==0.1.60 deepgnn-ge==0.1.60; pip install wandb==0.17.5; pip install peft; pip install accelerate; pip install openai; pip install Jinja2; pip install transformers==4.45.2

**Dataset**: https://drive.google.com/drive/folders/1RcJ2M1l5zWPHYuGd9l5Gibcs5w5aI3y6

ED2-**Single** Repo: https://huggingface.co/JayceAnova/Benchmark-Single/tree/main

ED2-**Dual** Repo: https://huggingface.co/JayceAnova/Benchmark-Dual/tree/main

**NOTE**: The Single Repo does not use user attributes, and no user-related tasks are added during SFT. The user dataset is in **Instruments.inter.user.json**.

**Reproduction**:
1. Pretrain RQ-VAE and save the checkpoint: Script locates at ED2/index/run.sh.
2. Set the model, checkpoint and dataset paths in `main.sh`. It runs `pre-train.py`, `generate_indices.py`, `fine-tune.py` and `evaluate-finetuned.py` in order.

### Training and inference

- Training tasks share source tables within each process. SeqRec, FusionSeqRec and UserSearch construct training histories at retrieval time. The `usersearch`, `user2pref` and `pref2user` fine-tuning tasks now use each example's actual IDs and text in place of literal template fields.
- Both training scripts accept `--train_sid_rows_only`. By default both vocabulary tables are fully trainable. This option freezes their original rows and trains the added ID rows, including collision suffixes during fine-tuning. LoRA and RQ training are unchanged. This can affect text tasks. Saved weights use the standard full tables. Keep the same setting when restoring optimizer state.
- To build both indices from a joint checkpoint in one pass, run `python generate_indices.py --ckpt_path "$CKPT_PATH" --save_path "$CKPT_PATH" --device_map 0`. The script passes pooled embeddings directly to RQ. For existing TSV files, supply both `--item_data_path` and `--user_data_path`. The separate `generate_embeddings.py` export remains available.
- `main.sh` reads the required `--reindex` count from the new `reindex.item.json`. It includes `<p-0>`. Older files stored the maximum suffix instead, so regenerate them before using the count. The quantizer still samples codes.
- With Transformers 4.45.2, multi-beam evaluation shares the prompt KV cache up to the final prompt token. Attention still uses a temporary dense KV tensor per layer.

Run the offline CPU tests with `python -m unittest discover -s tests -v` (requires SentencePiece).

### LLM Backbone

| LLM Backbone | Scale | Hidden Dim | Vocab Size |
|--------------|-------|------------|------------|
| GPT-2        | 124M  | 768        | 50257      |
| Ministral    | 3B    | 4096       | 32000      |
| LLaMA-3      | 8B    | 4096       | 128256     |

<img width="835" alt="image" src="https://github.com/user-attachments/assets/db633259-4187-4e0e-9447-f60f93596c2e" />

- --
If this work is helpful, please consider citing it through,
```bibtex
@inproceedings{ed22025,
  title={{Unleash LLMs Potential for Sequential Recommendation by Coordinating Dual Dynamic Index Mechanism}},
  author={Jun Yin and Zhengxin Zeng and Mingzheng Li and Hao Yan and Chaozhuo Li and Weihao Han and Jianjin Zhang and Ruochen Liu and Hao Sun and Weiwei Deng and Feng Sun and Qi Zhang and Shirui Pan and Senzhang Wang},
  journal={Proceedings of the ACM on Web Conference},
  year={2025}
}
```
