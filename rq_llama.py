import os
import json
import re
import wandb
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
import transformers
from transformers import LlamaPreTrainedModel, LlamaTokenizer, LlamaConfig

from peft import (
    TaskType,
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)

from index.models import *
from index.models.rqvae import RQVAE
from response_loss import ResponseLlamaForCausalLM


TASK_FIELDS = {
    'seqrec': ('inters', 'item', 'user'),
    'itemsearch': ('inters', 'item'),
    'inters2title': ('inters', 'user'),
    'inters2description': ('inters', 'user'),
    'preferenceobtain': ('inters',),
    'intertitles2item': ('item', 'user'),
    'query2item': ('item', 'user'),
    'item2index': ('item',),
    'index2item': ('item',),
    'usersearch': ('item', 'users', 'user'),
    'user2pref': ('user',),
    'pref2user': ('user',),
}


def alignment_loss(aligned, texts, groups):
    # Contrast only within a sample's own history (including its target).
    contrastive = reconstruction = 0
    num_cts = num_rec = 0
    for sample in groups:
        mse = count = 0
        for rows, history in sample:
            a, b = aligned[rows], texts[rows]
            if history:
                scores = F.normalize(a.float()) @ F.normalize(b.float()).T / 0.1
                targets = torch.arange(len(a), device=a.device)
                contrastive = contrastive + F.cross_entropy(scores, targets, reduction='sum')
                num_cts += len(a)
            else:
                mse = mse + F.mse_loss(a.float(), b.float())
                count += 1
        # Preserve the original per-sample weighting of two reconstruction terms.
        reconstruction = reconstruction + mse * count
        num_rec += count
    return contrastive / max(1, num_cts) + reconstruction / max(1, num_rec)


class LlamaWithRQ(LlamaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)

        args = config.args
        
        tokenizer = LlamaTokenizer.from_pretrained(
            args['base_model'],
            model_max_length = args['model_max_length'],
            padding_side ="right",
        )
        tokenizer.pad_token_id = 0

        item_tokens = []
        prefix = ['<a-{}>','<b-{}>','<c-{}>','<d-{}>','<e-{}>']
        for i in range(len(args['num_emb_list'])):
            item_tokens.extend([prefix[i].format(int(x)) for x in range(args['num_emb_list'][i])])
        self.prefix = prefix

        user_tokens = []
        user_prefix = ['<z-{}>','<y-{}>','<x-{}>','<w-{}>','<v-{}>']
        for i in range(len(args['num_emb_list'])):
            user_tokens.extend([user_prefix[i].format(int(x)) for x in range(args['num_emb_list'][i])])
        self.user_prefix = user_prefix

        tokenizer.add_tokens(item_tokens)
        tokenizer.add_tokens(user_tokens)
        config.vocab_size = len(tokenizer)

        self._text_tokens = {}
        self._markers = item_tokens
        sizes = args['num_emb_list']
        for kind, tokens in [('item', item_tokens), ('user', user_tokens)]:
            ids = torch.tensor(tokenizer.convert_tokens_to_ids(tokens), dtype=torch.long)
            table = pad_sequence(ids.split(sizes), batch_first=True)
            self.register_buffer(kind + '_token_ids', table, persistent=False)

        llama_model = ResponseLlamaForCausalLM.from_pretrained(args['base_model'])
        llama_model.only_train_response = args['only_train_response']
        llama_model.resize_token_embeddings(len(tokenizer))
        
        lora_config = LoraConfig(
            r = args['lora_r'],
            lora_alpha = args['lora_alpha'],
            target_modules = args['lora_target_modules'].split(","),
            modules_to_save = args['lora_modules_to_save'].split(","),
            lora_dropout = args['lora_dropout'],
            bias = "none",
            inference_mode = False,
            task_type = TaskType.CAUSAL_LM
        )
        llama_model = get_peft_model(llama_model, lora_config)

        for n, p in llama_model.named_parameters():
            if "original_module" in n and any(module_name in n for module_name in lora_config.modules_to_save):
                p.requires_grad = False

        self.tokenizer = tokenizer
        self.model = llama_model

        item_json = os.path.join(args['data_path'], args['dataset'], args['dataset'] + ".item.json")
        with open(item_json, 'r') as f:
            self.item_texts = json.load(f)

        user_json = os.path.join(args['data_path'], args['dataset'], args['dataset'] + ".user.json")
        with open(user_json, 'r') as f:
            self.user_texts = json.load(f)
            self.user_texts = self.user_texts['user_explicit_preference']

        self.item_rqvae = RQVAE(
            in_dim = config.hidden_size,
            num_emb_list = args['num_emb_list'],
            e_dim = args['e_dim'],
            layers = args['layers'],
            dropout_prob = args['dropout_prob'],
            bn = args['bn'],
            loss_type = args['loss_type'],
            quant_loss_weight = args['quant_loss_weight'],
            kmeans_init = args['kmeans_init'],
            kmeans_iters = args['kmeans_iters'],
            sk_epsilons = args['sk_epsilons'],
            sk_iters = args['sk_iters'])

        self.user_rqvae = RQVAE(
            in_dim = config.hidden_size,
            num_emb_list = args['num_emb_list'],
            e_dim = args['e_dim'],
            layers = args['layers'],
            dropout_prob = args['dropout_prob'],
            bn = args['bn'],
            loss_type = args['loss_type'],
            quant_loss_weight = args['quant_loss_weight'],
            kmeans_init = args['kmeans_init'],
            kmeans_iters = args['kmeans_iters'],
            sk_epsilons = args['sk_epsilons'],
            sk_iters = args['sk_iters'])

        # self.projector = nn.Linear(args['e_dim'], config.hidden_size)
        # self.item_projector = nn.Linear(args['e_dim'], config.hidden_size)
        # self.user_projector = nn.Linear(args['e_dim'], config.hidden_size)
        self.args = args

    @torch.no_grad()
    def _encode_texts(self, entities):
        # Cache tokenization only. LoRA weights and dropout change the embeddings.
        sequences = []
        for kind, key in entities:
            if (kind, key) not in self._text_tokens:
                if kind == 'item':
                    item = self.item_texts[key]
                    text = item['title'] + ' ' + item['description']
                else:
                    text = ' '.join(self.user_texts[key])
                ids = self.tokenizer(text, truncation=True).input_ids
                self._text_tokens[kind, key] = torch.tensor(ids, dtype=torch.int32)
            sequences.append(self._text_tokens[kind, key])

        order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
        # Bound padded tokens per call by one full context, even for long descriptions.
        budget = self.tokenizer.model_max_length
        pooled = []
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and (end - start + 1) * len(sequences[order[end]]) <= budget:
                end += 1
            rows = [sequences[i] for i in order[start:end]]
            ids = pad_sequence(rows, batch_first=True, padding_value=self.tokenizer.pad_token_id)
            lengths = torch.tensor([len(row) for row in rows])
            mask = torch.arange(ids.size(1)) < lengths[:, None]
            pooled.append(self._pool(ids.to(self.device, dtype=torch.long), mask.to(self.device)))
            start = end
        inverse = torch.empty(len(order), dtype=torch.long)
        inverse[order] = torch.arange(len(order))
        return torch.cat(pooled)[inverse.to(self.device)]

    def _pool(self, ids, mask):
        hidden = self.model.get_decoder()(input_ids=ids, attention_mask=mask,
                                          use_cache=False).last_hidden_state
        return (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)

    def _quantize(self, texts, rqvae, token_table):
        reconstructed, quant_loss, codes = rqvae(texts)
        loss, _ = rqvae.compute_loss(reconstructed, quant_loss, texts)
        return token_table.gather(1, codes.T).T, loss

    def _encode_sids(self, sids):
        ids = sids
        if self.tokenizer.add_bos_token:
            ids = torch.cat([ids.new_full((len(ids), 1), self.tokenizer.bos_token_id), ids], dim=1)
        if self.tokenizer.add_eos_token:
            ids = torch.cat([ids, ids.new_full((len(ids), 1), self.tokenizer.eos_token_id)], dim=1)
        return self._pool(ids, torch.ones_like(ids))

    def _lm_inputs(self, prompts, targets, layouts, sids):
        # Tokenize a template with one added-token slot per code. This keeps
        # SentencePiece boundaries exact without reading dynamic IDs on the CPU.
        depth = sids.size(1)
        marker = next(t for t in self._markers if all(t not in text for text in targets))
        slot_id = self.tokenizer.convert_tokens_to_ids(marker)
        full, inputs, source = [], [], []
        response_only = self.args['only_train_response']
        for prompt, target, fields in zip(prompts, targets, layouts):
            slots = {name: ', '.join([marker * depth] * len(rows)) for name, rows in fields.items()}
            full.append(target.format(**slots))
            if response_only:
                inputs.append(prompt.format(**slots))
            # The order of fields varies across prompts, including usersearch.
            source.append([i for name in re.findall(r'\{(inters|item|users|user)\}', target)
                           for row in fields[name] for i in range(row * depth, (row + 1) * depth)])

        batch = self.tokenizer(full, text_target=inputs if response_only else None,
                               padding=True, truncation=True,
                               return_tensors='pt')
        ids = batch.input_ids
        slots = ids.eq(slot_id)
        # Right truncation can cut through the last SID.
        indices = [i for row, count in zip(source, slots.sum(1).tolist()) for i in row[:count]]
        indices = torch.tensor(indices, device=sids.device, dtype=torch.long)
        ids = ids.to(sids.device)
        ids.masked_scatter_(slots.to(sids.device), sids.flatten()[indices])
        labels = ids.clone()
        if response_only:
            ignore = batch.input_ids.eq(self.tokenizer.pad_token_id)
            ignore[:, :batch.labels.size(1)] |= batch.labels.ne(self.tokenizer.pad_token_id)
            labels.masked_fill_(ignore.to(sids.device), -100)
        return dict(input_ids=ids, attention_mask=batch.attention_mask.to(sids.device), labels=labels)

    def forward(self, input_ids, labels, inters, item, users, user, task):
        values = dict(inters=inters, item=item, users=users, user=user)
        layouts = [{} for _ in task]
        groups = [[] for _ in task]
        entities = []
        for kind, names in [('item', ('inters', 'item')), ('user', ('users', 'user'))]:
            for i, name in enumerate(task):
                start = len(entities)
                for field in names:
                    if field in TASK_FIELDS[name.lower()]:
                        offset = len(entities)
                        entities.extend((kind, key) for key in values[field][i].split(','))
                        layouts[i][field] = range(offset, len(entities))
                if len(entities) > start:
                    groups[i].append((slice(start, len(entities)), names[0] in layouts[i]))
            if kind == 'item':
                num_items = len(entities)

        texts = self._encode_texts(entities)
        codes = []
        rq_loss = 0
        # Each RQ loss is a mean over entities of its own type.
        for rows, rqvae, table in [(texts[:num_items], self.item_rqvae, self.item_token_ids),
                                   (texts[num_items:], self.user_rqvae, self.user_token_ids)]:
            if len(rows):
                ids, loss = self._quantize(rows, rqvae, table)
                codes.append(ids)
                rq_loss = rq_loss + loss

        sids = torch.cat(codes)
        aligned = self._encode_sids(sids)
        align_loss = alignment_loss(aligned, texts, groups)
        batch = self._lm_inputs(input_ids, labels, layouts, sids)
        result = self.model(**batch, use_cache=False)
        result.loss = result.loss + rq_loss + align_loss
        return result

    def floating_point_ops(self, inputs):
        return 0