import inspect
import torch, math
import importlib
from torch import nn
from torch.nn import functional as F
import torch.optim.lr_scheduler as lrs
from torch.optim.lr_scheduler import LambdaLR
import pytorch_lightning as pl
import json
import random
from pandas.core.frame import DataFrame
import os.path as op
import os
import numpy as np
import itertools as it
import time
from utils.util import get_json_data
from transformers import LlamaForCausalLM, Qwen2ForCausalLM, Phi3ForCausalLM, AutoConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

from utils.metrics4rec import evaluate_all


class MultiCategoryGuidedCrossAttention(nn.Module):
    def __init__(self, hidden_size, num_categories, num_heads=8, dropout=0.1):
        super().__init__()
        self.category_embeddings = nn.Embedding(num_categories + 1, hidden_size, padding_idx=num_categories)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=num_heads,
            dropout=dropout, batch_first=True
        )
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, hidden_states, cate_ids, cate_masks):
        cate_embeds = self.category_embeddings(cate_ids)
        attn_output, attn_weights = self.cross_attn(
            query=hidden_states,
            key=cate_embeds,
            value=cate_embeds,
            key_padding_mask=~cate_masks.bool()
        )
        hidden_states = self.layer_norm(hidden_states + attn_output)
        return hidden_states, attn_weights

class CategoryFusionMixin:
    def __init__(self, tokenizer, base_model, cross_attn_module, alpha: float = 1.0):
        super().__init__(base_model.config)
        del self.model
        del self.lm_head
        self.tokenizer = tokenizer
        self.model = base_model.model
        self.lm_head = base_model.lm_head
        self.cross_attn_module = cross_attn_module
        self.alpha = nn.Parameter(torch.tensor(alpha))
        # self.model = base_model

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        labels=None,
        #
        mashup_cate_id=None,
        cate_masks_batch=None,
        **kwargs,
    ):
        _ = kwargs.pop("output_hidden_states", None)
        base_out = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            **kwargs
        )

        last_hidden = base_out.hidden_states[-1]
        extra_hidden, extra_attn = self.cross_attn_module(last_hidden, mashup_cate_id, cate_masks_batch)
        # extra_logits = self.lm_head(extra_hidden)
        # fused_logits = base_out.logits + self.alpha * extra_logits

        delta_hidden = extra_hidden - last_hidden.detach()
        delta_norm = delta_hidden.norm(dim=-1).mean()
        self.last_delta_norm = delta_norm
        fused_hidden = last_hidden + self.alpha * delta_hidden
        fused_logits = self.lm_head(fused_hidden)

        hidden_states = list(base_out.hidden_states)
        hidden_states[-1] = fused_hidden
        hidden_states = tuple(hidden_states)


        # base_logits = self.lm_head(last_hidden)
        # extra_hidden, extra_attn = self.cross_attn_module(last_hidden, mashup_cate_id, cate_masks_batch)
        # extra_logits = self.lm_head(extra_hidden)
        # delta_logits = extra_logits - base_logits.detach()
        # fused_logits = base_logits + self.alpha * delta_logits

        loss = None
        if labels is not None:
            shift_logits = fused_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=fused_logits,
            past_key_values=base_out.past_key_values,
            hidden_states=hidden_states,
            attentions=base_out.attentions,
        )

class LlamaWithExtra(CategoryFusionMixin, LlamaForCausalLM):
    """Category fusion using Llama's native forward and generation methods."""


class Qwen2WithExtra(CategoryFusionMixin, Qwen2ForCausalLM):
    """Category fusion using Qwen2's native forward and generation methods."""


class Phi3WithExtra(CategoryFusionMixin, Phi3ForCausalLM):
    """Category fusion using Phi-3's native forward and generation methods."""


class MaskedAttnPool(nn.Module):
    """Learned attention pooling over masked tokens"""
    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.q = nn.Parameter(torch.zeros(hidden_size))
        nn.init.normal_(self.q, std=hidden_size ** -0.5)

    def forward(self, hidden: torch.Tensor, mask_bool: torch.Tensor):
        h = torch.tanh(self.proj(hidden))                 # [B, T, D]
        attn = torch.einsum('btd,d->bt', h, self.q)       # [B, T]
        attn = attn.masked_fill(~mask_bool, -1e4)         # mask out
        w = torch.softmax(attn, dim=1)                    # [B, T]
        pooled = torch.einsum('btd,bt->bd', hidden, w)    # [B, D]
        return pooled

class MInterfaceCa(pl.LightningModule):
    def __init__(self, tokenizer, base_model, **kargs):
        super().__init__()
        self.save_hyperparameters(ignore=["llama_tokenizer", "llama_model", "logger", "callbacks"])
        self.hidden_size = base_model.config.hidden_size
        self.tokenizer = tokenizer
        num_cate_mashup = len(get_json_data(self.hparams.mashup_cate))

        cross_attn_module = MultiCategoryGuidedCrossAttention(hidden_size=self.hidden_size, num_categories=num_cate_mashup)
        wrappers = {'llama': LlamaWithExtra, 'qwen2': Qwen2WithExtra, 'phi3': Phi3WithExtra}
        model_type = base_model.config.model_type
        if model_type not in wrappers:
            raise ValueError(f'Unsupported category-fusion backbone: {model_type}')
        self.model = wrappers[model_type](tokenizer, base_model, cross_attn_module, self.hparams.alpha)
        if self.hparams.multi_task:
            self.load_cate_head()
            self.cate_criterion = nn.BCEWithLogitsLoss()

    def load_cate_head(self):
        self.num_cate_api = len(get_json_data(self.hparams.api_cate))
        self.hidden_size = self.model.model.config.hidden_size
        self.pooler = MaskedAttnPool(self.hidden_size)
        width = self.hparams.cate_head_width
        inner = self.hidden_size * width
        drop = self.hparams.cate_dropout

        self.cate_head = nn.Sequential(
            nn.LayerNorm(self.hidden_size),
            nn.Linear(self.hidden_size, inner),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(inner, self.hidden_size),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(self.hidden_size, self.num_cate_api),
        )

    def _build_labels(self, batch):
        labels = batch["tokens"].input_ids.clone()
        labels = labels.masked_fill(labels == self.tokenizer.pad_token_id, -100)
        labels = labels.masked_fill(batch["tokens"].token_type_ids == 0, -100)
        return labels

    def forward(self, batch):
        labels = self._build_labels(batch)
        inputs_embeds = self.model.get_input_embeddings()(batch["tokens"].input_ids)
        out = self.model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=batch["tokens"].attention_mask,
            labels=labels,
            #
            mashup_cate_id=batch["mashup_cate_id"],
            cate_masks_batch=batch["cate_masks_batch"],
        )
        return out

    def training_step(self, batch, batch_idx):
        out = self(batch)
        L_name = out.loss

        logits = out.logits
        if self.hparams.multi_task:
            hidden_last = out.hidden_states[-2]
            pool_mask = (batch["tokens"].attention_mask.bool() & batch["tokens"].token_type_ids).to(dtype=torch.bool, device=logits.device)
            pooled = self.pooler(hidden_last, pool_mask)
            cate_logits = self.cate_head(pooled)

            cate_mh = batch["cate_multi_hot"].to(cate_logits.dtype)
            L_cate = self.cate_criterion(cate_logits, cate_mh)
            loss = self.hparams.lambda_cate * L_cate + L_name
        else:
            loss = L_name

        self.log('loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('L_name', L_name, on_step=True, on_epoch=True, prog_bar=True)
        self.log('lr', self.trainer.optimizers[0].param_groups[0]["lr"], on_step=True, on_epoch=True, prog_bar=True)
        self.log('global_step_num', self.trainer.global_step, on_step=True, on_epoch=True, prog_bar=True)
        self.log('alpha_value', self.model.alpha.detach(), on_step=True, on_epoch=True, prog_bar=True)
        self.log('delta_norm', self.model.last_delta_norm.detach(), on_step=True, on_epoch=True, prog_bar=False)
        if self.hparams.multi_task:
            self.log('L_cate', L_cate, on_step=True, on_epoch=True, prog_bar=True)

        return loss

    def on_validation_epoch_start(self):
        self.val_content={
            "generate":[],
            "real":[],
        }

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        inputs_embeds = self.model.get_input_embeddings()(batch["tokens"].input_ids)
        generate_ids = self.model.generate(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            mashup_cate_id=batch["mashup_cate_id"],    # +++
            cate_masks_batch=batch["cate_masks_batch"],    # +++
            attention_mask=batch["tokens"].attention_mask,
            max_new_tokens=64,
            min_new_tokens=1,
            do_sample=False,
            num_beams=self.hparams.num_beams,
            temperature=0.8,
            num_beam_groups=1,
            diversity_penalty=0,
            pad_token_id=self.tokenizer.pad_token_id,
            repetition_penalty=1.0,
            length_penalty=1.0,
            num_return_sequences=self.hparams.num_return_sequences,
            return_dict_in_generate=True,
            output_scores=True,
        )
        output_text=self.tokenizer.batch_decode(generate_ids.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        generate_output = [text.strip().split("\n")[0] for text in output_text]
        generate_output = [generate_output[i*self.hparams.num_return_sequences:(i+1)*self.hparams.num_return_sequences] for i in range(int(len(generate_output)/self.hparams.num_return_sequences))]

        seq_scores = generate_ids.sequences_scores
        generate_output_score = [seq_scores[i*self.hparams.num_return_sequences:(i+1)*self.hparams.num_return_sequences] for i in range(int(len(seq_scores)/self.hparams.num_return_sequences))]

        batch_ranked_texts = []
        batch_ranked_scores = []
        for cand_texts, cand_scores in zip(generate_output, generate_output_score):
            ranked_texts, ranked_scores = self.dedup_and_rank_one_sample(
                cand_texts=cand_texts,
                cand_scores=cand_scores,
            )
            batch_ranked_texts.append(ranked_texts)
            batch_ranked_scores.append(ranked_scores)
        output=[]
        for i,generate in enumerate(batch_ranked_texts):
            real=batch['apis_name'][i]
            output.append((generate,real))
        return output

    def on_validation_batch_end(self, outputs, batch, batch_idx, dataloader_idx: int = 0):
        for generate,real in outputs:
            self.val_content["generate"].append(generate)
            self.val_content["real"].append(real)

    def prepare4eavl(self, val_or_test_content):
        all_info = []
        for index in range(len(val_or_test_content['generate'])):
            all_info.append({"target_item": val_or_test_content['real'][index],
                              "gen_item_list": val_or_test_content['generate'][index]})
        gt = {}
        gen = {}
        for i, info in enumerate(all_info):
            gt[i] = info["target_item"]
            gen[i] = info["gen_item_list"]
        return gen, gt

    def on_validation_epoch_end(self):
        df=DataFrame(self.val_content)
        df.to_csv(op.join(self.hparams.log_dir, f'valid_{int(time.time())}.csv'))
        ui_scores, gt = self.prepare4eavl(self.val_content)
        for at_k in self.hparams.at_k:
            msg, res = evaluate_all(ui_scores, gt, at_k)
            for k, v in res.items():
                self.log(f'{k}@{at_k}', v, on_step=False, on_epoch=True, prog_bar=True)
                if at_k == 5:
                    metric = res['ndcg']
        self.log('metric', metric, on_step=False, on_epoch=True, prog_bar=True)
            # print(res)
        return {'metric': metric}

    def on_test_epoch_start(self):
        self.test_content={
            "generate":[],
            "real":[],
        }

    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        inputs_embeds = self.model.get_input_embeddings()(batch["tokens"].input_ids)
        generate_ids = self.model.generate(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            mashup_cate_id=batch["mashup_cate_id"],    # +++
            cate_masks_batch=batch["cate_masks_batch"],    # +++
            attention_mask=batch["tokens"].attention_mask,
            max_new_tokens=64,
            min_new_tokens=1,
            do_sample=False,
            num_beams=self.hparams.num_beams,
            temperature=0.8,
            num_beam_groups=1,
            diversity_penalty=0,
            pad_token_id=self.tokenizer.pad_token_id,
            repetition_penalty=1.0,
            length_penalty=1.0,
            num_return_sequences=self.hparams.num_beams,
            return_dict_in_generate=True,
            output_scores=True,
        )
        output_text=self.tokenizer.batch_decode(generate_ids.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        generate_output = [text.strip().split("\n")[0] for text in output_text]
        generate_output = [generate_output[i*self.hparams.num_return_sequences:(i+1)*self.hparams.num_return_sequences] for i in range(int(len(generate_output)/self.hparams.num_return_sequences))]

        seq_scores = generate_ids.sequences_scores
        generate_output_score = [seq_scores[i*self.hparams.num_return_sequences:(i+1)*self.hparams.num_return_sequences] for i in range(int(len(seq_scores)/self.hparams.num_return_sequences))]

        batch_ranked_texts = []
        batch_ranked_scores = []
        for cand_texts, cand_scores in zip(generate_output, generate_output_score):
            ranked_texts, ranked_scores = self.dedup_and_rank_one_sample(
                cand_texts=cand_texts,
                cand_scores=cand_scores,
            )
            batch_ranked_texts.append(ranked_texts)
            batch_ranked_scores.append(ranked_scores)
        output=[]
        for i, generate in enumerate(batch_ranked_texts):
            real=batch['apis_name'][i]
            output.append((generate,real))
        return output

    def dedup_and_rank_one_sample(self,cand_texts, cand_scores):
        if hasattr(cand_scores, "detach"):
            cand_scores = cand_scores.detach().float().cpu().tolist()
        else:
            cand_scores = [float(x) for x in cand_scores]

        best = {}  # canon -> (original_text, best_score)
        for t, s in zip(cand_texts, cand_scores):
            raw = (t or "").strip()
            if raw == "":
                continue
            key = raw

            if (key not in best) or (s > best[key][1]):
                best[key] = (raw, s)
        ranked = sorted(best.values(), key=lambda x: x[1], reverse=True)
        ranked_texts = [x[0] for x in ranked]
        ranked_scores = [x[1] for x in ranked]
        return ranked_texts, ranked_scores

    @torch.no_grad()
    def test_step_old(self, batch, batch_idx):
        inputs_embeds = self.model.get_input_embeddings()(batch["tokens"].input_ids)
        generate_ids = self.model.generate(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            mashup_cate_id=batch["mashup_cate_id"],    # +++
            cate_masks_batch=batch["cate_masks_batch"],    # +++
            attention_mask=batch["tokens"].attention_mask,
            max_new_tokens=64,
            min_new_tokens=1,
            do_sample=False,
            num_beams=self.hparams.num_beams,
            temperature=0.8,
            num_beam_groups=1,
            diversity_penalty=0,
            pad_token_id=self.tokenizer.pad_token_id,
            repetition_penalty=1.0,
            length_penalty=1.0,
            num_return_sequences=self.hparams.num_beams,
            return_dict_in_generate=True,
            output_scores=True,
        )
        output_text=self.tokenizer.batch_decode(generate_ids.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        generate_output = [text.strip().split("\n")[0] for text in output_text]
        generate_output = [generate_output[i*self.hparams.num_return_sequences:(i+1)*self.hparams.num_return_sequences] for i in range(int(len(generate_output)/self.hparams.num_return_sequences))]
        output=[]
        for i,generate in enumerate(generate_output):
            real=batch['apis_name'][i]
            output.append((generate,real))
        return output

    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx: int = 0):
        for generate,real in outputs:
            self.test_content["generate"].append(generate)
            self.test_content["real"].append(real)

    def on_test_epoch_end(self):
        df=DataFrame(self.test_content)
        df.to_csv(op.join(self.hparams.log_dir, f'test_{int(time.time())}.csv'))
        ui_scores, gt = self.prepare4eavl(self.test_content)
        for k in self.hparams.at_k:
            msg, res = evaluate_all(ui_scores, gt, k)
            # metric = res['ndcg']
            if k == 5:
                self.log('metric', res['ndcg'], on_step=False, on_epoch=True, prog_bar=True)
            print(res)

    def configure_optimizers(self):
        param_groups = [
            {
              'params': self.model.model.parameters(),
              'lr': self.hparams.lr,
              'weight_decay':self.hparams.weight_decay
            },
            {
              'params': self.model.cross_attn_module.parameters(),
              'lr': self.hparams.lr * self.hparams.lr_ratio,
              'weight_decay': 0
            },
            {
              'params': [self.model.alpha],
              'lr': self.hparams.lr * self.hparams.lr_ratio,
              'weight_decay': 0
            },
        ]
        if self.hparams.multi_task:
              param_groups.append({
                  'params': list(self.pooler.parameters()) + list(self.cate_head.parameters()),
                  'lr': self.hparams.lr * self.hparams.lr_ratio,
                  'weight_decay': 0
              })
        optimizer = torch.optim.AdamW(param_groups)

        opt_ids = {id(p) for p in it.chain.from_iterable(g["params"] for g in optimizer.param_groups)}
        missing = [(n, p.shape) for n, p in self.named_parameters()
                   if p.requires_grad and id(p) not in opt_ids]
        if missing:
            raise RuntimeError(f"以下 requires_grad=True 但未进 optimizer 的参数: {missing}")
        max_step = self.trainer.max_steps
        warmup_steps = int(max_step * self.hparams.warmup_step_ratio)
        print(f'max_step: {max_step}')
        print(f'warmup_steps: {warmup_steps}')

        start_ratio = self.hparams.warmup_lr_ratio
        min_ratio = self.hparams.lr_min_ratio

        def lr_lambda(step):
            if step < warmup_steps:
                return start_ratio + (1.0 - start_ratio) * (step / warmup_steps)
            progress = (step - warmup_steps) / max(1, max_step - warmup_steps)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        sched = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": sched,
                "interval": "step",
                "frequency": 1,
            },
        }

    def on_save_checkpoint(self, checkpoint):
        if self.hparams.save == 'part':
            # checkpoint.pop('optimizer_states')
            # to_be_removed = []
            # for key, value in checkpoint['state_dict'].items():
            #     try:
            #         if not self.get_parameter(key).requires_grad:
            #             to_be_removed.append(key)
            #     except AttributeError:
            #         to_be_removed.append(key)
            # for key in to_be_removed:
            #     checkpoint['state_dict'].pop(key)
            checkpoint.clear()
            checkpoint["state_dict"] = self.state_dict()
            # checkpoint.pop('optimizer_states', None)

            state_dict = checkpoint.get('state_dict', {})
            new_state_dict = {}

            for key, value in state_dict.items():
                keep = False

                if "lora_" in key:
                    keep = True

                if key.startswith("model.cross_attn_module."):
                    keep = True

                if key.endswith("alpha") or key.endswith("alpha.weight") or key.endswith("alpha.bias"):
                    keep = True

                if key.startswith("model.lm_head."):
                    keep = True

                if keep:
                    new_state_dict[key] = value

            checkpoint['state_dict'] = new_state_dict
        elif self.hparams.save == 'all':
            pass
