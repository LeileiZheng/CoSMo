import torch
class Collater:
    def __init__(self,
                 prompt=None,
                 llm_tokenizer=None,
                 train=False,
                 num_cates4api=None,
                 num_cates4mashup=None,
                 terminator="\n",
                 max_step=1):
        self.prompt = prompt
        self.llm_tokenizer = llm_tokenizer
        self.train=train
        self.num_cates4api=num_cates4api
        self.num_cates4mashup=num_cates4mashup
        self.terminator = terminator
        self.max_step = max_step
        self.cur_step = 1


    def __call__(self, batch):
        inputs_text = [self.prompt] * len(batch)

        for i, sample in enumerate(batch):
            input_text=inputs_text[i]
            # input_text=input_text.replace('[mashup_name]',sample['mashup_name'])
            input_text=input_text.replace('[mashup_desc]',sample['mashup_desc'])
            input_text=input_text.replace('[mashup_cate]',', '.join(sample['mashup_cate']))
            inputs_text[i]=input_text
        self.cur_step += 1


        mashup_cate_ids, cate_masks_batch = self.get_mashup_cate_ids(batch)
        if self.train:
            targets_text = [sample['api_name'] for sample in batch]
            targets_text=[target_text + self.terminator for target_text in targets_text]
            inputs_pair = [[p, t] for p, t in zip(inputs_text, targets_text)]
            batch_tokens = self.llm_tokenizer(
                inputs_pair,
                return_tensors="pt",
                padding="longest",
                truncation=False,
                add_special_tokens=True,
                return_attention_mask=True,
                return_token_type_ids=True)
            cate_multi_hot = torch.zeros((batch_tokens['input_ids'].size(0), self.num_cates4api), dtype=torch.float)
            for i, f in enumerate(batch):
                for c in f["api_cate_id"]:
                    cate_multi_hot[i, c] = 1.0

            new_batch={"tokens":batch_tokens,
                       "mashup_cate_id": mashup_cate_ids,
                       "cate_masks_batch": cate_masks_batch,
                       "cate_multi_hot": cate_multi_hot,
                       }
        else:
            batch_tokens = self.llm_tokenizer(
                inputs_text,
                return_tensors="pt",
                padding="longest",
                truncation=False,
                add_special_tokens=True,
                return_attention_mask=True)
            new_batch={"tokens":batch_tokens,
                       "mashup_cate_id": mashup_cate_ids,
                       "cate_masks_batch": cate_masks_batch,
                       "apis_name": [sample['api_name'] for sample in batch],
                       }
        return new_batch

    def get_mashup_cate_ids(self, batch):
        max_cates = max(len(b["mashup_cate_id"]) for b in batch)
        mashup_cate_ids_batch, cate_masks_batch = [], []
        for b in batch:
            ids = torch.tensor(b["mashup_cate_id"])
            pad_len = max_cates - len(ids)
            if pad_len > 0:
                pad_value = torch.full((pad_len,), self.num_cates4mashup, dtype=torch.long)
                ids = torch.cat([ids, pad_value])
            mashup_cate_ids_batch.append(ids.unsqueeze(0))

            mask = torch.zeros(max_cates, dtype=torch.bool)
            mask[:len(b["mashup_cate_id"])] = True
            cate_masks_batch.append(mask.unsqueeze(0))
        mashup_cate_ids_batch = torch.cat(mashup_cate_ids_batch, dim=0)
        cate_masks_batch = torch.cat(cate_masks_batch, dim=0)
        return mashup_cate_ids_batch, cate_masks_batch
