import pytorch_lightning as pl
from torch.utils.data import DataLoader

import random
import os
from data.collater import Collater
from data.pw_data import PWData
from utils.util import get_json_data



class DInterface(pl.LightningDataModule):
    def __init__(self,
                 llm_tokenizer=None,
                 **kwargs):
        super().__init__()
        self.llm_tokenizer=llm_tokenizer
        self.save_hyperparameters()
        self.load_prompt(self.hparams.prompt_path)

        self.api_cate_data = get_json_data(self.hparams.api_cate) # cate2id_file_path)
        self.mashup_cate_data = get_json_data(self.hparams.mashup_cate)

        self.trainset = PWData(self.hparams.data_path, stage='train',
                               api_cate=self.api_cate_data, mashup_cate=self.mashup_cate_data)
        self.valset = PWData(self.hparams.data_path, stage='valid',
                             api_cate=self.api_cate_data, mashup_cate=self.mashup_cate_data)
        self.testset = PWData(self.hparams.data_path, stage='test',
                              api_cate=self.api_cate_data, mashup_cate=self.mashup_cate_data)
        self.max_steps = self.hparams.max_epochs*(len(self.trainset)//self.hparams.batch_size)//self.hparams.num_workers
        self.collater = Collater # self.create_instance()


    def train_dataloader(self):
        return DataLoader(self.trainset,
                          batch_size=self.hparams.batch_size,
                          num_workers=self.hparams.num_workers,
                          shuffle=True,
                          drop_last=True,
                          collate_fn=self.collater(prompt=self.prompt,llm_tokenizer=self.llm_tokenizer,train=True, max_step=self.max_steps,
                                                   num_cates4api=len(self.api_cate_data), num_cates4mashup=len(self.mashup_cate_data)))

    def val_dataloader(self):
        return DataLoader(self.valset,
                          batch_size=self.hparams.valid_batch_size,
                          num_workers=self.hparams.num_workers,
                          shuffle=False,
                          collate_fn=self.collater(prompt=self.prompt,llm_tokenizer=self.llm_tokenizer,train=False,
                                                   num_cates4api=len(self.api_cate_data), num_cates4mashup=len(self.mashup_cate_data)))

    def test_dataloader(self):
        return DataLoader(self.testset,
                          batch_size=self.hparams.batch_size,
                          num_workers=self.hparams.num_workers,
                          shuffle=False,
                          collate_fn=self.collater(prompt=self.prompt,llm_tokenizer=self.llm_tokenizer,train=False,
                                                   num_cates4api=len(self.api_cate_data), num_cates4mashup=len(self.mashup_cate_data)))

    def load_prompt(self,prompt_path):
        if os.path.isfile(prompt_path):
            with open(prompt_path, 'r') as f:
                raw_prompts = f.read()
            self.prompt = raw_prompts
            print('Prompt Example \n{}'.format(random.choice(self.prompt)))
