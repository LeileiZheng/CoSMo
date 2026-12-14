# CoSMo

Code for paper: Web API Recommendation for Mashup Development via LLM-Guided Collaborative Semantics Modeling

Core implementation of the CoSMo API recommendation method. It combines a
LoRA-adapted causal language model with category-guided cross-attention and a
learnable fusion weight. Mashup descriptions and categories enter the prompt;
category IDs also enter the attention module.

This release includes only the main method, data pipeline, evaluation functions,
prompt and a small CPU test suite. Datasets, pretrained models, checkpoints,
experiment logs, predictions, tuning scripts, reviewer experiments and baselines
are not included.

## Code layout

- `main_sft.py`: training and test entry point for the main method.
- `all_parse.py`: command-line configuration.
- `model/model_interface_atten.py`: category attention, fusion, generation and optimization.
- `data/`: JSON dataset loading, prompt construction and batching.
- `utils/util.py`: backbone and LoRA loading.
- `utils/metrics4rec.py`: the original experiment's metric implementation.
- `prompt/pw_wo_name.txt`: description-and-category prompt.
- `tests/test_category_fusion_backbones.py`: small Llama, Qwen2 and Phi-3 checks.

## Installation

Use Python 3.10 or newer and a PyTorch build compatible with your GPU:

```bash
pip install -r requirements.txt
```

The backbone wrappers support Hugging Face models whose `model_type` is `llama`,
`qwen2` or `phi3`. Download the chosen backbone separately and pass its local path.

## Data format

Provide a directory containing all five files (also required by the current
data module when running test mode):

```text
datasets/my_data/
  train_data.json
  valid_data.json
  test_data.json
  cate2id_mashup.json
  cate2id_api.json
```

Each split is a JSON object keyed by mashup ID. A synthetic schema example is:

```json
{
  "example-1": {
    "mashup_desc": "Show locations on a map.",
    "mashup_cate": ["mapping"],
    "api_name": ["example-map-api"],
    "api_cate": [["mapping"]]
  }
}
```

Each category mapping is an object such as `{"mapping": 0}`. Use lowercase
category keys and contiguous IDs starting at zero. Each mashup must have at least
one category and one target API; `api_name` and `api_cate` must be aligned.
Keep the same mappings across training and evaluation.

## Train and evaluate

```bash
CUDA_VISIBLE_DEVICES=0 python main_sft.py \
  --llm_path /path/to/backbone \
  --data_path ./datasets/my_data \
  --mode train
```

```bash
CUDA_VISIBLE_DEVICES=0 python main_sft.py \
  --llm_path /path/to/backbone \
  --data_path ./datasets/my_data \
  --mode test \
  --ckpt_path /path/to/checkpoint.ckpt
```

Run `python main_sft.py --help` for options. Paths are configurable; no server-local
paths or external experiment-tracking account are required. Logs, prediction CSVs
and checkpoints are written beneath `outputs/` by default. Checkpoint selection
uses the validation implementation's NDCG@5. The default `--save part` retains
selected model weights and is intended for loading with the same pretrained
backbone, not for a complete optimizer-state training resume. Use trusted checkpoints.

Generation uses 10 beams by default. Keep `--num_beams` and
`--num_return_sequences` equal. `--batch_size` also controls test batches;
`--valid_batch_size` controls validation batches. The retained data module requires
`--num_workers` to be at least 1.

## Evaluation behavior

The model decodes tokens while skipping special tokens, strips surrounding
whitespace and keeps the first line. Within each sample it removes empty strings,
deduplicates exact names by retaining the highest sequence score, and sorts by
that score. It does not refill candidates after deduplication.

API names are case-sensitive. No lowercase normalization, alias mapping, fuzzy
matching or API-catalog filtering is applied. Metrics compare the first K
candidates with the sample's ground-truth API names.

The evaluation functions are preserved from the local experiment. In particular,
NDCG's ideal DCG is formed by sorting the retrieved relevance vector, and AP is
divided by the number of hits in the retrieved prefix. These conventions differ
from implementations that use the full ground-truth count for ideal DCG or AP.
Use the same evaluation convention for all methods being compared.

## Validation

```bash
python -m unittest discover -s tests -v
```

The CPU tests use tiny randomly initialized backbones and do not download model
weights. They check fusion, gradients, beam generation and weight reload. Full
training and benchmark reproduction require the separately prepared data and
backbone. The release entry point simplifies the local experiment launcher;
the model, batching and metric computations retain their existing behavior.
