import json
from transformers import LlamaForCausalLM, LlamaTokenizer, AutoTokenizer, AutoModelForCausalLM
from peft.tuners.lora import LoraConfig
import torch
from peft import TaskType, get_peft_model

def get_json_data(path):
    with open(path) as f:
        data = json.load(f)
    return data


def load_llm(args):
    print(f'Loading backbone: {args.llm_path}')
    llama_tokenizer = AutoTokenizer.from_pretrained(args.llm_path)
    llama_tokenizer.pad_token = llama_tokenizer.eos_token
    llama_tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    llama_tokenizer.padding_side = "right"
    llama_model = AutoModelForCausalLM.from_pretrained(args.llm_path, dtype=torch.bfloat16)
    llama_model.config.output_hidden_states = True
    llama_model.config.return_dict = True
    llama_model.resize_token_embeddings(len(llama_tokenizer))
    peft_config = LoraConfig(task_type=TaskType.CAUSAL_LM,
                              inference_mode=False,
                              r=args.lora_r,
                              lora_alpha=args.lora_alpha,
                              lora_dropout=args.lora_dropout,
                              target_modules=lora_target_modules(llama_model.config.model_type))
    llama_model = get_peft_model(llama_model, peft_config)
    llama_model.print_trainable_parameters()
    print('Loading backbone done')
    return llama_tokenizer, llama_model


def lora_target_modules(model_type):
    # Phi-3 fuses Q/K/V and gate/up into single linear layers.
    if model_type == 'phi3':
        return ['qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj']
    return ['k_proj', 'v_proj', 'q_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
