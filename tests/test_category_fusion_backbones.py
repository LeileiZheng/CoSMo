"""Small CPU checks for native backbone dispatch, fusion, and beam generation."""
import unittest

import torch
from transformers import (LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM,
                          Phi3Config, Phi3ForCausalLM)
from peft import LoraConfig, TaskType, get_peft_model
from utils.util import lora_target_modules

from model.model_interface_atten import (
    LlamaWithExtra,
    Qwen2WithExtra,
    Phi3WithExtra,
    MultiCategoryGuidedCrossAttention,
)


class CategoryFusionBackboneTests(unittest.TestCase):
    def test_native_logits_gradients_generation_and_reload(self):
        torch.set_num_threads(1)
        for config_cls, base_cls, wrapper_cls in (
            (LlamaConfig, LlamaForCausalLM, LlamaWithExtra),
            (Qwen2Config, Qwen2ForCausalLM, Qwen2WithExtra),
            (Phi3Config, Phi3ForCausalLM, Phi3WithExtra),
        ):
            with self.subTest(backbone=config_cls.model_type):
                torch.manual_seed(42)
                config = config_cls(
                    vocab_size=32, hidden_size=32, intermediate_size=64,
                    num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, bos_token_id=1,
                    eos_token_id=2, pad_token_id=0,
                )
                base = base_cls(config).eval()
                model = wrapper_cls(
                    None, base, MultiCategoryGuidedCrossAttention(32, 3), alpha=0.0,
                ).eval()
                ids = torch.tensor([[1, 5, 6], [1, 7, 8]])
                mask = torch.ones_like(ids)
                categories = dict(
                    mashup_cate_id=torch.tensor([[0], [1]]),
                    cate_masks_batch=torch.ones(2, 1, dtype=torch.bool),
                )
                with torch.no_grad():
                    expected = base(input_ids=ids, attention_mask=mask).logits
                    actual = model(input_ids=ids, attention_mask=mask, **categories).logits
                torch.testing.assert_close(actual, expected)

                model.alpha.data.fill_(0.5)
                model.train()
                loss = model(input_ids=ids, attention_mask=mask, labels=ids, **categories).loss
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for parameter in (model.alpha, model.cross_attn_module.category_embeddings.weight):
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(parameter.grad.abs().sum().item(), 0)

                model.eval()
                with torch.no_grad():
                    generated = model.generate(
                        inputs_embeds=model.get_input_embeddings()(ids),
                        attention_mask=mask, **categories,
                        num_beams=2, num_return_sequences=2,
                        min_new_tokens=2, max_new_tokens=2, do_sample=False,
                    )
                self.assertEqual(tuple(generated.shape), (4, 2))
                restored = wrapper_cls(
                    None, base_cls(config), MultiCategoryGuidedCrossAttention(32, 3), alpha=0.0,
                ).eval()
                restored.load_state_dict(model.state_dict(), strict=True)
                with torch.no_grad():
                    torch.testing.assert_close(
                        restored(input_ids=ids, attention_mask=mask, **categories).logits,
                        model(input_ids=ids, attention_mask=mask, **categories).logits,
                    )

    def test_phi3_lora_targets_and_gradients(self):
        config = Phi3Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, pad_token_id=0)
        targets = lora_target_modules('phi3')
        base = get_peft_model(Phi3ForCausalLM(config), LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=2, lora_alpha=4,
            target_modules=targets))
        actual = [name for name, module in base.named_modules() if hasattr(module, 'lora_A')]
        self.assertEqual(len(actual), config.num_hidden_layers * len(targets))
        self.assertEqual({name.rsplit('.', 1)[-1] for name in actual}, set(targets))
        model = Phi3WithExtra(None, base.model,
                             MultiCategoryGuidedCrossAttention(32, 3), alpha=0.01)
        ids = torch.tensor([[1, 5, 6]])
        loss = model(input_ids=ids, labels=ids, attention_mask=torch.ones_like(ids),
                     mashup_cate_id=torch.tensor([[0]]),
                     cate_masks_batch=torch.ones(1, 1, dtype=torch.bool)).loss
        loss.backward()
        for name, parameter in model.named_parameters():
            if 'lora_B' in name:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertGreater(parameter.grad.abs().sum().item(), 0, name)


if __name__ == '__main__':
    unittest.main()
