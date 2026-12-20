import types
import unittest

import torch
from torch import nn

from llava.model.multimodal_encoder.clip_encoder_modules import (
    AttentionHookManager,
    HeadLevelHookManager,
)


class FakeAttention(nn.Module):
    def __init__(self, embed_dim=8, num_heads=2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.dropout = 0.0
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, hidden_states, attention_mask=None, causal_attention_mask=None, output_attentions=False):
        batch, length, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        weights = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        output = torch.matmul(weights, v).transpose(1, 2).reshape(batch, length, -1)
        return self.out_proj(output), weights if output_attentions else None


def make_vision_model(num_layers=2):
    layers = [types.SimpleNamespace(self_attn=FakeAttention()) for _ in range(num_layers)]
    return types.SimpleNamespace(vision_model=types.SimpleNamespace(encoder=types.SimpleNamespace(layers=layers)))


class HookLifecycleTest(unittest.TestCase):
    def test_projection_hooks_are_removed_after_success_and_failure(self):
        layer = types.SimpleNamespace(self_attn=FakeAttention())
        manager = AttentionHookManager()
        manager.register_layers([(4, layer)], primary_layer_idx=4)

        def forward_pass():
            values = torch.randn(1, 4, 8)
            layer.self_attn.q_proj(values)
            layer.self_attn.k_proj(values)

        manager.run_forward(forward_pass)
        self.assertEqual(manager.handles, [])
        self.assertIn("desired_q", manager.get_outputs())
        self.assertIn("desired_k", manager.get_outputs())
        manager.clear()
        self.assertEqual(manager.get_outputs(), {})

        manager.register_layers([(4, layer)], primary_layer_idx=4)
        with self.assertRaisesRegex(RuntimeError, "expected"):
            manager.run_forward(lambda: (_ for _ in ()).throw(RuntimeError("expected")))
        self.assertEqual(manager.handles, [])
        manager.clear()

    def test_head_patch_restores_original_forward_and_supports_reuse(self):
        vision_model = make_vision_model()
        caller = types.SimpleNamespace(head_level_outputs=[])
        manager = HeadLevelHookManager()
        originals = [layer.self_attn.forward for layer in vision_model.vision_model.encoder.layers]
        values = torch.randn(1, 4, 8)

        manager.register_head_hooks(vision_model, [0, 1], caller)
        output, _ = vision_model.vision_model.encoder.layers[0].self_attn(values)
        self.assertEqual(output.shape, values.shape)
        self.assertEqual(set(manager.head_outputs), {0})
        self.assertEqual(len(caller.head_level_outputs), 1)
        manager.clear()

        for layer, original in zip(vision_model.vision_model.encoder.layers, originals):
            self.assertIs(layer.self_attn.forward.__func__, original.__func__)
        self.assertEqual(caller.head_level_outputs, [])

        manager.register_head_hooks(vision_model, [0, 1], caller)
        vision_model.vision_model.encoder.layers[1].self_attn(values)
        self.assertEqual(set(manager.head_outputs), {1})
        manager.clear()
        self.assertFalse(manager._is_hooked)


if __name__ == "__main__":
    unittest.main()
