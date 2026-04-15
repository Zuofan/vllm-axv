"""Tests for the full MiniMax-M2.5 model integration."""

import torch
import pytest

from vllm_axv.model.minimax_m2 import MiniMaxM25Config, MiniMaxM25Model


class TestMiniMaxM25Config:
    def test_defaults(self):
        """Default config should have correct MiniMax values."""
        config = MiniMaxM25Config()
        assert config.vocab_size == 200064
        assert config.hidden_size == 3072
        assert config.num_hidden_layers == 62
        assert config.num_attention_heads == 64
        assert config.num_key_value_heads == 8
        assert config.head_dim == 128
        assert config.rotary_dim == 64
        assert config.num_experts == 256
        assert config.num_experts_per_tok == 8
        assert config.attn_type == 1


class TestMiniMaxM25Model:
    @pytest.fixture
    def small_model(self):
        """Create a small model for testing (reduced dimensions)."""
        config = MiniMaxM25Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rotary_dim=8,
            max_position_embeddings=512,
            num_experts=8,
            num_experts_per_tok=2,
            num_expert_group=2,
            topk_group=2,
            chunk_size=8,
            dtype=torch.float32,
        )
        return MiniMaxM25Model(config, tp_size=1, tp_rank=0)

    def test_forward_shape(self, small_model):
        """Forward pass should produce logits of correct shape."""
        B, L = 2, 4
        input_ids = torch.randint(0, 256, (B, L))
        positions = torch.arange(L).unsqueeze(0).expand(B, -1)
        logits = small_model(input_ids, positions, is_prefill=True)
        assert logits.shape == (B, L, 256)

    def test_decode_step(self, small_model):
        """Single decode step should work after prefill."""
        B = 1
        # Prefill
        input_ids = torch.randint(0, 256, (B, 4))
        positions = torch.arange(4).unsqueeze(0)
        _ = small_model(input_ids, positions, is_prefill=True)

        # Decode
        token = torch.randint(0, 256, (B, 1))
        pos = torch.tensor([[4]])
        logits = small_model(token, pos, is_prefill=False)
        assert logits.shape == (B, 1, 256)

    def test_generate(self, small_model):
        """Generate should produce tokens."""
        input_ids = torch.randint(0, 256, (1, 3))
        output = small_model.generate(input_ids, max_new_tokens=5, greedy=True)
        assert output.shape == (1, 8)  # 3 prompt + 5 generated

    def test_state_manager_init(self, small_model):
        """State manager should be lazy-initialized."""
        assert small_model._state_manager is None
        sm = small_model.state_manager
        assert sm is not None
        assert len(sm.states) == 2  # num_hidden_layers

    def test_explicit_state_manager(self, small_model):
        """init_state_manager should set batch size."""
        sm = small_model.init_state_manager(max_batch_size=16)
        assert sm.max_batch_size == 16
