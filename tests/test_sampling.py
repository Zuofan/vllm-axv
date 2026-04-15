"""Tests for Feature 11: Basic Sampling."""

import torch

from vllm_axv.ops.sampling import sample, _top_k_filter, _top_p_filter, apply_repetition_penalty


class TestSampling:
    def test_greedy(self):
        """Greedy sampling should return argmax."""
        logits = torch.tensor([[0.1, 0.9, 0.5, 0.3]])
        token = sample(logits, greedy=True)
        assert token.item() == 1

    def test_greedy_batch(self):
        """Greedy should work for batch."""
        logits = torch.tensor([
            [0.1, 0.9, 0.5],
            [0.8, 0.1, 0.2],
        ])
        tokens = sample(logits, greedy=True)
        assert tokens.tolist() == [1, 0]

    def test_output_shape(self):
        """Output should have shape [batch]."""
        logits = torch.randn(4, 1000)
        tokens = sample(logits, temperature=1.0)
        assert tokens.shape == (4,)

    def test_temperature_effect(self):
        """Lower temperature should produce sharper distribution."""
        torch.manual_seed(42)
        logits = torch.randn(1000, 10)
        # Very low temperature → almost deterministic
        tokens_cold = sample(logits, temperature=0.01)
        tokens_greedy = sample(logits, greedy=True)
        # Most should match greedy
        match_rate = (tokens_cold == tokens_greedy).float().mean()
        assert match_rate > 0.9

    def test_valid_token_ids(self):
        """Sampled tokens should be valid indices."""
        vocab_size = 100
        logits = torch.randn(8, vocab_size)
        tokens = sample(logits)
        assert (tokens >= 0).all()
        assert (tokens < vocab_size).all()


class TestTopKFilter:
    def test_basic(self):
        """Top-k should keep only k highest logits."""
        logits = torch.tensor([[1.0, 5.0, 3.0, 2.0, 4.0]])
        filtered = _top_k_filter(logits, top_k=2)
        # Only positions 1 (5.0) and 4 (4.0) should be kept
        assert filtered[0, 1].item() == 5.0
        assert filtered[0, 4].item() == 4.0
        assert filtered[0, 0].item() == float("-inf")


class TestTopPFilter:
    def test_basic(self):
        """Top-p should keep tokens until cumulative prob exceeds threshold."""
        logits = torch.tensor([[10.0, 1.0, 0.1, 0.01]])
        filtered = _top_p_filter(logits, top_p=0.9)
        # The top token (10.0) has >90% probability, so only it should survive
        probs = torch.softmax(filtered, dim=-1)
        assert probs[0, 0] > 0.99


class TestRepetitionPenalty:
    def test_no_penalty(self):
        """Penalty=1.0 should not change logits."""
        logits = torch.randn(2, 100)
        input_ids = torch.randint(0, 100, (2, 10))
        result = apply_repetition_penalty(logits, input_ids, penalty=1.0)
        assert torch.equal(result, logits)

    def test_penalty_reduces_positive(self):
        """Penalty > 1.0 should reduce positive logits for repeated tokens."""
        logits = torch.ones(1, 10) * 5.0
        input_ids = torch.tensor([[0, 1, 2]])
        result = apply_repetition_penalty(logits, input_ids, penalty=2.0)
        assert result[0, 0] < 5.0
        assert result[0, 5] == 5.0  # Non-repeated token unchanged
