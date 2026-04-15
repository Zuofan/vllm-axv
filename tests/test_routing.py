"""Tests for Feature 8: Sigmoid Routing + Bias."""

import torch

from vllm_axv.ops.routing import sigmoid_routing_with_bias, _grouped_topk, select_experts


class TestSigmoidRouting:
    def test_basic_shape(self):
        """Output shapes match expectations."""
        N, E, K = 4, 256, 8
        logits = torch.randn(N, E)
        weights, ids = sigmoid_routing_with_bias(logits, top_k=K)
        assert weights.shape == (N, K)
        assert ids.shape == (N, K)

    def test_sigmoid_scores_range(self):
        """Routing weights should be in (0, 1) since sigmoid is used."""
        N, E = 8, 256
        logits = torch.randn(N, E)
        weights, ids = sigmoid_routing_with_bias(logits, top_k=8)
        assert (weights >= 0).all()
        assert (weights <= 1).all()

    def test_expert_ids_valid(self):
        """Selected expert IDs should be in [0, E)."""
        N, E = 4, 256
        logits = torch.randn(N, E)
        _, ids = sigmoid_routing_with_bias(logits, top_k=8)
        assert (ids >= 0).all()
        assert (ids < E).all()

    def test_unique_experts_per_token(self):
        """Each token should select unique experts."""
        N, E = 4, 256
        logits = torch.randn(N, E)
        _, ids = sigmoid_routing_with_bias(logits, top_k=8)
        for i in range(N):
            assert len(ids[i].unique()) == 8, "Duplicate experts selected"

    def test_correction_bias(self):
        """Correction bias should change which experts are selected."""
        N, E = 4, 256
        logits = torch.randn(N, E)

        weights_no_bias, ids_no_bias = sigmoid_routing_with_bias(logits, top_k=8)

        # Apply a strong bias to a subset of experts
        bias = torch.zeros(E)
        bias[100:108] = 100.0  # Strongly prefer experts 100-107

        weights_with_bias, ids_with_bias = sigmoid_routing_with_bias(
            logits, top_k=8, e_score_correction_bias=bias
        )

        # The bias should change selection compared to no-bias
        # (selection differs because bias shifts which groups/experts win)
        assert not torch.equal(ids_no_bias, ids_with_bias), \
            "Bias should change expert selection"

        # Final weights should still be original sigmoid scores (not biased)
        original_scores = logits.float().sigmoid()
        for i in range(N):
            expected_weights = original_scores[i].gather(0, ids_with_bias[i])
            assert torch.allclose(weights_with_bias[i], expected_weights, atol=1e-5)

    def test_grouped_topk(self):
        """Grouped top-k should select from at most topk_group groups."""
        N, E = 4, 256
        scores = torch.randn(N, E)
        num_groups = 32
        topk_group = 8
        experts_per_group = E // num_groups

        ids = _grouped_topk(scores, top_k=8, num_expert_group=num_groups, topk_group=topk_group)

        for i in range(N):
            groups_used = set()
            for eid in ids[i].tolist():
                groups_used.add(eid // experts_per_group)
            assert len(groups_used) <= topk_group

    def test_renormalize(self):
        """When renormalize=True, weights should sum to ~1."""
        N, E = 4, 256
        logits = torch.randn(N, E)
        weights, _ = sigmoid_routing_with_bias(logits, top_k=8, renormalize=True)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_select_experts_softmax(self):
        """select_experts with softmax scoring should also work."""
        N, E = 4, 256
        logits = torch.randn(N, E)
        hidden = torch.randn(N, 3072)
        weights, ids = select_experts(
            hidden, logits, top_k=8, scoring_func="softmax",
            num_expert_group=32, topk_group=8,
        )
        assert weights.shape == (N, 8)
        assert ids.shape == (N, 8)


class TestGroupedTopK:
    def test_deterministic(self):
        """Same input should give same output."""
        scores = torch.randn(4, 256)
        ids1 = _grouped_topk(scores, top_k=8, num_expert_group=32, topk_group=8)
        ids2 = _grouped_topk(scores, top_k=8, num_expert_group=32, topk_group=8)
        assert torch.equal(ids1, ids2)
