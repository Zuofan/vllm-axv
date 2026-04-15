"""Tests for Feature 6: KV Head Replication & Weight Sharding."""

import torch

from vllm_axv.model.weight_utils import (
    compute_kv_head_mapping,
    shard_qkv_weight,
    shard_knorm_weight,
    shard_expert_weight,
    WeightLoader,
)


class TestKVHeadMapping:
    def test_standard_split(self):
        """When num_kv_heads >= tp_size, standard split."""
        mapping = compute_kv_head_mapping(num_kv_heads=8, tp_size=4, tp_rank=1)
        assert mapping["local_kv_heads"] == 2
        assert mapping["kv_head_indices"] == [2, 3]
        assert mapping["replicated"] is False

    def test_replication(self):
        """When num_kv_heads < tp_size, heads are replicated."""
        mapping = compute_kv_head_mapping(num_kv_heads=8, tp_size=8, tp_rank=3)
        assert mapping["local_kv_heads"] == 1
        assert mapping["kv_head_indices"] == [3]
        assert mapping["replicated"] is True
        assert mapping["replication_factor"] == 1

    def test_heavy_replication(self):
        """When num_kv_heads << tp_size, multiple ranks share a head."""
        mapping = compute_kv_head_mapping(num_kv_heads=2, tp_size=8, tp_rank=5)
        assert mapping["local_kv_heads"] == 1
        assert mapping["replicated"] is True
        assert mapping["replication_factor"] == 4
        assert mapping["kv_head_indices"] == [1]  # rank 5 // 4 = 1


class TestShardQKVWeight:
    def test_q_shard(self):
        """Q projection should be column-parallel split."""
        weight = torch.randn(8192, 3072)  # 64 heads * 128 dim
        shard = shard_qkv_weight(weight, 64, 8, 128, tp_size=8, tp_rank=0, proj_type="q")
        assert shard.shape == (1024, 3072)  # 8 heads * 128 dim

    def test_k_shard_replicated(self):
        """K projection with 8 KV heads / TP=8 should get 1 head."""
        weight = torch.randn(1024, 3072)  # 8 heads * 128 dim
        shard = shard_qkv_weight(weight, 64, 8, 128, tp_size=8, tp_rank=3, proj_type="k")
        assert shard.shape == (128, 3072)  # 1 head * 128 dim

    def test_v_shard(self):
        """V projection should shard same as K."""
        weight = torch.randn(1024, 3072)
        shard = shard_qkv_weight(weight, 64, 8, 128, tp_size=8, tp_rank=5, proj_type="v")
        assert shard.shape == (128, 3072)


class TestShardKnormWeight:
    def test_shard_by_kv_head(self):
        """k_norm weight should be sharded by KV head."""
        weight = torch.arange(1024, dtype=torch.float32)  # 8 heads * 128 dim
        shard = shard_knorm_weight(weight, num_kv_heads=8, head_dim=128, tp_size=8, tp_rank=2)
        assert shard.shape == (128,)
        expected = weight[256:384]
        assert torch.equal(shard, expected)


class TestShardExpertWeight:
    def test_column_parallel(self):
        """Expert gate/up weight: shard along dim 0."""
        weight = torch.randn(9216, 3072)
        shard = shard_expert_weight(weight, tp_size=8, tp_rank=0, shard_dim=0)
        assert shard.shape == (1152, 3072)

    def test_row_parallel(self):
        """Expert down weight: shard along dim 1."""
        weight = torch.randn(3072, 9216)
        shard = shard_expert_weight(weight, tp_size=8, tp_rank=0, shard_dim=1)
        assert shard.shape == (3072, 1152)


class TestWeightLoader:
    def test_q_proj_sharding(self):
        """WeightLoader should shard q_proj correctly."""
        loader = WeightLoader(tp_size=8, tp_rank=0)
        weight = torch.randn(8192, 3072)
        shard = loader.shard_weight("layers.0.self_attn.q_proj.weight", weight)
        assert shard.shape == (1024, 3072)

    def test_gate_not_sharded(self):
        """Gate weight should not be sharded."""
        loader = WeightLoader(tp_size=8, tp_rank=0)
        weight = torch.randn(256, 3072)
        shard = loader.shard_weight("layers.0.block_sparse_moe.gate.weight", weight)
        assert shard.shape == (256, 3072)

    def test_no_shard_tp1(self):
        """TP=1 should return weight unchanged."""
        loader = WeightLoader(tp_size=1, tp_rank=0)
        weight = torch.randn(100, 200)
        shard = loader.shard_weight("anything.weight", weight)
        assert torch.equal(shard, weight)
