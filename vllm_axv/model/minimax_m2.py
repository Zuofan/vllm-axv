"""
MiniMax-M2.5 230B Model — Full Integration

Pure PyTorch/Python implementation of the MiniMax-M2.5 230B model
for single-node 8-GPU inference with Tensor Parallelism.

Architecture:
    - 62 transformer layers, ALL using linear attention (GDN)
    - MoE FFN: 256 experts, 8 activated per token, sigmoid routing
    - GQA: 64 Q heads, 8 KV heads
    - head_dim = 128, hidden_dim = 3072
    - Partial RoPE: rotary_dim = 64 (first 64 of 128 dims)
    - FP8 block-wise quantized checkpoint (128×128 blocks)
    - QK Norm with TP-aware variance correction

This module defines the complete model graph and can be used either:
  1. Standalone (with the weight loader and state manager)
  2. As a vLLM model plugin (registered via the platform)

All operations use standard PyTorch — no custom C++ operators.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

from vllm_axv.attention.linear_attention import (
    chunk_gated_delta_rule_forward,
    gated_delta_rule_recurrent_step,
)
from vllm_axv.attention.state_manager import StateManager
from vllm_axv.ops.layernorm import RMSNorm, RMSNormTP
from vllm_axv.ops.moe import MoELayer
from vllm_axv.ops.rotary_embedding import RotaryEmbedding
from vllm_axv.ops.sampling import sample

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

class MiniMaxM25Config:
    """MiniMax-M2.5 230B model configuration."""

    def __init__(
        self,
        vocab_size: int = 200064,
        hidden_size: int = 3072,
        intermediate_size: int = 9216,
        num_hidden_layers: int = 62,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        rotary_dim: int = 64,
        max_position_embeddings: int = 200000,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        num_expert_group: int = 32,
        topk_group: int = 8,
        attn_type: int = 1,  # 1 = linear attention (GDN)
        chunk_size: int = 64,
        dtype: torch.dtype = torch.bfloat16,
        **kwargs: Any,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.attn_type = attn_type
        self.chunk_size = chunk_size
        self.dtype = dtype

    @classmethod
    def from_pretrained(cls, model_name_or_path: str, **kwargs: Any) -> "MiniMaxM25Config":
        """Load config from a HuggingFace model directory or hub."""
        try:
            from transformers import AutoConfig
            hf_config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
            return cls(
                vocab_size=getattr(hf_config, "vocab_size", 200064),
                hidden_size=getattr(hf_config, "hidden_size", 3072),
                intermediate_size=getattr(hf_config, "intermediate_size", 9216),
                num_hidden_layers=getattr(hf_config, "num_hidden_layers", 62),
                num_attention_heads=getattr(hf_config, "num_attention_heads", 64),
                num_key_value_heads=getattr(hf_config, "num_key_value_heads", 8),
                head_dim=getattr(hf_config, "head_dim", 128),
                rotary_dim=getattr(hf_config, "rotary_dim", 64),
                max_position_embeddings=getattr(hf_config, "max_position_embeddings", 200000),
                rope_theta=getattr(hf_config, "rope_theta", 10000.0),
                rms_norm_eps=getattr(hf_config, "rms_norm_eps", 1e-6),
                num_experts=getattr(hf_config, "num_local_experts", 256),
                num_experts_per_tok=getattr(hf_config, "num_experts_per_tok", 8),
                num_expert_group=getattr(hf_config, "num_expert_group", 32),
                topk_group=getattr(hf_config, "topk_group", 8),
                attn_type=getattr(hf_config, "attn_type", 1),
                chunk_size=getattr(hf_config, "chunk_size", 64),
                **kwargs,
            )
        except Exception as e:
            logger.warning("Failed to load HF config: %s. Using defaults.", e)
            return cls(**kwargs)


# ---------------------------------------------------------------------------
# Attention layer (wraps GDN with RoPE and QK Norm)
# ---------------------------------------------------------------------------

class MiniMaxAttention(nn.Module):
    """
    Single attention layer for MiniMax-M2.5.

    Includes:
      - QKV projections
      - RoPE (partial dimension)
      - QK Norm (TP-aware)
      - GDN linear attention (prefill chunk / decode recurrent)
      - Output projection
    """

    def __init__(
        self,
        config: MiniMaxM25Config,
        layer_idx: int,
        tp_size: int = 1,
        tp_rank: int = 0,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim

        # TP-sharded head counts
        self.num_q_heads = config.num_attention_heads // tp_size
        if config.num_key_value_heads >= tp_size:
            self.num_kv_heads = config.num_key_value_heads // tp_size
        else:
            self.num_kv_heads = 1  # replicated
        self.num_kv_groups = self.num_q_heads // self.num_kv_heads

        dtype = config.dtype

        # Q/K/V/O projections
        self.q_proj = nn.Linear(
            config.hidden_size, self.num_q_heads * config.head_dim,
            bias=False, dtype=dtype, device=device,
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * config.head_dim,
            bias=False, dtype=dtype, device=device,
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * config.head_dim,
            bias=False, dtype=dtype, device=device,
        )
        self.o_proj = nn.Linear(
            self.num_q_heads * config.head_dim, config.hidden_size,
            bias=False, dtype=dtype, device=device,
        )

        # Beta gate projection (for GDN)
        self.beta_proj = nn.Linear(
            config.hidden_size, self.num_q_heads,
            bias=False, dtype=dtype, device=device,
        )

        # QK Norm
        self.q_norm = RMSNormTP(
            self.num_q_heads * config.head_dim,
            eps=config.rms_norm_eps,
            tp_world_size=tp_size,
            dtype=dtype,
        )
        self.k_norm = RMSNorm(
            self.num_kv_heads * config.head_dim,
            eps=config.rms_norm_eps,
            dtype=dtype,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb: RotaryEmbedding,
        state: torch.Tensor | None = None,
        is_prefill: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: [batch, seq_len, hidden_size]
            positions:     [batch, seq_len] or [num_tokens]
            rotary_emb:    Shared RoPE module
            state:         [batch, num_q_heads, head_dim, head_dim] or None
            is_prefill:    Whether this is a prefill (chunk) or decode (recurrent)

        Returns:
            output: [batch, seq_len, hidden_size]
            new_state: [batch, num_q_heads, head_dim, head_dim]
        """
        B, L, _ = hidden_states.shape

        # 1. QKV projections
        q = self.q_proj(hidden_states)  # [B, L, num_q_heads * D]
        k = self.k_proj(hidden_states)  # [B, L, num_kv_heads * D]
        v = self.v_proj(hidden_states)  # [B, L, num_kv_heads * D]
        beta = self.beta_proj(hidden_states).sigmoid()  # [B, L, num_q_heads]

        # 2. QK Norm
        q = self.q_norm(q)
        k = self.k_norm(k)

        # 3. Reshape to heads
        q = q.view(B, L, self.num_q_heads, self.head_dim)
        k = k.view(B, L, self.num_kv_heads, self.head_dim)
        v = v.view(B, L, self.num_kv_heads, self.head_dim)

        # 4. RoPE (partial dimension)
        if positions.dim() == 1:
            positions = positions.unsqueeze(0).expand(B, -1)
        # Flatten for RoPE, then reshape back
        q_flat = q.reshape(B * L, self.num_q_heads, self.head_dim)
        k_flat = k.reshape(B * L, self.num_kv_heads, self.head_dim)
        pos_flat = positions.reshape(B * L)
        q_flat, k_flat = rotary_emb(q_flat, k_flat, pos_flat)
        q = q_flat.view(B, L, self.num_q_heads, self.head_dim)
        k = k_flat.view(B, L, self.num_kv_heads, self.head_dim)

        # 5. Expand KV heads (GQA)
        if self.num_kv_groups > 1:
            k = k.unsqueeze(3).expand(-1, -1, -1, self.num_kv_groups, -1)
            k = k.reshape(B, L, self.num_q_heads, self.head_dim)
            v = v.unsqueeze(3).expand(-1, -1, -1, self.num_kv_groups, -1)
            v = v.reshape(B, L, self.num_q_heads, self.head_dim)

        # 6. GDN linear attention
        # Rearrange: [B, L, H, D] → [B, H, L, D]
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        beta_h = beta.unsqueeze(-1).permute(0, 2, 1, 3)  # [B, H, L, 1]

        if is_prefill and L > 1:
            attn_output, new_state = chunk_gated_delta_rule_forward(
                q, k, v, beta_h,
                initial_state=state,
                chunk_size=self.config.chunk_size,
            )
        else:
            # Decode: single token
            q_s = q.squeeze(2)       # [B, H, D]
            k_s = k.squeeze(2)
            v_s = v.squeeze(2)
            b_s = beta_h.squeeze(2)  # [B, H, 1]

            if state is None:
                state = torch.zeros(
                    B, self.num_q_heads, self.head_dim, self.head_dim,
                    device=hidden_states.device, dtype=torch.float32,
                )
            attn_output, new_state = gated_delta_rule_recurrent_step(
                q_s, k_s, v_s, b_s, state,
            )
            attn_output = attn_output.unsqueeze(2)  # [B, H, 1, D]

        # [B, H, L, D] → [B, L, H*D]
        attn_output = attn_output.permute(0, 2, 1, 3).reshape(B, L, -1)

        # 7. Output projection
        output = self.o_proj(attn_output.to(hidden_states.dtype))

        # 8. TP all_reduce
        if self.tp_size > 1:
            import torch.distributed as dist
            dist.all_reduce(output)

        return output, new_state


# ---------------------------------------------------------------------------
# Transformer layer
# ---------------------------------------------------------------------------

class MiniMaxTransformerLayer(nn.Module):
    """
    Single transformer layer: Attention + MoE FFN with residual connections.
    """

    def __init__(
        self,
        config: MiniMaxM25Config,
        layer_idx: int,
        tp_size: int = 1,
        tp_rank: int = 0,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        dtype = config.dtype

        # Pre-attention norm
        self.input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype,
        )

        # Attention
        self.self_attn = MiniMaxAttention(
            config, layer_idx, tp_size=tp_size, tp_rank=tp_rank, device=device,
        )

        # Post-attention norm
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype,
        )

        # MoE FFN
        self.block_sparse_moe = MoELayer(
            hidden_dim=config.hidden_size,
            intermediate_dim=config.intermediate_size,
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            num_expert_group=config.num_expert_group,
            topk_group=config.topk_group,
            tp_size=tp_size,
            dtype=dtype,
            device=device,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb: RotaryEmbedding,
        state: torch.Tensor | None = None,
        is_prefill: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: [batch, seq_len, hidden_size]

        Returns:
            hidden_states: [batch, seq_len, hidden_size]
            new_state: attention state for this layer
        """
        # Attention with residual
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_output, new_state = self.self_attn(
            hidden_states, positions, rotary_emb, state=state, is_prefill=is_prefill,
        )
        hidden_states = residual + attn_output

        # MoE FFN with residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        # Flatten for MoE: [B, L, D] → [B*L, D]
        B, L, D = hidden_states.shape
        moe_input = hidden_states.view(-1, D)
        moe_output = self.block_sparse_moe(moe_input)
        hidden_states = residual + moe_output.view(B, L, D)

        return hidden_states, new_state


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class MiniMaxM25Model(nn.Module):
    """
    Complete MiniMax-M2.5 230B model.

    Architecture:
        Embedding → 62 × (Attention + MoE) → RMSNorm → LM Head

    Usage (standalone)::

        config = MiniMaxM25Config()
        model = MiniMaxM25Model(config)
        # Load weights ...
        output = model(input_ids, positions)

    Usage (with vLLM)::

        # Registered automatically via platform plugin.
        # vLLM calls model.forward() during inference.
    """

    def __init__(
        self,
        config: MiniMaxM25Config,
        tp_size: int = 1,
        tp_rank: int = 0,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.config = config
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        dtype = config.dtype

        # Token embedding (column-parallel)
        local_vocab = config.vocab_size // tp_size if tp_size > 1 else config.vocab_size
        self.embed_tokens = nn.Embedding(
            local_vocab, config.hidden_size, dtype=dtype, device=device,
        )

        # Shared RoPE
        self.rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim,
            rotary_dim=config.rotary_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
            device=device,
        )

        # Transformer layers
        self.layers = nn.ModuleList([
            MiniMaxTransformerLayer(
                config, layer_idx=i, tp_size=tp_size, tp_rank=tp_rank, device=device,
            )
            for i in range(config.num_hidden_layers)
        ])

        # Final norm
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, dtype=dtype)

        # LM head (tied or separate)
        self.lm_head = nn.Linear(
            config.hidden_size, local_vocab, bias=False, dtype=dtype, device=device,
        )

        # State manager (lazy init)
        self._state_manager: StateManager | None = None

    @property
    def state_manager(self) -> StateManager:
        """Lazy-init state manager."""
        if self._state_manager is None:
            self._state_manager = StateManager(
                num_layers=self.config.num_hidden_layers,
                num_heads=self.config.num_attention_heads // self.tp_size,
                head_dim=self.config.head_dim,
                max_batch_size=32,
                device=next(self.parameters()).device,
            )
        return self._state_manager

    def init_state_manager(self, max_batch_size: int = 32) -> StateManager:
        """Explicitly initialize the state manager with a specific batch size."""
        device = next(self.parameters()).device
        self._state_manager = StateManager(
            num_layers=self.config.num_hidden_layers,
            num_heads=self.config.num_attention_heads // self.tp_size,
            head_dim=self.config.head_dim,
            max_batch_size=max_batch_size,
            device=device,
        )
        return self._state_manager

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool = False,
        batch_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Full forward pass.

        Args:
            input_ids:     [batch, seq_len] token IDs.
            positions:     [batch, seq_len] position indices.
            is_prefill:    True for prefill phase, False for decode.
            batch_indices: State slot indices for each batch entry.

        Returns:
            Logits of shape ``[batch, seq_len, vocab_size]`` (local vocab if TP>1).
        """
        # 1. Embedding
        hidden_states = self.embed_tokens(input_ids)  # [B, L, D]

        B = hidden_states.shape[0]

        # Default batch_indices: use first B slots
        if batch_indices is None:
            batch_indices = torch.arange(B, device=hidden_states.device)

        # 2. Transformer layers
        for i, layer in enumerate(self.layers):
            state = self.state_manager.get_ssm_state(i, batch_indices)

            hidden_states, new_state = layer(
                hidden_states, positions, self.rotary_emb,
                state=state, is_prefill=is_prefill,
            )

            # Update state
            self.state_manager.update_state(i, new_state, batch_indices)

        # 3. Final norm + LM head
        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)

        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        greedy: bool = False,
    ) -> torch.Tensor:
        """
        Simple autoregressive generation loop.

        Args:
            input_ids:      [batch, prompt_len]
            max_new_tokens: Maximum new tokens to generate.
            temperature:    Sampling temperature.
            top_k:          Top-k filter.
            top_p:          Nucleus sampling threshold.
            greedy:         If True, use greedy decoding.

        Returns:
            Generated token IDs of shape ``[batch, prompt_len + new_tokens]``.
        """
        B, L = input_ids.shape
        device = input_ids.device

        # Initialize state manager
        self.init_state_manager(max_batch_size=B)

        # Prefill
        positions = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
        logits = self.forward(input_ids, positions, is_prefill=True)

        # Sample first token
        next_logits = logits[:, -1, :]  # [B, V]
        next_token = sample(next_logits, temperature, top_k, top_p, greedy)
        generated = [next_token.unsqueeze(1)]

        # Decode loop
        for step in range(max_new_tokens - 1):
            pos = torch.full((B, 1), L + step, device=device, dtype=torch.long)
            token_input = next_token.unsqueeze(1)  # [B, 1]
            logits = self.forward(token_input, pos, is_prefill=False)
            next_logits = logits[:, -1, :]
            next_token = sample(next_logits, temperature, top_k, top_p, greedy)
            generated.append(next_token.unsqueeze(1))

        all_tokens = torch.cat([input_ids] + generated, dim=1)
        return all_tokens
