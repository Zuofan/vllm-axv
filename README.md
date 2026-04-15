# vllm-axv

A pure PyTorch/Python vLLM platform plugin for running **MiniMax-M2.5 230B** on new NPU platforms.

Implements all 11 Tier-1 features required for single-node 8-GPU inference with Tensor Parallelism, using only standard PyTorch operations (no custom C++/CUDA operators).

## Features

| # | Feature | Module | Status |
|---|---------|--------|--------|
| 1 | Platform Registration & Device Management | `vllm_axv/platform.py` | Done |
| 2 | Tensor Parallelism Basics | `vllm_axv/communicator.py` | Done |
| 3 | MoE Forward (TP mode) | `vllm_axv/ops/moe.py` | Done |
| 4 | Linear Attention (GDN) | `vllm_axv/attention/linear_attention.py` | Done |
| 5 | QK Norm with TP Awareness | `vllm_axv/ops/layernorm.py` | Done |
| 6 | KV Head Replication & k_norm Sharding | `vllm_axv/model/weight_utils.py` | Done |
| 7 | FP8 Weight Loading | `vllm_axv/ops/fp8_utils.py` | Done |
| 8 | Sigmoid Routing + Bias | `vllm_axv/ops/routing.py` | Done |
| 9 | RoPE (Partial Dimension) | `vllm_axv/ops/rotary_embedding.py` | Done |
| 10 | State Management | `vllm_axv/attention/state_manager.py` | Done |
| 11 | Basic Sampling | `vllm_axv/ops/sampling.py` | Done |

Full model integration: `vllm_axv/model/minimax_m2.py`

## Architecture

```
vllm_axv/
  __init__.py              # Plugin registration (register() entry point)
  platform.py              # AXVPlatform: device lifecycle, memory, streams
  communicator.py          # AXVCommunicator: TP collectives via torch.distributed
  ops/
    fp8_utils.py           # Block-wise FP8 dequantization (128x128 blocks)
    routing.py             # Sigmoid routing + grouped top-k + correction bias
    layernorm.py           # RMSNorm, TP-aware RMSNorm, QK Norm
    rotary_embedding.py    # Partial-dimension RoPE (rotary_dim=64, head_dim=128)
    moe.py                 # MoE with sort-and-slice dispatch, SwiGLU
    sampling.py            # Top-k / top-p / temperature / greedy sampling
  attention/
    linear_attention.py    # GDN: chunk-based prefill + recurrent decode
    state_manager.py       # Fixed-size state allocation, snapshot/rollback
    backend.py             # Attention backend dispatch
  model/
    minimax_m2.py          # Complete MiniMax-M2.5 model (62 layers)
    weight_utils.py        # TP weight sharding, KV head replication
tests/
  test_routing.py          # Sigmoid routing tests
  test_fp8_utils.py        # FP8 dequantization tests
  test_layernorm.py        # RMSNorm / TP-aware norm tests
  test_linear_attention.py # GDN recurrent + chunk tests
  test_state_manager.py    # State lifecycle tests
  test_moe.py              # MoE forward tests
  test_rotary_embedding.py # RoPE tests
  test_weight_utils.py     # Weight sharding / KV head replication tests
  test_sampling.py         # Sampling tests
  test_model.py            # Full model integration tests
```

## Installation

```bash
# Clone the repository
git clone https://github.com/Zuofan/vllm-axv.git
cd vllm-axv

# Install in development mode
pip install -e ".[dev]"

# Verify installation
python -c "import vllm_axv; print(vllm_axv.__version__)"
```

## Quick Start

### Standalone Usage (without vLLM)

```python
import torch
from vllm_axv.model.minimax_m2 import MiniMaxM25Config, MiniMaxM25Model

# Create a small model for testing
config = MiniMaxM25Config(
    vocab_size=256,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    num_experts=8,
    num_experts_per_tok=2,
    num_expert_group=2,
    topk_group=2,
    dtype=torch.float32,
)

model = MiniMaxM25Model(config, tp_size=1, tp_rank=0)

# Generate tokens
input_ids = torch.randint(0, 256, (1, 4))
output = model.generate(input_ids, max_new_tokens=10, greedy=True)
print(f"Generated: {output}")
```

### As a vLLM Plugin

The package registers itself as a vLLM platform plugin via `pyproject.toml` entry points:

```toml
[project.entry-points."vllm.platform_plugins"]
axv = "vllm_axv:register"
```

When vLLM is installed alongside this package, the AXV platform is automatically discovered.

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific feature tests
pytest tests/test_routing.py -v       # Sigmoid routing
pytest tests/test_linear_attention.py -v  # GDN attention
pytest tests/test_model.py -v         # Full model integration
```

## Key Design Decisions

### Pure PyTorch
All operations use standard `torch.*` APIs. No custom C++/CUDA operators (csrc). This ensures portability to any platform that supports PyTorch.

### Linear Attention (GDN)
MiniMax-M2.5 uses Gated Delta Networks for ALL 62 layers (no standard attention). Two execution paths:
- **Prefill (chunk)**: O(L*C) complexity, processes sequences in chunks
- **Decode (recurrent)**: O(1) per token, single-step state update

The recurrent state `S` has shape `[batch, heads, head_dim, head_dim]` and is **fixed-size** (not growing like KV cache).

### MoE with Sigmoid Routing
256 experts, 8 activated per token. Uses sigmoid scoring (not softmax), grouped top-k selection (32 groups, 8 activated), and correction bias. Sort-and-slice dispatch avoids Python loops.

### FP8 at Load Time
Block-wise (128x128) dequantization from FP8 to BF16 during weight loading. If the target platform supports FP8 natively, dequantization can be skipped.

## Model Configuration (MiniMax-M2.5 230B)

| Parameter | Value |
|-----------|-------|
| Hidden size | 3072 |
| Layers | 62 |
| Q heads | 64 |
| KV heads | 8 |
| Head dim | 128 |
| Rotary dim | 64 |
| Experts | 256 (8 active) |
| Expert groups | 32 |
| Intermediate size | 9216 |
| Vocab size | 200064 |

## License

Apache 2.0
