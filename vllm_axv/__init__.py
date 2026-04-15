"""
vllm-axv: Pure PyTorch/Python vLLM plugin for MiniMax-M2.5 on new NPU hardware.

This plugin provides all 11 Tier-1 features needed to run MiniMax-M2.5 230B
on a single node with 8 accelerators, using only standard PyTorch operations
(no C++/CUDA custom operators required).
"""

__version__ = "0.1.0"


def register():
    """Register the AXV platform plugin with vLLM."""
    return "vllm_axv.platform.AXVPlatform"
