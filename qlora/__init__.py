"""Lightweight Apple Silicon MLX QLoRA training & dual-export package for `.miv` (`mivfp4` / `mivfp4e`).

Strictly decoupled from `miv/` C++ runtime (zero Python / zero MLX dependency in `miv/`).
"""

from .export_adapter import (
    export_native_miv_adapter,
    export_unrotated_standard_adapter,
    invert_rotated_lora_to_standard,
)
from .miv_loader import (
    MivArtifactReader,
    MivWeightObject,
    RotationBasis,
    dequantize_packed_weight_bf16,
    fwht64_mlx,
    load_rotation_basis,
)
from .mivfp4_qlora import (
    Mivfp4CausalLM,
    Mivfp4QLoRALinear,
    load_miv_qlora_model,
)

__all__ = [
    "MivArtifactReader",
    "MivWeightObject",
    "RotationBasis",
    "dequantize_packed_weight_bf16",
    "fwht64_mlx",
    "load_rotation_basis",
    "Mivfp4QLoRALinear",
    "Mivfp4CausalLM",
    "load_miv_qlora_model",
    "export_native_miv_adapter",
    "export_unrotated_standard_adapter",
    "invert_rotated_lora_to_standard",
]
