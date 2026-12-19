#!/usr/bin/env python3
"""Estimate Phi-3.5-MoE slot startup memory from metadata, without Torch or weights."""

import argparse
import json
from pathlib import Path
import shutil

MIB = 1 << 20
GIB = 1 << 30


def estimate(config, index, *, cache_bytes, vram_total_bytes, vram_free_bytes,
             expert_cache_format="native", expert_cache_blocksizes=None):
    """Estimate a uniform numbered expert bank without reading tensors."""
    if expert_cache_format not in ("native", "nf4"):
        raise ValueError("expert_cache_format must be 'native' or 'nf4'")
    if expert_cache_blocksizes is not None and expert_cache_format != "nf4":
        raise ValueError("expert_cache_blocksizes requires expert_cache_format='nf4'")
    if config.get("model_type") != "phimoe" or config.get("torch_dtype") not in (
        "float16", "bfloat16"
    ) or config.get("quantization_config"):
        raise ValueError("expected an uncompressed FP16/BF16 PhiMoE checkpoint")
    if not 0 < vram_free_bytes <= vram_total_bytes:
        raise ValueError("free VRAM must be positive and no greater than total VRAM")
    layers, experts, hidden, intermediate = (
        config[key] for key in ("num_hidden_layers", "num_local_experts", "hidden_size", "intermediate_size")
    )
    if min(layers, experts, hidden, intermediate) <= 0:
        raise ValueError("checkpoint dimensions must be positive")
    expected = {
        f"model.layers.{layer}.block_sparse_moe.experts.{expert}.w{projection}.weight"
        for layer in range(layers) for expert in range(experts) for projection in (1, 2, 3)
    }
    indexed = {key for key in index["weight_map"] if ".experts." in key}
    if indexed != expected:
        raise ValueError("index does not match the numbered PhiMoE expert layout")
    per_expert = 3 * hidden * intermediate
    checkpoint_bytes = index["metadata"]["total_size"]
    dense_bytes = checkpoint_bytes - layers * experts * (2 * per_expert)
    if dense_bytes <= 0:
        raise ValueError("index metadata leaves no dense checkpoint payload")
    expert_bytes = 2 * per_expert
    if expert_cache_format == "nf4":
        # Match the PhiMoE adapter default. Blocks sit on each projection's input width:
        # gate/up over hidden, down over intermediate.
        blocksizes = expert_cache_blocksizes or (64, 64, 64)
        if isinstance(blocksizes, int):
            blocksizes = (blocksizes,) * 3
        blocksizes = tuple(blocksizes)
        if len(blocksizes) != 3:
            raise ValueError("expert_cache_blocksizes must be one integer or three values")
        widths = (hidden, hidden, intermediate)
        for width, blocksize in zip(widths, blocksizes):
            if blocksize <= 0 or width % blocksize:
                raise ValueError("NF4 slots require expert input widths divisible by the block size")
        # Like NF4ExpertWeights: packed nibbles and one FP32 scale per block, no nested quant.
        gate_blocks = (hidden * intermediate) // blocksizes[0]
        up_blocks = (hidden * intermediate) // blocksizes[1]
        down_blocks = (hidden * intermediate) // blocksizes[2]
        expert_bytes = per_expert // 2 + 4 * (gate_blocks + up_blocks + down_blocks)
    bank_bytes = layers * experts * expert_bytes
    slots = cache_bytes // expert_bytes
    if slots < 1:
        raise ValueError(f"GPU cache budget must fit one expert ({expert_bytes / MIB:g} MiB)")
    scratch_bytes = 2 * expert_bytes
    # Keep aligned with install_phimoe_slots. This is a startup estimate, not a peak.
    reserve_bytes = max(512 * MIB, vram_total_bytes // 10)
    required_bytes = dense_bytes + slots * expert_bytes + scratch_bytes + reserve_bytes
    return {
        "expert_cache_format": expert_cache_format,
        "checkpoint_payload_bytes": checkpoint_bytes,
        "original_plus_splits_payload_estimate_bytes": checkpoint_bytes * 2,
        "eager_host_expert_bytes": bank_bytes,
        "nf4_blocksizes": tuple(blocksizes) if expert_cache_format == "nf4" else None,
        "host_startup_required_bytes_estimate": bank_bytes + scratch_bytes + 2 * GIB,
        "expert_bytes": expert_bytes,
        "dense_bytes_estimate": dense_bytes,
        "gpu_slots": slots,
        "gpu_slot_bytes": slots * expert_bytes,
        "gpu_scratch_bytes": scratch_bytes,
        "gpu_reserve_bytes": reserve_bytes,
        "gpu_startup_required_bytes_estimate": required_bytes,
        "gpu_margin_bytes_estimate": vram_free_bytes - required_bytes,
        "gpu_startup_budget_passes_estimate": vram_free_bytes >= required_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata_dir", type=Path, help="Directory with config.json and model.safetensors.index.json")
    parser.add_argument("--cache-mib", type=int, required=True)
    parser.add_argument("--expert-cache-format", choices=("native", "nf4"), default="native")
    parser.add_argument("--expert-cache-blocksizes", default=None,
                        help="NF4 block sizes: one integer, or GATE,UP,DOWN (default 64,64,64)")
    parser.add_argument("--vram-total-mib", type=int, required=True)
    parser.add_argument("--vram-free-mib", type=int, required=True, help="Measured free VRAM, or total for an optimistic bound")
    parser.add_argument("--disk-path", type=Path, help="Check space for originals plus splits on this existing filesystem")
    args = parser.parse_args()
    blocksizes = None
    if args.expert_cache_blocksizes is not None:
        parts = [int(part) for part in args.expert_cache_blocksizes.split(",")]
        blocksizes = parts[0] if len(parts) == 1 else tuple(parts)
    try:
        result = estimate(
            json.loads((args.metadata_dir / "config.json").read_text()),
            json.loads((args.metadata_dir / "model.safetensors.index.json").read_text()),
            cache_bytes=args.cache_mib * MIB,
            vram_total_bytes=args.vram_total_mib * MIB,
            vram_free_bytes=args.vram_free_mib * MIB,
            expert_cache_format=args.expert_cache_format,
            expert_cache_blocksizes=blocksizes,
        )
        if args.disk_path is not None:
            free = shutil.disk_usage(args.disk_path).free
            result["disk_free_bytes"] = free
            result["disk_payload_budget_passes_estimate"] = free >= result["original_plus_splits_payload_estimate_bytes"]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if (result["gpu_startup_budget_passes_estimate"] and
                 result.get("disk_payload_budget_passes_estimate", True)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
