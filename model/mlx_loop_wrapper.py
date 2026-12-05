"""Zero-Finetuning Middle-Layer Looping Wrapper for MLX Transformer Models.

Reuses a contiguous middle slice `layers[start:end]` `k` times per forward pass by
expanding `model.model.layers` with weight-tied references to the exact same
TransformerBlock instances:
  - 0.00 GB extra weight memory (true weight-tying!)
  - Native per-virtual-layer KV caching (`mlx_lm` creates one KVCache per entry in `model.layers`)
  - Works seamlessly with both base 4-bit MLX models and LoRA adapters!
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple


def apply_middle_layer_loop(
    model: Any,
    loop_k: int = 1,
    loop_start: Optional[int] = None,
    loop_end: Optional[int] = None,
    loop_width: int = 8,
) -> Tuple[int, int, int, int]:
    """Configure weight-tied middle-layer looping on an MLX causal LM in place.

    Stores the original unlooped layer list on `model._orig_layers` so it can be
    cleanly reconfigured or restored anytime.

    Returns:
        (orig_depth, effective_depth, start, end)
    """
    assert loop_k >= 1, f"loop_k must be >= 1, got {loop_k}"
    backbone = model.model if hasattr(model, "model") else model
    assert hasattr(backbone, "layers"), "Model backbone has no `.layers` attribute"

    if not hasattr(model, "_orig_layers"):
        model._orig_layers = list(backbone.layers)

    orig: List[Any] = model._orig_layers
    n_orig = len(orig)

    if loop_k == 1:
        backbone.layers = list(orig)
        return n_orig, n_orig, 0, 0

    if loop_start is None or loop_end is None:
        w = min(max(1, loop_width), n_orig)
        start = (n_orig - w) // 2
        end = start + w
    else:
        start = int(loop_start)
        end = int(loop_end)

    assert 0 <= start < end <= n_orig, f"Invalid loop slice [{start}:{end}] for {n_orig} layers"

    looped = orig[:start] + (orig[start:end] * loop_k) + orig[end:]
    backbone.layers = looped
    return n_orig, len(looped), start, end


def restore_original_layers(model: Any) -> None:
    """Restore original unlooped layers (`k = 1`)."""
    if hasattr(model, "_orig_layers"):
        backbone = model.model if hasattr(model, "model") else model
        backbone.layers = list(model._orig_layers)
