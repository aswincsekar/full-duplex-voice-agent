"""Path B: Dual-Stream Layer-4 Audio Projector (Ridge Warm-Start + Residual Neural AEC) for 4-bit MLX Qwen3-4B.

Injects K=16 temporal audio slots from frozen `whisper-small.en` encoder (`d=768`) directly
into Qwen3-4B's Layer 4 residual stream (`d=2560`) — ZERO Whisper text decoder, ZERO VAD, ZERO DSP AEC!

Architecture:
    base  = (mic_enc - x_mean) @ W_ridge + y_mean         # Closed-form L4 Ridge semantic bus (Step 0 works!)
    delta = MLP(concat([mic_enc, asst_enc, mic_enc - asst_enc]))  # Zero-init residual for neural AEC + sharp phonetics
    slots = LayerNorm-matched (base + delta)              # [B, K, 2560] injected at Layer 4
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
import numpy as np


class L4DualStreamAudioProjector(nn.Module):
    """Dual-stream `[mic_enc, asst_enc]` -> Qwen3 Layer-4 residual stream `[B, K, 2560]`."""

    def __init__(
        self,
        enc_dim: int = 768,
        llm_dim: int = 2560,
        hidden_dim: int = 1024,
        n_slots: int = 16,
    ) -> None:
        super().__init__()
        self.enc_dim = enc_dim
        self.llm_dim = llm_dim
        self.hidden_dim = hidden_dim
        self.n_slots = n_slots

        # 1. Closed-form L4 Ridge-initialized linear path on mic_enc
        self.base_proj = nn.Linear(enc_dim, llm_dim, bias=True)

        # 2. Dual-stream residual MLP: sees [mic, asst, mic - asst] to perform implicit neural AEC + lexical sharpening
        #    Plus learnable slot positional embedding (helps temporal order across K=16 chunks)
        self.slot_pos = mx.zeros((1, n_slots, llm_dim), dtype=mx.float32)
        self.in_norm = nn.LayerNorm(enc_dim * 3)
        self.res_fc1 = nn.Linear(enc_dim * 3, hidden_dim, bias=True)
        self.res_fc2 = nn.Linear(hidden_dim, llm_dim, bias=True)

        # Zero-initialize final residual layer so Step 0 equals pure closed-form L4 Ridge!
        self.res_fc2.weight = mx.zeros_like(self.res_fc2.weight)
        self.res_fc2.bias = mx.zeros_like(self.res_fc2.bias)

        # Learnable global residual scale (starts at 1.0, stabilized by L4 target norm)
        self.out_scale = mx.array([1.0], dtype=mx.float32)

    def init_from_ridge(self, W_np: np.ndarray, x_mean_np: np.ndarray, y_mean_np: np.ndarray) -> None:
        """Load closed-form Ridge solution `y = (x - x_mean) @ W + y_mean` into `base_proj`."""
        # mlx nn.Linear computes `x @ weight.T + bias`
        W = W_np.astype(np.float32)  # [enc_dim, llm_dim]
        xm = x_mean_np.reshape(1, -1).astype(np.float32)
        ym = y_mean_np.reshape(1, -1).astype(np.float32)
        b = (ym - xm @ W).reshape(-1)
        self.base_proj.weight = mx.array(W.T)
        self.base_proj.bias = mx.array(b)

    def __call__(self, mic_enc: mx.array, asst_enc: mx.array) -> mx.array:
        """
        Args:
            mic_enc:  [B, K, enc_dim] frozen Whisper encoder chunks of raw mic audio
            asst_enc: [B, K, enc_dim] frozen Whisper encoder chunks of speaker output (zeros if silent)
        Returns:
            [B, K, llm_dim] Layer-4 residual states
        """
        base = self.base_proj(mic_enc)
        dual = mx.concatenate([mic_enc, asst_enc, mic_enc - asst_enc], axis=-1)
        delta = self.res_fc2(nn.gelu(self.res_fc1(self.in_norm(dual))))
        return (base + delta + self.slot_pos) * self.out_scale

    def save_weights_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        flat = dict(nn.utils.tree_flatten(self.parameters()))
        mx.savez(str(path), **flat)

    def load_weights_npz(self, path: Path) -> None:
        loaded = mx.load(str(path))
        self.load_weights(list(loaded.items()))


def build_audio_prompt_ids(
    tokenizer: Any,
    system_prompt: str,
    context_prefix: str = "",
    n_slots: int = 16,
) -> Tuple[List[int], int, int]:
    """Build tokenized prompt with `n_slots` placeholder tokens inside the user turn.

    Returns `(prompt_ids, slot_start, slot_end)`.
    """
    sentinel = "AUDIO_SLOTS_SENTINEL_XYZ"
    user_text = f"{context_prefix}{sentinel}" if context_prefix else sentinel
    full = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    pre_str, suf_str = full.split(sentinel)
    pre_ids = tokenizer.encode(pre_str, add_special_tokens=False)
    suf_ids = tokenizer.encode(suf_str, add_special_tokens=False)
    slot_tok = tokenizer.encode(" audio", add_special_tokens=False)[0]
    prompt_ids = pre_ids + [slot_tok] * n_slots + suf_ids
    return prompt_ids, len(pre_ids), len(pre_ids) + n_slots


def forward_qwen_with_l4_patch(
    qwen_model: Any,
    input_ids: mx.array,          # [1, L_total]
    patched_slots: mx.array,      # [1, K, llm_dim]
    slot_start: int,
    slot_end: int,
    patch_layer: int = 4,
) -> mx.array:
    """Differentiable forward pass through Qwen3 with `patched_slots` injected right before `patch_layer`."""
    h = qwen_model.model.embed_tokens(input_ids)
    mask = create_attention_mask(h, None)
    patched = patched_slots.astype(h.dtype)

    for l_idx, layer in enumerate(qwen_model.model.layers):
        if l_idx == patch_layer:
            h = mx.concatenate([h[:, :slot_start, :], patched, h[:, slot_end:, :]], axis=1)
        h = layer(h, mask, None)

    h = qwen_model.model.norm(h)
    if qwen_model.args.tie_word_embeddings:
        return qwen_model.model.embed_tokens.as_linear(h)
    return qwen_model.lm_head(h)


def generate_qwen_with_l4_audio(
    qwen_model: Any,
    tokenizer: Any,
    projector: L4DualStreamAudioProjector,
    prompt_ids: List[int],
    slot_start: int,
    slot_end: int,
    mic_enc_np: np.ndarray,       # [K, enc_dim]
    asst_enc_np: np.ndarray,      # [K, enc_dim]
    patch_layer: int = 4,
    max_new_tokens: int = 64,
    temp: float = 0.0,
) -> str:
    """Fast KV-cached autoregressive generation directly from Layer-4 audio slots (ZERO transcript!)."""
    mic_mx = mx.array(mic_enc_np[None, :, :], dtype=mx.float32)
    asst_mx = mx.array(asst_enc_np[None, :, :], dtype=mx.float32)
    slots_mx = projector(mic_mx, asst_mx)

    cache = make_prompt_cache(qwen_model)
    x = mx.array([prompt_ids], dtype=mx.int32)
    h = qwen_model.model.embed_tokens(x)
    mask = create_attention_mask(h, cache[0])
    slots_cast = slots_mx.astype(h.dtype)

    for l_idx, (layer, c) in enumerate(zip(qwen_model.model.layers, cache)):
        if l_idx == patch_layer:
            h = mx.concatenate([h[:, :slot_start, :], slots_cast, h[:, slot_end:, :]], axis=1)
        h = layer(h, mask, c)

    h_norm = qwen_model.model.norm(h)
    if qwen_model.args.tie_word_embeddings:
        logits = qwen_model.model.embed_tokens.as_linear(h_norm[:, -1:, :])
    else:
        logits = qwen_model.lm_head(h_norm[:, -1:, :])

    eos_ids = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    def _sample(lvec: mx.array) -> int:
        if temp <= 0.0:
            return int(mx.argmax(lvec).item())
        return int(mx.random.categorical(lvec / temp).item())

    gen_ids: List[int] = []
    next_tok = _sample(logits[0, -1, :])
    for _ in range(max_new_tokens):
        if next_tok in eos_ids:
            break
        gen_ids.append(next_tok)
        step_logits = qwen_model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
        next_tok = _sample(step_logits[0, -1, :])

    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
