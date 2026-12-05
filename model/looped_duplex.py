"""Full-Duplex Speech-to-Speech Looped Transformer Model.

Architecture:
1. DualStreamInputMerger:
   - 4 user audio embedding tables (vocab 2048 each)
   - 4 assistant audio embedding tables (vocab 2048 + 1 <AUDIO_BOS>)
   - 1 assistant inner-monologue text embedding table (warm-started from LLM backbone)
   - Sums user_audio(t) + asst_audio(t-1) + asst_text(t-1) -> [B, T, D]

2. LoopedTemporalCore:
   - Extracts `num_core_layers` (default 4) contiguous middle transformer layers from
     HuggingFaceTB/SmolLM2-135M (or Qwen/Qwen2.5-0.5B).
   - Executes the 4-layer block `num_loops` (default k=3) times per forward pass
     (effective depth = 12 layers).
   - Adds learnable `loop_step_embeddings` (and optional rank-8 per-loop LoRA adapters)
     so each loop iteration is distinguishable.
   - Preserves strict causal attention and supports per-loop KV caching for real-time
     frame-by-frame inference at 12.5 Hz.

3. Temporal Heads:
   - `text_head`: Linear(D -> text_vocab_size) predicting inner-monologue text(t)
   - `cb0_head`: Linear(D -> audio_vocab_size) predicting semantic Codebook 0(t)

4. AcousticDepthHead:
   - 4-layer causal Transformer (d_model=512, n_heads=8) operating over depth steps
     0, 1, 2 conditioned on h(t) + CB0..CB2 embeddings to autoregressively predict
     Codebooks 1, 2, 3 with output shape [B, T, 3, 2048].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, DynamicCache, LlamaConfig
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)


@dataclass
class LoopedDuplexConfig:
    """Configuration for LoopedDuplexModel."""

    backbone_name: str = "HuggingFaceTB/SmolLM2-135M"
    warm_start_backbone: bool = True
    num_codebooks: int = 4
    audio_vocab_size: int = 2048
    text_vocab_size: int = 49154  # Base vocab + <TEXT_PAD> + <TEXT_BOS>
    text_pad_id: int = 49152
    text_bos_id: int = 49153
    d_model: int = 576
    num_core_layers: int = 4
    core_layer_start: Optional[int] = None
    num_loops: int = 3
    use_loop_lora: bool = False
    loop_lora_rank: int = 8
    loop_lora_alpha: float = 16.0
    depth_d_model: int = 512
    depth_n_heads: int = 8
    depth_n_layers: int = 4
    depth_ffn_dim: int = 2048
    depth_dropout: float = 0.05

    @property
    def audio_bos_id(self) -> int:
        return self.audio_vocab_size


def _make_causal_mask_4d(
    q_len: int,
    kv_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build additive 4D causal attention mask [1, 1, q_len, kv_len].

    For cached decoding (q_len == 1, kv_len == past_len + 1), all kv positions are
    <= current query position, so the mask is all zeros.
    """
    past_len = kv_len - q_len
    assert past_len >= 0, f"kv_len ({kv_len}) must be >= q_len ({q_len})"
    mask = torch.zeros((q_len, kv_len), device=device, dtype=dtype)
    if q_len > 1:
        upper = torch.triu(
            torch.full((q_len, q_len), torch.finfo(dtype).min, device=device, dtype=dtype),
            diagonal=1,
        )
        mask[:, past_len:] = upper
    return mask.unsqueeze(0).unsqueeze(0)


class LoopLoRAAdapter(nn.Module):
    """Lightweight rank-r per-loop residual adapter."""

    def __init__(self, d_model: int, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.scale = alpha / float(rank)
        self.lora_a = nn.Linear(d_model, rank, bias=False)
        self.lora_b = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.lora_a.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lora_b.weight, mean=0.0, std=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora_b(self.lora_a(x)) * self.scale


class DualStreamInputMerger(nn.Module):
    """Sums 4 user audio embeddings (t), 4 assistant audio embeddings (t-1), and 1 text embedding (t-1)."""

    def __init__(
        self,
        num_codebooks: int,
        audio_vocab_size: int,
        text_vocab_size: int,
        d_model: int,
        pretrained_text_embedding: Optional[nn.Embedding] = None,
    ) -> None:
        super().__init__()
        assert num_codebooks == 4, f"Expected 4 RVQ codebooks, got {num_codebooks}"
        self.num_codebooks = num_codebooks
        self.audio_vocab_size = audio_vocab_size
        self.audio_bos_id = audio_vocab_size
        self.text_vocab_size = text_vocab_size
        self.d_model = d_model

        # 4 user audio embedding tables (vocab 2048 each)
        self.user_audio_embs = nn.ModuleList(
            [nn.Embedding(audio_vocab_size, d_model) for _ in range(num_codebooks)]
        )
        # 4 assistant audio embedding tables (vocab 2048 + 1 <AUDIO_BOS> at index 2048)
        self.asst_audio_embs = nn.ModuleList(
            [nn.Embedding(audio_vocab_size + 1, d_model) for _ in range(num_codebooks)]
        )
        # Assistant inner-monologue text embedding table
        self.text_emb = nn.Embedding(text_vocab_size, d_model)

        self._init_weights(pretrained_text_embedding)

    def _init_weights(self, pretrained_text_embedding: Optional[nn.Embedding]) -> None:
        std = 0.02
        for emb in list(self.user_audio_embs) + list(self.asst_audio_embs):
            nn.init.normal_(emb.weight, mean=0.0, std=std)
        nn.init.normal_(self.text_emb.weight, mean=0.0, std=std)
        if pretrained_text_embedding is not None:
            src_w = pretrained_text_embedding.weight.detach()
            copy_rows = min(src_w.shape[0], self.text_emb.weight.shape[0])
            assert (
                src_w.shape[1] == self.d_model
            ), f"Pretrained embedding dim {src_w.shape[1]} != d_model {self.d_model}"
            with torch.no_grad():
                self.text_emb.weight[:copy_rows].copy_(src_w[:copy_rows])

    def forward(
        self,
        user_audio_t: torch.Tensor,
        asst_audio_prev: torch.Tensor,
        asst_text_prev: torch.Tensor,
    ) -> torch.Tensor:
        """Merge dual audio streams and inner-monologue text stream.

        Args:
            user_audio_t:    [B, T, 4] int64 in [0, 2047]
            asst_audio_prev: [B, T, 4] int64 in [0, 2048] (2048 = <AUDIO_BOS> at t=0)
            asst_text_prev:  [B, T]    int64 in [0, text_vocab_size - 1]

        Returns:
            merged: [B, T, D] float tensor
        """
        assert user_audio_t.ndim == 3 and user_audio_t.shape[-1] == self.num_codebooks, (
            f"user_audio_t must have shape [B, T, {self.num_codebooks}], got {tuple(user_audio_t.shape)}"
        )
        assert asst_audio_prev.shape == user_audio_t.shape, (
            f"asst_audio_prev shape {tuple(asst_audio_prev.shape)} != user_audio_t shape {tuple(user_audio_t.shape)}"
        )
        B, T, _ = user_audio_t.shape
        assert asst_text_prev.shape == (B, T), (
            f"asst_text_prev must have shape ({B}, {T}), got {tuple(asst_text_prev.shape)}"
        )

        merged = self.text_emb(asst_text_prev)
        for q in range(self.num_codebooks):
            merged = merged + self.user_audio_embs[q](user_audio_t[:, :, q])
            merged = merged + self.asst_audio_embs[q](asst_audio_prev[:, :, q])

        assert merged.shape == (B, T, self.d_model), (
            f"DualStreamInputMerger output shape {tuple(merged.shape)} != ({B}, {T}, {self.d_model})"
        )
        return merged


class LoopedTemporalCore(nn.Module):
    """Weight-tied 4-layer transformer block executed `num_loops` (k=3) times."""

    def __init__(
        self,
        layers: nn.ModuleList,
        rotary_emb: nn.Module,
        norm: nn.Module,
        d_model: int,
        num_loops: int = 3,
        use_loop_lora: bool = False,
        loop_lora_rank: int = 8,
        loop_lora_alpha: float = 16.0,
    ) -> None:
        super().__init__()
        assert len(layers) >= 1, "LoopedTemporalCore requires at least 1 decoder layer"
        assert num_loops >= 1, "num_loops must be >= 1"

        self.layers = layers
        self.rotary_emb = rotary_emb
        self.norm = norm
        self.d_model = d_model
        self.num_core_layers = len(layers)
        self.num_loops = num_loops
        self.use_loop_lora = use_loop_lora

        # Remap layer indices to 0..(num_core_layers - 1) so each per-loop DynamicCache
        # indexes cleanly into its own cache slots.
        for idx, layer in enumerate(self.layers):
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
                layer.self_attn.layer_idx = idx

        # Learnable loop-step embeddings make each loop iteration distinguishable
        self.loop_step_embeddings = nn.Embedding(num_loops, d_model)
        nn.init.normal_(self.loop_step_embeddings.weight, mean=0.0, std=0.02)

        # Optional per-loop rank-r LoRA residual adapters
        if use_loop_lora:
            self.loop_loras = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            LoopLoRAAdapter(d_model, rank=loop_lora_rank, alpha=loop_lora_alpha)
                            for _ in range(self.num_core_layers)
                        ]
                    )
                    for _ in range(num_loops)
                ]
            )
        else:
            self.loop_loras = None

    def init_kv_caches(self) -> List[DynamicCache]:
        """Create one independent DynamicCache per loop iteration."""
        return [DynamicCache() for _ in range(self.num_loops)]

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_values: Optional[List[DynamicCache]] = None,
        use_cache: bool = False,
        position_offset: int = 0,
    ) -> Tuple[torch.Tensor, Optional[List[DynamicCache]]]:
        """Run the weight-tied transformer stack for `num_loops` iterations.

        Args:
            hidden_states:   [B, T, D]
            past_key_values: Optional list of `num_loops` DynamicCache instances.
            use_cache:       Whether to update and return KV caches.
            position_offset: Starting frame position (0 for full sequence; `t` for step decoding).

        Returns:
            output_states:   [B, T, D]
            next_caches:     List of `num_loops` DynamicCache if use_cache else None
        """
        assert hidden_states.ndim == 3 and hidden_states.shape[-1] == self.d_model, (
            f"Expected [B, T, {self.d_model}], got {tuple(hidden_states.shape)}"
        )
        B, T, D = hidden_states.shape
        device = hidden_states.device
        dtype = hidden_states.dtype

        if use_cache and past_key_values is None:
            past_key_values = self.init_kv_caches()
        if past_key_values is not None:
            assert len(past_key_values) == self.num_loops, (
                f"Expected {self.num_loops} per-loop KV caches, got {len(past_key_values)}"
            )

        position_ids = torch.arange(
            position_offset, position_offset + T, device=device, dtype=torch.long
        ).unsqueeze(0).expand(B, T)
        cache_position = torch.arange(
            position_offset, position_offset + T, device=device, dtype=torch.long
        )
        kv_len = position_offset + T
        causal_mask = _make_causal_mask_4d(T, kv_len, device=device, dtype=dtype)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        h = hidden_states
        for loop_idx in range(self.num_loops):
            loop_id = torch.tensor(loop_idx, device=device, dtype=torch.long)
            h = h + self.loop_step_embeddings(loop_id).view(1, 1, D)

            loop_cache = past_key_values[loop_idx] if past_key_values is not None else None
            for layer_idx, layer in enumerate(self.layers):
                layer_out = layer(
                    h,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_values=loop_cache,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )
                h = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                if self.loop_loras is not None:
                    h = h + self.loop_loras[loop_idx][layer_idx](h)

        h = self.norm(h)
        assert h.shape == (B, T, D), f"LoopedTemporalCore output shape {tuple(h.shape)} != ({B}, {T}, {D})"
        return h, (past_key_values if use_cache else None)


class AcousticDepthHead(nn.Module):
    """4-layer causal Transformer (d=512, h=8) predicting acoustic Codebooks 1, 2, 3.

    At each frame t, processes a depth sequence of length 3:
      step s=0: proj(h_t) + cb_emb[0](cb0_t) + pos_emb[0] -> logits for CB1
      step s=1: proj(h_t) + cb_emb[1](cb1_t) + pos_emb[1] -> logits for CB2
      step s=2: proj(h_t) + cb_emb[2](cb2_t) + pos_emb[2] -> logits for CB3
    """

    def __init__(
        self,
        temporal_d_model: int,
        audio_vocab_size: int = 2048,
        num_acoustic_codebooks: int = 3,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 4,
        ffn_dim: int = 2048,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        assert num_acoustic_codebooks == 3, f"Expected 3 acoustic codebooks (CB1..3), got {num_acoustic_codebooks}"
        self.temporal_d_model = temporal_d_model
        self.audio_vocab_size = audio_vocab_size
        self.num_acoustic_codebooks = num_acoustic_codebooks
        self.d_model = d_model

        self.temporal_proj = nn.Linear(temporal_d_model, d_model)
        # Embeddings for conditioning tokens CB0, CB1, CB2
        self.codebook_embs = nn.ModuleList(
            [nn.Embedding(audio_vocab_size, d_model) for _ in range(num_acoustic_codebooks)]
        )
        self.depth_pos_emb = nn.Embedding(num_acoustic_codebooks, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(d_model)
        # Separate linear heads for CB1, CB2, CB3
        self.output_heads = nn.ModuleList(
            [nn.Linear(d_model, audio_vocab_size) for _ in range(num_acoustic_codebooks)]
        )

    def _run_depth_transformer(self, depth_inputs: torch.Tensor) -> torch.Tensor:
        """Run causal depth transformer over [N, S, d_model] where S <= 3."""
        S = depth_inputs.shape[1]
        causal_mask = torch.triu(
            torch.full((S, S), float("-inf"), device=depth_inputs.device, dtype=depth_inputs.dtype),
            diagonal=1,
        )
        out = self.transformer(depth_inputs, mask=causal_mask)
        return self.final_norm(out)

    def forward(
        self,
        temporal_hidden: torch.Tensor,
        target_audio_codes: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher-forced forward pass predicting logits for Codebooks 1, 2, 3.

        Args:
            temporal_hidden:    [B, T, temporal_d_model]
            target_audio_codes: [B, T, 4] (uses CB0, CB1, CB2 to predict CB1, CB2, CB3)

        Returns:
            acoustic_logits: [B, T, 3, audio_vocab_size]
        """
        assert temporal_hidden.ndim == 3 and temporal_hidden.shape[-1] == self.temporal_d_model, (
            f"Expected temporal_hidden [B, T, {self.temporal_d_model}], got {tuple(temporal_hidden.shape)}"
        )
        B, T, _ = temporal_hidden.shape
        assert target_audio_codes.shape == (B, T, self.num_acoustic_codebooks + 1), (
            f"Expected target_audio_codes ({B}, {T}, 4), got {tuple(target_audio_codes.shape)}"
        )

        h_proj = self.temporal_proj(temporal_hidden).reshape(B * T, self.d_model)
        cond_codes = target_audio_codes[:, :, : self.num_acoustic_codebooks].reshape(
            B * T, self.num_acoustic_codebooks
        )

        pos_ids = torch.arange(self.num_acoustic_codebooks, device=temporal_hidden.device)
        pos_embs = self.depth_pos_emb(pos_ids)  # [3, d_model]

        step_inputs = []
        for s in range(self.num_acoustic_codebooks):
            step_vec = h_proj + self.codebook_embs[s](cond_codes[:, s]) + pos_embs[s].unsqueeze(0)
            step_inputs.append(step_vec)
        depth_seq = torch.stack(step_inputs, dim=1)  # [B*T, 3, d_model]

        depth_hidden = self._run_depth_transformer(depth_seq)  # [B*T, 3, d_model]

        logits_per_cb = [
            self.output_heads[s](depth_hidden[:, s, :]) for s in range(self.num_acoustic_codebooks)
        ]
        acoustic_logits = torch.stack(logits_per_cb, dim=1).reshape(
            B, T, self.num_acoustic_codebooks, self.audio_vocab_size
        )
        assert acoustic_logits.shape == (B, T, self.num_acoustic_codebooks, self.audio_vocab_size), (
            f"AcousticDepthHead output shape {tuple(acoustic_logits.shape)} != "
            f"({B}, {T}, {self.num_acoustic_codebooks}, {self.audio_vocab_size})"
        )
        return acoustic_logits

    @torch.no_grad()
    def generate_frame(
        self,
        temporal_hidden_t: torch.Tensor,
        cb0_t: torch.Tensor,
        temperature: float = 0.6,
        top_k: int = 50,
    ) -> torch.Tensor:
        """Autoregressively sample CB1, CB2, CB3 for a single frame.

        Args:
            temporal_hidden_t: [B, 1, temporal_d_model] or [B, temporal_d_model]
            cb0_t:             [B] int64 predicted Codebook 0 token

        Returns:
            acoustic_codes: [B, 3] int64 predicted tokens for CB1, CB2, CB3
        """
        if temporal_hidden_t.ndim == 3:
            assert temporal_hidden_t.shape[1] == 1
            temporal_hidden_t = temporal_hidden_t[:, 0, :]
        B = temporal_hidden_t.shape[0]
        assert cb0_t.shape == (B,), f"Expected cb0_t ({B},), got {tuple(cb0_t.shape)}"

        h_proj = self.temporal_proj(temporal_hidden_t)  # [B, d_model]
        pos_ids = torch.arange(self.num_acoustic_codebooks, device=temporal_hidden_t.device)
        pos_embs = self.depth_pos_emb(pos_ids)  # [3, d_model]

        prev_tok = cb0_t
        depth_tokens: List[torch.Tensor] = []
        sampled_acoustic: List[torch.Tensor] = []

        for s in range(self.num_acoustic_codebooks):
            step_vec = h_proj + self.codebook_embs[s](prev_tok) + pos_embs[s].unsqueeze(0)
            depth_tokens.append(step_vec)
            depth_seq = torch.stack(depth_tokens, dim=1)  # [B, s+1, d_model]
            depth_hidden = self._run_depth_transformer(depth_seq)
            logits_s = self.output_heads[s](depth_hidden[:, -1, :])  # [B, 2048]
            next_tok = _sample_logits(logits_s, temperature=temperature, top_k=top_k)
            sampled_acoustic.append(next_tok)
            prev_tok = next_tok

        result = torch.stack(sampled_acoustic, dim=1)  # [B, 3]
        assert result.shape == (B, self.num_acoustic_codebooks)
        return result


def _sample_logits(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int = 0,
) -> torch.Tensor:
    """Sample token IDs from [B, V] logits (greedy when temperature <= 0)."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits / temperature
    if top_k > 0 and top_k < scaled.shape[-1]:
        top_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
        cutoff = top_vals[:, -1:].expand_as(scaled)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


class LoopedDuplexModel(nn.Module):
    """End-to-end Full-Duplex Speech-to-Speech Looped Transformer Model."""

    def __init__(
        self,
        config: LoopedDuplexConfig,
        core_layers: nn.ModuleList,
        rotary_emb: nn.Module,
        core_norm: nn.Module,
        pretrained_text_embedding: Optional[nn.Embedding] = None,
        pretrained_lm_head: Optional[nn.Linear] = None,
    ) -> None:
        super().__init__()
        self.config = config

        self.input_merger = DualStreamInputMerger(
            num_codebooks=config.num_codebooks,
            audio_vocab_size=config.audio_vocab_size,
            text_vocab_size=config.text_vocab_size,
            d_model=config.d_model,
            pretrained_text_embedding=pretrained_text_embedding,
        )
        self.temporal_core = LoopedTemporalCore(
            layers=core_layers,
            rotary_emb=rotary_emb,
            norm=core_norm,
            d_model=config.d_model,
            num_loops=config.num_loops,
            use_loop_lora=config.use_loop_lora,
            loop_lora_rank=config.loop_lora_rank,
            loop_lora_alpha=config.loop_lora_alpha,
        )

        # Temporal prediction heads
        self.text_head = nn.Linear(config.d_model, config.text_vocab_size, bias=False)
        self.cb0_head = nn.Linear(config.d_model, config.audio_vocab_size, bias=True)
        nn.init.normal_(self.text_head.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.cb0_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.cb0_head.bias)

        if pretrained_lm_head is not None:
            src_w = pretrained_lm_head.weight.detach()
            copy_rows = min(src_w.shape[0], self.text_head.weight.shape[0])
            if src_w.shape[1] == config.d_model:
                with torch.no_grad():
                    self.text_head.weight[:copy_rows].copy_(src_w[:copy_rows])

        # Acoustic depth head for Codebooks 1, 2, 3
        self.depth_head = AcousticDepthHead(
            temporal_d_model=config.d_model,
            audio_vocab_size=config.audio_vocab_size,
            num_acoustic_codebooks=config.num_codebooks - 1,
            d_model=config.depth_d_model,
            n_heads=config.depth_n_heads,
            n_layers=config.depth_n_layers,
            ffn_dim=config.depth_ffn_dim,
            dropout=config.depth_dropout,
        )

    @classmethod
    def from_pretrained_backbone(cls, config: LoopedDuplexConfig) -> "LoopedDuplexModel":
        """Warm-start by extracting 4 contiguous middle layers from SmolLM2-135M or Qwen2.5-0.5B."""
        base_model = AutoModelForCausalLM.from_pretrained(
            config.backbone_name,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
        backbone = base_model.model
        total_layers = len(backbone.layers)
        assert total_layers >= config.num_core_layers, (
            f"Backbone {config.backbone_name} has {total_layers} layers < {config.num_core_layers}"
        )

        if config.core_layer_start is None:
            start = (total_layers - config.num_core_layers) // 2
        else:
            start = config.core_layer_start
        end = start + config.num_core_layers
        assert 0 <= start and end <= total_layers, (
            f"Invalid layer slice [{start}:{end}] for {total_layers}-layer backbone"
        )

        # Ensure explicit SDPA attention implementation
        for layer in backbone.layers[start:end]:
            attn = getattr(layer, "self_attn", None)
            attn_cfg = getattr(attn, "config", None) if attn is not None else None
            if attn_cfg is not None and getattr(attn_cfg, "_attn_implementation", None) is None:
                attn_cfg._attn_implementation = "sdpa"

        core_layers = nn.ModuleList([backbone.layers[i] for i in range(start, end)])
        rotary_emb = backbone.rotary_emb
        core_norm = backbone.norm
        pretrained_emb = backbone.embed_tokens
        pretrained_lm_head = getattr(base_model, "lm_head", None)

        base_vocab = base_model.config.vocab_size
        config.d_model = base_model.config.hidden_size
        config.core_layer_start = start
        config.text_pad_id = base_vocab
        config.text_bos_id = base_vocab + 1
        config.text_vocab_size = base_vocab + 2

        return cls(
            config=config,
            core_layers=core_layers,
            rotary_emb=rotary_emb,
            core_norm=core_norm,
            pretrained_text_embedding=pretrained_emb,
            pretrained_lm_head=pretrained_lm_head,
        )

    @classmethod
    def from_dummy_config(
        cls,
        config: Optional[LoopedDuplexConfig] = None,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        intermediate_size: int = 128,
    ) -> "LoopedDuplexModel":
        """Build an offline lightweight model using LlamaConfig (ideal for CPU unit tests)."""
        if config is None:
            config = LoopedDuplexConfig(
                backbone_name="dummy-llama",
                warm_start_backbone=False,
                d_model=64,
                text_vocab_size=130,
                text_pad_id=128,
                text_bos_id=129,
                num_core_layers=4,
                core_layer_start=0,
                num_loops=3,
                depth_d_model=512,
                depth_n_heads=8,
                depth_n_layers=4,
                depth_ffn_dim=1024,
                depth_dropout=0.0,
            )

        llama_cfg = LlamaConfig(
            vocab_size=config.text_vocab_size,
            hidden_size=config.d_model,
            intermediate_size=intermediate_size,
            num_hidden_layers=config.num_core_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv_heads,
            max_position_embeddings=4096,
        )
        llama_cfg._attn_implementation = "sdpa"

        core_layers = nn.ModuleList(
            [LlamaDecoderLayer(llama_cfg, layer_idx=i) for i in range(config.num_core_layers)]
        )
        rotary_emb = LlamaRotaryEmbedding(config=llama_cfg)
        core_norm = LlamaRMSNorm(config.d_model, eps=llama_cfg.rms_norm_eps)

        return cls(
            config=config,
            core_layers=core_layers,
            rotary_emb=rotary_emb,
            core_norm=core_norm,
        )

    def shift_assistant_inputs(
        self,
        asst_audio: torch.Tensor,
        asst_text: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Shift assistant audio and text right by 1 frame, prepending BOS at t=0."""
        B, T, Q = asst_audio.shape
        device = asst_audio.device

        audio_bos = torch.full(
            (B, 1, Q), self.config.audio_bos_id, device=device, dtype=asst_audio.dtype
        )
        text_bos = torch.full(
            (B, 1), self.config.text_bos_id, device=device, dtype=asst_text.dtype
        )
        if T == 1:
            return audio_bos, text_bos
        asst_audio_prev = torch.cat([audio_bos, asst_audio[:, :-1, :]], dim=1)
        asst_text_prev = torch.cat([text_bos, asst_text[:, :-1]], dim=1)
        return asst_audio_prev, asst_text_prev

    def forward(
        self,
        user_audio: torch.Tensor,
        asst_audio: torch.Tensor,
        asst_text: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Full-sequence causal teacher-forced forward pass.

        Args:
            user_audio: [B, T, 4] int64 user Mimi codes at frame t
            asst_audio: [B, T, 4] int64 assistant Mimi target codes at frame t
            asst_text:  [B, T]    int64 assistant inner-monologue target text at frame t

        Returns:
            dict containing:
              - merged:          [B, T, D]
              - temporal_hidden: [B, T, D]
              - text_logits:     [B, T, text_vocab_size]
              - cb0_logits:      [B, T, 2048]
              - acoustic_logits: [B, T, 3, 2048]
        """
        B, T, Q = user_audio.shape
        assert Q == self.config.num_codebooks
        assert asst_audio.shape == (B, T, Q)
        assert asst_text.shape == (B, T)

        asst_audio_prev, asst_text_prev = self.shift_assistant_inputs(asst_audio, asst_text)
        merged = self.input_merger(user_audio, asst_audio_prev, asst_text_prev)
        temporal_hidden, _ = self.temporal_core(merged, use_cache=False, position_offset=0)

        text_logits = self.text_head(temporal_hidden)
        cb0_logits = self.cb0_head(temporal_hidden)
        acoustic_logits = self.depth_head(temporal_hidden, asst_audio)

        assert text_logits.shape == (B, T, self.config.text_vocab_size)
        assert cb0_logits.shape == (B, T, self.config.audio_vocab_size)
        assert acoustic_logits.shape == (B, T, self.config.num_codebooks - 1, self.config.audio_vocab_size)

        return {
            "merged": merged,
            "temporal_hidden": temporal_hidden,
            "text_logits": text_logits,
            "cb0_logits": cb0_logits,
            "acoustic_logits": acoustic_logits,
        }

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        asst_audio: torch.Tensor,
        asst_text: torch.Tensor,
        loss_weights: Optional[Dict[str, float]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute weighted cross-entropy loss across text + CB0 + CB1..3."""
        w = {
            "text_weight": 1.0,
            "cb0_weight": 1.0,
            "cb1_weight": 0.25,
            "cb2_weight": 0.25,
            "cb3_weight": 0.25,
            "text_pad_weight": 1.0,
        }
        if loss_weights is not None:
            w.update(loss_weights)

        text_logits = outputs["text_logits"]
        cb0_logits = outputs["cb0_logits"]
        acoustic_logits = outputs["acoustic_logits"]

        # Optional per-token weighting for <TEXT_PAD>
        text_pad_w = float(w.get("text_pad_weight", 1.0))
        if text_pad_w != 1.0:
            class_weights = torch.ones(
                self.config.text_vocab_size,
                device=text_logits.device,
                dtype=text_logits.dtype,
            )
            class_weights[self.config.text_pad_id] = text_pad_w
            loss_text = F.cross_entropy(
                text_logits.reshape(-1, text_logits.shape[-1]),
                asst_text.reshape(-1),
                weight=class_weights,
            )
        else:
            loss_text = F.cross_entropy(
                text_logits.reshape(-1, text_logits.shape[-1]),
                asst_text.reshape(-1),
            )

        loss_cb0 = F.cross_entropy(
            cb0_logits.reshape(-1, cb0_logits.shape[-1]),
            asst_audio[:, :, 0].reshape(-1),
        )
        loss_cb1 = F.cross_entropy(
            acoustic_logits[:, :, 0, :].reshape(-1, self.config.audio_vocab_size),
            asst_audio[:, :, 1].reshape(-1),
        )
        loss_cb2 = F.cross_entropy(
            acoustic_logits[:, :, 1, :].reshape(-1, self.config.audio_vocab_size),
            asst_audio[:, :, 2].reshape(-1),
        )
        loss_cb3 = F.cross_entropy(
            acoustic_logits[:, :, 2, :].reshape(-1, self.config.audio_vocab_size),
            asst_audio[:, :, 3].reshape(-1),
        )

        total_loss = (
            w["text_weight"] * loss_text
            + w["cb0_weight"] * loss_cb0
            + w["cb1_weight"] * loss_cb1
            + w["cb2_weight"] * loss_cb2
            + w["cb3_weight"] * loss_cb3
        )

        metrics = {
            "loss_total": float(total_loss.detach().item()),
            "loss_text": float(loss_text.detach().item()),
            "loss_cb0": float(loss_cb0.detach().item()),
            "loss_cb1": float(loss_cb1.detach().item()),
            "loss_cb2": float(loss_cb2.detach().item()),
            "loss_cb3": float(loss_cb3.detach().item()),
        }
        return total_loss, metrics

    @torch.no_grad()
    def step(
        self,
        user_audio_t: torch.Tensor,
        asst_audio_prev: torch.Tensor,
        asst_text_prev: torch.Tensor,
        past_key_values: Optional[List[DynamicCache]],
        position_offset: int,
        text_temperature: float = 0.0,
        cb0_temperature: float = 0.6,
        cb0_top_k: int = 50,
        acoustic_temperature: float = 0.6,
        acoustic_top_k: int = 50,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[DynamicCache], torch.Tensor]:
        """Single-frame autoregressive inference step with per-loop KV caching.

        Args:
            user_audio_t:    [B, 1, 4]
            asst_audio_prev: [B, 1, 4]
            asst_text_prev:  [B, 1]
            past_key_values: List of `num_loops` DynamicCache (or None at t=0)
            position_offset: Current frame index t

        Returns:
            next_asst_audio: [B, 1, 4]
            next_asst_text:  [B, 1]
            next_caches:     Updated list of `num_loops` DynamicCache
            temporal_hidden: [B, 1, D]
        """
        merged = self.input_merger(user_audio_t, asst_audio_prev, asst_text_prev)
        temporal_hidden, next_caches = self.temporal_core(
            merged,
            past_key_values=past_key_values,
            use_cache=True,
            position_offset=position_offset,
        )
        assert next_caches is not None

        text_logits = self.text_head(temporal_hidden[:, 0, :])  # [B, V_text]
        cb0_logits = self.cb0_head(temporal_hidden[:, 0, :])    # [B, 2048]

        next_text = _sample_logits(text_logits, temperature=text_temperature, top_k=0)
        next_cb0 = _sample_logits(cb0_logits, temperature=cb0_temperature, top_k=cb0_top_k)
        next_acoustic = self.depth_head.generate_frame(
            temporal_hidden,
            next_cb0,
            temperature=acoustic_temperature,
            top_k=acoustic_top_k,
        )  # [B, 3]

        next_audio = torch.cat([next_cb0.unsqueeze(1), next_acoustic], dim=1).unsqueeze(1)  # [B, 1, 4]
        return next_audio, next_text.unsqueeze(1), next_caches, temporal_hidden


def build_model_from_config(cfg: Dict[str, Any]) -> LoopedDuplexModel:
    """Instantiate LoopedDuplexModel from a parsed YAML config dict."""
    audio_cfg = cfg["audio"]
    model_cfg = cfg["model"]
    duplex_cfg = LoopedDuplexConfig(
        backbone_name=model_cfg["backbone_name"],
        warm_start_backbone=bool(model_cfg.get("warm_start_backbone", True)),
        num_codebooks=int(audio_cfg.get("num_codebooks", 4)),
        audio_vocab_size=int(audio_cfg.get("audio_vocab_size", 2048)),
        num_core_layers=int(model_cfg.get("num_core_layers", 4)),
        core_layer_start=model_cfg.get("core_layer_start", None),
        num_loops=int(model_cfg.get("num_loops", 3)),
        use_loop_lora=bool(model_cfg.get("use_loop_lora", False)),
        loop_lora_rank=int(model_cfg.get("loop_lora_rank", 8)),
        loop_lora_alpha=float(model_cfg.get("loop_lora_alpha", 16.0)),
        depth_d_model=int(model_cfg.get("depth_d_model", 512)),
        depth_n_heads=int(model_cfg.get("depth_n_heads", 8)),
        depth_n_layers=int(model_cfg.get("depth_n_layers", 4)),
        depth_ffn_dim=int(model_cfg.get("depth_ffn_dim", 2048)),
        depth_dropout=float(model_cfg.get("depth_dropout", 0.05)),
    )
    if duplex_cfg.warm_start_backbone:
        return LoopedDuplexModel.from_pretrained_backbone(duplex_cfg)
    return LoopedDuplexModel.from_dummy_config(duplex_cfg)
