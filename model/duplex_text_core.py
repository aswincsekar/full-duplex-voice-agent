"""Option B: Decoupled Full-Duplex Core (Continuous Speech Encoder -> Frozen Looped Text LLM).

Instead of modeling 4 discrete acoustic RVQ codebooks inside the LLM, this model:
  1. Projects continuous 12.5 Hz user speech encoder features (e.g., Whisper or Mimi
     pre-quantizer latents) into the LLM latent space via a lightweight AudioProjector
     that supports closed-form Ridge regression warm-start (zero gradient steps).
  2. Combines projected user audio(t) + assistant text(t-1) + assistant speaking state(t)
     (0 = silent, 1 = TTS currently playing).
  3. Runs a weight-tied LoopedTemporalCore (k=3 loops, backbone weights frozen by default)
     with learnable loop-step embeddings and optional rank-8 per-loop LoRA adapters.
  4. Emits a 12.5 Hz full-duplex text + control stream:
       - Regular LLM vocabulary tokens -> sent immediately to streaming TTS
       - <PAD>  (base_vocab + 0)       -> stay silent / continue listening
       - <BOS>  (base_vocab + 1)       -> start of stream
       - <STOP> (base_vocab + 2)       -> immediate barge-in mute/flush of TTS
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

from model.looped_duplex import LoopedTemporalCore, _sample_logits


@dataclass
class DuplexTextCoreConfig:
    """Configuration for Option B LoopedTextDuplexModel."""

    backbone_name: str = "HuggingFaceTB/SmolLM2-135M"
    warm_start_backbone: bool = True
    freeze_backbone: bool = True
    d_enc: int = 512
    d_model: int = 576
    base_vocab_size: int = 49152
    num_core_layers: Optional[int] = 4
    core_layer_start: Optional[int] = None
    num_loops: int = 3
    use_loop_lora: bool = True
    loop_lora_rank: int = 8
    loop_lora_alpha: float = 16.0
    projector_type: str = "linear"  # "linear" (supports Ridge init) or "mlp"

    @property
    def text_pad_id(self) -> int:
        return self.base_vocab_size

    @property
    def text_bos_id(self) -> int:
        return self.base_vocab_size + 1

    @property
    def text_stop_id(self) -> int:
        return self.base_vocab_size + 2

    @property
    def total_vocab_size(self) -> int:
        return self.base_vocab_size + 3


class AudioProjector(nn.Module):
    """Projects continuous 12.5 Hz speech encoder frames [B, T, d_enc] -> [B, T, d_model]."""

    def __init__(
        self,
        d_enc: int,
        d_model: int,
        projector_type: str = "linear",
    ) -> None:
        super().__init__()
        assert projector_type in ("linear", "mlp"), f"Unknown projector_type: {projector_type}"
        self.d_enc = d_enc
        self.d_model = d_model
        self.projector_type = projector_type

        self.norm = nn.LayerNorm(d_enc)
        if projector_type == "linear":
            self.proj = nn.Linear(d_enc, d_model, bias=True)
            self.mlp = None
        else:
            self.proj = nn.Linear(d_enc, d_model, bias=True)
            self.mlp = nn.Sequential(
                nn.GELU(),
                nn.Linear(d_model, d_model, bias=True),
            )

    def forward(self, audio_feats: torch.Tensor) -> torch.Tensor:
        assert audio_feats.ndim == 3 and audio_feats.shape[-1] == self.d_enc, (
            f"Expected audio_feats [B, T, {self.d_enc}], got {tuple(audio_feats.shape)}"
        )
        x = self.norm(audio_feats)
        out = self.proj(x)
        if self.mlp is not None:
            out = self.mlp(out)
        assert out.shape == (audio_feats.shape[0], audio_feats.shape[1], self.d_model)
        return out

    @torch.no_grad()
    def fit_ridge_closed_form(
        self,
        audio_feats_2d: torch.Tensor,
        target_embs_2d: torch.Tensor,
        ridge_lambda: float = 10.0,
    ) -> Dict[str, float]:
        """Solve closed-form Ridge regression to align continuous audio features to LLM text embeddings.

        Solves: min_W || X_aug W - Y ||_F^2 + lambda || W_no_bias ||_F^2
        Works with zero gradient steps and populates `self.proj.weight` and `self.proj.bias`.
        """
        assert audio_feats_2d.ndim == 2 and audio_feats_2d.shape[1] == self.d_enc
        assert target_embs_2d.ndim == 2 and target_embs_2d.shape[1] == self.d_model
        assert audio_feats_2d.shape[0] == target_embs_2d.shape[0] and audio_feats_2d.shape[0] > 0

        device = self.proj.weight.device
        dtype = self.proj.weight.dtype

        x_norm_dev = self.norm(audio_feats_2d.to(device=device, dtype=dtype))
        y_dev = target_embs_2d.to(device=device, dtype=dtype)
        mse_before = float(F.mse_loss(self.proj(x_norm_dev).float(), y_dev.float()).item())

        # Solve closed-form Ridge in float64 on CPU for numerical stability across CUDA/MPS/CPU
        x_norm = x_norm_dev.detach().cpu().to(torch.float64)
        y = y_dev.detach().cpu().to(torch.float64)

        N = x_norm.shape[0]
        ones = torch.ones((N, 1), dtype=torch.float64)
        x_aug = torch.cat([x_norm, ones], dim=1)  # [N, d_enc + 1]

        xtx = x_aug.T @ x_aug  # [d_enc + 1, d_enc + 1]
        reg = torch.eye(self.d_enc + 1, dtype=torch.float64) * float(ridge_lambda)
        reg[-1, -1] = 1e-6  # Do not heavily penalize bias term
        xty = x_aug.T @ y  # [d_enc + 1, d_model]

        w_aug = torch.linalg.solve(xtx + reg, xty)  # [d_enc + 1, d_model]
        w = w_aug[:-1, :].T.contiguous()  # [d_model, d_enc]
        b = w_aug[-1, :].contiguous()     # [d_model]

        self.proj.weight.copy_(w.to(device=device, dtype=dtype))
        self.proj.bias.copy_(b.to(device=device, dtype=dtype))

        mse_after = float(F.mse_loss(self.proj(x_norm_dev).float(), y_dev.float()).item())
        return {
            "ridge_samples": float(N),
            "mse_before": mse_before,
            "mse_after": mse_after,
        }


class SplitVocabEmbedding(nn.Module):
    """Keeps pretrained LLM token embeddings frozen while training 3 control tokens (<PAD>, <BOS>, <STOP>)."""

    def __init__(
        self,
        base_vocab_size: int,
        d_model: int,
        pretrained_embedding: Optional[nn.Embedding] = None,
        freeze_pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.base_vocab_size = base_vocab_size
        self.d_model = d_model

        if pretrained_embedding is not None:
            self.pretrained_emb = pretrained_embedding
        else:
            self.pretrained_emb = nn.Embedding(base_vocab_size, d_model)
            nn.init.normal_(self.pretrained_emb.weight, mean=0.0, std=0.02)

        if freeze_pretrained:
            for p in self.pretrained_emb.parameters():
                p.requires_grad_(False)

        # Dedicated trainable embeddings for <PAD> (0), <BOS> (1), <STOP> (2)
        self.special_emb = nn.Embedding(3, d_model)
        nn.init.normal_(self.special_emb.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        is_special = token_ids >= self.base_vocab_size
        base_ids = token_ids.clamp(0, self.base_vocab_size - 1)
        spec_ids = (token_ids - self.base_vocab_size).clamp(0, 2)

        base_vec = self.pretrained_emb(base_ids)
        spec_vec = self.special_emb(spec_ids)
        return torch.where(is_special.unsqueeze(-1), spec_vec, base_vec)


class SplitVocabLMHead(nn.Module):
    """Keeps pretrained LLM output head frozen while training logits for <PAD>, <BOS>, <STOP>."""

    def __init__(
        self,
        base_vocab_size: int,
        d_model: int,
        pretrained_head: Optional[nn.Linear] = None,
        freeze_pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.base_vocab_size = base_vocab_size
        self.d_model = d_model

        if pretrained_head is not None:
            self.pretrained_head = pretrained_head
        else:
            self.pretrained_head = nn.Linear(d_model, base_vocab_size, bias=False)
            nn.init.normal_(self.pretrained_head.weight, mean=0.0, std=0.02)

        if freeze_pretrained:
            for p in self.pretrained_head.parameters():
                p.requires_grad_(False)

        self.special_head = nn.Linear(d_model, 3, bias=True)
        nn.init.normal_(self.special_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.special_head.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        base_logits = self.pretrained_head(hidden_states)
        special_logits = self.special_head(hidden_states)
        return torch.cat([base_logits, special_logits], dim=-1)


class LoopedTextDuplexModel(nn.Module):
    """Option B: Continuous Audio Encoder -> Projector -> Frozen Looped Text LLM -> 12.5 Hz Text + <STOP>."""

    def __init__(
        self,
        config: DuplexTextCoreConfig,
        core_layers: nn.ModuleList,
        rotary_emb: nn.Module,
        core_norm: nn.Module,
        pretrained_text_embedding: Optional[nn.Embedding] = None,
        pretrained_lm_head: Optional[nn.Linear] = None,
    ) -> None:
        super().__init__()
        self.config = config

        self.audio_projector = AudioProjector(
            d_enc=config.d_enc,
            d_model=config.d_model,
            projector_type=config.projector_type,
        )
        self.text_embedding = SplitVocabEmbedding(
            base_vocab_size=config.base_vocab_size,
            d_model=config.d_model,
            pretrained_embedding=pretrained_text_embedding,
            freeze_pretrained=config.freeze_backbone,
        )
        # 2-state embedding indicating whether TTS is currently speaking (1) or silent (0)
        self.speaking_state_emb = nn.Embedding(2, config.d_model)
        nn.init.normal_(self.speaking_state_emb.weight, mean=0.0, std=0.02)

        # Optionally freeze backbone transformer layers + final norm BEFORE adding loop embeddings / LoRAs
        if config.freeze_backbone:
            for p in core_layers.parameters():
                p.requires_grad_(False)
            for p in core_norm.parameters():
                p.requires_grad_(False)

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
        self.lm_head = SplitVocabLMHead(
            base_vocab_size=config.base_vocab_size,
            d_model=config.d_model,
            pretrained_head=pretrained_lm_head,
            freeze_pretrained=config.freeze_backbone,
        )

    @classmethod
    def from_pretrained_backbone(cls, config: DuplexTextCoreConfig) -> "LoopedTextDuplexModel":
        base_model = AutoModelForCausalLM.from_pretrained(
            config.backbone_name,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
        backbone = base_model.model
        total_layers = len(backbone.layers)

        if config.num_core_layers is None or config.num_core_layers >= total_layers:
            start = 0
            end = total_layers
        else:
            start = (
                (total_layers - config.num_core_layers) // 2
                if config.core_layer_start is None
                else config.core_layer_start
            )
            end = start + config.num_core_layers
        assert 0 <= start < end <= total_layers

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

        config.d_model = int(base_model.config.hidden_size)
        config.base_vocab_size = int(base_model.config.vocab_size)
        config.core_layer_start = start
        config.num_core_layers = end - start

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
        config: Optional[DuplexTextCoreConfig] = None,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        intermediate_size: int = 128,
    ) -> "LoopedTextDuplexModel":
        if config is None:
            config = DuplexTextCoreConfig(
                backbone_name="dummy-llama",
                warm_start_backbone=False,
                freeze_backbone=True,
                d_enc=48,
                d_model=64,
                base_vocab_size=128,
                num_core_layers=4,
                core_layer_start=0,
                num_loops=3,
                use_loop_lora=True,
                loop_lora_rank=8,
                projector_type="linear",
            )

        n_layers = int(config.num_core_layers or 4)
        llama_cfg = LlamaConfig(
            vocab_size=config.base_vocab_size,
            hidden_size=config.d_model,
            intermediate_size=intermediate_size,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv_heads,
            max_position_embeddings=4096,
        )
        llama_cfg._attn_implementation = "sdpa"

        core_layers = nn.ModuleList([LlamaDecoderLayer(llama_cfg, layer_idx=i) for i in range(n_layers)])
        rotary_emb = LlamaRotaryEmbedding(config=llama_cfg)
        core_norm = LlamaRMSNorm(config.d_model, eps=llama_cfg.rms_norm_eps)

        return cls(
            config=config,
            core_layers=core_layers,
            rotary_emb=rotary_emb,
            core_norm=core_norm,
        )

    def shift_text_inputs(self, asst_text: torch.Tensor) -> torch.Tensor:
        """Shift assistant text right by 1 frame, prepending <BOS> at t=0."""
        B, T = asst_text.shape
        bos = torch.full((B, 1), self.config.text_bos_id, device=asst_text.device, dtype=asst_text.dtype)
        if T == 1:
            return bos
        return torch.cat([bos, asst_text[:, :-1]], dim=1)

    def merge_inputs(
        self,
        user_audio_feats: torch.Tensor,
        asst_text_prev: torch.Tensor,
        asst_speaking_state: torch.Tensor,
    ) -> torch.Tensor:
        """Merge continuous user audio features (t), previous assistant text (t-1), and speaking state (t)."""
        B, T, _ = user_audio_feats.shape
        assert asst_text_prev.shape == (B, T)
        assert asst_speaking_state.shape == (B, T)

        audio_emb = self.audio_projector(user_audio_feats)
        text_emb = self.text_embedding(asst_text_prev)
        state_emb = self.speaking_state_emb(asst_speaking_state.clamp(0, 1))
        merged = audio_emb + text_emb + state_emb
        assert merged.shape == (B, T, self.config.d_model)
        return merged

    def forward(
        self,
        user_audio_feats: torch.Tensor,
        asst_text: torch.Tensor,
        asst_speaking_state: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Full-sequence causal teacher-forced forward pass.

        Args:
            user_audio_feats:    [B, T, d_enc] continuous 12.5 Hz user encoder features
            asst_text:           [B, T] int64 target tokens in [0, total_vocab_size - 1]
            asst_speaking_state: [B, T] int64 in {0, 1} (whether TTS was playing at frame t)

        Returns:
            dict with `merged`, `temporal_hidden`, and `logits` [B, T, total_vocab_size].
        """
        B, T, _ = user_audio_feats.shape
        asst_text_prev = self.shift_text_inputs(asst_text)
        merged = self.merge_inputs(user_audio_feats, asst_text_prev, asst_speaking_state)
        temporal_hidden, _ = self.temporal_core(merged, use_cache=False, position_offset=0)
        logits = self.lm_head(temporal_hidden)
        assert logits.shape == (B, T, self.config.total_vocab_size)
        return {
            "merged": merged,
            "temporal_hidden": temporal_hidden,
            "logits": logits,
        }

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        asst_text: torch.Tensor,
        loss_weights: Optional[Dict[str, float]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Weighted cross-entropy emphasizing spoken text tokens and <STOP> barge-in interrupts."""
        w = {"pad_weight": 0.15, "text_weight": 1.0, "stop_weight": 5.0}
        if loss_weights is not None:
            w.update(loss_weights)

        logits = outputs["logits"]
        V = self.config.total_vocab_size
        class_weights = torch.full((V,), float(w["text_weight"]), device=logits.device, dtype=logits.dtype)
        class_weights[self.config.text_pad_id] = float(w["pad_weight"])
        class_weights[self.config.text_bos_id] = float(w["pad_weight"])
        class_weights[self.config.text_stop_id] = float(w["stop_weight"])

        flat_logits = logits.reshape(-1, V)
        flat_targets = asst_text.reshape(-1)
        total_loss = F.cross_entropy(flat_logits, flat_targets, weight=class_weights)

        with torch.no_grad():
            per_tok = F.cross_entropy(flat_logits, flat_targets, reduction="none")
            is_pad = flat_targets == self.config.text_pad_id
            is_stop = flat_targets == self.config.text_stop_id
            is_text = (~is_pad) & (~is_stop) & (flat_targets != self.config.text_bos_id)

            preds = flat_logits.argmax(dim=-1)
            stop_count = int(is_stop.sum().item())
            stop_hits = int((preds[is_stop] == self.config.text_stop_id).sum().item()) if stop_count > 0 else 0

            metrics = {
                "loss_total": float(total_loss.item()),
                "loss_pad": float(per_tok[is_pad].mean().item()) if is_pad.any() else 0.0,
                "loss_text": float(per_tok[is_text].mean().item()) if is_text.any() else 0.0,
                "loss_stop": float(per_tok[is_stop].mean().item()) if is_stop.any() else 0.0,
                "stop_recall": float(stop_hits / stop_count) if stop_count > 0 else 1.0,
            }
        return total_loss, metrics

    @torch.no_grad()
    def step(
        self,
        user_audio_feat_t: torch.Tensor,
        asst_text_prev: torch.Tensor,
        asst_speaking_state_t: torch.Tensor,
        past_key_values: Optional[List[DynamicCache]],
        position_offset: int,
        temperature: float = 0.0,
        top_k: int = 0,
    ) -> Tuple[torch.Tensor, List[DynamicCache], torch.Tensor]:
        """Single-frame 12.5 Hz autoregressive inference step with per-loop KV caching."""
        merged = self.merge_inputs(user_audio_feat_t, asst_text_prev, asst_speaking_state_t)
        temporal_hidden, next_caches = self.temporal_core(
            merged,
            past_key_values=past_key_values,
            use_cache=True,
            position_offset=position_offset,
        )
        assert next_caches is not None
        logits_t = self.lm_head(temporal_hidden[:, 0, :])  # [B, total_vocab_size]
        next_tok = _sample_logits(logits_t, temperature=temperature, top_k=top_k)
        return next_tok.unsqueeze(1), next_caches, logits_t


def build_option_b_model(cfg: Dict[str, Any]) -> LoopedTextDuplexModel:
    enc_cfg = cfg["encoder"]
    m_cfg = cfg["model"]
    core_cfg = DuplexTextCoreConfig(
        backbone_name=str(m_cfg["backbone_name"]),
        warm_start_backbone=bool(m_cfg.get("warm_start_backbone", True)),
        freeze_backbone=bool(m_cfg.get("freeze_backbone", True)),
        d_enc=int(enc_cfg.get("d_enc", 512)),
        num_core_layers=m_cfg.get("num_core_layers", 4),
        core_layer_start=m_cfg.get("core_layer_start", None),
        num_loops=int(m_cfg.get("num_loops", 3)),
        use_loop_lora=bool(m_cfg.get("use_loop_lora", True)),
        loop_lora_rank=int(m_cfg.get("loop_lora_rank", 8)),
        loop_lora_alpha=float(m_cfg.get("loop_lora_alpha", 16.0)),
        projector_type=str(m_cfg.get("projector_type", "linear")),
    )
    if core_cfg.warm_start_backbone:
        return LoopedTextDuplexModel.from_pretrained_backbone(core_cfg)
    return LoopedTextDuplexModel.from_dummy_config(core_cfg)
