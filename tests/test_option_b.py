"""Offline CPU unit tests for Option B (Continuous Speech Encoder + Frozen Looped Text LLM -> Streaming TTS).

Verifies:
  1. Closed-form Ridge regression warm-start slashes projector MSE with zero gradients.
  2. Strict frozen-backbone invariants: pretrained LLM layers, norm, pretrained vocab
     embeddings, and pretrained LM head receive zero gradients and stay bitwise identical
     while all adapter/control parameters update cleanly.
  3. Strict causal masking and exact numerical parity between full-sequence forward
     and 12.5 Hz KV-cached step decoding across k=3 loops.
  4. <STOP> barge-in target placement and StreamingTTSScheduler instant mute cutoff (<= 320 ms).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from data.extract_encoder_features import SAMPLES_PER_FRAME, build_duplex_targets_and_state
from data.generate_synthetic_bargein import TTSBackend
from eval_bargein import analyze_bargein_silence_drop
from eval_option_b import StreamingTTSScheduler
from model.duplex_text_core import DuplexTextCoreConfig, LoopedTextDuplexModel


def _make_dummy_option_b(freeze_backbone: bool = True, use_loop_lora: bool = True) -> LoopedTextDuplexModel:
    torch.manual_seed(7)
    cfg = DuplexTextCoreConfig(
        backbone_name="dummy-llama",
        warm_start_backbone=False,
        freeze_backbone=freeze_backbone,
        d_enc=48,
        d_model=64,
        base_vocab_size=128,
        num_core_layers=4,
        core_layer_start=0,
        num_loops=3,
        use_loop_lora=use_loop_lora,
        loop_lora_rank=8,
        loop_lora_alpha=16.0,
        projector_type="linear",
    )
    return LoopedTextDuplexModel.from_dummy_config(cfg, n_heads=4, n_kv_heads=2, intermediate_size=128)


def test_ridge_closed_form_projector_warm_start() -> None:
    model = _make_dummy_option_b()
    torch.manual_seed(123)

    # Synthetic ground-truth linear relation between normalized encoder features and LLM embeddings
    N = 256
    x_audio = torch.randn(N, model.config.d_enc)
    true_w = torch.randn(model.config.d_enc, model.config.d_model) * 0.25
    true_b = torch.randn(1, model.config.d_model) * 0.1
    with torch.no_grad():
        x_norm = model.audio_projector.norm(x_audio)
        y_target = x_norm @ true_w + true_b + 0.01 * torch.randn(N, model.config.d_model)

    stats = model.audio_projector.fit_ridge_closed_form(x_audio, y_target, ridge_lambda=1e-2)
    assert stats["mse_after"] < 0.05 * stats["mse_before"], f"Ridge did not reduce MSE enough: {stats}"
    assert stats["mse_after"] < 5e-3


def test_frozen_backbone_stays_untouched_while_adapters_update() -> None:
    model = _make_dummy_option_b(freeze_backbone=True, use_loop_lora=True)
    model.train()

    frozen_before = {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad}
    trainable_before = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}

    # Sanity check: backbone layers & pretrained vocab must be in frozen_before
    assert any("temporal_core.layers." in n for n in frozen_before)
    assert "text_embedding.pretrained_emb.weight" in frozen_before
    assert "lm_head.pretrained_head.weight" in frozen_before

    # Sanity check: projector, loop embeddings, loop LoRAs, speaking state, special tokens must be trainable
    assert "audio_projector.proj.weight" in trainable_before
    assert "speaking_state_emb.weight" in trainable_before
    assert "temporal_core.loop_step_embeddings.weight" in trainable_before
    assert "text_embedding.special_emb.weight" in trainable_before
    assert "lm_head.special_head.weight" in trainable_before

    B, T = 2, 14
    user_feats = torch.randn(B, T, model.config.d_enc)
    # Include regular text tokens, <PAD>, and <STOP> so every special embedding row is exercised
    asst_text = torch.full((B, T), model.config.text_pad_id, dtype=torch.long)
    asst_text[:, 2:5] = torch.randint(0, model.config.base_vocab_size, (B, 3))
    asst_text[:, 7] = model.config.text_stop_id
    speaking = torch.zeros((B, T), dtype=torch.long)
    speaking[:, 2:8] = 1

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    optimizer.zero_grad()

    outputs = model(user_feats, asst_text, speaking)
    assert outputs["logits"].shape == (B, T, model.config.total_vocab_size)

    loss, metrics = model.compute_loss(outputs, asst_text)
    assert torch.isfinite(loss)
    for k, v in metrics.items():
        assert np.isfinite(v), f"Non-finite metric {k}: {v}"

    loss.backward()

    # Frozen parameters must have grad=None
    for name, p in model.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, f"Frozen parameter {name} unexpectedly received a gradient"
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert p.grad.abs().sum().item() > 0.0, f"Trainable parameter {name} got zero gradient"

    optimizer.step()

    # Frozen parameters bitwise identical; trainable parameters updated
    for name, p in model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p.detach(), frozen_before[name]), f"Frozen parameter {name} changed!"
        else:
            assert not torch.equal(p.detach(), trainable_before[name]), f"Trainable parameter {name} did not update!"


def test_option_b_causality_and_kv_cache_step_parity() -> None:
    model = _make_dummy_option_b(freeze_backbone=True, use_loop_lora=True)
    model.eval()
    B, T = 2, 10

    user_feats = torch.randn(B, T, model.config.d_enc)
    asst_text = torch.full((B, T), model.config.text_pad_id, dtype=torch.long)
    asst_text[:, 2] = 15
    asst_text[:, 6] = model.config.text_stop_id
    speaking = torch.zeros((B, T), dtype=torch.long)
    speaking[:, 2:7] = 1

    with torch.no_grad():
        full_out = model(user_feats, asst_text, speaking)["logits"]

        # Strict causality: perturbing user audio at t >= 5 must not affect logits at t < 5
        feats_pert = user_feats.clone()
        feats_pert[:, 5:, :] = feats_pert[:, 5:, :] + torch.randn_like(feats_pert[:, 5:, :]) * 3.0
        pert_out = model(feats_pert, asst_text, speaking)["logits"]
        assert (full_out[:, :5, :] - pert_out[:, :5, :]).abs().max().item() < 1e-5
        assert (full_out[:, 5:, :] - pert_out[:, 5:, :]).abs().max().item() > 1e-3

        # Step-by-step KV-cached logits must match full-sequence teacher-forced logits
        caches = model.temporal_core.init_kv_caches()
        asst_text_prev_all = model.shift_text_inputs(asst_text)
        step_logits = []
        for t in range(T):
            _, caches, logits_t = model.step(
                user_audio_feat_t=user_feats[:, t : t + 1, :],
                asst_text_prev=asst_text_prev_all[:, t : t + 1],
                asst_speaking_state_t=speaking[:, t : t + 1],
                past_key_values=caches,
                position_offset=t,
                temperature=0.0,
            )
            step_logits.append(logits_t.unsqueeze(1))
        cached_out = torch.cat(step_logits, dim=1)
        assert (full_out - cached_out).abs().max().item() < 1e-4


def test_stop_target_placement_and_streaming_tts_bargein_cutoff() -> None:
    class _DummyTok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return [5 + (len(text.strip()) % 50)]

    T = 40  # 3.2 seconds at 12.5 Hz
    sr = 24000
    t_axis = np.arange(T * SAMPLES_PER_FRAME, dtype=np.float32) / sr
    asst_wav = np.zeros_like(t_axis)
    # Assistant speaks from frame 4 to frame 20
    asst_wav[4 * SAMPLES_PER_FRAME : 20 * SAMPLES_PER_FRAME] = 0.25 * np.sin(
        2.0 * np.pi * 260.0 * t_axis[4 * SAMPLES_PER_FRAME : 20 * SAMPLES_PER_FRAME]
    )

    asst_text, speaking = build_duplex_targets_and_state(
        asst_wav=asst_wav,
        asst_words=[{"word": "Photosynthesis", "start": 0.4, "end": 0.9}],
        barge_in_frames=[12],
        num_frames=T,
        tokenizer=_DummyTok(),
        text_pad_id=128,
        text_stop_id=130,
        stop_trigger_delay_frames=2,
    )
    assert asst_text[14].item() == 130, "Expected <STOP> placed 2 frames (160 ms) after barge-in frame 12"
    assert speaking[12].item() == 1

    # Verify StreamingTTSScheduler cuts audio immediately on <STOP> within <= 320 ms
    tts = TTSBackend(engine="synthetic")
    sched = StreamingTTSScheduler(total_frames=50, tts=tts)
    sched.push_text_piece("Photosynthesis converts sunlight water and carbon dioxide into glucose.", frame_idx=2)
    assert sched.is_speaking(10) == 1

    # Barge-in starts at frame 10; model emits <STOP> at frame 12 (+160 ms)
    sched.interrupt_at(frame_idx=12)
    assert sched.is_speaking(12) == 0
    out_wav = sched.finalize()

    res = analyze_bargein_silence_drop(out_wav, barge_in_time_sec=10 * 0.08, silence_window_ms=320)
    assert res["dropped_to_silence_within_window"] is True
    assert res["detected_stop_latency_ms"] is not None and res["detected_stop_latency_ms"] <= 320
