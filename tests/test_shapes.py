"""Offline CPU unit tests for the Full-Duplex Looped Transformer PoC.

No large model weights or network downloads required: uses compact dummy
LlamaConfig and MimiConfig instances.

Verifies:
  1. Dual-stream input merger outputs exact shape [B, T, D].
  2. Looped temporal core executes k=3 iterations with distinct loop embeddings,
     preserves strict causal masking, and matches KV-cached step decoding.
  3. Acoustic depth head predicts Codebooks 1-3 with shape [B, T, 3, 2048] and
     preserves autoregressive depth causality.
  4. Weighted loss computes cleanly without NaNs, and a single backward +
     optimizer step updates all trainable parameters while keeping Mimi frozen.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import MimiConfig, MimiModel

from data.tokenize_mimi import align_text_to_frames
from eval_bargein import analyze_bargein_silence_drop
from model.looped_duplex import LoopedDuplexConfig, LoopedDuplexModel


def _make_dummy_model(use_loop_lora: bool = False) -> LoopedDuplexModel:
    torch.manual_seed(0)
    cfg = LoopedDuplexConfig(
        backbone_name="dummy-llama",
        warm_start_backbone=False,
        num_codebooks=4,
        audio_vocab_size=2048,
        text_vocab_size=130,
        text_pad_id=128,
        text_bos_id=129,
        d_model=64,
        num_core_layers=4,
        core_layer_start=0,
        num_loops=3,
        use_loop_lora=use_loop_lora,
        loop_lora_rank=8,
        loop_lora_alpha=16.0,
        depth_d_model=512,
        depth_n_heads=8,
        depth_n_layers=4,
        depth_ffn_dim=1024,
        depth_dropout=0.0,
    )
    return LoopedDuplexModel.from_dummy_config(cfg, n_heads=4, n_kv_heads=2, intermediate_size=128)


def _make_dummy_frozen_mimi() -> MimiModel:
    """Create a tiny offline MimiModel with 4 quantizers and all weights frozen."""
    mimi_cfg = MimiConfig(
        sampling_rate=24000,
        frame_rate=12.5,
        hidden_size=32,
        upsample_groups=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=64,
        num_filters=8,
        codebook_size=2048,
        codebook_dim=32,
        vector_quantization_hidden_dimension=32,
        num_quantizers=4,
        num_semantic_quantizers=1,
        upsampling_ratios=[8, 6, 5, 4],
    )
    mimi = MimiModel(mimi_cfg)
    mimi.eval()
    for p in mimi.parameters():
        p.requires_grad_(False)
    return mimi


def test_dual_stream_input_merger_shape_and_bos_shift() -> None:
    model = _make_dummy_model()
    B, T, D = 2, 12, model.config.d_model

    user_audio = torch.randint(0, 2048, (B, T, 4))
    asst_audio = torch.randint(0, 2048, (B, T, 4))
    asst_text = torch.randint(0, model.config.text_pad_id + 1, (B, T))

    asst_audio_prev, asst_text_prev = model.shift_assistant_inputs(asst_audio, asst_text)
    assert torch.all(asst_audio_prev[:, 0, :] == model.config.audio_bos_id)
    assert torch.all(asst_text_prev[:, 0] == model.config.text_bos_id)
    assert torch.equal(asst_audio_prev[:, 1:, :], asst_audio[:, :-1, :])
    assert torch.equal(asst_text_prev[:, 1:], asst_text[:, :-1])

    merged = model.input_merger(user_audio, asst_audio_prev, asst_text_prev)
    assert merged.shape == (B, T, D), f"Expected {(B, T, D)}, got {tuple(merged.shape)}"
    assert torch.isfinite(merged).all()


@pytest.mark.parametrize("use_loop_lora", [False, True])
def test_looped_core_iterations_distinct_embeddings_and_causality(use_loop_lora: bool) -> None:
    model = _make_dummy_model(use_loop_lora=use_loop_lora)
    model.eval()
    B, T, D = 2, 10, model.config.d_model

    # Count exact executions of the 4-layer block -> must be k=3
    call_count = 0

    def _count_hook(_module, _inp, _out):
        nonlocal call_count
        call_count += 1

    handle = model.temporal_core.layers[0].register_forward_hook(_count_hook)
    try:
        x = torch.randn(B, T, D)
        out_full, _ = model.temporal_core(x, use_cache=False, position_offset=0)
    finally:
        handle.remove()

    assert call_count == 3, f"Expected k=3 loop executions, got {call_count}"
    assert out_full.shape == (B, T, D)

    # Distinct loop embeddings: altering loop 2 embedding must alter output
    with torch.no_grad():
        orig_loop2 = model.temporal_core.loop_step_embeddings.weight[2].clone()
        model.temporal_core.loop_step_embeddings.weight[2].add_(1.5)
        out_modified, _ = model.temporal_core(x, use_cache=False, position_offset=0)
        model.temporal_core.loop_step_embeddings.weight[2].copy_(orig_loop2)
    assert (out_full - out_modified).abs().max().item() > 1e-3, "Loop embeddings had no effect"

    # Strict causal masking: perturbing frames >= t_cut must NOT affect outputs at frames < t_cut
    t_cut = 5
    x_perturbed = x.clone()
    x_perturbed[:, t_cut:, :] += 5.0
    out_perturbed, _ = model.temporal_core(x_perturbed, use_cache=False, position_offset=0)

    past_diff = (out_full[:, :t_cut, :] - out_perturbed[:, :t_cut, :]).abs().max().item()
    future_diff = (out_full[:, t_cut:, :] - out_perturbed[:, t_cut:, :]).abs().max().item()
    assert past_diff < 1e-5, f"Causal leakage detected! Max diff before t_cut: {past_diff}"
    assert future_diff > 1e-3, "Perturbing future tokens unexpectedly had no effect on future outputs"

    # Per-loop KV-cached step decoding must match full-sequence causal forward pass
    caches = model.temporal_core.init_kv_caches()
    step_outputs = []
    with torch.no_grad():
        for t in range(T):
            out_t, caches = model.temporal_core(
                x[:, t : t + 1, :],
                past_key_values=caches,
                use_cache=True,
                position_offset=t,
            )
            step_outputs.append(out_t)
    out_cached = torch.cat(step_outputs, dim=1)
    cache_diff = (out_full - out_cached).abs().max().item()
    assert cache_diff < 1e-4, f"KV-cached looped output diverged from full forward: max diff {cache_diff}"


def test_acoustic_depth_head_shape_depth_causality_and_generation() -> None:
    model = _make_dummy_model()
    model.eval()
    B, T, D = 2, 8, model.config.d_model

    temporal_hidden = torch.randn(B, T, D)
    target_codes = torch.randint(0, 2048, (B, T, 4))

    logits = model.depth_head(temporal_hidden, target_codes)
    assert logits.shape == (B, T, 3, 2048), f"Expected {(B, T, 3, 2048)}, got {tuple(logits.shape)}"
    assert torch.isfinite(logits).all()

    # Depth causality: changing CB2 (index 2) must NOT affect CB1 (slot 0) or CB2 (slot 1) logits
    perturbed_cb2 = target_codes.clone()
    perturbed_cb2[:, :, 2] = (perturbed_cb2[:, :, 2] + 17) % 2048
    logits_p2 = model.depth_head(temporal_hidden, perturbed_cb2)
    assert (logits[:, :, 0, :] - logits_p2[:, :, 0, :]).abs().max().item() < 1e-5
    assert (logits[:, :, 1, :] - logits_p2[:, :, 1, :]).abs().max().item() < 1e-5
    assert (logits[:, :, 2, :] - logits_p2[:, :, 2, :]).abs().max().item() > 1e-3

    # Autoregressive single-frame acoustic sampling
    cb0_t = torch.randint(0, 2048, (B,))
    sampled = model.depth_head.generate_frame(temporal_hidden[:, :1, :], cb0_t, temperature=0.0)
    assert sampled.shape == (B, 3)
    assert sampled.min().item() >= 0 and sampled.max().item() < 2048


def test_weighted_loss_backward_updates_all_trainable_params_and_keeps_mimi_frozen() -> None:
    model = _make_dummy_model(use_loop_lora=False)
    model.train()
    mimi = _make_dummy_frozen_mimi()

    # Snapshot frozen Mimi weights and trainable model weights
    mimi_before = {name: p.detach().clone() for name, p in mimi.named_parameters()}
    model_before = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    assert len(mimi_before) > 0
    assert len(model_before) > 0

    # Encode a short dummy 24 kHz stereo waveform (~0.64s = 8 frames) via frozen Mimi
    B = 2
    wav_len = 1920 * 8
    dummy_user_wav = torch.randn(B, 1, wav_len) * 0.1
    dummy_asst_wav = torch.randn(B, 1, wav_len) * 0.1

    with torch.no_grad():
        u_enc = mimi.encode(dummy_user_wav, num_quantizers=4)
        a_enc = mimi.encode(dummy_asst_wav, num_quantizers=4)
        user_codes = u_enc.audio_codes.transpose(1, 2).contiguous().long()  # [B, T, 4]
        asst_codes = a_enc.audio_codes.transpose(1, 2).contiguous().long()  # [B, T, 4]

    T = user_codes.shape[1]
    assert user_codes.shape == (B, T, 4)
    assert asst_codes.shape == (B, T, 4)

    asst_text = torch.randint(0, model.config.text_pad_id + 1, (B, T))

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    optimizer.zero_grad()

    outputs = model(user_codes, asst_codes, asst_text)
    loss_weights = {
        "text_weight": 1.0,
        "cb0_weight": 1.0,
        "cb1_weight": 0.25,
        "cb2_weight": 0.25,
        "cb3_weight": 0.25,
    }
    total_loss, metrics = model.compute_loss(outputs, asst_codes, asst_text, loss_weights=loss_weights)

    assert torch.isfinite(total_loss), f"Loss is not finite: {total_loss}"
    for k, v in metrics.items():
        assert np.isfinite(v), f"Metric {k} is not finite: {v}"

    total_loss.backward()

    # Check every trainable parameter received a finite, non-zero gradient
    missing_grad = []
    zero_grad = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            missing_grad.append(name)
        elif not torch.isfinite(p.grad).all():
            pytest.fail(f"Non-finite gradient on parameter {name}")
        elif p.grad.abs().sum().item() == 0.0:
            zero_grad.append(name)

    assert not missing_grad, f"Parameters missing gradients: {missing_grad}"
    assert not zero_grad, f"Parameters with all-zero gradients: {zero_grad}"

    optimizer.step()

    # Verify every trainable parameter updated
    unchanged = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and torch.equal(p.detach(), model_before[name])
    ]
    assert not unchanged, f"Trainable parameters failed to update: {unchanged}"

    # Verify frozen Mimi stayed completely untouched
    for name, p in mimi.named_parameters():
        assert not p.requires_grad, f"Mimi param {name} unexpectedly has requires_grad=True"
        assert p.grad is None, f"Frozen Mimi param {name} unexpectedly received a gradient"
        assert torch.equal(p.detach(), mimi_before[name]), f"Frozen Mimi param {name} changed!"


def test_inner_monologue_alignment_and_bargein_energy_check() -> None:
    class _DummyTok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return [10 + (len(text.strip()) % 20)]

    words = [{"word": "Hello", "start": 0.80, "end": 1.04}]  # frame 10 -> shifted 1 frame ahead to frame 9
    aligned = align_text_to_frames(
        words=words,
        num_frames=20,
        tokenizer=_DummyTok(),
        text_pad_id=128,
        frame_rate=12.5,
        lookahead_frames=1,
    )
    assert aligned.shape == (20,)
    assert aligned[9].item() != 128, "Expected word onset shifted 1 frame ahead (frame 9)"
    assert (aligned[:9] == 128).all() and (aligned[10:] == 128).all()

    # Barge-in energy check: speech until frame 12 (barge-in at frame 10 => stops at +160 ms <= 320 ms)
    sr = 24000
    spf = 1920
    t = np.arange(20 * spf, dtype=np.float32) / sr
    speech = 0.25 * np.sin(2.0 * np.pi * 300.0 * t)
    stopped_wav = speech.copy()
    stopped_wav[12 * spf :] = 0.0

    pass_res = analyze_bargein_silence_drop(stopped_wav, barge_in_time_sec=10 * 0.08, silence_window_ms=320)
    assert pass_res["dropped_to_silence_within_window"] is True
    assert pass_res["detected_stop_latency_ms"] is not None and pass_res["detected_stop_latency_ms"] <= 320

    fail_res = analyze_bargein_silence_drop(speech, barge_in_time_sec=10 * 0.08, silence_window_ms=320)
    assert fail_res["dropped_to_silence_within_window"] is False
