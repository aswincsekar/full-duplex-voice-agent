"""Experiment #3: Closed-Form Mid-Layer Ridge vs. Gradient-Trained MLP Projectors
on Frozen `openai/whisper-large-v3-turbo` (L32, 1280-d) -> Frozen 4-bit `Qwen3.5-4B` (L=0 vs L=3 FA).

Strict apples-to-apples comparison on the exact same N = 3,480 utterances (50,420 token-aligned rows,
90/10 utterance train/val split), evaluated on:
  - 30 Held-Out Spoken QA
  - 10 Held-Out Voice Intents
  - 50 Strictly Unseen LibriSpeech Human Speakers (Verbatim Repeat WF1 / CF1 / WAcc)

Compares 6 methods:
  1. L=0 Closed-Form Ridge (0 steps, <1s CPU)
  2. L=0 Gradient 2-Layer MLP (AdamW, 30 epochs, random init) — input-layer projector baseline
  3. L=3 Closed-Form Ridge (0 steps, <1s CPU)
  4. L=3 Gradient Linear Projector (AdamW, 30 epochs, same 3.28M params as Ridge)
  5. L=3 Gradient 2-Layer MLP (AdamW, 30 epochs, random init) — learning curve at ep {1, 3, 5, 10, 30}
  6. L=3 Ridge-Initialized Residual MLP (starts at exact Ridge at ep 0, refines nonlinear residual)
     — learning curve at ep {0, 1, 3, 5, 10, 30}

Whisper's text decoder is NEVER loaded or called.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.generate_synthetic_bargein import TTSBackend
from exp_l5_ridge_audio import HELD_OUT_INTENTS, HELD_OUT_QA, build_fit_sentences, pool_to_k_bins
from exp_ridge_extract_cache import SR, load_librispeech_splits
from exp_ridge_scale_ablation import LLMBackend, compute_repeat_metrics, get_test_k


# ---------------------------------------------------------------------------
# 1. Compact Cache Builder (`whisper-large-v3-turbo` L32 1280-d + Qwen3.5 L=0, L=3)
# ---------------------------------------------------------------------------
def build_or_load_dataset(cache_path: Path) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"[Cache] Loading existing compact dataset -> {cache_path}", flush=True)
        d = np.load(cache_path, allow_pickle=True)
        return {k: d[k] for k in d.files}

    t0 = time.monotonic()
    fit_tts_texts = build_fit_sentences()
    test_qa_items = HELD_OUT_QA + HELD_OUT_INTENTS
    test_qa_texts = [item["spoken"] for item in test_qa_items]

    print(f"[1/3] Synthesizing {len(fit_tts_texts)} fit TTS + {len(test_qa_texts)} test QA/Intent clips...", flush=True)
    tts = TTSBackend(engine="kokoro", kokoro_voice="af_heart")

    def _synth_16k(texts: List[str]) -> List[np.ndarray]:
        wavs = []
        for idx, txt in enumerate(texts):
            role = "assistant" if (idx % 2 == 0) else "user"
            wav_24k, _ = tts.synthesize(txt, role=role)
            n16 = max(320, int(round(len(wav_24k) * (16000.0 / 24000.0))))
            w16 = np.interp(
                np.linspace(0.0, 1.0, n16, dtype=np.float32),
                np.linspace(0.0, 1.0, len(wav_24k), dtype=np.float32),
                wav_24k,
            ).astype(np.float32)
            wavs.append(w16)
        return wavs

    fit_tts_wavs = _synth_16k(fit_tts_texts)
    test_qa_wavs = _synth_16k(test_qa_texts)
    del tts
    gc.collect()

    libri_train, libri_val = load_librispeech_splits(max_train=3200, max_val=50)
    all_fit_texts = fit_tts_texts + [x[1] for x in libri_train]
    all_fit_wavs = fit_tts_wavs + [x[0] for x in libri_train]
    test_libri_wavs = [x[0] for x in libri_val]
    test_libri_texts = [x[1] for x in libri_val]

    # Extract Qwen3.5-4B L=0 and L=3 hidden states FIRST (takes ~15s), then unload before Whisper MPS
    print("[2/3] Extracting Qwen3.5-4B hidden states at L={0, 3}...", flush=True)
    q35 = LLMBackend("mlx-community/Qwen3.5-4B-MLX-4bit", "qwen35")
    st_dict = q35.extract_layer_states(all_fit_texts, [0, 3])
    y_l0_list = st_dict[0]
    y_l3_list = st_dict[3]
    tok_lens = np.array([y.shape[0] for y in y_l3_list], dtype=np.int32)
    q35.unload()
    del q35
    gc.collect()
    mx.clear_cache()

    # Stream whisper-large-v3-turbo L32 ONLY (no output_hidden_states overhead!) -> token-aligned pool on the fly
    print(f"[3/3] Extracting frozen openai/whisper-large-v3-turbo L32 across {len(all_fit_wavs)} + 90 clips...", flush=True)
    from transformers import WhisperFeatureExtractor, WhisperModel

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-large-v3-turbo")
    w_model = WhisperModel.from_pretrained("openai/whisper-large-v3-turbo")
    del w_model.decoder
    dtype = torch.float16 if device == "mps" else torch.float32
    encoder = w_model.encoder.to(device=device, dtype=dtype).eval()
    del w_model

    x_fit_pooled: List[np.ndarray] = []
    fit_nframes: List[int] = []
    batch_size = 16
    t_enc = time.monotonic()
    for s in range(0, len(all_fit_wavs), batch_size):
        e = min(len(all_fit_wavs), s + batch_size)
        b = all_fit_wavs[s:e]
        nfs = [max(4, min(1500, int(math.ceil(len(w) / 320.0)))) for w in b]
        mel = fe(b, sampling_rate=SR, return_tensors="pt").input_features.to(device=device, dtype=dtype)
        with torch.no_grad():
            hl = encoder(mel).last_hidden_state.cpu().numpy().astype(np.float32)
        for bi, nf in enumerate(nfs):
            utt_i = s + bi
            fit_nframes.append(nf)
            k = int(tok_lens[utt_i])
            x_fit_pooled.append(pool_to_k_bins(hl[bi, :nf, :], k).astype(np.float16))
        if e % 400 == 0 or e == len(all_fit_wavs):
            el = time.monotonic() - t_enc
            print(f"  [turbo L32 fit] {e}/{len(all_fit_wavs)} ({el:.1f}s | {1000.0 * el / e:.1f} ms/clip)", flush=True)

    def _extract_raw_test(wavs: List[np.ndarray]) -> List[np.ndarray]:
        out_l = []
        for s in range(0, len(wavs), batch_size):
            b = wavs[s : s + batch_size]
            nfs = [max(4, min(1500, int(math.ceil(len(w) / 320.0)))) for w in b]
            mel = fe(b, sampling_rate=SR, return_tensors="pt").input_features.to(device=device, dtype=dtype)
            with torch.no_grad():
                hl = encoder(mel).last_hidden_state.cpu().numpy().astype(np.float16)
            for bi, nf in enumerate(nfs):
                out_l.append(hl[bi, :nf, :])
        return out_l

    test_qa_l32 = _extract_raw_test(test_qa_wavs)
    test_libri_l32 = _extract_raw_test(test_libri_wavs)

    del encoder
    if device == "mps":
        torch.mps.empty_cache()
    gc.collect()

    # Flatten fit matrices with utterance boundary offsets for fast PyTorch indexing
    offsets = np.zeros(len(tok_lens) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(tok_lens)
    X_fit_flat = np.concatenate(x_fit_pooled, axis=0)  # [50420, 1280] fp16
    Y_l0_flat = np.concatenate(y_l0_list, axis=0)      # [50420, 2560] fp16
    Y_l3_flat = np.concatenate(y_l3_list, axis=0)      # [50420, 2560] fp16
    avg_fpt = float(np.median(np.array(fit_nframes, dtype=np.float32) / np.maximum(1.0, tok_lens)))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        X_fit_flat=X_fit_flat,
        Y_l0_flat=Y_l0_flat,
        Y_l3_flat=Y_l3_flat,
        offsets=offsets,
        avg_fpt=np.array([avg_fpt], dtype=np.float32),
        test_qa_l32=np.array(test_qa_l32, dtype=object),
        test_libri_l32=np.array(test_libri_l32, dtype=object),
        test_libri_texts=np.array(test_libri_texts, dtype=object),
    )
    print(f"[Cache] Saved compact turbo L32 dataset -> {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB, {time.monotonic() - t0:.1f}s)", flush=True)
    d = np.load(cache_path, allow_pickle=True)
    return {k: d[k] for k in d.files}


# ---------------------------------------------------------------------------
# 2. Exact Closed-Form Ridge & PyTorch Gradient Projector Models
# ---------------------------------------------------------------------------
def fit_exact_ridge(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    lambdas: Tuple[float, ...] = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0),
) -> Dict[str, Any]:
    t0 = time.monotonic()
    Xtr64 = X_tr.astype(np.float64)
    Ytr64 = Y_tr.astype(np.float64)
    Xva64 = X_va.astype(np.float64)
    Yva64 = Y_va.astype(np.float64)

    xm = Xtr64.mean(axis=0, keepdims=True)
    ym = Ytr64.mean(axis=0, keepdims=True)
    Xc = Xtr64 - xm
    Yc = Ytr64 - ym
    D = Xc.shape[1]
    G = Xc.T @ Xc
    C = Xc.T @ Yc
    eye = np.eye(D, dtype=np.float64)

    Xva_c = Xva64 - xm
    Yva_norms = np.linalg.norm(Yva64, axis=-1) + 1e-8

    best_lam, best_cos, best_W = lambdas[0], -1e9, None
    for lam in lambdas:
        W_try = np.linalg.solve(G + lam * eye, C)
        Yhat = Xva_c @ W_try + ym
        cos = float(np.mean(np.sum(Yhat * Yva64, axis=-1) / ((np.linalg.norm(Yhat, axis=-1) + 1e-8) * Yva_norms)))
        if cos > best_cos:
            best_cos = cos
            best_lam = lam
            best_W = W_try

    assert best_W is not None
    train_sec = time.monotonic() - t0
    ref_norm = float(np.mean(np.linalg.norm(Ytr64, axis=-1)))
    return {
        "W": best_W.astype(np.float32),
        "xm": xm.astype(np.float32),
        "ym": ym.astype(np.float32),
        "lambda": float(best_lam),
        "val_cos": float(best_cos),
        "ref_norm": ref_norm,
        "train_sec": round(train_sec, 2),
    }


class LinearProjector(nn.Module):
    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_in, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class MLPProjector(nn.Module):
    """Standard 2-layer GELU MLP projector (LLaVA / Qwen-Audio style) with LayerNorm."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RidgeInitResidualMLP(nn.Module):
    """Exact Closed-Form Ridge linear backbone + zero-initialized nonlinear MLP residual!
    At Epoch 0 (0 gradient steps), output is BIT-IDENTICAL to Closed-Form Ridge."""

    def __init__(
        self,
        W_ridge: np.ndarray,  # [d_in, d_out] in raw centered X space
        x_std: np.ndarray,    # [1, d_in]
        d_hidden: int = 2048,
        dropout: float = 0.15,
        freeze_linear: bool = False,
    ) -> None:
        super().__init__()
        d_in, d_out = W_ridge.shape
        # Since input to forward() is x_norm = (X - xm) / x_std,
        # x_norm @ (W_ridge * x_std.T) == (X - xm) @ W_ridge!
        W_scaled = (W_ridge * x_std.T).T.astype(np.float32)  # [d_out, d_in] for nn.Linear
        self.linear = nn.Linear(d_in, d_out, bias=True)
        with torch.no_grad():
            self.linear.weight.copy_(torch.from_numpy(W_scaled))
            self.linear.bias.zero_()
        if freeze_linear:
            for p in self.linear.parameters():
                p.requires_grad = False

        self.res_fc1 = nn.Linear(d_in, d_hidden)
        self.res_ln = nn.LayerNorm(d_hidden)
        self.res_drop = nn.Dropout(dropout)
        self.res_fc2 = nn.Linear(d_hidden, d_out)
        # Zero-init final projection so epoch 0 == exact Closed-Form Ridge!
        nn.init.zeros_(self.res_fc2.weight)
        nn.init.zeros_(self.res_fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.linear(x)
        res = self.res_fc2(self.res_drop(F.gelu(self.res_ln(self.res_fc1(x)))))
        return base + res


def train_torch_projector(
    name: str,
    model: nn.Module,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    xm: np.ndarray,
    x_std: np.ndarray,
    ym: np.ndarray,
    epochs: int = 30,
    eval_epochs: Tuple[int, ...] = (1, 3, 5, 10, 30),
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 512,
    cos_weight: float = 0.5,
) -> Dict[int, Dict[str, Any]]:
    """Train projector on PyTorch MPS with AdamW + Cosine schedule; snapshot weights at `eval_epochs`."""
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    torch.manual_seed(42)
    model = model.to(device)

    Xtr_n = torch.from_numpy(((X_tr.astype(np.float32) - xm) / x_std).astype(np.float32))
    Ytr_c = torch.from_numpy((Y_tr.astype(np.float32) - ym).astype(np.float32))
    Xva_n = torch.from_numpy(((X_va.astype(np.float32) - xm) / x_std).astype(np.float32)).to(device)
    Yva_t = torch.from_numpy(Y_va.astype(np.float32)).to(device)
    ym_t = torch.from_numpy(ym.astype(np.float32)).to(device)

    # Normalize MSE by target variance so MSE and (1 - cos) are O(1)
    y_var = float(torch.var(Ytr_c).item()) + 1e-6

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    steps_per_ep = math.ceil(len(Xtr_n) / batch_size)
    total_steps = max(1, epochs * steps_per_ep)
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    def _val_cos() -> float:
        model.eval()
        with torch.no_grad():
            pred = model(Xva_n) + ym_t
            return float(F.cosine_similarity(pred, Yva_t, dim=-1).mean().item())

    snapshots: Dict[int, Dict[str, Any]] = {}
    if 0 in eval_epochs:
        snapshots[0] = {
            "epoch": 0,
            "train_sec": 0.0,
            "val_cos": round(_val_cos(), 4),
            "n_params": n_params,
            "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        }

    t0 = time.monotonic()
    n_tr = len(Xtr_n)
    g = torch.Generator().manual_seed(42)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=g)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            xb = Xtr_n[idx].to(device)
            yb_c = Ytr_c[idx].to(device)
            pred_c = model(xb)
            loss_mse = F.mse_loss(pred_c, yb_c) / y_var
            if cos_weight > 0.0:
                loss_cos = (1.0 - F.cosine_similarity(pred_c + ym_t, yb_c + ym_t, dim=-1)).mean()
                loss = loss_mse + cos_weight * loss_cos
            else:
                loss = loss_mse
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        if ep in eval_epochs:
            if device.type == "mps":
                torch.mps.synchronize()
            el = time.monotonic() - t0
            vc = _val_cos()
            print(f"  [Train {name:28s}] ep={ep:2d}/{epochs} ({el:5.1f}s) | val_cos={vc:.4f}", flush=True)
            snapshots[ep] = {
                "epoch": ep,
                "train_sec": round(el, 2),
                "val_cos": round(vc, 4),
                "n_params": n_params,
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }

    del Xtr_n, Ytr_c, Xva_n, Yva_t, ym_t, opt, sched
    if device.type == "mps":
        torch.mps.empty_cache()
    return snapshots


# ---------------------------------------------------------------------------
# 3. Unified Downstream Evaluator on Qwen3.5-4B (L=0 or L=3)
# ---------------------------------------------------------------------------
def evaluate_predictor(
    label: str,
    llm: LLMBackend,
    patch_layer: int,
    predict_fn: Any,
    ref_norm: float,
    avg_fpt: float,
    test_qa_items: List[Dict[str, Any]],
    test_qa_l32: List[np.ndarray],
    test_libri_texts: List[str],
    test_libri_l32: List[np.ndarray],
    do_l2_norm: bool = True,
    meta: Optional[Dict[str, Any]] = None,
    save_samples: bool = False,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    n_qa = len(HELD_OUT_QA)
    n_int = len(HELD_OUT_INTENTS)
    qa_pass, int_pass = 0, 0
    qa_samples = []

    for i, item in enumerate(test_qa_items):
        k_t = get_test_k(test_qa_l32[i].shape[0], "token_aligned", avg_fpt)
        X_t = pool_to_k_bins(test_qa_l32[i].astype(np.float32), k_t)
        Y_hat = predict_fn(X_t)
        if do_l2_norm:
            norms = np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8
            Y_hat = (Y_hat * (ref_norm / norms)).astype(np.float32)
        resp = llm.generate_with_patch(llm.qa_prefix, llm.qa_suffix, patch_layer, Y_hat, max_new_tokens=28)
        ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
        if i < n_qa:
            qa_pass += int(ok)
        else:
            int_pass += int(ok)
        if save_samples:
            qa_samples.append({"id": item["id"], "spoken": item["spoken"], "output": resp, "pass": ok})

    wf1s, cf1s, waccs = [], [], []
    libri_samples = []
    for i, ref_txt in enumerate(test_libri_texts):
        k_t = get_test_k(test_libri_l32[i].shape[0], "token_aligned", avg_fpt)
        X_t = pool_to_k_bins(test_libri_l32[i].astype(np.float32), k_t)
        Y_hat = predict_fn(X_t)
        if do_l2_norm:
            norms = np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8
            Y_hat = (Y_hat * (ref_norm / norms)).astype(np.float32)
        resp = llm.generate_with_patch(llm.rep_prefix, llm.rep_suffix, patch_layer, Y_hat, max_new_tokens=36)
        m = compute_repeat_metrics(ref_txt, resp)
        wf1s.append(m["word_f1"])
        cf1s.append(m["content_f1"])
        waccs.append(m["word_acc"])
        if save_samples:
            libri_samples.append({"ref": ref_txt, "hyp": resp, "word_f1": round(m["word_f1"], 3)})

    mx.clear_cache()
    sec = round(time.monotonic() - t0, 1)
    wf1 = round(100.0 * float(np.mean(wf1s)), 1)
    cf1 = round(100.0 * float(np.mean(cf1s)), 1)
    wacc = round(100.0 * float(np.mean(waccs)), 1)

    rec: Dict[str, Any] = {
        "label": label,
        "L": patch_layer,
        "l2_norm": do_l2_norm,
        "qa_pass": qa_pass,
        "qa_pct": round(100.0 * qa_pass / n_qa, 1),
        "int_pass": int_pass,
        "int_pct": round(100.0 * int_pass / n_int, 1),
        "total_40": qa_pass + int_pass,
        "libri_word_f1": wf1,
        "libri_content_f1": cf1,
        "libri_word_acc": wacc,
        "eval_sec": sec,
    }
    if meta:
        rec.update(meta)
    if save_samples:
        rec["qa_samples"] = qa_samples
        rec["libri_samples"] = libri_samples[:15]

    t_str = f"train={rec.get('train_sec', 0):5.2f}s" if "train_sec" in rec else ""
    vc_str = f"cos={rec.get('val_cos', 0):.4f}" if "val_cos" in rec else ""
    print(
        f"  [{label:38s}] L={patch_layer} {t_str:13s} {vc_str:10s} | "
        f"QA={qa_pass:2d}/30 ({rec['qa_pct']:5.1f}%) Int={int_pass:2d}/10 ({rec['int_pct']:5.1f}%) | "
        f"Libri50 WF1={wf1:4.1f}% CF1={cf1:4.1f}% WAcc={wacc:4.1f}%",
        flush=True,
    )
    return rec


def main() -> None:
    t_all = time.monotonic()
    out_dir = Path("artifacts/ridge_vs_mlp")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "turbo_l32_N3480.npz"

    ds = build_or_load_dataset(cache_path)
    X_flat = ds["X_fit_flat"]    # [M, 1280] fp16
    Y_l0_flat = ds["Y_l0_flat"]  # [M, 2560] fp16
    Y_l3_flat = ds["Y_l3_flat"]  # [M, 2560] fp16
    offsets = ds["offsets"]
    avg_fpt = float(ds["avg_fpt"][0])
    test_qa_l32 = list(ds["test_qa_l32"])
    test_libri_l32 = list(ds["test_libri_l32"])
    test_libri_texts = list(ds["test_libri_texts"])
    test_qa_items = HELD_OUT_QA + HELD_OUT_INTENTS

    n_utts = len(offsets) - 1
    rng = np.random.default_rng(42)
    perm = rng.permutation(n_utts)
    n_val = max(20, int(round(0.1 * n_utts)))
    val_utts = set(int(x) for x in perm[:n_val])

    tr_rows, va_rows = [], []
    for u in range(n_utts):
        idx = np.arange(offsets[u], offsets[u + 1], dtype=np.int64)
        if u in val_utts:
            va_rows.append(idx)
        else:
            tr_rows.append(idx)
    tr_idx = np.concatenate(tr_rows)
    va_idx = np.concatenate(va_rows)

    X_tr = X_flat[tr_idx].astype(np.float32)
    X_va = X_flat[va_idx].astype(np.float32)
    Y0_tr = Y_l0_flat[tr_idx].astype(np.float32)
    Y0_va = Y_l0_flat[va_idx].astype(np.float32)
    Y3_tr = Y_l3_flat[tr_idx].astype(np.float32)
    Y3_va = Y_l3_flat[va_idx].astype(np.float32)

    xm = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    x_std = (X_tr.std(axis=0, keepdims=True) + 1e-5).astype(np.float32)
    ym0 = Y0_tr.mean(axis=0, keepdims=True).astype(np.float32)
    ym3 = Y3_tr.mean(axis=0, keepdims=True).astype(np.float32)
    ref_norm0 = float(np.mean(np.linalg.norm(Y0_tr, axis=-1)))
    ref_norm3 = float(np.mean(np.linalg.norm(Y3_tr, axis=-1)))
    d_in, d_out = X_tr.shape[1], Y3_tr.shape[1]

    print(
        f"\n[Split] N={n_utts} utts ({len(tr_idx)} train rows / {len(va_idx)} val rows) | "
        f"d_in={d_in} -> d_out={d_out} | avg_fpt={avg_fpt:.2f}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # PHASE A: Fit Closed-Form Ridge & Train All Gradient Models on PyTorch MPS
    # -----------------------------------------------------------------------
    print("\n================ PHASE A: Fitting Ridge & Training Gradient Models ================", flush=True)
    ridge_l0 = fit_exact_ridge(X_tr, Y0_tr, X_va, Y0_va)
    print(f"  [Ridge L=0] train={ridge_l0['train_sec']}s | lam={ridge_l0['lambda']:g} | val_cos={ridge_l0['val_cos']:.4f}", flush=True)

    ridge_l3 = fit_exact_ridge(X_tr, Y3_tr, X_va, Y3_va)
    print(f"  [Ridge L=3] train={ridge_l3['train_sec']}s | lam={ridge_l3['lambda']:g} | val_cos={ridge_l3['val_cos']:.4f}", flush=True)

    # 1. L=0 Gradient 2-Layer MLP (standard LLaVA / Qwen-Audio input-layer projector)
    mlp_l0_snaps = train_torch_projector(
        "L0_MLP_rand_30ep",
        MLPProjector(d_in, 2560, d_out, dropout=0.1),
        X_tr, Y0_tr, X_va, Y0_va, xm, x_std, ym0,
        epochs=30, eval_epochs=(10, 30), lr=1e-3, weight_decay=1e-2, cos_weight=0.5,
    )

    # 2. L=3 Gradient Linear (exact same 3.28M params as Ridge, trained via AdamW)
    lin_l3_snaps = train_torch_projector(
        "L3_Linear_AdamW_30ep",
        LinearProjector(d_in, d_out),
        X_tr, Y3_tr, X_va, Y3_va, xm, x_std, ym3,
        epochs=30, eval_epochs=(1, 5, 10, 30), lr=2e-3, weight_decay=1e-2, cos_weight=0.5,
    )

    # 3. L=3 Gradient 2-Layer MLP (Random Init) — full learning curve!
    mlp_l3_rand_snaps = train_torch_projector(
        "L3_MLP_rand_30ep",
        MLPProjector(d_in, 2560, d_out, dropout=0.1),
        X_tr, Y3_tr, X_va, Y3_va, xm, x_std, ym3,
        epochs=30, eval_epochs=(1, 3, 5, 10, 30), lr=1e-3, weight_decay=1e-2, cos_weight=0.5,
    )

    # 4. L=3 Gradient 2-Layer MLP (Pure MSE loss control, Random Init, 30ep)
    mlp_l3_mse_snaps = train_torch_projector(
        "L3_MLP_rand_MSEonly_30ep",
        MLPProjector(d_in, 2560, d_out, dropout=0.1),
        X_tr, Y3_tr, X_va, Y3_va, xm, x_std, ym3,
        epochs=30, eval_epochs=(30,), lr=1e-3, weight_decay=1e-2, cos_weight=0.0,
    )

    # 5. L=3 Ridge-Initialized Residual MLP (jointly tuned, lr=3e-4) — full learning curve from ep 0!
    mlp_l3_ridge_joint_snaps = train_torch_projector(
        "L3_RidgeInit_ResMLP_joint",
        RidgeInitResidualMLP(ridge_l3["W"], x_std, d_hidden=2048, dropout=0.15, freeze_linear=False),
        X_tr, Y3_tr, X_va, Y3_va, xm, x_std, ym3,
        epochs=30, eval_epochs=(0, 1, 3, 5, 10, 30), lr=3e-4, weight_decay=2e-2, cos_weight=0.5,
    )

    # 6. L=3 Ridge-Initialized Residual MLP (frozen Ridge backbone + nonlinear residual only)
    mlp_l3_ridge_froz_snaps = train_torch_projector(
        "L3_RidgeInit_ResMLP_frozen",
        RidgeInitResidualMLP(ridge_l3["W"], x_std, d_hidden=2048, dropout=0.15, freeze_linear=True),
        X_tr, Y3_tr, X_va, Y3_va, xm, x_std, ym3,
        epochs=30, eval_epochs=(1, 3, 5, 10, 30), lr=5e-4, weight_decay=2e-2, cos_weight=0.5,
    )

    # Free training tensors before loading MLX Qwen3.5-4B
    del X_tr, X_va, Y0_tr, Y0_va, Y3_tr, Y3_va, X_flat, Y_l0_flat, Y_l3_flat
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    gc.collect()

    # -----------------------------------------------------------------------
    # PHASE B: Evaluate All Projectors Inside Frozen 4-bit Qwen3.5-4B
    # -----------------------------------------------------------------------
    print("\n================ PHASE B: Evaluating Inside Frozen Qwen3.5-4B ================", flush=True)
    q35 = LLMBackend("mlx-community/Qwen3.5-4B-MLX-4bit", "qwen35")
    results: List[Dict[str, Any]] = []

    def _make_torch_pred(ctor: Any, state_dict: Dict[str, torch.Tensor], ym_vec: np.ndarray) -> Any:
        m = ctor()
        m.load_state_dict(state_dict)
        m.eval()

        def _pred(X_np: np.ndarray) -> np.ndarray:
            Xn = ((X_np.astype(np.float32) - xm) / x_std).astype(np.float32)
            with torch.no_grad():
                out = m(torch.from_numpy(Xn)).numpy() + ym_vec
            return out.astype(np.float32)

        return _pred

    # 1. L=0 Ridge & L=0 MLP
    results.append(evaluate_predictor(
        "L0_Ridge_closed_form", q35, 0,
        lambda X: ((X - ridge_l0["xm"]) @ ridge_l0["W"] + ridge_l0["ym"]).astype(np.float32),
        ref_norm0, avg_fpt, test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
        do_l2_norm=True,
        meta={"family": "L0_Ridge", "epoch": 0, "train_sec": ridge_l0["train_sec"], "val_cos": round(ridge_l0["val_cos"], 4), "n_params": d_in * d_out},
    ))
    for ep, snap in sorted(mlp_l0_snaps.items()):
        pred_fn = _make_torch_pred(lambda: MLPProjector(d_in, 2560, d_out, dropout=0.1), snap["state_dict"], ym0)
        results.append(evaluate_predictor(
            f"L0_MLP_rand_ep{ep:02d}_l2", q35, 0, pred_fn,
            ref_norm0, avg_fpt, test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
            do_l2_norm=True,
            meta={"family": "L0_MLP_rand", "epoch": ep, "train_sec": snap["train_sec"], "val_cos": snap["val_cos"], "n_params": snap["n_params"]},
        ))
        if ep == 30:
            results.append(evaluate_predictor(
                f"L0_MLP_rand_ep{ep:02d}_raw", q35, 0, pred_fn,
                ref_norm0, avg_fpt, test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
                do_l2_norm=False,
                meta={"family": "L0_MLP_rand_raw", "epoch": ep, "train_sec": snap["train_sec"], "val_cos": snap["val_cos"], "n_params": snap["n_params"]},
            ))

    # 2. L=3 Closed-Form Ridge (0 steps!)
    results.append(evaluate_predictor(
        "L3_Ridge_closed_form_l2", q35, 3,
        lambda X: ((X - ridge_l3["xm"]) @ ridge_l3["W"] + ridge_l3["ym"]).astype(np.float32),
        ref_norm3, avg_fpt, test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
        do_l2_norm=True,
        meta={"family": "L3_Ridge", "epoch": 0, "train_sec": ridge_l3["train_sec"], "val_cos": round(ridge_l3["val_cos"], 4), "n_params": d_in * d_out},
        save_samples=True,
    ))

    # 3. L=3 Gradient Linear (AdamW)
    for ep, snap in sorted(lin_l3_snaps.items()):
        pred_fn = _make_torch_pred(lambda: LinearProjector(d_in, d_out), snap["state_dict"], ym3)
        results.append(evaluate_predictor(
            f"L3_Linear_AdamW_ep{ep:02d}", q35, 3, pred_fn,
            ref_norm3, avg_fpt, test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
            do_l2_norm=True,
            meta={"family": "L3_Linear_AdamW", "epoch": ep, "train_sec": snap["train_sec"], "val_cos": snap["val_cos"], "n_params": snap["n_params"]},
        ))

    # 4. L=3 Gradient 2-Layer MLP (Random Init) learning curve
    for ep, snap in sorted(mlp_l3_rand_snaps.items()):
        pred_fn = _make_torch_pred(lambda: MLPProjector(d_in, 2560, d_out, dropout=0.1), snap["state_dict"], ym3)
        results.append(evaluate_predictor(
            f"L3_MLP_rand_ep{ep:02d}_l2", q35, 3, pred_fn,
            ref_norm3, avg_fpt, test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
            do_l2_norm=True,
            meta={"family": "L3_MLP_rand", "epoch": ep, "train_sec": snap["train_sec"], "val_cos": snap["val_cos"], "n_params": snap["n_params"]},
            save_samples=(ep == 30),
        ))
        if ep == 30:
            results.append(evaluate_predictor(
                f"L3_MLP_rand_ep{ep:02d}_raw", q35, 3, pred_fn,
                ref_norm3, avg_fpt, test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
                do_l2_norm=False,
                meta={"family": "L3_MLP_rand_raw", "epoch": ep, "train_sec": snap["train_sec"], "val_cos": snap["val_cos"], "n_params": snap["n_params"]},
            ))

    # 5. L=3 Gradient 2-Layer MLP (MSE-only control)
    snap_mse = mlp_l3_mse_snaps[30]
    pred_mse = _make_torch_pred(lambda: MLPProjector(d_in, 2560, d_out, dropout=0.1), snap_mse["state_dict"], ym3)
    results.append(evaluate_predictor(
        "L3_MLP_rand_MSEonly_ep30", q35, 3, pred_mse,
        ref_norm3, avg_fpt, test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
        do_l2_norm=True,
        meta={"family": "L3_MLP_rand_MSEonly", "epoch": 30, "train_sec": snap_mse["train_sec"], "val_cos": snap_mse["val_cos"], "n_params": snap_mse["n_params"]},
    ))

    # 6. L=3 Ridge-Init Residual MLP (Jointly Tuned) learning curve
    for ep, snap in sorted(mlp_l3_ridge_joint_snaps.items()):
        pred_fn = _make_torch_pred(
            lambda: RidgeInitResidualMLP(ridge_l3["W"], x_std, d_hidden=2048, dropout=0.15, freeze_linear=False),
            snap["state_dict"], ym3,
        )
        results.append(evaluate_predictor(
            f"L3_RidgeInit_joint_ep{ep:02d}", q35, 3, pred_fn,
            ref_norm3, avg_fpt, test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
            do_l2_norm=True,
            meta={"family": "L3_RidgeInit_joint", "epoch": ep, "train_sec": round(ridge_l3["train_sec"] + snap["train_sec"], 2), "val_cos": snap["val_cos"], "n_params": snap["n_params"]},
            save_samples=(ep in (5, 30)),
        ))

    # 7. L=3 Ridge-Init Residual MLP (Frozen Ridge + Residual MLP) learning curve
    for ep, snap in sorted(mlp_l3_ridge_froz_snaps.items()):
        pred_fn = _make_torch_pred(
            lambda: RidgeInitResidualMLP(ridge_l3["W"], x_std, d_hidden=2048, dropout=0.15, freeze_linear=True),
            snap["state_dict"], ym3,
        )
        results.append(evaluate_predictor(
            f"L3_RidgeInit_frozen_ep{ep:02d}", q35, 3, pred_fn,
            ref_norm3, avg_fpt, test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
            do_l2_norm=True,
            meta={"family": "L3_RidgeInit_frozen", "epoch": ep, "train_sec": round(ridge_l3["train_sec"] + snap["train_sec"], 2), "val_cos": snap["val_cos"], "n_params": snap["n_params"]},
            save_samples=(ep in (5, 30)),
        ))

    q35.unload()
    payload = {
        "encoder": "openai/whisper-large-v3-turbo (L32, 1280-d)",
        "llm": "mlx-community/Qwen3.5-4B-MLX-4bit",
        "n_utts": n_utts,
        "n_train_rows": int(len(tr_idx)),
        "n_val_rows": int(len(va_idx)),
        "avg_fpt": round(avg_fpt, 3),
        "results": results,
        "total_sec": round(time.monotonic() - t_all, 1),
    }
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== DONE Experiment #3! Saved -> {out_path} ({payload['total_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
