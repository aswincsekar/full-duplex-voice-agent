"""Unit tests for real-time Partitioned-Block Frequency-Domain NLMS Acoustic Echo Canceller."""

import numpy as np

from audio_aec import PartitionedBlockAEC, rms_dbfs


def _make_room_echo(ref: np.ndarray, delay_samples: int = 1440) -> np.ndarray:
    """Simulate realistic MacBook CoreAudio delay (90 ms) + multi-tap room impulse response."""
    rng = np.random.default_rng(7)
    ir = np.zeros(512, dtype=np.float32)
    ir[0] = 0.42
    ir[18] = -0.22
    ir[47] = 0.14
    ir[110] = -0.08
    ir[230] = 0.04
    ir += rng.normal(0.0, 0.004, size=512).astype(np.float32) * np.exp(-np.arange(512) / 140.0)
    conv = np.convolve(ref, ir)[: len(ref)]
    out = np.zeros_like(ref)
    if delay_samples < len(ref):
        out[delay_samples:] = conv[: len(ref) - delay_samples]
    return out.astype(np.float32)


def test_aec_delay_estimation_and_erle_and_double_talk():
    sr = 16000
    rng = np.random.default_rng(42)
    # 2.5s speech-like colored far-end signal (AR(1) filtered noise)
    raw = rng.normal(0.0, 0.25, size=int(2.5 * sr)).astype(np.float32)
    ref_cal = np.zeros_like(raw)
    for i in range(1, len(raw)):
        ref_cal[i] = 0.85 * ref_cal[i - 1] + 0.15 * raw[i]
    # Modulate envelope like syllables
    t = np.arange(len(ref_cal)) / sr
    ref_cal *= (0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * t)).astype(np.float32)

    true_delay = 1440  # 90 ms CoreAudio + air path
    mic_cal = _make_room_echo(ref_cal, delay_samples=true_delay)

    aec = PartitionedBlockAEC(sample_rate=sr, block_size=256, n_partitions=10)
    est_delay, raw_peak, aec_peak, erle = aec.calibrate(ref_cal, mic_cal, passes=4)

    # Delay should be within ~80 samples (5 ms) of true_delay - 64
    assert abs((est_delay + 64) - true_delay) <= 80, f"Bad delay estimate: {est_delay} vs {true_delay}"
    # Must achieve strong echo suppression (>15 dB ERLE)
    assert erle >= 15.0, f"Expected >=15 dB ERLE, got {erle:.1f} dB (raw={raw_peak:.1f}, aec={aec_peak:.1f})"

    # Now stream a double-talk test: far-end echo + QUIETER near-end user speech (-6 dB quieter than echo!)
    n_test = int(2.0 * sr)
    raw2 = rng.normal(0.0, 0.25, size=n_test).astype(np.float32)
    ref2 = np.zeros_like(raw2)
    for i in range(1, n_test):
        ref2[i] = 0.85 * ref2[i - 1] + 0.15 * raw2[i]
    echo2 = _make_room_echo(ref2, delay_samples=true_delay)

    # Near-end user starts speaking at t=0.8s (1000 Hz harmonic speech proxy, 6 dB quieter than speaker echo!)
    user2 = np.zeros(n_test, dtype=np.float32)
    t2 = np.arange(n_test) / sr
    u_mask = t2 >= 0.8
    user2[u_mask] = 0.04 * np.sin(2 * np.pi * 440 * t2[u_mask]) + 0.03 * np.sin(2 * np.pi * 880 * t2[u_mask])
    mic2 = echo2 + user2

    # Stream in 640-sample (40 ms) synchronized blocks just like live_mac_duplex.py!
    clean_chunks = []
    for i in range(0, n_test, 640):
        c = aec.process(ref2[i : i + 640], mic2[i : i + 640])
        if len(c) > 0:
            clean_chunks.append(c)
    clean = np.concatenate(clean_chunks)

    # Before user speaks (0.2s..0.7s): echo should be crushed by >=14 dB
    pre_raw = rms_dbfs(mic2[int(0.2 * sr) : int(0.7 * sr)])
    pre_aec = rms_dbfs(clean[int(0.2 * sr) : int(0.7 * sr)])
    assert (pre_raw - pre_aec) >= 14.0, f"Streaming ERLE too low: {pre_raw:.1f} -> {pre_aec:.1f}"

    # During double-talk (1.0s..1.8s): near-end user speech MUST survive cleanly above post-AEC echo floor!
    dt_aec = rms_dbfs(clean[int(1.0 * sr) : int(1.8 * sr)])
    assert dt_aec > pre_aec + 6.0, f"Double-talk user voice lost! pre_aec={pre_aec:.1f}, dt_aec={dt_aec:.1f}"
