"""Tests for audio decoding, quality gating, inference backends, and /analyze API."""
from __future__ import annotations

import io
import subprocess
import wave

import numpy as np
from fastapi.testclient import TestClient

from app.audio import TARGET_SR, analyze_audio_metrics, load_audio
from app.inference import Predictor
from app.main import app

client = TestClient(app)


def _make_wav_bytes(samples: np.ndarray, sr: int = TARGET_SR) -> bytes:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_healthz():
    res = client.get("/healthz")
    assert res.status_code == 200
    assert res.json()["ok"] is True


def test_ui_index_served():
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "Caller Gender Inference" in res.text


def test_analyze_returns_contract():
    with open("samples/male/sample.wav", "rb") as fh:
        res = client.post("/analyze", files={"audio": ("sample.wav", fh, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert {"contact_id", "gender", "age_bracket", "language", "processing_ms", "audio_quality"} <= body.keys()
    assert body["audio_quality"] in {"good", "degraded"}
    assert body["gender"]["prediction"] in {"male", "female"}
    assert 0.58 <= body["gender"]["confidence"] <= 1.0
    assert body["age_bracket"]["prediction"] == "unknown"
    assert body["language"]["prediction"] == "unknown"
    assert body["processing_ms"] < 500


def test_analyze_empty_or_corrupt_returns_insufficient():
    for filename, payload in [("empty.wav", b""), ("garbage.webm", b"not-valid-audio-bytes")]:
        res = client.post("/analyze", files={"audio": (filename, payload, "application/octet-stream")})
        assert res.status_code == 200
        body = res.json()
        assert body["audio_quality"] == "insufficient"
        assert body["gender"]["prediction"] == "unknown"
        assert body["gender"]["confidence"] == 0.0


def test_analyze_silence_and_too_short_return_insufficient():
    silence = np.zeros(TARGET_SR * 2, dtype=np.float32)
    res_sil = client.post("/analyze", files={"audio": ("silence.wav", _make_wav_bytes(silence), "audio/wav")})
    assert res_sil.status_code == 200
    assert res_sil.json()["audio_quality"] == "insufficient"
    assert res_sil.json()["gender"]["prediction"] == "unknown"

    t_short = np.linspace(0, 0.2, int(TARGET_SR * 0.2), endpoint=False)
    short_tone = (0.3 * np.sin(2 * np.pi * 180 * t_short)).astype(np.float32)
    res_short = client.post("/analyze", files={"audio": ("short.wav", _make_wav_bytes(short_tone), "audio/wav")})
    assert res_short.status_code == 200
    assert res_short.json()["audio_quality"] == "insufficient"
    assert res_short.json()["gender"]["prediction"] == "unknown"


def test_analyze_decodes_webm_opus():
    with open("samples/male/sample.wav", "rb") as fh:
        wav_bytes = fh.read()
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0", "-c:a", "libopus", "-f", "webm", "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
        check=True,
    )
    res = client.post("/analyze", files={"audio": ("clip.webm", proc.stdout, "audio/webm")})
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] in {"good", "degraded"}
    assert body["gender"]["prediction"] in {"male", "female"}


def test_degraded_quality_reduces_confidence():
    with open("samples/male/sample.wav", "rb") as fh:
        wave_clean, sr = load_audio(fh.read())

    rng = np.random.default_rng(123)
    # Add stationary noise to force ~10 dB SNR -> degraded
    noisy = np.clip(wave_clean + rng.normal(0, 0.015, size=wave_clean.shape).astype(np.float32), -1.0, 1.0)
    metrics_clean = analyze_audio_metrics(wave_clean, sr)
    metrics_noisy = analyze_audio_metrics(noisy, sr)
    assert metrics_clean.quality == "good"
    assert metrics_noisy.quality in {"degraded", "insufficient"}

    p = Predictor(backend="hybrid")
    clean_pred = p.predict(wave_clean, sr, quality="good")["gender"]
    degraded_pred = p.predict(wave_clean, sr, quality="degraded")["gender"]
    assert degraded_pred.confidence <= clean_pred.confidence


def test_all_backends_predict_sample():
    with open("samples/male/sample.wav", "rb") as fh:
        wave_data, sr = load_audio(fh.read())

    for backend in ("acoustic", "neural", "hybrid"):
        p = Predictor(backend=backend)
        out = p.predict(wave_data, sr, quality="good")
        assert out["gender"].prediction in {"male", "female"}
        assert 0.58 <= out["gender"].confidence <= 1.0
        assert out["age_bracket"].prediction == "unknown"
        assert out["language"].prediction == "unknown"


def test_silero_vad_runs_once_per_request(monkeypatch):
    from app.audio import _get_silero_vad

    vad = _get_silero_vad()
    assert vad is not None
    calls = 0
    orig = vad.chunk_probabilities

    def counted(wave, sr=TARGET_SR):
        nonlocal calls
        calls += 1
        return orig(wave, sr)

    monkeypatch.setattr(vad, "chunk_probabilities", counted)
    with open("samples/male/sample.wav", "rb") as fh:
        res = client.post("/analyze", files={"audio": ("sample.wav", fh, "audio/wav")})
    assert res.status_code == 200
    assert calls == 1

