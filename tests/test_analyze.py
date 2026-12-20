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
    assert "Caller Attribute Inference" in res.text
    assert "Predicted Language" in res.text


def test_analyze_returns_contract():
    with open("samples/male/male_uk_clean.mp3", "rb") as fh:
        res = client.post("/analyze", files={"audio": ("sample.mp3", fh, "audio/mpeg")})
    assert res.status_code == 200
    body = res.json()
    assert {"contact_id", "gender", "age_bracket", "language", "processing_ms", "audio_quality"} <= body.keys()
    assert body["audio_quality"] in {"good", "degraded"}
    assert body["gender"]["prediction"] in {"male", "female"}
    assert 0.58 <= body["gender"]["confidence"] <= 1.0
    assert body["age_bracket"]["prediction"] == "unknown"
    assert body["language"]["prediction"] == "en"
    assert body["language"]["name"] == "English"
    assert 0.50 <= body["language"]["confidence"] <= 1.0
    assert body["processing_ms"] < 500


def test_analyze_empty_or_corrupt_returns_insufficient():
    for filename, payload in [("empty.wav", b""), ("garbage.webm", b"not-valid-audio-bytes")]:
        res = client.post("/analyze", files={"audio": (filename, payload, "application/octet-stream")})
        assert res.status_code == 200
        body = res.json()
        assert body["audio_quality"] == "insufficient"
        assert body["gender"]["prediction"] == "unknown"
        assert body["gender"]["confidence"] == 0.0
        assert body["language"]["prediction"] == "unknown"
        assert body["language"]["name"] == "unknown"


def test_analyze_silence_and_too_short_return_insufficient():
    silence = np.zeros(TARGET_SR * 2, dtype=np.float32)
    res_sil = client.post("/analyze", files={"audio": ("silence.wav", _make_wav_bytes(silence), "audio/wav")})
    assert res_sil.status_code == 200
    assert res_sil.json()["audio_quality"] == "insufficient"
    assert res_sil.json()["gender"]["prediction"] == "unknown"
    assert res_sil.json()["language"]["prediction"] == "unknown"

    t_short = np.linspace(0, 0.2, int(TARGET_SR * 0.2), endpoint=False)
    short_tone = (0.3 * np.sin(2 * np.pi * 180 * t_short)).astype(np.float32)
    res_short = client.post("/analyze", files={"audio": ("short.wav", _make_wav_bytes(short_tone), "audio/wav")})
    assert res_short.status_code == 200
    assert res_short.json()["audio_quality"] == "insufficient"
    assert res_short.json()["gender"]["prediction"] == "unknown"
    assert res_short.json()["language"]["prediction"] == "unknown"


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
    with open("samples/male/male_uk_clean.mp3", "rb") as fh:
        wave_data, sr = load_audio(fh.read())

    for backend in ("acoustic", "neural", "hybrid"):
        p = Predictor(backend=backend)
        out = p.predict(wave_data, sr, quality="good")
        assert out["gender"].prediction in {"male", "female"}
        assert 0.58 <= out["gender"].confidence <= 1.0
        assert out["age_bracket"].prediction == "unknown"
        assert out["language"].prediction == "en"
        assert out["language"].name == "English"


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


def test_uploads_over_1mb_stay_in_memory_without_temp_files(monkeypatch):
    import tempfile

    def forbid_spool(*args, **kwargs):
        raise AssertionError("SpooledTemporaryFile must not be created for uploads <= 15 MB")

    monkeypatch.setattr(tempfile, "SpooledTemporaryFile", forbid_spool)

    # Create a >1 MB (~2.4 MB) valid WAV clip by tiling real speech audio
    with open("samples/male/sample.wav", "rb") as fh:
        wave_data, sr = load_audio(fh.read())
    long_wave = np.tile(wave_data, 18)  # ~83s -> ~2.65 MB PCM WAV
    big_wav = _make_wav_bytes(long_wave, sr)
    assert len(big_wav) > 1024 * 1024

    res = client.post("/analyze", files={"audio": ("big.wav", big_wav, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] in {"good", "degraded"}
    assert body["gender"]["prediction"] in {"male", "female"}


def test_upload_over_15mb_rejected_without_disk_writes():
    too_big = b"\x00" * (15 * 1024 * 1024 + 1024)
    res = client.post("/analyze", files={"audio": ("huge.wav", too_big, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "insufficient"
    assert body["gender"]["prediction"] == "unknown"


def test_processing_ms_excludes_upload_read_time():
    import asyncio
    import httpx

    with open("samples/male/sample.wav", "rb") as fh:
        wav_bytes = fh.read()

    boundary = "testboundary123"
    prefix = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="audio"; filename="sample.wav"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode()
    suffix = f"\r\n--{boundary}--\r\n".encode()
    mid = len(wav_bytes) // 2

    async def slow_body():
        yield prefix + wav_bytes[:mid]
        await asyncio.sleep(0.25)
        yield wav_bytes[mid:] + suffix

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
            res = await ac.post(
                "/analyze",
                content=slow_body(),
                headers={"content-type": f"multipart/form-data; boundary={boundary}"},
            )
            return res

    res = asyncio.run(run())
    assert res.status_code == 200
    body = res.json()
    assert body["gender"]["prediction"] == "male"
    assert body["processing_ms"] < 250


def test_five_concurrent_analyze_requests():
    import asyncio
    import time
    import httpx

    samples = [
        ("samples/male/sample.wav", "male"),
        ("samples/female/female_us_clean.mp3", "female"),
        ("samples/noisy/male/male_noisy_call.webm", "male"),
        ("samples/noisy/female/female_noisy_degraded.wav", "female"),
        ("samples/male/male_uk_clean.mp3", "male"),
    ]
    payloads = [(name, open(name, "rb").read(), expected) for name, expected in samples]

    async def run():
        t0 = time.perf_counter()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
            tasks = [
                ac.post("/analyze", files={"audio": ("clip", data, "application/octet-stream")})
                for _, data, _ in payloads
            ]
            responses = await asyncio.gather(*tasks)
        wall_ms = int((time.perf_counter() - t0) * 1000)
        return responses, wall_ms

    responses, wall_ms = asyncio.run(run())
    assert len(responses) == 5
    for res, (_, _, expected) in zip(responses, payloads):
        assert res.status_code == 200
        body = res.json()
        assert body["audio_quality"] in {"good", "degraded"}
        assert body["gender"]["prediction"] == expected
        assert body["processing_ms"] < 500
    assert wall_ms < 1000


def test_multilingual_language_detection():
    cases = [
        ("samples/multilingual/hi/female/cv17_hi_test_11_female.mp3", "hi", "Hindi"),
        ("samples/multilingual/fr/male/cv17_fr_test_19_male.mp3", "fr", "French"),
        ("samples/multilingual/ja/female/cv17_ja_test_16_female.mp3", "ja", "Japanese"),
    ]
    for path, expected_code, expected_name in cases:
        with open(path, "rb") as fh:
            res = client.post("/analyze", files={"audio": ("clip.mp3", fh, "audio/mpeg")})
        assert res.status_code == 200
        body = res.json()
        assert body["language"]["prediction"] == expected_code
        assert body["language"]["name"] == expected_name
        assert body["language"]["confidence"] >= 0.50
        assert body["processing_ms"] < 500


def test_language_failure_keeps_gender_working(monkeypatch):
    from app.main import predictor

    def boom(*args, **kwargs):
        raise RuntimeError("simulated language failure")

    assert predictor._language_estimator is not None
    monkeypatch.setattr(predictor._language_estimator, "predict_language", boom)

    with open("samples/male/sample.wav", "rb") as fh:
        res = client.post("/analyze", files={"audio": ("sample.wav", fh, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["gender"]["prediction"] == "male"
    assert body["gender"]["confidence"] >= 0.85
    assert body["language"]["prediction"] == "unknown"
    assert body["language"]["name"] == "unknown"
    assert body["language"]["confidence"] == 0.0




