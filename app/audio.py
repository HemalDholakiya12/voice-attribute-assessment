"""Audio loading, in-memory decoding, Silero VAD segmentation, and quality assessment.

All decoding happens strictly in memory via ffmpeg stdin/stdout pipes so no caller
audio is ever written to disk (preserving PII privacy).
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from loguru import logger

TARGET_SR = 16000
MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB upload guard
MAX_DECODE_SECONDS = 30
FFMPEG_TIMEOUT_SEC = 5

SILERO_REPO_ID = "onnx-community/silero-vad"
SILERO_ONNX_FILE = "onnx/model.onnx"
VAD_CHUNK_SAMPLES = 512   # 32 ms @ 16 kHz
VAD_CONTEXT_SAMPLES = 64
VAD_SPEECH_THRESHOLD = 0.35


class AudioDecodeError(Exception):
    """Raised when uploaded bytes cannot be decoded into valid audio."""


@dataclass(frozen=True)
class AudioQualityMetrics:
    quality: str  # "good" | "degraded" | "insufficient"
    duration_sec: float
    active_speech_sec: float
    rms_dbfs: float
    snr_db: float
    clipping_ratio: float


class SileroVAD:
    """Lightweight ONNX wrapper around Silero VAD v5 (16 kHz mono)."""

    def __init__(self, model_path: str) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.session = ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        # Warm up VAD session graph/allocator once at startup
        self.chunk_probabilities(np.zeros(VAD_CHUNK_SAMPLES, dtype=np.float32), TARGET_SR)

    def chunk_probabilities(self, wave: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
        """Return per-32ms-chunk speech probability array in [0, 1]."""
        if wave.size == 0 or sr != TARGET_SR:
            return np.empty(0, dtype=np.float32)

        n_chunks = (wave.size + VAD_CHUNK_SAMPLES - 1) // VAD_CHUNK_SAMPLES
        padded_len = n_chunks * VAD_CHUNK_SAMPLES
        buf = np.pad(wave, (0, padded_len - wave.size)) if padded_len > wave.size else wave

        state = np.zeros((2, 1, 128), dtype=np.float32)
        ctx = np.zeros((1, VAD_CONTEXT_SAMPLES), dtype=np.float32)
        sr_arr = np.array(sr, dtype=np.int64)
        probs = np.empty(n_chunks, dtype=np.float32)

        for i in range(n_chunks):
            seg = buf[i * VAD_CHUNK_SAMPLES : (i + 1) * VAD_CHUNK_SAMPLES]
            x = np.concatenate([ctx, seg[None, :]], axis=1).astype(np.float32)
            out, state = self.session.run(None, {"input": x, "state": state, "sr": sr_arr})
            ctx = x[:, -VAD_CONTEXT_SAMPLES:]
            probs[i] = float(out[0][0])

        return probs


@lru_cache(maxsize=1)
def _get_silero_vad() -> SileroVAD | None:
    if os.getenv("DISABLE_SILERO_VAD", "0") == "1":
        return None
    try:
        from huggingface_hub import hf_hub_download

        model_path = hf_hub_download(
            repo_id=os.getenv("SILERO_VAD_REPO", SILERO_REPO_ID),
            filename=os.getenv("SILERO_VAD_FILE", SILERO_ONNX_FILE),
        )
        vad = SileroVAD(model_path)
        logger.info("Loaded Silero VAD ONNX model from {}", SILERO_REPO_ID)
        return vad
    except Exception as exc:
        logger.warning("Silero VAD unavailable ({}); falling back to RMS VAD.", exc)
        return None


def warmup_vad() -> None:
    """Eagerly load and warm up Silero VAD at server startup."""
    _get_silero_vad()


def load_audio(raw: bytes, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Decode raw audio bytes to a mono float32 waveform at `target_sr` in RAM."""
    if not raw:
        raise AudioDecodeError("Empty audio payload.")
    if len(raw) > MAX_AUDIO_BYTES:
        raise AudioDecodeError(
            f"Audio payload exceeds maximum allowed size ({len(raw)} > {MAX_AUDIO_BYTES} bytes)."
        )
    if target_sr <= 0:
        raise AudioDecodeError(f"Invalid target sample rate: {target_sr}")

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-t",
        str(MAX_DECODE_SECONDS),
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "pipe:1",
    ]

    try:
        proc = subprocess.run(
            cmd,
            input=raw,
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_SEC,
            check=False,
        )
    except FileNotFoundError as exc:
        raise AudioDecodeError("ffmpeg binary is not available.") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError("Audio decoding timed out.") from exc

    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise AudioDecodeError(f"ffmpeg failed to decode audio: {stderr or 'unknown error'}")

    if not proc.stdout:
        raise AudioDecodeError("Decoded audio stream is empty.")

    usable_len = len(proc.stdout) - (len(proc.stdout) % 4)
    if usable_len == 0:
        raise AudioDecodeError("Decoded audio stream contains no samples.")

    wave = np.frombuffer(proc.stdout[:usable_len], dtype=np.float32).copy()
    wave = np.nan_to_num(wave, nan=0.0, posinf=1.0, neginf=-1.0)
    wave = np.clip(wave, -1.0, 1.0)
    return wave, target_sr


def _frame_rms_db(wave: np.ndarray, sr: int, frame_ms: int = 20, hop_ms: int = 10) -> tuple[np.ndarray, float]:
    """Compute per-frame RMS energy in dBFS and hop duration in seconds."""
    frame_len = max(1, int(sr * frame_ms / 1000))
    hop_len = max(1, int(sr * hop_ms / 1000))
    hop_sec = hop_len / float(sr)

    if wave.size < frame_len:
        rms = float(np.sqrt(np.mean(np.square(wave), dtype=np.float64) + 1e-12))
        return np.array([20.0 * np.log10(max(rms, 1e-9))], dtype=np.float32), wave.size / float(sr)

    num_frames = 1 + (wave.size - frame_len) // hop_len
    strides = (wave.strides[0] * hop_len, wave.strides[0])
    frames = np.lib.stride_tricks.as_strided(wave, shape=(num_frames, frame_len), strides=strides)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-9))
    return db.astype(np.float32), hop_sec


def _chunk_powers(wave: np.ndarray, chunk_size: int = VAD_CHUNK_SAMPLES) -> np.ndarray:
    n_chunks = (wave.size + chunk_size - 1) // chunk_size
    padded_len = n_chunks * chunk_size
    buf = np.pad(wave, (0, padded_len - wave.size)) if padded_len > wave.size else wave
    chunks = buf.reshape(n_chunks, chunk_size)
    return np.mean(np.square(chunks, dtype=np.float64), axis=1)


def compute_vad_probabilities(wave: np.ndarray, sr: int = TARGET_SR) -> np.ndarray | None:
    """Run Silero VAD once and return per-chunk speech probabilities, or None if unavailable."""
    if wave.size == 0 or sr != TARGET_SR:
        return None
    vad = _get_silero_vad()
    if vad is None:
        return None
    return vad.chunk_probabilities(wave, sr)


def analyze_audio_metrics(
    wave: np.ndarray,
    sr: int,
    vad_probs: np.ndarray | None = None,
) -> AudioQualityMetrics:
    """Compute duration, Silero VAD active speech, RMS level, SNR, clipping, and quality."""
    if wave.size == 0 or sr <= 0:
        return AudioQualityMetrics(
            quality="insufficient",
            duration_sec=0.0,
            active_speech_sec=0.0,
            rms_dbfs=-120.0,
            snr_db=0.0,
            clipping_ratio=0.0,
        )

    duration_sec = float(wave.size) / float(sr)
    overall_rms = float(np.sqrt(np.mean(np.square(wave, dtype=np.float64)) + 1e-12))
    rms_dbfs = float(20.0 * np.log10(max(overall_rms, 1e-9)))
    clipping_ratio = float(np.mean(np.abs(wave) >= 0.99))

    probs = vad_probs if vad_probs is not None else compute_vad_probabilities(wave, sr)
    if probs is not None:
        speech_mask = probs >= VAD_SPEECH_THRESHOLD
        noise_mask = probs < 0.20
        chunk_sec = VAD_CHUNK_SAMPLES / float(sr)
        active_speech_sec = float(np.sum(speech_mask)) * chunk_sec

        powers = _chunk_powers(wave, VAD_CHUNK_SAMPLES)
        if np.any(speech_mask) and np.any(noise_mask):
            # 75th-percentile speech power avoids diluting SNR with soft inter-word gaps
            p_speech_plus_noise = float(np.percentile(powers[speech_mask], 75))
            p_noise = float(np.median(powers[noise_mask]))
            if p_noise <= 1e-12:
                snr_db = 60.0
            else:
                p_signal = max(0.0, p_speech_plus_noise - p_noise)
                snr_db = float(10.0 * np.log10(max(p_signal, 1e-12) / p_noise)) if p_signal > 0 else 0.0
        else:
            # Fallback if entire clip is continuous speech with no non-speech chunks
            frame_db, _ = _frame_rms_db(wave, sr)
            snr_db = max(0.0, float(np.percentile(frame_db, 90)) - float(np.percentile(frame_db, 15)))
    else:
        frame_db, hop_sec = _frame_rms_db(wave, sr)
        noise_db = float(np.percentile(frame_db, 15))
        speech_db = float(np.percentile(frame_db, 90))
        snr_db = max(0.0, speech_db - noise_db)
        speech_thresh_db = max(min(speech_db - 18.0, -30.0), noise_db + 6.0, -50.0)
        active_speech_sec = float(np.sum(frame_db >= speech_thresh_db)) * hop_sec

    if (
        duration_sec < 0.5
        or active_speech_sec < 0.5
        or rms_dbfs < -50.0
        or snr_db < 2.0
        or clipping_ratio > 0.10
    ):
        quality = "insufficient"
    elif (
        active_speech_sec < 1.5
        or rms_dbfs < -38.0
        or snr_db < 14.0
        or clipping_ratio > 0.01
    ):
        quality = "degraded"
    else:
        quality = "good"

    return AudioQualityMetrics(
        quality=quality,
        duration_sec=round(duration_sec, 3),
        active_speech_sec=round(active_speech_sec, 3),
        rms_dbfs=round(rms_dbfs, 2),
        snr_db=round(snr_db, 2),
        clipping_ratio=round(clipping_ratio, 4),
    )


def extract_active_speech(
    wave: np.ndarray,
    sr: int,
    max_seconds: float = 5.0,
    vad_probs: np.ndarray | None = None,
) -> np.ndarray:
    """Use Silero VAD (or energy fallback) to trim outer silence while preserving natural cadence."""
    if wave.size == 0 or sr <= 0:
        return wave

    max_samples = int(max_seconds * sr)
    probs = vad_probs if vad_probs is not None else compute_vad_probabilities(wave, sr)
    if probs is not None:
        active_idx = np.where(probs >= VAD_SPEECH_THRESHOLD)[0]
        if active_idx.size > 0:
            # Bridge pauses <= 320 ms (10 chunks) and keep 96 ms (3 chunks) padding
            # so natural word cadence and phase continuity are preserved.
            pad_chunks = 3
            bridge_chunks = 10
            segments: list[np.ndarray] = []
            seg_start = max(0, int(active_idx[0]) - pad_chunks)
            prev = int(active_idx[0])

            for idx in active_idx[1:]:
                idx_int = int(idx)
                if idx_int - prev > bridge_chunks:
                    seg_end = min(probs.size, prev + pad_chunks + 1)
                    segments.append(
                        wave[seg_start * VAD_CHUNK_SAMPLES : min(wave.size, seg_end * VAD_CHUNK_SAMPLES)]
                    )
                    seg_start = max(0, idx_int - pad_chunks)
                prev = idx_int

            seg_end = min(probs.size, prev + pad_chunks + 1)
            segments.append(
                wave[seg_start * VAD_CHUNK_SAMPLES : min(wave.size, seg_end * VAD_CHUNK_SAMPLES)]
            )
            trimmed = np.concatenate(segments) if len(segments) > 1 else segments[0]
            return trimmed[:max_samples]

    frame_len = max(1, int(sr * 0.02))
    hop_len = max(1, int(sr * 0.01))
    if wave.size <= frame_len:
        return wave[:max_samples]

    frame_db, _ = _frame_rms_db(wave, sr)
    noise_db = float(np.percentile(frame_db, 15))
    speech_db = float(np.percentile(frame_db, 90))
    speech_thresh_db = max(min(speech_db - 18.0, -30.0), noise_db + 6.0, -50.0)
    active_idx = np.where(frame_db >= speech_thresh_db)[0]
    if active_idx.size == 0:
        return wave[:max_samples]

    pad_frames = 5
    segments_fb: list[np.ndarray] = []
    start_f = max(0, int(active_idx[0]) - pad_frames)
    prev_f = int(active_idx[0])
    for idx in active_idx[1:]:
        idx_int = int(idx)
        if idx_int - prev_f > 20:
            end_f = min(len(frame_db) - 1, prev_f + pad_frames)
            segments_fb.append(wave[start_f * hop_len : end_f * hop_len + frame_len])
            start_f = max(0, idx_int - pad_frames)
        prev_f = idx_int
    end_f = min(len(frame_db) - 1, prev_f + pad_frames)
    segments_fb.append(wave[start_f * hop_len : end_f * hop_len + frame_len])
    trimmed_fb = np.concatenate(segments_fb) if len(segments_fb) > 1 else segments_fb[0]
    return trimmed_fb[:max_samples]
