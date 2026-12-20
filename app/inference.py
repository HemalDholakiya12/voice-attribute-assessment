"""Gender inference backends: acoustic, neural (ONNX), and hybrid.

Select backend via `PREDICTOR_BACKEND` env var ("hybrid" | "neural" | "acoustic"),
defaulting to "hybrid". Models are loaded and warmed once at startup.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from loguru import logger
from scipy import signal

from app.audio import extract_active_speech
from app.language import WhisperLanguageEstimator, get_language_estimator
from app.models import Attribute, LanguageAttribute

DEFAULT_MODEL_REPO = "Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8-v2"
DEFAULT_ONNX_FILE = "onnx/model_quantized.onnx"
MIN_CONFIDENCE = 0.58


@dataclass(frozen=True)
class AcousticFeatures:
    f0_median_hz: float
    voiced_ratio: float
    spectral_centroid_hz: float
    low_high_ratio_db: float
    p_female: float


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -20.0, 20.0))
    return float(1.0 / (1.0 + np.exp(-x)))


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits.astype(np.float64) / max(temperature, 1e-6)
    shifted = scaled - np.max(scaled)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _calibrate_attribute(
    p_female: float,
    quality: str,
    min_confidence: float = MIN_CONFIDENCE,
    agreement_penalty: float = 1.0,
) -> Attribute:
    """Convert raw probability into a calibrated Attribute with quality gating."""
    if quality == "insufficient":
        return Attribute(prediction="unknown", confidence=0.0)

    p_female = float(np.clip(p_female, 0.0, 1.0))
    raw_conf = max(p_female, 1.0 - p_female)
    pred = "female" if p_female >= 0.5 else "male"

    # Pull confidence toward 0.5 under degraded conditions or cross-signal disagreement
    quality_scale = 0.80 if quality == "degraded" else 1.0
    factor = quality_scale * agreement_penalty
    calibrated_conf = 0.5 + (raw_conf - 0.5) * factor
    calibrated_conf = round(float(np.clip(calibrated_conf, 0.0, 0.99)), 4)

    if calibrated_conf < min_confidence:
        return Attribute(prediction="unknown", confidence=calibrated_conf)

    return Attribute(prediction=pred, confidence=calibrated_conf)


def extract_acoustic_features(wave: np.ndarray, sr: int) -> AcousticFeatures:
    """Extract noise-resistant pitch (F0) via YIN-style CMNDF and spectral tilt."""
    if wave.size < int(0.1 * sr):
        return AcousticFeatures(0.0, 0.0, 0.0, 0.0, 0.5)

    # High-pass above 65 Hz to strip DC offset and low-frequency road/wind rumble
    sos = signal.butter(4, 65.0, btype="highpass", fs=sr, output="sos")
    filtered = signal.sosfilt(sos, wave).astype(np.float32)

    frame_len = max(256, int(0.04 * sr))  # 40ms
    hop_len = max(128, int(0.01 * sr))    # 10ms
    min_lag = max(1, int(sr / 330.0))     # ~330 Hz max F0
    max_lag = max(min_lag + 2, int(sr / 75.0))  # ~75 Hz min F0

    if filtered.size < frame_len + max_lag:
        return AcousticFeatures(0.0, 0.0, 0.0, 0.0, 0.5)

    num_frames = 1 + (filtered.size - frame_len) // hop_len
    strides = (filtered.strides[0] * hop_len, filtered.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        filtered, shape=(num_frames, frame_len), strides=strides
    )

    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1) + 1e-12)
    energy_thresh = max(float(np.percentile(frame_rms, 30)) * 1.4, 1e-4)
    candidate_indices = np.where(frame_rms >= energy_thresh)[0]

    # Limit pitch frames analyzed to keep acoustic path <15ms even on long arrays
    if candidate_indices.size > 150:
        step = max(1, candidate_indices.size // 150)
        candidate_indices = candidate_indices[::step]

    f0_estimates: list[float] = []
    w_len = frame_len - max_lag - 1
    num_lags = max_lag - min_lag + 1
    lag_slice = slice(min_lag, min_lag + num_lags)

    for idx in candidate_indices:
        frame = frames[idx].astype(np.float64)
        base = frame[:w_len]
        base_energy = float(np.dot(base, base))
        if base_energy < 1e-8:
            continue

        # Vectorized normalized autocorrelation across lags [min_lag, max_lag] (releases GIL)
        shifted_mat = np.lib.stride_tricks.sliding_window_view(frame, w_len)[lag_slice]
        dots = shifted_mat @ base
        shifted_energies = np.einsum("ij,ij->i", shifted_mat, shifted_mat)
        corrs = dots / np.sqrt(base_energy * shifted_energies + 1e-12)

        # Pick first prominent peak >= 0.90 * global max to avoid octave-halving errors
        max_corr = float(np.max(corrs))
        if max_corr < 0.58:
            continue

        peak_threshold = max(0.58, max_corr * 0.90)
        is_peak = (corrs >= peak_threshold)
        if num_lags >= 2:
            is_peak[0] &= corrs[0] >= corrs[1]
            is_peak[-1] &= corrs[-1] >= corrs[-2]
        if num_lags >= 3:
            is_peak[1:-1] &= (corrs[1:-1] >= corrs[:-2]) & (corrs[1:-1] >= corrs[2:])

        peak_offsets = np.flatnonzero(is_peak)
        if peak_offsets.size > 0:
            best_offset = int(peak_offsets[0])
            best_corr = float(corrs[best_offset])
            best_lag = min_lag + best_offset
            if best_lag > 0 and best_corr >= 0.58:
                f0_estimates.append(sr / float(best_lag))

    voiced_ratio = len(f0_estimates) / max(1, len(candidate_indices))
    f0_median = float(np.median(f0_estimates)) if len(f0_estimates) >= 3 else 0.0

    # Spectral centroid & low-vs-high band balance (helps in 155-185 Hz F0 overlap)
    window = np.hanning(frame_len)
    voiced_frames = frames[candidate_indices] if candidate_indices.size > 0 else frames
    spec = np.abs(np.fft.rfft(voiced_frames * window, axis=1))
    power = np.mean(np.square(spec), axis=0)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)

    band_mask = (freqs >= 80.0) & (freqs <= 4000.0)
    band_power = power[band_mask]
    band_freqs = freqs[band_mask]
    total_power = float(np.sum(band_power)) + 1e-12
    centroid_hz = float(np.sum(band_freqs * band_power) / total_power)

    low_power = float(np.sum(power[(freqs >= 80.0) & (freqs <= 260.0)])) + 1e-12
    mid_power = float(np.sum(power[(freqs > 260.0) & (freqs <= 3000.0)])) + 1e-12
    low_high_ratio_db = float(10.0 * np.log10(mid_power / low_power))

    if f0_median <= 0.0:
        p_female = 0.5
    else:
        # Logistic fusion: F0 (primary) + spectral centroid / band tilt (secondary)
        z_f0 = (f0_median - 165.0) / 24.0
        z_centroid = (centroid_hz - 1050.0) / 450.0
        z_tilt = (low_high_ratio_db - 2.0) / 6.0
        p_female = _sigmoid(0.82 * z_f0 + 0.12 * z_centroid + 0.06 * z_tilt)

    return AcousticFeatures(
        f0_median_hz=round(f0_median, 2),
        voiced_ratio=round(voiced_ratio, 3),
        spectral_centroid_hz=round(centroid_hz, 1),
        low_high_ratio_db=round(low_high_ratio_db, 2),
        p_female=round(p_female, 4),
    )


class GenderEstimator(Protocol):
    name: str

    def predict_gender(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str,
        speech: np.ndarray | None = None,
    ) -> Attribute: ...


class AcousticGenderEstimator:
    name = "acoustic"

    def predict_gender(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str,
        speech: np.ndarray | None = None,
    ) -> Attribute:
        active = speech if speech is not None else extract_active_speech(wave, sr, max_seconds=5.0)
        feats = extract_acoustic_features(active, sr)
        if feats.f0_median_hz <= 0.0 or feats.voiced_ratio < 0.08:
            return Attribute(prediction="unknown", confidence=0.0)
        return _calibrate_attribute(feats.p_female, quality=quality)


class NeuralGenderEstimator:
    name = "neural"

    def __init__(
        self,
        repo_id: str | None = None,
        onnx_filename: str | None = None,
    ) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        self.repo_id = repo_id or os.getenv("GENDER_MODEL_REPO", DEFAULT_MODEL_REPO)
        self.onnx_filename = onnx_filename or os.getenv("GENDER_ONNX_FILE", DEFAULT_ONNX_FILE)

        config_path = hf_hub_download(repo_id=self.repo_id, filename="config.json")
        preproc_path = hf_hub_download(repo_id=self.repo_id, filename="preprocessor_config.json")
        model_path = hf_hub_download(repo_id=self.repo_id, filename=self.onnx_filename)

        with open(config_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        with open(preproc_path, "r", encoding="utf-8") as fh:
            preproc = json.load(fh)

        self.do_normalize = bool(preproc.get("do_normalize", False))
        id2label = {int(k): str(v).lower() for k, v in cfg.get("id2label", {}).items()}
        self.female_idx = next((idx for idx, lbl in id2label.items() if "female" in lbl), 1)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cpu_count = os.cpu_count() or 2
        opts.intra_op_num_threads = min(4, cpu_count)
        opts.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

        # Warm up session graph/allocator once at startup so first request is fast
        dummy = np.zeros((1, 16000), dtype=np.float32)
        self.session.run(None, {self.input_name: dummy})
        logger.info(
            "Loaded ONNX neural gender model repo={} file={} do_normalize={}",
            self.repo_id,
            self.onnx_filename,
            self.do_normalize,
        )

    def predict_proba(
        self,
        wave: np.ndarray,
        sr: int,
        speech: np.ndarray | None = None,
    ) -> float:
        active = speech if speech is not None else extract_active_speech(wave, sr, max_seconds=5.0)
        min_samples = int(0.5 * sr)
        if active.size < min_samples:
            active = np.pad(active, (0, min_samples - active.size))

        # High-pass above 80 Hz to remove wind/road rumble without touching vocal harmonics
        sos = signal.butter(4, 80.0, btype="highpass", fs=sr, output="sos")
        filtered = signal.sosfilt(sos, active).astype(np.float32)

        if self.do_normalize:
            mean = float(np.mean(filtered))
            var = float(np.var(filtered))
            filtered = ((filtered - mean) / np.sqrt(var + 1e-7)).astype(np.float32)

        inputs = np.expand_dims(filtered, axis=0)

        logits = self.session.run(None, {self.input_name: inputs})[0][0]
        probs = _softmax(logits, temperature=1.25)
        return float(probs[self.female_idx])

    def predict_gender(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str,
        speech: np.ndarray | None = None,
    ) -> Attribute:
        p_female = self.predict_proba(wave, sr, speech=speech)
        return _calibrate_attribute(p_female, quality=quality)


class HybridGenderEstimator:
    name = "hybrid"

    def __init__(self, neural: NeuralGenderEstimator | None = None) -> None:
        self.neural = neural

    def predict_gender(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str,
        speech: np.ndarray | None = None,
    ) -> Attribute:
        active = speech if speech is not None else extract_active_speech(wave, sr, max_seconds=5.0)
        feats = extract_acoustic_features(active, sr)

        if self.neural is None:
            if feats.f0_median_hz <= 0.0 or feats.voiced_ratio < 0.08:
                return Attribute(prediction="unknown", confidence=0.0)
            return _calibrate_attribute(feats.p_female, quality=quality)

        p_neural = self.neural.predict_proba(wave, sr, speech=active)
        has_valid_f0 = feats.f0_median_hz > 0.0 and feats.voiced_ratio >= 0.08

        if not has_valid_f0:
            logger.debug(
                "hybrid=no_valid_f0 p_neural={:.3f} voiced_ratio={:.3f}",
                p_neural,
                feats.voiced_ratio,
            )
            return _calibrate_attribute(p_neural, quality=quality, agreement_penalty=0.90)

        # ECAPA-TDNN is VoxCeleb2 multi-condition trained, so it remains primary on degraded audio
        neural_weight = 0.85 if quality == "good" else 0.78
        p_combined = neural_weight * p_neural + (1.0 - neural_weight) * feats.p_female

        # Penalize confidence when neural and strong acoustic F0 contradict
        neural_side = p_neural >= 0.5
        acoustic_side = feats.p_female >= 0.5
        disagree = (
            neural_side != acoustic_side
            and abs(p_neural - 0.5) > 0.25
            and abs(feats.p_female - 0.5) > 0.12
        )
        agreement_penalty = 0.65 if (disagree and quality == "degraded") else (0.82 if disagree else 1.0)

        logger.debug(
            "hybrid f0={}Hz voiced={} p_acoustic={:.3f} p_neural={:.3f} p_combined={:.3f} disagree={} penalty={}",
            feats.f0_median_hz,
            feats.voiced_ratio,
            feats.p_female,
            p_neural,
            p_combined,
            disagree,
            agreement_penalty,
        )

        return _calibrate_attribute(
            p_combined,
            quality=quality,
            agreement_penalty=agreement_penalty,
        )


class Predictor:
    """Load model/weights once at startup and reuse across requests."""

    def __init__(self, backend: str | None = None) -> None:
        requested = (backend or os.getenv("PREDICTOR_BACKEND", "hybrid")).strip().lower()
        self.backend = requested
        self._estimator: GenderEstimator

        if requested == "acoustic":
            self._estimator = AcousticGenderEstimator()
        elif requested == "neural":
            self._estimator = NeuralGenderEstimator()
        elif requested == "hybrid":
            try:
                neural = NeuralGenderEstimator()
            except Exception as exc:
                logger.warning("Neural model load failed ({}); falling back to acoustic-only.", exc)
                neural = None
                self.backend = "hybrid-fallback-acoustic"
            self._estimator = HybridGenderEstimator(neural=neural)
        else:
            raise ValueError(f"Unsupported PREDICTOR_BACKEND: {requested!r}")

        self._language_estimator: WhisperLanguageEstimator | None = None
        if os.getenv("DISABLE_LANGUAGE_MODEL", "0") != "1":
            try:
                self._language_estimator = get_language_estimator()
            except Exception as exc:
                logger.warning("Language model load failed ({}); language will return unknown.", exc)
        self._lang_pool = ThreadPoolExecutor(max_workers=4) if self._language_estimator is not None else None

    def _predict_language_safe(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str,
        speech: np.ndarray | None,
    ) -> LanguageAttribute:
        if self._language_estimator is None:
            return LanguageAttribute()
        try:
            return self._language_estimator.predict_language(
                wave, sr, quality=quality, speech=speech
            )
        except Exception:
            logger.exception("Language inference failed; returning unknown while keeping gender.")
            return LanguageAttribute()

    def predict(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str = "good",
        speech: np.ndarray | None = None,
    ) -> dict[str, Attribute]:
        """Return attributes dict with 'gender' and 'language' populated ('age_bracket' unknown)."""
        if self._language_estimator is not None and self._lang_pool is not None:
            lang_future = self._lang_pool.submit(
                self._predict_language_safe, wave, sr, quality, speech
            )
            gender_attr = self._estimator.predict_gender(wave, sr, quality=quality, speech=speech)
            lang_attr = lang_future.result()
        else:
            gender_attr = self._estimator.predict_gender(wave, sr, quality=quality, speech=speech)
            lang_attr = LanguageAttribute()

        return {
            "gender": gender_attr,
            "age_bracket": Attribute(),
            "language": lang_attr,
        }
