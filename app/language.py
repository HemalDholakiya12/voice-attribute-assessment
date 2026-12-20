"""Spoken language identification using Whisper-tiny ONNX (pure NumPy + ONNX Runtime).

No PyTorch or transformers dependency is required. Loads and warms up at startup
and supports fully offline execution via Hugging Face cache (`HF_HUB_OFFLINE=1`).
"""
from __future__ import annotations

from functools import lru_cache
import json
import os

import numpy as np
from loguru import logger

from app.audio import extract_active_speech
from app.models import LanguageAttribute

DEFAULT_LANGUAGE_REPO = "onnx-community/whisper-tiny"
DEFAULT_ENCODER_FILE = "onnx/encoder_model.onnx"
DEFAULT_DECODER_FILE = "onnx/decoder_model_quantized.onnx"
WHISPER_SOT_TOKEN = 50258
MIN_LANGUAGE_CONFIDENCE = 0.42

# All 99 Whisper multilingual language codes -> full English display names
LANGUAGE_NAMES: dict[str, str] = {
    "af": "Afrikaans",
    "am": "Amharic",
    "ar": "Arabic",
    "as": "Assamese",
    "az": "Azerbaijani",
    "ba": "Bashkir",
    "be": "Belarusian",
    "bg": "Bulgarian",
    "bn": "Bengali",
    "bo": "Tibetan",
    "br": "Breton",
    "bs": "Bosnian",
    "ca": "Catalan",
    "cs": "Czech",
    "cy": "Welsh",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "et": "Estonian",
    "eu": "Basque",
    "fa": "Persian",
    "fi": "Finnish",
    "fo": "Faroese",
    "fr": "French",
    "gl": "Galician",
    "gu": "Gujarati",
    "ha": "Hausa",
    "haw": "Hawaiian",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "ht": "Haitian Creole",
    "hu": "Hungarian",
    "hy": "Armenian",
    "id": "Indonesian",
    "is": "Icelandic",
    "it": "Italian",
    "ja": "Japanese",
    "jw": "Javanese",
    "ka": "Georgian",
    "kk": "Kazakh",
    "km": "Khmer",
    "kn": "Kannada",
    "ko": "Korean",
    "la": "Latin",
    "lb": "Luxembourgish",
    "ln": "Lingala",
    "lo": "Lao",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "mg": "Malagasy",
    "mi": "Maori",
    "mk": "Macedonian",
    "ml": "Malayalam",
    "mn": "Mongolian",
    "mr": "Marathi",
    "ms": "Malay",
    "mt": "Maltese",
    "my": "Myanmar",
    "ne": "Nepali",
    "nl": "Dutch",
    "nn": "Nynorsk",
    "no": "Norwegian",
    "oc": "Occitan",
    "pa": "Punjabi",
    "pl": "Polish",
    "ps": "Pashto",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sa": "Sanskrit",
    "sd": "Sindhi",
    "si": "Sinhala",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sn": "Shona",
    "so": "Somali",
    "sq": "Albanian",
    "sr": "Serbian",
    "su": "Sundanese",
    "sv": "Swedish",
    "sw": "Swahili",
    "ta": "Tamil",
    "te": "Telugu",
    "tg": "Tajik",
    "th": "Thai",
    "tk": "Turkmen",
    "tl": "Tagalog",
    "tr": "Turkish",
    "tt": "Tatar",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "uz": "Uzbek",
    "vi": "Vietnamese",
    "yi": "Yiddish",
    "yo": "Yoruba",
    "zh": "Chinese",
}


def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray | float:
    min_log_hz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    mels = 3.0 * freq / 200.0
    if isinstance(freq, np.ndarray):
        mask = freq >= min_log_hz
        mels[mask] = min_log_mel + np.log(freq[mask] / min_log_hz) * logstep
    elif freq >= min_log_hz:
        mels = min_log_mel + np.log(freq / min_log_hz) * logstep
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    min_log_hz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freqs = 200.0 * mels / 3.0
    mask = mels >= min_log_mel
    freqs[mask] = min_log_hz * np.exp(logstep * (mels[mask] - min_log_mel))
    return freqs


def _build_whisper_mel_filterbank(sr: int = 16000, n_fft: int = 400, n_mels: int = 80) -> np.ndarray:
    all_freqs = np.linspace(0.0, sr / 2.0, 1 + n_fft // 2)
    m_pts = np.linspace(_hz_to_mel_slaney(0.0), _hz_to_mel_slaney(sr / 2.0), n_mels + 2)
    f_pts = _mel_to_hz_slaney(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    fb = np.maximum(0.0, np.minimum(-slopes[:, :-2] / f_diff[:-1], slopes[:, 2:] / f_diff[1:])).T
    fb *= 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])[:, None]
    return fb.astype(np.float64)


_WHISPER_MEL_FB = _build_whisper_mel_filterbank()
_WHISPER_HANN = np.hanning(401)[:-1].astype(np.float64)


def _whisper_log_mel(audio: np.ndarray) -> np.ndarray:
    """Compute Whisper (1, 80, 3000) log-Mel spectrogram in pure NumPy without BLAS zero-block warnings."""
    wav = np.asarray(audio, dtype=np.float64)
    if wav.size > 480000:
        wav = wav[:480000]

    n_frames = min(3000, max(1, (wav.size // 160) + 2))
    padded_len = (n_frames - 1) * 160 + 400
    seg = np.pad(wav, (200, max(0, padded_len - 200 - wav.size)), mode="constant")[:padded_len]
    frames = np.lib.stride_tricks.sliding_window_view(seg, 400)[::160][:n_frames]
    mags = np.square(np.abs(np.fft.rfft(frames * _WHISPER_HANN, axis=1)))
    mel_active = np.einsum("mf,tf->mt", _WHISPER_MEL_FB, mags)

    log_spec = np.full((80, 3000), -10.0, dtype=np.float64)
    log_spec[:, :n_frames] = np.log10(np.maximum(mel_active, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0)[None, :, :].astype(np.float32)


class WhisperLanguageEstimator:
    """Single-step Whisper-tiny ONNX encoder + decoder language detector."""

    def __init__(
        self,
        repo_id: str | None = None,
        encoder_file: str | None = None,
        decoder_file: str | None = None,
    ) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        self.repo_id = repo_id or os.getenv("LANGUAGE_MODEL_REPO", DEFAULT_LANGUAGE_REPO)
        self.encoder_file = encoder_file or os.getenv("LANGUAGE_ENCODER_FILE", DEFAULT_ENCODER_FILE)
        self.decoder_file = decoder_file or os.getenv("LANGUAGE_DECODER_FILE", DEFAULT_DECODER_FILE)

        tok_path = hf_hub_download(repo_id=self.repo_id, filename="tokenizer_config.json")
        enc_path = hf_hub_download(repo_id=self.repo_id, filename=self.encoder_file)
        dec_path = hf_hub_download(repo_id=self.repo_id, filename=self.decoder_file)

        with open(tok_path, "r", encoding="utf-8") as fh:
            tok_cfg = json.load(fh)

        added = tok_cfg.get("added_tokens_decoder", {})
        lang_entries = sorted(
            (int(k), str(v["content"])[2:-2])
            for k, v in added.items()
            if 50259 <= int(k) <= 50357
            and str(v.get("content", "")).startswith("<|")
            and str(v.get("content", "")).endswith("|>")
        )
        if not lang_entries:
            raise RuntimeError("No Whisper language tokens found in tokenizer_config.json")

        self.lang_token_ids = [tok_id for tok_id, _ in lang_entries]
        self.lang_codes = [code for _, code in lang_entries]

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cpu_count = os.cpu_count() or 2
        opts.intra_op_num_threads = min(3, cpu_count)
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        self.encoder = ort.InferenceSession(enc_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.decoder = ort.InferenceSession(dec_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self._sot_ids = np.array([[WHISPER_SOT_TOKEN]], dtype=np.int64)

        # Warm up encoder & decoder once at startup
        dummy_mel = np.zeros((1, 80, 3000), dtype=np.float32)
        enc_out = self.encoder.run(None, {"input_features": dummy_mel})[0]
        self.decoder.run(None, {"input_ids": self._sot_ids, "encoder_hidden_states": enc_out})
        logger.info(
            "Loaded ONNX Whisper language model repo={} enc={} dec={} langs={}",
            self.repo_id,
            self.encoder_file,
            self.decoder_file,
            len(self.lang_codes),
        )

    def predict_language(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str,
        speech: np.ndarray | None = None,
    ) -> LanguageAttribute:
        if quality == "insufficient":
            return LanguageAttribute()

        active = speech if speech is not None else extract_active_speech(wave, sr, max_seconds=5.0)
        if active.size < int(0.4 * sr):
            return LanguageAttribute()

        mel = _whisper_log_mel(active)
        enc_out = self.encoder.run(None, {"input_features": mel})[0]
        logits = self.decoder.run(
            None,
            {"input_ids": self._sot_ids, "encoder_hidden_states": enc_out},
        )[0][0, -1, self.lang_token_ids]

        scaled = logits.astype(np.float64)
        shifted = scaled - np.max(scaled)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps)

        best_idx = int(np.argmax(probs))
        code = self.lang_codes[best_idx]
        raw_conf = float(probs[best_idx])

        # Dampen confidence on degraded audio so noisy uncertain guesses abstain cleanly
        quality_scale = 0.85 if quality == "degraded" else 1.0
        conf = round(float(np.clip(raw_conf * quality_scale, 0.0, 0.99)), 4)

        if conf < MIN_LANGUAGE_CONFIDENCE:
            return LanguageAttribute(prediction="unknown", name="unknown", confidence=conf)

        full_name = LANGUAGE_NAMES.get(code, code.upper())
        return LanguageAttribute(prediction=code, name=full_name, confidence=conf)


@lru_cache(maxsize=1)
def get_language_estimator() -> WhisperLanguageEstimator:
    return WhisperLanguageEstimator()

