"""Evaluation harness for the caller gender and language inference pipeline (hybrid backend).

Evaluates:
  - Default mode: samples/{male, female, noisy/male, noisy/female}
  - --multilingual: gender on samples/multilingual/<lang>/{male, female}
  - --language: language on 120 multilingual + 20 English (clean + noisy)
  - --noisy-language: language on noisy variants of all 120 multilingual clips
  - --all: all suites

Usage:
  python eval.py
  python eval.py --multilingual
  python eval.py --language
  python eval.py --noisy-language
  python eval.py --all --json
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

# Force hybrid backend and quiet info logs during batch evaluation
os.environ["PREDICTOR_BACKEND"] = "hybrid"
os.environ.setdefault("LOG_LEVEL", "WARNING")

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.audio import TARGET_SR, analyze_audio_metrics, load_audio  # noqa: E402
from app.main import app, predictor  # noqa: E402

AUDIO_EXTS = {".wav", ".mp3", ".webm", ".ogg", ".m4a", ".flac"}


@dataclass
class ClipResult:
    split: str
    condition: str  # "clean" | "noisy" | <lang>
    truth: str      # "male" | "female"
    filename: str
    prediction: str
    confidence: float
    audio_quality: str
    snr_db: float
    processing_ms: int

    @property
    def is_known(self) -> bool:
        return self.prediction != "unknown"

    @property
    def is_correct(self) -> bool:
        return self.prediction == self.truth


def _to_wav_bytes(wave_arr: np.ndarray, sr: int = TARGET_SR) -> bytes:
    pcm = np.clip(wave_arr * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _add_synthetic_noise(wave_arr: np.ndarray, rng: np.random.Generator, kind: str) -> np.ndarray:
    if kind == "white":
        noise = rng.normal(0.0, 1.0, size=wave_arr.shape).astype(np.float32)
        scale = 0.25
    else:
        white = rng.normal(0.0, 1.0, size=wave_arr.shape)
        freqs = np.fft.rfftfreq(wave_arr.size, d=1.0 / TARGET_SR)
        noise = np.fft.irfft(
            np.fft.rfft(white) / np.maximum(np.sqrt(freqs), 4.0),
            n=wave_arr.size,
        ).astype(np.float32)
        scale = 0.40
    noise /= float(np.sqrt(np.mean(noise ** 2))) + 1e-9
    speech_rms = float(np.sqrt(np.mean(wave_arr[np.abs(wave_arr) > np.percentile(np.abs(wave_arr), 65)] ** 2)) + 1e-9)
    return np.clip(wave_arr + noise * (speech_rms * scale), -1.0, 1.0).astype(np.float32)


def discover_standard_clips(samples_dir: Path) -> list[tuple[str, str, str, Path]]:
    groups = [
        ("clean/male", "clean", "male", samples_dir / "male"),
        ("clean/female", "clean", "female", samples_dir / "female"),
        ("noisy/male", "noisy", "male", samples_dir / "noisy" / "male"),
        ("noisy/female", "noisy", "female", samples_dir / "noisy" / "female"),
    ]
    items: list[tuple[str, str, str, Path]] = []
    for split, cond, truth, folder in groups:
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                items.append((split, cond, truth, p))
    return items


def discover_multilingual_clips(samples_dir: Path) -> list[tuple[str, str, str, Path]]:
    multi_dir = samples_dir / "multilingual"
    if not multi_dir.exists():
        return []
    items: list[tuple[str, str, str, Path]] = []
    for lang_dir in sorted(p for p in multi_dir.iterdir() if p.is_dir()):
        lang = lang_dir.name
        for truth in ("male", "female"):
            folder = lang_dir / truth
            if not folder.exists():
                continue
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                    items.append((f"{lang}/{truth}", lang, truth, p))
    return items


def discover_language_clips(samples_dir: Path) -> list[tuple[str, str, str, Path]]:
    """Return 120 multilingual clips + 20 English clips (10 clean + 10 noisy)."""
    items: list[tuple[str, str, str, Path]] = []
    for _, lang, _, p in discover_multilingual_clips(samples_dir):
        items.append((f"multi/{lang}", "clean", lang, p))

    en_clean_m = [p for p in sorted((samples_dir / "male").iterdir()) if p.is_file() and p.name.startswith(("male_", "cv_"))][:5]
    en_clean_f = [p for p in sorted((samples_dir / "female").iterdir()) if p.is_file() and p.name.startswith(("female_", "cv_"))][:5]
    en_noisy_m = [p for p in sorted((samples_dir / "noisy" / "male").iterdir()) if p.is_file() and p.name.startswith(("male_", "noisy_"))][:5]
    en_noisy_f = [p for p in sorted((samples_dir / "noisy" / "female").iterdir()) if p.is_file() and p.name.startswith(("female_", "noisy_"))][:5]

    for p in en_clean_m + en_clean_f:
        items.append(("en/clean", "clean", "en", p))
    for p in en_noisy_m + en_noisy_f:
        items.append(("en/noisy", "noisy", "en", p))
    return items


def discover_noisy_multilingual_clips(samples_dir: Path) -> list[tuple[str, str, str, Path]]:
    """Return all 120 multilingual clips tagged for in-memory noisy language evaluation."""
    return [(f"noisy/{lang}", "noisy", lang, p) for _, lang, _, p in discover_multilingual_clips(samples_dir)]


def summarize_group(name: str, rows: list[ClipResult]) -> dict:
    n = len(rows)
    if n == 0:
        return {"group": name, "n": 0}

    correct = sum(1 for r in rows if r.is_correct)
    unknown = sum(1 for r in rows if not r.is_known)
    wrong = n - correct - unknown
    known = n - unknown

    latencies = [r.processing_ms for r in rows]
    qual_counts = {
        q: sum(1 for r in rows if r.audio_quality == q)
        for q in ("good", "degraded", "insufficient")
    }

    return {
        "group": name,
        "n": n,
        "correct": correct,
        "wrong": wrong,
        "unknown": unknown,
        "coverage_pct": round(100.0 * known / n, 1),
        "selective_acc_pct": round(100.0 * correct / known, 1) if known else 0.0,
        "overall_acc_pct": round(100.0 * correct / n, 1),
        "quality": qual_counts,
        "mean_ms": round(float(np.mean(latencies)), 1),
        "p50_ms": round(float(np.percentile(latencies, 50)), 1),
        "p95_ms": round(float(np.percentile(latencies, 95)), 1),
        "max_ms": int(max(latencies)),
    }


def compute_calibration(rows: list[ClipResult], min_conf: float = 0.58) -> tuple[list[dict], float]:
    known_rows = [r for r in rows if r.is_known]
    if not known_rows:
        return [], 0.0

    bins = [(min_conf, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 1.01)]
    table: list[dict] = []
    ece = 0.0

    for lo, hi in bins:
        bucket = [r for r in known_rows if lo <= r.confidence < hi]
        if not bucket:
            table.append({
                "range": f"[{lo:.2f}, {min(hi, 1.0):.2f})",
                "count": 0,
                "avg_conf": None,
                "emp_acc": None,
                "gap": None,
            })
            continue
        avg_conf = float(np.mean([r.confidence for r in bucket]))
        emp_acc = float(np.mean([1.0 if r.is_correct else 0.0 for r in bucket]))
        gap = abs(emp_acc - avg_conf)
        ece += (len(bucket) / len(known_rows)) * gap
        table.append({
            "range": f"[{lo:.2f}, {min(hi, 1.0):.2f}{']' if hi > 1.0 else ')'}",
            "count": len(bucket),
            "avg_conf": round(avg_conf, 4),
            "emp_acc": round(emp_acc, 4),
            "gap": round(gap, 4),
        })

    return table, round(ece, 4)


def evaluate_clips(
    samples_dir: Path,
    clips: list[tuple[str, str, str, Path]],
    group_by: str = "standard",
) -> tuple[list[ClipResult], list[dict], list[dict], float]:
    if not predictor.backend.startswith("hybrid"):
        raise RuntimeError(f"Expected hybrid predictor backend, got {predictor.backend!r}")

    client = TestClient(app)
    results: list[ClipResult] = []
    is_lang = group_by in {"language", "noisy_language"}
    attr_key = "language" if is_lang else "gender"
    rng = np.random.default_rng(2026)

    for idx, (split, cond, truth, path) in enumerate(clips):
        raw = path.read_bytes()
        wave, sr = load_audio(raw)
        if group_by == "noisy_language":
            wave = _add_synthetic_noise(wave, rng, "pink" if idx % 2 == 0 else "white")
            raw = _to_wav_bytes(wave, sr)
        metrics = analyze_audio_metrics(wave, sr)

        t0 = time.perf_counter()
        res = client.post("/analyze", files={"audio": (path.name, raw, "application/octet-stream")})
        wall_ms = int((time.perf_counter() - t0) * 1000)
        res.raise_for_status()
        body = res.json()

        results.append(
            ClipResult(
                split=split,
                condition=cond,
                truth=truth,
                filename=str(path.relative_to(samples_dir)),
                prediction=body[attr_key]["prediction"],
                confidence=float(body[attr_key]["confidence"]),
                audio_quality=body["audio_quality"],
                snr_db=metrics.snr_db,
                processing_ms=int(body.get("processing_ms", wall_ms)),
            )
        )

    if group_by == "standard":
        summaries = [
            summarize_group("clean/male", [r for r in results if r.split == "clean/male"]),
            summarize_group("clean/female", [r for r in results if r.split == "clean/female"]),
            summarize_group("clean_all", [r for r in results if r.condition == "clean"]),
            summarize_group("noisy/male", [r for r in results if r.split == "noisy/male"]),
            summarize_group("noisy/female", [r for r in results if r.split == "noisy/female"]),
            summarize_group("noisy_all", [r for r in results if r.condition == "noisy"]),
            summarize_group("OVERALL", results),
        ]
    elif group_by == "language":
        langs = sorted({r.truth for r in results if r.truth != "en"})
        summaries = [summarize_group(f"multi/{lang}", [r for r in results if r.truth == lang]) for lang in langs]
        summaries.extend([
            summarize_group("en/clean", [r for r in results if r.split == "en/clean"]),
            summarize_group("en/noisy", [r for r in results if r.split == "en/noisy"]),
            summarize_group("en_all", [r for r in results if r.truth == "en"]),
            summarize_group("multi_all", [r for r in results if r.truth != "en"]),
            summarize_group("OVERALL", results),
        ])
    elif group_by == "noisy_language":
        langs = sorted({r.truth for r in results})
        summaries = [summarize_group(f"noisy/{lang}", [r for r in results if r.truth == lang]) for lang in langs]
        summaries.append(summarize_group("OVERALL", results))
    else:
        langs = sorted({r.condition for r in results})
        summaries = [summarize_group(lang, [r for r in results if r.condition == lang]) for lang in langs]
        summaries.extend([
            summarize_group("male_all", [r for r in results if r.truth == "male"]),
            summarize_group("female_all", [r for r in results if r.truth == "female"]),
            summarize_group("OVERALL", results),
        ])

    cal_table, ece = compute_calibration(results, min_conf=0.42 if is_lang else 0.58)
    return results, summaries, cal_table, ece


def print_report(
    title: str,
    results: list[ClipResult],
    summaries: list[dict],
    cal_table: list[dict],
    ece: float,
) -> None:
    print(f"\n=== {title} (backend={predictor.backend}, clips={len(results)}) ===\n")
    hdr = (
        f"{'Group':14s} | {'N':>3s} | {'OK':>3s} | {'Err':>3s} | {'Unk':>3s} | "
        f"{'Cov%':>5s} | {'SelAcc%':>7s} | {'AllAcc%':>7s} | "
        f"{'Good/Deg/Ins':12s} | {'Mean/P95 ms':11s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for s in summaries:
        if s["n"] == 0:
            continue
        q = s["quality"]
        q_str = f"{q['good']}/{q['degraded']}/{q['insufficient']}"
        lat_str = f"{s['mean_ms']:.0f}/{s['p95_ms']:.0f}"
        print(
            f"{s['group']:14s} | {s['n']:3d} | {s['correct']:3d} | {s['wrong']:3d} | {s['unknown']:3d} | "
            f"{s['coverage_pct']:5.1f} | {s['selective_acc_pct']:7.1f} | {s['overall_acc_pct']:7.1f} | "
            f"{q_str:12s} | {lat_str:>11s}"
        )

    print(f"\n=== Confidence Calibration (Predicted Clips Only, ECE={ece:.4f}) ===\n")
    print(f"{'Conf Bin':14s} | {'Count':>5s} | {'Avg Conf':>8s} | {'Emp Acc':>8s} | {'|Gap|':>7s}")
    print("-" * 54)
    for row in cal_table:
        avg_c = f"{row['avg_conf']:.4f}" if row["avg_conf"] is not None else "   —    "
        emp_a = f"{row['emp_acc']:.4f}" if row["emp_acc"] is not None else "   —    "
        gap = f"{row['gap']:.4f}" if row["gap"] is not None else "   —   "
        print(f"{row['range']:14s} | {row['count']:5d} | {avg_c:>8s} | {emp_a:>8s} | {gap:>7s}")

    errors = [r for r in results if not r.is_correct]
    print(f"\n=== Non-Hits (Errors & Abstentions: {len(errors)}/{len(results)}) ===")
    if not errors:
        print("None — 100% accuracy!")
    else:
        for r in errors:
            kind = "ABSTAIN" if not r.is_known else "WRONG  "
            print(
                f"  [{kind}] {r.filename:44s} | truth={r.truth:6s} pred={r.prediction:7s} "
                f"conf={r.confidence:.4f} quality={r.audio_quality:12s} snr={r.snr_db:4.1f}dB"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate hybrid gender and language recognition pipeline.")
    parser.add_argument("--samples-dir", type=Path, default=Path("samples"))
    parser.add_argument("--multilingual", action="store_true", help="Evaluate gender on samples/multilingual/.")
    parser.add_argument("--language", action="store_true", help="Evaluate language on 120 multilingual + 20 English clips.")
    parser.add_argument("--noisy-language", action="store_true", help="Evaluate language on noisy variants of 120 multilingual clips.")
    parser.add_argument("--all", action="store_true", help="Evaluate all gender and language suites.")
    parser.add_argument("--json", action="store_true", help="Output JSON report instead of text tables.")
    args = parser.parse_args()

    runs: list[tuple[str, str, list[tuple[str, str, str, Path]]]] = []
    if args.all or (not args.multilingual and not args.language and not args.noisy_language):
        runs.append(("Gender Recognition Evaluation", "standard", discover_standard_clips(args.samples_dir)))
    if args.all or args.multilingual:
        runs.append(("Multilingual Gender Recognition Evaluation", "multilingual", discover_multilingual_clips(args.samples_dir)))
    if args.all or args.language:
        runs.append(("Language Detection Evaluation", "language", discover_language_clips(args.samples_dir)))
    if args.all or args.noisy_language:
        runs.append(("Noisy Multilingual Language Detection Evaluation", "noisy_language", discover_noisy_multilingual_clips(args.samples_dir)))

    payload = {"backend": predictor.backend, "suites": []}
    for title, mode, clips in runs:
        results, summaries, cal_table, ece = evaluate_clips(args.samples_dir, clips, group_by=mode)
        if args.json:
            payload["suites"].append({
                "title": title,
                "summaries": summaries,
                "calibration": cal_table,
                "ece": ece,
                "clips": [asdict(r) for r in results],
            })
        else:
            print_report(title, results, summaries, cal_table, ece)

    if args.json:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
