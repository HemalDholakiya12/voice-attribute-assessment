"""Evaluation harness for the caller gender inference pipeline (hybrid backend).

Evaluates:
  - Default mode: samples/{male, female, noisy/male, noisy/female}
  - --multilingual: samples/multilingual/<lang>/{male, female}
  - --all: both suites

Usage:
  python eval.py
  python eval.py --multilingual
  python eval.py --all --json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

# Force hybrid backend and quiet info logs during batch evaluation
os.environ["PREDICTOR_BACKEND"] = "hybrid"
os.environ.setdefault("LOG_LEVEL", "WARNING")

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.audio import analyze_audio_metrics, load_audio  # noqa: E402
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
        return self.prediction in {"male", "female"}

    @property
    def is_correct(self) -> bool:
        return self.prediction == self.truth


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


def compute_calibration(rows: list[ClipResult]) -> tuple[list[dict], float]:
    known_rows = [r for r in rows if r.is_known]
    if not known_rows:
        return [], 0.0

    bins = [(0.58, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 1.01)]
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

    for split, cond, truth, path in clips:
        raw = path.read_bytes()
        wave, sr = load_audio(raw)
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
                prediction=body["gender"]["prediction"],
                confidence=float(body["gender"]["confidence"]),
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
    else:
        langs = sorted({r.condition for r in results})
        summaries = [summarize_group(lang, [r for r in results if r.condition == lang]) for lang in langs]
        summaries.extend([
            summarize_group("male_all", [r for r in results if r.truth == "male"]),
            summarize_group("female_all", [r for r in results if r.truth == "female"]),
            summarize_group("OVERALL", results),
        ])

    cal_table, ece = compute_calibration(results)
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
    parser = argparse.ArgumentParser(description="Evaluate hybrid gender recognition pipeline.")
    parser.add_argument("--samples-dir", type=Path, default=Path("samples"))
    parser.add_argument("--multilingual", action="store_true", help="Evaluate samples/multilingual/ instead of standard set.")
    parser.add_argument("--all", action="store_true", help="Evaluate both standard and multilingual sets.")
    parser.add_argument("--json", action="store_true", help="Output JSON report instead of text tables.")
    args = parser.parse_args()

    runs: list[tuple[str, str, list[tuple[str, str, str, Path]]]] = []
    if args.all or not args.multilingual:
        runs.append(("Gender Recognition Evaluation", "standard", discover_standard_clips(args.samples_dir)))
    if args.all or args.multilingual:
        runs.append(("Multilingual Gender Recognition Evaluation", "multilingual", discover_multilingual_clips(args.samples_dir)))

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
