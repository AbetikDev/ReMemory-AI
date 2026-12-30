"""CLI Benchmark Runner: SIFT vs DISK + LightGlue (TZ Section 16.2 & Appendix Б).

Evaluates precision, recall (IoU >= 0.70), false positives on extraneous fragments,
and median inference time across mosaic and facade modes, printing a ready-to-paste
Markdown table for the Acceptance Protocol (Appendix Б).

Usage:
    .venv/bin/python -m scripts.benchmark
    .venv/bin/python -m scripts.benchmark --methods sift disk_lightglue --json-out bench.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from samples.generate_samples import (
    cut_fragment_on_matte_bg,
    generate_facade_reference,
    generate_mosaic_reference,
)
from vision.geometry import compute_mask_iou
from vision.matcher import is_disk_lightglue_available, match_fragment_to_reference
from vision.preprocess import decode_and_normalize_image, extract_fragment_mask


def _build_cases() -> dict[str, dict[str, Any]]:
    """Build positive (rotated) + extraneous benchmark pairs for mosaic and building modes."""
    real_dir = Path(__file__).resolve().parent.parent / "samples" / "real_assets"
    if (real_dir / "mosaic_sunbird_ref.jpg").exists():
        m_pre = decode_and_normalize_image((real_dir / "mosaic_sunbird_ref.jpg").read_bytes())
    else:
        ok, buf = cv2.imencode(".png", generate_mosaic_reference(1200, 800))
        assert ok
        m_pre = decode_and_normalize_image(buf.tobytes())

    if (real_dir / "facade_reference.jpg").exists():
        f_pre = decode_and_normalize_image((real_dir / "facade_reference.jpg").read_bytes())
    else:
        ok, buf = cv2.imencode(".png", generate_facade_reference(1200, 800))
        assert ok
        f_pre = decode_and_normalize_image(buf.tobytes())

    mw, mh = m_pre.width, m_pre.height
    fw, fh = f_pre.width, f_pre.height

    mosaic_positives = []
    for idx, (ang, cx, cy) in enumerate(
        [(0, 0.35, 0.42), (45, 0.72, 0.32), (90, 0.22, 0.62), (180, 0.76, 0.70)]
    ):
        bgr, H_gt = cut_fragment_on_matte_bg(
            m_pre.full_bgr, (int(mw * cx), int(mh * cy)), (160, 140), angle_deg=float(ang), seed=300 + idx
        )
        mosaic_positives.append((f"mosaic_rot{ang}", bgr, H_gt))

    # Extraneous shards for mosaic: cut from facade (unrelated artwork)
    mosaic_extraneous = []
    for idx, cx in enumerate([0.25, 0.50, 0.75]):
        bgr, _ = cut_fragment_on_matte_bg(
            f_pre.full_bgr, (int(fw * cx), int(fh * 0.55)), (140, 140), angle_deg=15.0 * idx, seed=400 + idx
        )
        mosaic_extraneous.append((f"mosaic_ext{idx+1}", bgr))

    # Facade positives + extraneous
    plane_full = [[int(fw * 0.02), int(fh * 0.10)], [int(fw * 0.98), int(fh * 0.10)], [int(fw * 0.98), int(fh * 0.94)], [int(fw * 0.02), int(fh * 0.94)]]
    facade_positives = []
    for idx, (ang, cx, cy) in enumerate(
        [(0, 0.50, 0.55), (15, 0.25, 0.55), (-20, 0.75, 0.45), (90, 0.50, 0.32)]
    ):
        bgr, H_gt = cut_fragment_on_matte_bg(
            f_pre.full_bgr, (int(fw * cx), int(fh * cy)), (140, 140), angle_deg=float(ang), seed=500 + idx
        )
        facade_positives.append((f"facade_rot{ang}", bgr, H_gt))

    facade_extraneous = []
    for idx, cx in enumerate([0.25, 0.55, 0.80]):
        bgr, _ = cut_fragment_on_matte_bg(
            m_pre.full_bgr, (int(mw * cx), int(mh * 0.50)), (150, 140), angle_deg=20.0 * idx, seed=600 + idx
        )
        facade_extraneous.append((f"facade_ext{idx+1}", bgr))

    return {
        "mosaic": {
            "ref": m_pre,
            "plane": None,
            "positives": mosaic_positives,
            "extraneous": mosaic_extraneous,
        },
        "building": {
            "ref": f_pre,
            "plane": plane_full,
            "positives": facade_positives,
            "extraneous": facade_extraneous,
        },
    }


def evaluate_method(method: str, cases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Run all benchmark cases for one CV method and compute Appendix Б metrics."""
    if method == "disk_lightglue" and not is_disk_lightglue_available():
        return {"method": method, "available": False, "modes": {}}

    out: dict[str, Any] = {"method": method, "available": True, "modes": {}}
    for mode_name, cfg in cases.items():
        ref = cfg["ref"]
        plane = cfg["plane"]

        correct = 0
        proposed_pos = 0
        false_pos = 0
        times_ms: list[int] = []

        for label, frag_bgr, H_gt in cfg["positives"]:
            mask_res = extract_fragment_mask(frag_bgr)
            res = match_fragment_to_reference(
                frag_bgr,
                mask_res.mask,
                1.0,
                1.0,
                ref.work_bgr,
                ref.width,
                ref.height,
                ref.scale_x,
                ref.scale_y,
                method=method,
                plane_polygon_full=plane,
            )
            times_ms.append(res.elapsed_ms)
            print(
                f"  {method} {mode_name} {label}: {res.status}, {res.elapsed_ms / 1000:.1f} s",
                file=sys.stderr,
                flush=True,
            )
            if res.status == "proposed" and res.H is not None:
                proposed_pos += 1
                w_pred = cv2.warpPerspective(
                    mask_res.mask, np.asarray(res.H), (ref.width, ref.height), flags=cv2.INTER_NEAREST
                )
                w_gt = cv2.warpPerspective(
                    mask_res.mask, H_gt, (ref.width, ref.height), flags=cv2.INTER_NEAREST
                )
                if compute_mask_iou(w_pred, w_gt) >= 0.70:
                    correct += 1

        for label, frag_bgr in cfg["extraneous"]:
            mask_res = extract_fragment_mask(frag_bgr)
            res = match_fragment_to_reference(
                frag_bgr,
                mask_res.mask,
                1.0,
                1.0,
                ref.work_bgr,
                ref.width,
                ref.height,
                ref.scale_x,
                ref.scale_y,
                method=method,
                plane_polygon_full=plane,
            )
            times_ms.append(res.elapsed_ms)
            print(
                f"  {method} {mode_name} {label}: {res.status}, {res.elapsed_ms / 1000:.1f} s",
                file=sys.stderr,
                flush=True,
            )
            if res.status == "proposed":
                false_pos += 1

        total_pos = len(cfg["positives"])
        total_ext = len(cfg["extraneous"])
        total_issued = proposed_pos + false_pos
        precision = (100.0 * correct / total_issued) if total_issued > 0 else None
        recall = 100.0 * correct / max(total_pos, 1)
        median_s = round(statistics.median(times_ms) / 1000.0, 3) if times_ms else 0.0

        out["modes"][mode_name] = {
            "correct": correct,
            "issued": total_issued,
            "positives": total_pos,
            "false_positives": false_pos,
            "extraneous": total_ext,
            "precision_percent": round(precision, 1) if precision is not None else None,
            "recall_percent": round(recall, 1),
            "median_s": median_s,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="ReMemory AI CV Benchmark (Appendix Б)")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["sift", "disk_lightglue"],
        choices=["sift", "disk_lightglue"],
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    cases = _build_cases()
    report = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "results": [evaluate_method(m, cases) for m in args.methods],
    }

    print(f"# ReMemory AI Benchmark ({report['platform']}, Python {report['python']})\n")
    for res in report["results"]:
        print(f"## Method: `{res['method']}`")
        if not res["available"]:
            print("- Status: Not installed locally (see `python -m scripts.weights`).\n")
            continue
        print("| Режим | Точність (прав./видані) | Повнота (прав./позитивні) | Хибні / сторонні | Медіана, с |")
        print("| :--- | :---: | :---: | :---: | :---: |")
        for mode_name, m in res["modes"].items():
            label = "Мозаїки" if mode_name == "mosaic" else "Будівлі"
            prec = f"{m['precision_percent']}% ({m['correct']}/{m['issued']})" if m["precision_percent"] is not None else "немає даних"
            rec = f"{m['recall_percent']}% ({m['correct']}/{m['positives']})"
            fp = f"{m['false_positives']}/{m['extraneous']}"
            print(f"| **{label}** | {prec} | {rec} | {fp} | {m['median_s']} |")
        print()

    if args.json_out:
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
