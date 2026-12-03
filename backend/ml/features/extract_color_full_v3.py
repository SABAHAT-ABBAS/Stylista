"""Stage 2B/2C: Resumable Multi-Worker `rembg_u2netp` Foreground Colour Extraction (`color_full_v3`).

Reads unique required item IDs from:
    backend/ml/datasets/derived_v3/required_image_ids.csv

Writes versioned outputs strictly under:
    backend/ml/features/color_full_v3/
      - color_features.csv          (31 legacy color_full_v2 columns + 6 explicit provenance columns)
      - fallback_items.csv          (items where foreground segmentation failed and raw fallback was used)
      - failed_items.csv            (items with hard I/O or extraction errors)
      - processing_manifest.json    (atomically updated checkpoint manifest)
      - processing_summary.json     (cumulative run & audit metrics)

Strictly read-only with respect to color_full_v2, clip_full_v1, derived_v2, and all models.
Never silently treats raw fallback colours as successful foreground extraction.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import io
import json
import os
import sys
import tempfile
import time
from collections import Counter
from ctypes import wintypes
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))

from preprocessing.extract_colors import (
    MAX_IMAGE_SIZE,
    extract_dominant_colors,
    extract_dominant_colors_from_rgba,
)

REQUIRED_IDS_CSV = ML_DIR / "datasets" / "derived_v3" / "required_image_ids.csv"
IMAGES_DIR = ML_DIR / "datasets" / "required_images"
OUTPUT_DIR = ML_DIR / "features" / "color_full_v3"

COLOR_COLUMNS = (
    ["item_id"]
    + [
        f"color_{idx}_{field}"
        for idx in range(1, 6)
        for field in ("name", "hex", "percentage", "hue", "saturation", "value")
    ]
    + [
        "color_source",
        "foreground_segmented",
        "fg_ratio",
        "near_white_flag",
        "fallback_reason",
        "extraction_ms",
    ]
)

CONTAMINATION_SAT_MAX = 15.0
CONTAMINATION_VAL_MIN = 85.0


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_memory_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) accurately on 64-bit Windows."""
    try:
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        ok = psapi.GetProcessMemoryInfo(
            k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        if ok:
            return (
                round(counters.WorkingSetSize / (1024 * 1024), 2),
                round(counters.PeakWorkingSetSize / (1024 * 1024), 2),
            )
    except Exception:
        pass
    return (-1.0, -1.0)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# --- Worker globals ---
_WORKER_SESSION = None
_WORKER_PID = -1


def _init_worker(threads_per_worker: int) -> None:
    global _WORKER_SESSION, _WORKER_PID
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads_per_worker)
    os.environ["MKL_NUM_THREADS"] = str(threads_per_worker)

    import onnxruntime as ort
    from rembg import new_session

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = threads_per_worker
    sess_opts.inter_op_num_threads = 1
    _WORKER_SESSION = new_session("u2netp", sess_opts=sess_opts)
    _WORKER_PID = os.getpid()


def _extract_single_item(task: tuple[str, str]) -> dict[str, Any]:
    """Process one image with rembg_u2netp; return row dict + explicit status + worker mem."""
    from rembg import remove

    item_id, image_path_str = task
    image_path = Path(image_path_str)
    t0 = time.perf_counter()

    if not image_path.is_file():
        _, peak_mb = get_process_memory_mb()
        return {
            "status": "hard_failure",
            "item_id": item_id,
            "error": f"missing_image_file:{image_path.name}",
            "worker_pid": _WORKER_PID,
            "worker_peak_rss_mb": peak_mb,
        }

    colors: list[dict[str, Any]] | None = None
    color_source = "rembg_u2netp"
    foreground_segmented = True
    fg_ratio = 0.0
    fallback_reason = ""

    try:
        with Image.open(image_path) as source_img:
            isolated_img = remove(
                source_img,
                session=_WORKER_SESSION,
                post_process_mask=True,
            )
        try:
            resized = isolated_img.convert("RGBA")
            try:
                resized.thumbnail(MAX_IMAGE_SIZE)
                alpha = np.asarray(resized, dtype=np.uint8)[:, :, 3]
                fg_ratio = float((alpha >= 128).mean()) if alpha.size > 0 else 0.0
            finally:
                resized.close()
            colors = extract_dominant_colors_from_rgba(isolated_img, number_of_colors=5)
        finally:
            isolated_img.close()
    except Exception as seg_exc:
        # Explicitly mark as raw_fallback_on_failure; NEVER pretend foreground succeeded!
        color_source = "raw_fallback_on_failure"
        foreground_segmented = False
        fg_ratio = 0.0
        fallback_reason = f"{type(seg_exc).__name__}: {seg_exc}"
        try:
            colors = extract_dominant_colors(str(image_path), number_of_colors=5)
        except Exception as raw_exc:
            _, peak_mb = get_process_memory_mb()
            return {
                "status": "hard_failure",
                "item_id": item_id,
                "error": f"seg_err={fallback_reason} | raw_err={type(raw_exc).__name__}: {raw_exc}",
                "worker_pid": _WORKER_PID,
                "worker_peak_rss_mb": peak_mb,
            }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if colors is None or len(colors) != 5:
        _, peak_mb = get_process_memory_mb()
        return {
            "status": "hard_failure",
            "item_id": item_id,
            "error": f"expected_5_colors_got_{0 if colors is None else len(colors)}",
            "worker_pid": _WORKER_PID,
            "worker_peak_rss_mb": peak_mb,
        }

    row: dict[str, Any] = {"item_id": item_id}
    for idx, c in enumerate(colors, start=1):
        hsv = c["hsv"]
        row[f"color_{idx}_name"] = c["name"]
        row[f"color_{idx}_hex"] = c["hex"]
        row[f"color_{idx}_percentage"] = round(float(c["percentage"]), 4)
        row[f"color_{idx}_hue"] = float(hsv["hue"])
        row[f"color_{idx}_saturation"] = float(hsv["saturation"])
        row[f"color_{idx}_value"] = float(hsv["value"])

    c1_hsv = colors[0]["hsv"]
    near_white = (
        float(c1_hsv["saturation"]) < CONTAMINATION_SAT_MAX
        and float(c1_hsv["value"]) > CONTAMINATION_VAL_MIN
    )
    row["color_source"] = color_source
    row["foreground_segmented"] = "true" if foreground_segmented else "false"
    row["fg_ratio"] = round(fg_ratio, 4)
    row["near_white_flag"] = "true" if near_white else "false"
    row["fallback_reason"] = fallback_reason
    row["extraction_ms"] = elapsed_ms

    _, peak_mb = get_process_memory_mb()
    return {
        "status": "ok" if foreground_segmented else "raw_fallback",
        "item_id": item_id,
        "row": row,
        "fallback_reason": fallback_reason,
        "worker_pid": _WORKER_PID,
        "worker_peak_rss_mb": peak_mb,
    }


def load_existing_completed_ids(csv_path: Path) -> tuple[set[str], int, dict[str, int]]:
    """Load already-extracted item IDs from color_features.csv and audit for duplicates."""
    completed: set[str] = set()
    duplicates = 0
    source_counts: Counter = Counter()
    if not csv_path.is_file():
        return completed, duplicates, {}

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            iid = row.get("item_id", "").strip()
            if not iid:
                continue
            if iid in completed:
                duplicates += 1
                continue
            completed.add(iid)
            source_counts[row.get("color_source", "unknown")] += 1
    return completed, duplicates, dict(source_counts)


def audit_output_csv(
    csv_path: Path,
    target_ids: list[str],
    all_required_ids: list[str],
) -> dict[str, Any]:
    """Full disk audit of color_features.csv for completeness, duplicates, and source stats."""
    rows_seen = 0
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    source_counts: Counter = Counter()
    fg_true = 0
    fg_false = 0
    near_white_true = 0
    fg_ratios: list[float] = []
    extract_ms: list[float] = []

    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                rows_seen += 1
                iid = row["item_id"]
                if iid in seen_ids:
                    duplicate_ids.append(iid)
                else:
                    seen_ids.add(iid)
                src = row["color_source"]
                source_counts[src] += 1
                if row["foreground_segmented"] == "true":
                    fg_true += 1
                    fg_ratios.append(float(row["fg_ratio"]))
                else:
                    fg_false += 1
                if row["near_white_flag"] == "true":
                    near_white_true += 1
                extract_ms.append(float(row["extraction_ms"]))

    target_set = set(target_ids)
    missing_from_target = sorted(target_set - seen_ids)
    remaining_required_total = len(set(all_required_ids) - seen_ids)

    return {
        "total_rows_on_disk": rows_seen,
        "unique_item_ids_on_disk": len(seen_ids),
        "duplicate_item_count": len(duplicate_ids),
        "target_scope_count": len(target_ids),
        "missing_from_target_scope_count": len(missing_from_target),
        "missing_from_target_sample": missing_from_target[:10],
        "total_required_derived_v3_count": len(all_required_ids),
        "remaining_required_for_stage_2c": remaining_required_total,
        "source_breakdown": dict(source_counts),
        "foreground_segmented_success_count": fg_true,
        "foreground_segmented_success_rate": (
            round(fg_true / max(len(seen_ids), 1), 6)
        ),
        "raw_fallback_count": fg_false,
        "raw_fallback_rate": round(fg_false / max(len(seen_ids), 1), 6),
        "near_white_flag_count": near_white_true,
        "near_white_flag_rate": round(near_white_true / max(len(seen_ids), 1), 6),
        "mean_fg_ratio_on_segmented": (
            round(float(np.mean(fg_ratios)), 4) if fg_ratios else 0.0
        ),
        "per_item_extraction_ms": (
            {
                "mean": round(float(np.mean(extract_ms)), 2),
                "median": round(float(np.median(extract_ms)), 2),
                "p95": round(float(np.percentile(extract_ms, 95)), 2),
            }
            if extract_ms
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable U2NetP color_full_v3 extractor")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap target scope to the first N required item IDs (e.g., 5000 for Stage 2B pilot).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel worker processes (default: 4).",
    )
    parser.add_argument(
        "--threads-per-worker",
        type=int,
        default=2,
        help="ONNX Runtime intra-op threads per worker (default: 2).",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100,
        help="Flush CSV and update atomic manifest every N items (default: 100).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Versioned output directory.",
    )
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "color_features.csv"
    fallback_csv_path = out_dir / "fallback_items.csv"
    failed_csv_path = out_dir / "failed_items.csv"
    manifest_path = out_dir / "processing_manifest.json"
    summary_path = out_dir / "processing_summary.json"

    # Load required IDs from derived_v3
    with REQUIRED_IDS_CSV.open("r", encoding="utf-8", newline="") as fh:
        all_required_rows = list(csv.DictReader(fh))
    all_required_ids = [r["item_id"] for r in all_required_rows]
    target_rows = all_required_rows[: args.limit] if args.limit is not None else all_required_rows
    target_ids = [r["item_id"] for r in target_rows]

    # Resume state
    completed_ids, existing_dups, existing_sources = load_existing_completed_ids(csv_path)
    assert existing_dups == 0, f"Existing CSV already has {existing_dups} duplicate IDs!"

    pending_tasks = [
        (r["item_id"], str(IMAGES_DIR / f"{r['item_id']}.jpg"))
        for r in target_rows
        if r["item_id"] not in completed_ids
    ]

    run_mode = f"pilot_{args.limit}" if args.limit is not None else "full"
    print(
        f"[color_full_v3 | mode={run_mode}] target={len(target_ids)} | "
        f"already_completed={len(completed_ids & set(target_ids))} | "
        f"pending_this_run={len(pending_tasks)} | workers={args.workers}",
        flush=True,
    )

    # Ensure headers exist if starting fresh
    if not csv_path.is_file():
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            csv.DictWriter(fh, fieldnames=COLOR_COLUMNS).writeheader()
    if not fallback_csv_path.is_file():
        with fallback_csv_path.open("w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerow(["item_id", "fallback_reason"])
    if not failed_csv_path.is_file():
        with failed_csv_path.open("w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerow(["item_id", "error"])

    run_t0 = time.perf_counter()
    processed_this_run = 0
    fg_success_this_run = 0
    raw_fallback_this_run = 0
    hard_failure_this_run = 0
    checkpoints_written = 0
    worker_peaks: dict[int, float] = {}

    if pending_tasks:
        row_buffer: list[dict[str, Any]] = []
        fb_buffer: list[tuple[str, str]] = []
        fail_buffer: list[tuple[str, str]] = []

        def _flush_checkpoint() -> None:
            nonlocal checkpoints_written
            if row_buffer:
                with csv_path.open("a", encoding="utf-8", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=COLOR_COLUMNS)
                    writer.writerows(row_buffer)
                    fh.flush()
                    os.fsync(fh.fileno())
                row_buffer.clear()
            if fb_buffer:
                with fallback_csv_path.open("a", encoding="utf-8", newline="") as fh:
                    writer = csv.writer(fh)
                    writer.writerows(fb_buffer)
                    fh.flush()
                    os.fsync(fh.fileno())
                fb_buffer.clear()
            if fail_buffer:
                with failed_csv_path.open("a", encoding="utf-8", newline="") as fh:
                    writer = csv.writer(fh)
                    writer.writerows(fail_buffer)
                    fh.flush()
                    os.fsync(fh.fileno())
                fail_buffer.clear()

            checkpoints_written += 1
            _, main_peak = get_process_memory_mb()
            elapsed = time.perf_counter() - run_t0
            manifest = {
                "version": "color_full_v3",
                "extraction_model": "rembg_u2netp",
                "run_mode": run_mode,
                "target_limit": args.limit,
                "workers": args.workers,
                "threads_per_worker": args.threads_per_worker,
                "checkpoint_interval": args.checkpoint_interval,
                "checkpoints_written_this_run": checkpoints_written,
                "processed_this_run": processed_this_run,
                "foreground_success_this_run": fg_success_this_run,
                "raw_fallback_this_run": raw_fallback_this_run,
                "hard_failure_this_run": hard_failure_this_run,
                "total_completed_records": len(completed_ids),
                "remaining_in_target_scope": max(len(target_ids) - len(completed_ids & set(target_ids)), 0),
                "remaining_in_full_derived_v3": max(len(all_required_ids) - len(completed_ids), 0),
                "elapsed_seconds_this_run": round(elapsed, 2),
                "throughput_images_per_sec": round(processed_this_run / max(elapsed, 1e-6), 3),
                "memory_mb": {
                    "main_peak_rss_mb": main_peak,
                    "max_worker_peak_rss_mb": round(max(worker_peaks.values()), 2) if worker_peaks else 0.0,
                    "sum_workers_peak_rss_mb": round(sum(worker_peaks.values()), 2) if worker_peaks else 0.0,
                    "combined_peak_rss_mb": round(main_peak + sum(worker_peaks.values()), 2),
                },
            }
            atomic_write_json(manifest_path, manifest)

        def _handle_result(res: dict[str, Any]) -> None:
            nonlocal processed_this_run, fg_success_this_run, raw_fallback_this_run, hard_failure_this_run
            iid = res["item_id"]
            wpid = res["worker_pid"]
            wpeak = res["worker_peak_rss_mb"]
            if wpeak > worker_peaks.get(wpid, 0.0):
                worker_peaks[wpid] = wpeak

            # Duplicate prevention guard
            if iid in completed_ids:
                return

            processed_this_run += 1
            if res["status"] == "hard_failure":
                hard_failure_this_run += 1
                fail_buffer.append((iid, res["error"]))
            else:
                completed_ids.add(iid)
                row_buffer.append(res["row"])
                if res["status"] == "ok":
                    fg_success_this_run += 1
                else:
                    raw_fallback_this_run += 1
                    fb_buffer.append((iid, res["fallback_reason"]))

            if processed_this_run % args.checkpoint_interval == 0:
                _flush_checkpoint()
                if processed_this_run % 500 == 0 or processed_this_run == len(pending_tasks):
                    el = time.perf_counter() - run_t0
                    rate = processed_this_run / max(el, 1e-6)
                    print(
                        f"  [{run_mode}] +{processed_this_run}/{len(pending_tasks)} "
                        f"(total={len(completed_ids)}) | fg_ok={fg_success_this_run} "
                        f"| fb={raw_fallback_this_run} | fail={hard_failure_this_run} "
                        f"| {rate:.2f} img/s | elapsed={el:.1f}s",
                        flush=True,
                    )

        if args.workers <= 1:
            _init_worker(args.threads_per_worker)
            for task in pending_tasks:
                _handle_result(_extract_single_item(task))
        else:
            with Pool(
                processes=args.workers,
                initializer=_init_worker,
                initargs=(args.threads_per_worker,),
            ) as pool:
                for res in pool.imap_unordered(_extract_single_item, pending_tasks, chunksize=4):
                    _handle_result(res)

        # Final flush for remaining < checkpoint_interval records
        if row_buffer or fb_buffer or fail_buffer or checkpoints_written == 0:
            _flush_checkpoint()

    elapsed_total = round(time.perf_counter() - run_t0, 2)
    _, main_peak = get_process_memory_mb()
    disk_audit = audit_output_csv(csv_path, target_ids, all_required_ids)

    # Project remaining Stage 2C runtime from measured throughput
    measured_rate = processed_this_run / max(elapsed_total, 1e-6) if processed_this_run > 0 else 0.0
    remaining_2c = disk_audit["remaining_required_for_stage_2c"]
    proj_2c_hours = (
        round((remaining_2c / measured_rate) / 3600.0, 2) if measured_rate > 0 else None
    )

    summary = {
        "version": "color_full_v3",
        "extraction_model": "rembg_u2netp",
        "post_process_mask": True,
        "run_mode": run_mode,
        "this_run_stats": {
            "workers": args.workers,
            "threads_per_worker": args.threads_per_worker,
            "checkpoint_interval": args.checkpoint_interval,
            "pending_at_start": len(pending_tasks),
            "processed_this_run": processed_this_run,
            "foreground_success_this_run": fg_success_this_run,
            "raw_fallback_this_run": raw_fallback_this_run,
            "hard_failure_this_run": hard_failure_this_run,
            "checkpoints_written_this_run": checkpoints_written,
            "elapsed_seconds": elapsed_total,
            "wall_throughput_images_per_sec": round(measured_rate, 3),
            "effective_wall_ms_per_image": (
                round(elapsed_total / processed_this_run * 1000.0, 2)
                if processed_this_run > 0
                else 0.0
            ),
            "memory_mb": {
                "main_peak_rss_mb": main_peak,
                "max_worker_peak_rss_mb": round(max(worker_peaks.values()), 2) if worker_peaks else 0.0,
                "sum_workers_peak_rss_mb": round(sum(worker_peaks.values()), 2) if worker_peaks else 0.0,
                "combined_peak_rss_mb": (
                    main_peak
                    if args.workers <= 1
                    else round(main_peak + sum(worker_peaks.values()), 2)
                ),
                "per_worker_peak_rss_mb": {str(k): v for k, v in sorted(worker_peaks.items())},
            },
            "projected_remaining_stage_2c_hours": proj_2c_hours,
        },
        "cumulative_disk_audit": disk_audit,
    }
    atomic_write_json(summary_path, summary)
    print(f"\nRun finished in {elapsed_total:.2f}s | Disk audit: {json.dumps(disk_audit, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
