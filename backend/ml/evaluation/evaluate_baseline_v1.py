"""Stage 0: Baseline v1 Evaluation Harness & 3-Way Item-Disjoint Split Check.

Read-only with respect to all existing models, datasets, and feature files.
Saves versioned evaluation outputs to backend/ml/evaluation/stage0_baseline_v1/.
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))

from inference.aggregation import aggregate_outfit_features
from inference.structural_validation import validate_outfit_structure

MODEL_DIR = ML_DIR / "models" / "STYLISTA_FINAL_MODEL"
DERIVED_V2 = ML_DIR / "datasets" / "derived_v2"
META_PATH = ML_DIR / "datasets" / "polyvore_item_metadata.json"
CLIP_DIR = ML_DIR / "features" / "clip_full_v1"
COLOR_V2_DIR = ML_DIR / "features" / "color_full_v2"
OUTPUT_DIR = ML_DIR / "evaluation" / "stage0_baseline_v1"


def compute_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_stats = []
    n = len(y_true)
    for idx in range(n_bins):
        lo, hi = float(bins[idx]), float(bins[idx + 1])
        mask = (y_prob >= lo) & (y_prob <= hi if idx == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_pred = float(y_prob[mask].mean())
            emp_rate = float(y_true[mask].mean())
            gap = abs(mean_pred - emp_rate)
            ece += (cnt / n) * gap
            mce = max(mce, gap)
            bin_stats.append({
                "bin": f"[{lo:.1f}, {hi:.1f}]",
                "count": cnt,
                "mean_predicted_prob": round(mean_pred, 6),
                "empirical_positive_rate": round(emp_rate, 6),
                "signed_gap": round(mean_pred - emp_rate, 6),
                "abs_gap": round(gap, 6),
            })
        else:
            bin_stats.append({
                "bin": f"[{lo:.1f}, {hi:.1f}]",
                "count": 0,
                "mean_predicted_prob": None,
                "empirical_positive_rate": None,
                "signed_gap": None,
                "abs_gap": None,
            })

    brier = float(brier_score_loss(y_true, y_prob)) if n > 0 else None
    ll = (
        float(log_loss(y_true, np.clip(y_prob, 1e-15, 1 - 1e-15), labels=[0, 1]))
        if n > 0
        else None
    )
    return {
        "brier_score": brier,
        "log_loss": ll,
        "ece_10bin": float(ece),
        "mce_10bin": float(mce),
        "bins": bin_stats,
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict:
    n = len(y_true)
    if n == 0:
        return {"count": 0}
    has_both = len(set(y_true.tolist())) == 2
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None
    result = {
        "count": n,
        "positives": int((y_true == 1).sum()),
        "negatives": int((y_true == 0).sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else None,
        "fpr": fpr,
        "predicted_positive_rate": float((y_pred == 1).mean()),
        "mean_probability": float(y_prob.mean()),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "calibration": compute_calibration(y_true, y_prob, n_bins=10),
    }
    return result


def demonstrate_three_way_item_disjoint_split(meta: dict) -> dict:
    """Demonstrate a strict 3-way item-disjoint split across train/valid/test."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    clean_outfits: list[tuple[str, list[str], list[str]]] = []
    noisy_count = 0
    for split in ("train", "valid", "test"):
        outfits = json.loads((DERIVED_V2 / f"{split}.json").read_text(encoding="utf-8"))
        for outfit in outfits:
            iids = [str(it["item_id"]) for it in outfit["items"]]
            cats = [meta.get(iid, {}).get("semantic_category", "unknown") for iid in iids]
            cat_counts = Counter(cats)
            if (
                cat_counts["bottoms"] > 1
                or cat_counts["tops"] > 1
                or cat_counts["shoes"] > 1
                or cat_counts["all-body"] > 1
            ):
                noisy_count += 1
                continue
            oid = f"{split}:{outfit['set_id']}"
            clean_outfits.append((oid, iids, cats))
            for iid in iids:
                if iid not in parent:
                    parent[iid] = iid
            for iid in iids[1:]:
                union(iids[0], iid)

    comp_to_outfits: dict[str, list[tuple[str, list[str], list[str]]]] = defaultdict(list)
    for rec in clean_outfits:
        if rec[1]:
            comp_to_outfits[find(rec[1][0])].append(rec)

    # Sort components descending by outfit count; deterministic tie-break by root ID
    ordered_comps = sorted(
        comp_to_outfits.items(),
        key=lambda kv: (-len(kv[1]), kv[0]),
    )
    total_clean = len(clean_outfits)
    target_valid = int(round(total_clean * 0.15))
    target_test = int(round(total_clean * 0.15))

    # Giant component goes strictly to train; remaining components deterministically
    # allocated round-robin/greedy to valid (15%), test (15%), and train (70%)
    # stratified by component size so valid and test match in component-size distribution.
    assigned: dict[str, list[tuple[str, list[str], list[str]]]] = {
        "train": [],
        "valid": [],
        "test": [],
    }
    comp_counts = {"train": 0, "valid": 0, "test": 0}

    giant_root, giant_outfits = ordered_comps[0]
    assigned["train"].extend(giant_outfits)
    comp_counts["train"] += 1

    # Distribute non-giant components deterministically in interleaved order
    non_giant = ordered_comps[1:]
    valid_n = 0
    test_n = 0
    for idx, (_root, outfits_in_comp) in enumerate(non_giant):
        k = len(outfits_in_comp)
        if valid_n + k <= target_valid and (valid_n <= test_n):
            assigned["valid"].extend(outfits_in_comp)
            comp_counts["valid"] += 1
            valid_n += k
        elif test_n + k <= target_test:
            assigned["test"].extend(outfits_in_comp)
            comp_counts["test"] += 1
            test_n += k
        else:
            assigned["train"].extend(outfits_in_comp)
            comp_counts["train"] += 1

    split_items = {
        sp: {iid for _, iids, _ in recs for iid in iids}
        for sp, recs in assigned.items()
    }
    split_combos = {
        sp: {tuple(sorted(iids)) for _, iids, _ in recs}
        for sp, recs in assigned.items()
    }

    overlaps = {
        "train_valid_items": len(split_items["train"] & split_items["valid"]),
        "train_test_items": len(split_items["train"] & split_items["test"]),
        "valid_test_items": len(split_items["valid"] & split_items["test"]),
        "train_valid_combos": len(split_combos["train"] & split_combos["valid"]),
        "train_test_combos": len(split_combos["train"] & split_combos["test"]),
        "valid_test_combos": len(split_combos["valid"] & split_combos["test"]),
    }

    # Degree stats per split to quantify popularity shift honestly
    global_deg = Counter(iid for _, iids, _ in clean_outfits for iid in iids)
    split_summary = {}
    for sp, recs in assigned.items():
        items = split_items[sp]
        degs = [global_deg[i] for i in items]
        split_summary[sp] = {
            "components": comp_counts[sp],
            "outfits": len(recs),
            "outfit_share_pct": round(100.0 * len(recs) / total_clean, 2),
            "unique_items": len(items),
            "mean_item_degree": round(float(np.mean(degs)), 3),
            "pct_degree_1_items": round(100.0 * sum(1 for d in degs if d == 1) / len(degs), 2),
        }

    return {
        "total_clean_outfits": total_clean,
        "excluded_noisy_multi_slot_outfits": noisy_count,
        "giant_component_outfits": len(giant_outfits),
        "giant_component_share_pct": round(100.0 * len(giant_outfits) / total_clean, 2),
        "splits": split_summary,
        "overlap_verification": overlaps,
        "all_three_splits_strictly_item_disjoint": (
            overlaps["train_valid_items"] == 0
            and overlaps["train_test_items"] == 0
            and overlaps["valid_test_items"] == 0
        ),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    saved_metrics = json.loads(
        (MODEL_DIR / "final_test_metrics.json").read_text(encoding="utf-8")
    )
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    # Load derived_v2 split item sets for item-overlap check
    split_items = {}
    ref_maps = {}
    for split in ("train", "valid", "test"):
        outfits = json.loads((DERIVED_V2 / f"{split}.json").read_text(encoding="utf-8"))
        rm = {}
        items_set = set()
        for o in outfits:
            oid = str(o["set_id"])
            for it in o["items"]:
                iid = str(it["item_id"])
                rm[f"{oid}_{it['index']}"] = iid
                items_set.add(iid)
        ref_maps[split] = rm
        split_items[split] = items_set

    seen_in_train_or_valid = split_items["train"] | split_items["valid"]

    # Load CLIP embeddings to compute clip_cosine_mean for test proxy hard negatives
    clip_ids = []
    with (CLIP_DIR / "clip_item_ids.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            clip_ids.append(str(r["item_id"]))
    clip_arr = np.load(CLIP_DIR / "clip_embeddings.npy", mmap_mode="r")
    clip_idx = {iid: i for i, iid in enumerate(clip_ids)}

    # Load test predictions
    with (MODEL_DIR / "final_test_predictions.csv").open("r", encoding="utf-8") as fh:
        pred_rows = list(csv.DictReader(fh))
    y_true = np.array([int(float(r["actual_label"])) for r in pred_rows], dtype=np.int32)
    y_pred = np.array([int(float(r["predicted_label"])) for r in pred_rows], dtype=np.int32)
    y_prob = np.array([float(r["compatibility_probability"]) for r in pred_rows], dtype=np.float64)

    # Parse derived_v2/compatibility_test.txt aligned with final_test_predictions.csv
    test_records = []
    with (DERIVED_V2 / "compatibility_test.txt").open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if not parts:
                continue
            label = int(parts[0])
            refs = parts[1:]
            iids = [ref_maps["test"][r] for r in refs]
            cats = [meta.get(i, {}).get("semantic_category", "unknown") for i in iids]
            sv = validate_outfit_structure(cats, cats)
            has_overlap = any(i in seen_in_train_or_valid for i in iids)
            vecs = [clip_arr[clip_idx[i]] for i in iids]
            sims = [float(np.dot(a, b)) for a, b in combinations(vecs, 2)]
            cos_mean = float(np.mean(sims)) if sims else 0.0
            test_records.append({
                "label": label,
                "n_items": len(iids),
                "cats": cats,
                "structurally_valid": sv["is_valid"],
                "has_train_or_valid_item_overlap": has_overlap,
                "clip_cosine_mean": cos_mean,
                "iids": iids,
            })

    assert len(test_records) == len(y_true), "Test row count mismatch"
    assert all(test_records[i]["label"] == int(y_true[i]) for i in range(len(y_true))), "Label alignment mismatch"

    # Cross-verify saved model live on first 200 test rows
    color_map = {}
    with (COLOR_V2_DIR / "color_features.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            color_map[str(r["item_id"])] = {"color_1_hex": str(r["color_1_hex"])}
    feature_cols = json.loads((MODEL_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    model = joblib.load(MODEL_DIR / "stylista_compatibility_model.joblib")
    sample_vecs = []
    for rec in test_records[:200]:
        embs = np.stack([clip_arr[clip_idx[i]] for i in rec["iids"]]).astype(np.float32)
        cols_rec = [color_map[i] for i in rec["iids"]]
        feats = aggregate_outfit_features(embs, cols_rec, rec["cats"])
        sample_vecs.append([feats[c] for c in feature_cols])
    live_probs = model.predict_proba(np.asarray(sample_vecs, dtype=np.float32))[:, 1]
    max_live_prob_diff = float(np.max(np.abs(live_probs - y_prob[:200])))

    overall = compute_classification_metrics(y_true, y_pred, y_prob)
    repro_diffs = {
        "accuracy_diff": abs(overall["accuracy"] - saved_metrics["test_accuracy"]),
        "precision_diff": abs(overall["precision"] - saved_metrics["test_precision"]),
        "recall_diff": abs(overall["recall"] - saved_metrics["test_recall"]),
        "f1_diff": abs(overall["f1"] - saved_metrics["test_f1"]),
        "roc_auc_diff": abs(overall["roc_auc"] - saved_metrics["test_roc_auc"]),
        "max_live_model_prob_diff_200rows": max_live_prob_diff,
        "within_tolerance_1e6": (
            max(
                abs(overall["accuracy"] - saved_metrics["test_accuracy"]),
                abs(overall["precision"] - saved_metrics["test_precision"]),
                abs(overall["recall"] - saved_metrics["test_recall"]),
                abs(overall["f1"] - saved_metrics["test_f1"]),
                abs(overall["roc_auc"] - saved_metrics["test_roc_auc"]),
            )
            <= 1e-6
        ),
    }

    def slice_metrics(mask: np.ndarray) -> dict:
        return compute_classification_metrics(y_true[mask], y_pred[mask], y_prob[mask])

    n_arr = np.array([r["n_items"] for r in test_records])
    sv_arr = np.array([r["structurally_valid"] for r in test_records])
    ov_arr = np.array([r["has_train_or_valid_item_overlap"] for r in test_records])
    cos_arr = np.array([r["clip_cosine_mean"] for r in test_records])

    # Proxy hard negatives: top 10% highest clip_cosine_mean among structurally valid test negatives
    sv_neg_mask = (y_true == 0) & sv_arr
    cos_p90_neg = float(np.quantile(cos_arr[sv_neg_mask], 0.90))
    proxy_hard_neg_mask = sv_neg_mask & (cos_arr >= cos_p90_neg)

    subgroups = {
        "item_disjoint_test_only": slice_metrics(~ov_arr),
        "length_2_items": slice_metrics(n_arr == 2),
        "length_3_items": slice_metrics(n_arr == 3),
        "length_4_plus_items": slice_metrics(n_arr >= 4),
        "structurally_valid_all": slice_metrics(sv_arr),
        "structurally_invalid_all": slice_metrics(~sv_arr),
        "structurally_invalid_negatives": slice_metrics((~sv_arr) & (y_true == 0)),
        "structurally_valid_2_items": slice_metrics(sv_arr & (n_arr == 2)),
        "structurally_valid_3_items": slice_metrics(sv_arr & (n_arr == 3)),
        "proxy_hard_negatives_top10pct_clip_cos": {
            "clip_cosine_threshold_p90": round(cos_p90_neg, 6),
            **slice_metrics(proxy_hard_neg_mask),
        },
    }

    three_way_demo = demonstrate_three_way_item_disjoint_split(meta)

    report = {
        "model": "STYLISTA_FINAL_MODEL (Baseline v1)",
        "reproduction_check": repro_diffs,
        "overall_test_metrics": overall,
        "subgroup_metrics": subgroups,
        "three_way_item_disjoint_split_demonstration": three_way_demo,
    }

    (OUTPUT_DIR / "baseline_v1_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with (OUTPUT_DIR / "baseline_v1_reliability_curve.csv").open(
        "w", newline="", encoding="utf-8"
    ) as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "bin",
                "count",
                "mean_predicted_prob",
                "empirical_positive_rate",
                "signed_gap",
                "abs_gap",
            ],
        )
        writer.writeheader()
        writer.writerows(overall["calibration"]["bins"])

    print("Stage 0 complete. Saved to:", OUTPUT_DIR)
    print("Reproduction check:", json.dumps(repro_diffs, indent=2))
    print("Overall:", {k: overall[k] for k in ["count", "accuracy", "precision", "recall", "f1", "roc_auc", "fpr", "confusion_matrix"]})
    print("Overall calibration:", {k: overall["calibration"][k] for k in ["brier_score", "log_loss", "ece_10bin", "mce_10bin"]})
    for name, m in subgroups.items():
        cal = m.get("calibration", {})
        print(
            f"  Subgroup {name:40s}: n={m['count']:5d} acc={m.get('accuracy',0):.4f} "
            f"auc={str(round(m['roc_auc'],4)) if m.get('roc_auc') is not None else 'N/A':>6s} "
            f"fpr={str(round(m['fpr'],4)) if m.get('fpr') is not None else 'N/A':>6s} "
            f"brier={str(round(cal.get('brier_score',0),4)) if cal.get('brier_score') is not None else 'N/A':>6s} "
            f"ece={str(round(cal.get('ece_10bin',0),4)) if cal.get('ece_10bin') is not None else 'N/A':>6s}"
        )
    print("\n3-Way Item-Disjoint Split Demonstration:")
    print(json.dumps(three_way_demo, indent=2))


if __name__ == "__main__":
    main()
