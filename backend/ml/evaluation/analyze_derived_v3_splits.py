"""Stage 2A Diagnostic: Compare candidate 3-way strictly item-disjoint split
strategies on clean structurally valid Polyvore outfits, measuring distribution
shifts across outfit length, category proportions, and item degree.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))

from inference.structural_validation import validate_outfit_structure

DERIVED_V2 = ML_DIR / "datasets" / "derived_v2"
META_PATH = ML_DIR / "datasets" / "polyvore_item_metadata.json"
REQ_IMGS_DIR = ML_DIR / "datasets" / "required_images"
CLIP_IDS_PATH = ML_DIR / "features" / "clip_full_v1" / "clip_item_ids.csv"


def load_clean_outfits() -> tuple[list[dict], Counter]:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    req_imgs = {p.stem for p in REQ_IMGS_DIR.glob("*.jpg")}
    clip_ids: set[str] = set()
    with CLIP_IDS_PATH.open("r", encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            clip_ids.add(line.strip().split(",")[0])

    all_outfits: list[dict] = []
    seen_set_ids: set[str] = set()
    seen_item_combos: set[tuple[str, ...]] = set()
    exclusion_counts: Counter = Counter()

    for split in ("train", "valid", "test"):
        data = json.loads((DERIVED_V2 / f"{split}.json").read_text(encoding="utf-8"))
        for o in data:
            sid = str(o["set_id"])
            if sid in seen_set_ids:
                exclusion_counts["duplicate_set_id"] += 1
                continue
            seen_set_ids.add(sid)
            iids = [str(it["item_id"]) for it in o["items"]]
            combo = tuple(sorted(iids))
            if combo in seen_item_combos:
                exclusion_counts["duplicate_exact_item_set"] += 1
                continue
            if len(iids) < 2:
                exclusion_counts["fewer_than_2_items"] += 1
                continue
            if not all(i in req_imgs for i in iids):
                exclusion_counts["missing_image"] += 1
                continue
            if not all(i in clip_ids for i in iids):
                exclusion_counts["missing_clip"] += 1
                continue
            cats = [meta.get(i, {}).get("semantic_category", "unknown") for i in iids]
            sv = validate_outfit_structure(cats, cats)
            if not sv["is_valid"]:
                for issue in sv["issues"]:
                    if "multiple top" in issue:
                        exclusion_counts["invalid_multiple_tops"] += 1
                    elif "multiple bottom" in issue:
                        exclusion_counts["invalid_multiple_bottoms"] += 1
                    elif "multiple full-body" in issue:
                        exclusion_counts["invalid_multiple_all_body"] += 1
                    elif "multiple pairs of shoes" in issue:
                        exclusion_counts["invalid_multiple_shoes"] += 1
                    elif "at least one core" in issue:
                        exclusion_counts["invalid_no_core_garment"] += 1
                    else:
                        exclusion_counts["invalid_other"] += 1
                exclusion_counts["total_structurally_invalid"] += 1
                continue
            seen_item_combos.add(combo)
            all_outfits.append({
                "set_id": sid,
                "orig_split": split,
                "item_ids": iids,
                "cats": cats,
                "len": len(iids),
            })

    return all_outfits, exclusion_counts


def connected_components(outfits: list[dict]) -> list[list[dict]]:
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

    for o in outfits:
        for i in o["item_ids"]:
            if i not in parent:
                parent[i] = i
        for i in o["item_ids"][1:]:
            union(o["item_ids"][0], i)

    comps: dict[str, list[dict]] = defaultdict(list)
    for o in outfits:
        comps[find(o["item_ids"][0])].append(o)
    return sorted(comps.values(), key=len, reverse=True)


def evaluate_strategy(name: str, splits: dict[str, list[dict]], total_clean: int) -> dict:
    item_sets = {s: {i for o in ol for i in o["item_ids"]} for s, ol in splits.items()}
    ov_tv = len(item_sets["train"] & item_sets["valid"])
    ov_tt = len(item_sets["train"] & item_sets["test"])
    ov_vt = len(item_sets["valid"] & item_sets["test"])
    kept = sum(len(ol) for ol in splits.values())
    dropped = total_clean - kept

    print(f"\n================ {name} ================")
    print(
        f"Kept: {kept}/{total_clean} (dropped={dropped}, {dropped/total_clean*100:.2f}%) | "
        f"Item overlaps(tv,tt,vt)=({ov_tv},{ov_tt},{ov_vt})"
    )

    stats: dict[str, dict] = {}
    for s in ("train", "valid", "test"):
        ol = splits[s]
        lens = [o["len"] for o in ol]
        items = [i for o in ol for i in o["item_ids"]]
        degs = Counter(items)
        dv = list(degs.values())
        cats = Counter(c for o in ol for c in o["cats"])
        tc = sum(cats.values())
        len_dist = {
            k: sum(1 for l in lens if (l == k if k < 6 else l >= 6)) / len(ol)
            for k in (2, 3, 4, 5, 6)
        }
        cat_dist = {k: cats[k] / tc for k in sorted(cats)}
        deg2p = sum(1 for d in dv if d >= 2) / len(dv)
        deg5p = sum(1 for d in dv if d >= 5) / len(dv)
        stats[s] = {
            "outfits": len(ol),
            "unique_items": len(degs),
            "mean_len": float(np.mean(lens)),
            "len_dist": len_dist,
            "cat_dist": cat_dist,
            "mean_deg": float(np.mean(dv)),
            "deg2p": deg2p,
            "deg5p": deg5p,
            "max_deg": max(dv),
        }
        len_str = "/".join(f"{len_dist[k]*100:.1f}%" for k in (2, 3, 4, 5, 6))
        print(
            f"  {s:5s}: outfits={len(ol):5d} ({len(ol)/kept*100:4.1f}%), "
            f"items={len(degs):5d}, mean_len={np.mean(lens):.3f}, len(2/3/4/5/6+)={len_str}, "
            f"mean_deg={np.mean(dv):.3f}, deg>=2={deg2p*100:.2f}%, max_deg={max(dv)}"
        )

    all_cats = sorted(
        set(stats["train"]["cat_dist"])
        | set(stats["valid"]["cat_dist"])
        | set(stats["test"]["cat_dist"])
    )
    for target in ("valid", "test"):
        len_tvd = 0.5 * sum(
            abs(stats["train"]["len_dist"][k] - stats[target]["len_dist"][k])
            for k in (2, 3, 4, 5, 6)
        )
        cat_tvd = 0.5 * sum(
            abs(stats["train"]["cat_dist"].get(k, 0) - stats[target]["cat_dist"].get(k, 0))
            for k in all_cats
        )
        max_cat_k = max(
            all_cats,
            key=lambda k: abs(
                stats["train"]["cat_dist"].get(k, 0) - stats[target]["cat_dist"].get(k, 0)
            ),
        )
        max_cat_diff = (
            stats["train"]["cat_dist"].get(max_cat_k, 0)
            - stats[target]["cat_dist"].get(max_cat_k, 0)
        )
        deg_diff = stats["train"]["deg2p"] - stats[target]["deg2p"]
        print(
            f"  Shift train vs {target:5s}: len_TVD={len_tvd*100:.2f}pp, "
            f"cat_TVD={cat_tvd*100:.2f}pp, max_cat={max_cat_k}({max_cat_diff*100:+.2f}pp), "
            f"deg>=2_diff={deg_diff*100:+.2f}pp"
        )
    return stats


def spectral_partition_gc(gc: list[dict], valid_frac: float = 0.16, test_frac: float = 0.16) -> dict[str, list[dict]]:
    gc_items = sorted({i for o in gc for i in o["item_ids"]})
    i2idx = {i: idx for idx, i in enumerate(gc_items)}
    rows, cols = [], []
    for oi, o in enumerate(gc):
        for i in o["item_ids"]:
            rows.append(oi)
            cols.append(i2idx[i])
    B = csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(len(gc), len(gc_items)),
    )
    A = (B @ B.T).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    D_inv = diags(inv_sqrt)
    M = D_inv @ A @ D_inv

    vals, vecs = eigsh(M, k=3, which="LA", tol=1e-4)
    ev_order = np.argsort(vals)[::-1]
    fiedler = vecs[:, ev_order[1]] * inv_sqrt
    order = np.argsort(fiedler)

    n = len(gc)
    v_end = int(round(valid_frac * n))
    t_start = n - int(round(test_frac * n))
    raw_splits = {
        "valid": [gc[i] for i in order[:v_end]],
        "train": [gc[i] for i in order[v_end:t_start]],
        "test": [gc[i] for i in order[t_start:]],
    }

    # Assign every item to the split where it appears most often (ties broken to train)
    item_votes: dict[str, Counter] = defaultdict(Counter)
    for sname, ol in raw_splits.items():
        for o in ol:
            for i in o["item_ids"]:
                item_votes[i][sname] += 1

    def choose_owner(cnt: Counter) -> str:
        best = max(cnt.values())
        for pref in ("train", "valid", "test"):
            if cnt[pref] == best:
                return pref
        return cnt.most_common(1)[0][0]

    owner = {i: choose_owner(cnt) for i, cnt in item_votes.items()}
    clean = {"train": [], "valid": [], "test": []}
    for sname, ol in raw_splits.items():
        for o in ol:
            if all(owner[i] == sname for i in o["item_ids"]):
                clean[sname].append(o)
    return clean


def bfs_ball_partition_gc(gc: list[dict], target_valid: int, target_test: int) -> dict[str, list[dict]]:
    """Carve two compact, low-boundary balls (valid & test) from peripheral regions
    of the giant component using minimum-boundary greedy BFS, leaving the core in train.
    """
    n = len(gc)
    item_to_outfits: dict[str, list[int]] = defaultdict(list)
    for idx, o in enumerate(gc):
        for i in o["item_ids"]:
            item_to_outfits[i].append(idx)

    adj: list[set[int]] = [set() for _ in range(n)]
    for olist in item_to_outfits.values():
        if len(olist) > 1:
            for a in olist:
                for b in olist:
                    if a != b:
                        adj[a].add(b)

    # Find peripheral seed 1 (farthest BFS node from node 0) and seed 2 (farthest from seed 1)
    def farthest(start: int, blocked: set[int]) -> int:
        vis = {start}
        q = [start]
        last = start
        head = 0
        while head < len(q):
            u = q[head]
            head += 1
            last = u
            for v in adj[u]:
                if v not in vis and v not in blocked:
                    vis.add(v)
                    q.append(v)
        return last

    seed_v = farthest(0, set())
    seed_t = farthest(seed_v, set())

    def grow_ball(seed: int, target_sz: int, blocked: set[int]) -> set[int]:
        ball = {seed}
        frontier = set(adj[seed]) - blocked - ball
        while len(ball) < target_sz and frontier:
            # Pick frontier node with max neighbors inside ball (minimizes cut boundary)
            best_node = max(
                frontier,
                key=lambda u: (len(adj[u] & ball), -len(adj[u])),
            )
            ball.add(best_node)
            frontier.remove(best_node)
            frontier.update(adj[best_node] - blocked - ball)
        return ball

    ball_v = grow_ball(seed_v, target_valid, set())
    ball_t = grow_ball(seed_t, target_test, ball_v)
    raw_splits = {
        "valid": [gc[i] for i in ball_v],
        "test": [gc[i] for i in ball_t],
        "train": [gc[i] for i in range(n) if i not in ball_v and i not in ball_t],
    }

    # Strict item disjointness: any item touching >1 split is owned by train, drop cross-split outfits
    item_splits: dict[str, set[str]] = defaultdict(set)
    for sname, ol in raw_splits.items():
        for o in ol:
            for i in o["item_ids"]:
                item_splits[i].add(sname)

    clean = {"train": [], "valid": [], "test": []}
    for sname, ol in raw_splits.items():
        for o in ol:
            if sname == "train":
                if all("train" in item_splits[i] and len(item_splits[i]) == 1 for i in o["item_ids"]):
                    clean["train"].append(o)
                elif all(len(item_splits[i] - {"train"}) <= 1 for i in o["item_ids"]):
                    # If we assign shared boundary items to train, train keeps all its outfits!
                    clean["train"].append(o)
            else:
                if all(item_splits[i] == {sname} for i in o["item_ids"]):
                    clean[sname].append(o)

    # Re-verify strict disjointness (if a shared item was kept in train, ensure it's NOT in valid/test,
    # and if an item was ONLY in valid & test, drop from both)
    train_items = {i for o in clean["train"] for i in o["item_ids"]}
    valid_items = {i for o in clean["valid"] for i in o["item_ids"]}
    test_items = {i for o in clean["test"] for i in o["item_ids"]}
    assert not (train_items & valid_items)
    assert not (train_items & test_items)
    assert not (valid_items & test_items)
    return clean


def main() -> None:
    all_outfits, excl = load_clean_outfits()
    print(f"Loaded {len(all_outfits)} clean structurally valid outfits. Exclusions: {dict(excl)}")
    comps = connected_components(all_outfits)
    gc = comps[0]
    non_gc = comps[1:]
    print(f"Components: {len(comps)} | GC={len(gc)} outfits, Non-GC={sum(len(c) for c in non_gc)} outfits")

    # Strategy A: Naive GC -> Train
    rng = random.Random(42)
    sh = list(non_gc)
    rng.shuffle(sh)
    sa = {"train": list(gc), "valid": [], "test": []}
    tv = int(round(0.15 * len(all_outfits)))
    tt = int(round(0.15 * len(all_outfits)))
    for c in sh:
        if len(sa["valid"]) < tv:
            sa["valid"].extend(c)
        elif len(sa["test"]) < tt:
            sa["test"].extend(c)
        else:
            sa["train"].extend(c)
    evaluate_strategy("Strategy A: Naive GC -> Train (70/15/15)", sa, len(all_outfits))

    # Strategy B: Spectral Fiedler Cut of GC + Non-GC (70/15/15)
    gc_spec = spectral_partition_gc(gc, valid_frac=0.16, test_frac=0.16)
    sb = {k: list(v) for k, v in gc_spec.items()}
    rng2 = random.Random(42)
    sh2 = list(non_gc)
    rng2.shuffle(sh2)
    non_gc_tot = sum(len(c) for c in non_gc)
    nv, nt = int(round(0.15 * non_gc_tot)), int(round(0.15 * non_gc_tot))
    cv = ct = 0
    for c in sh2:
        if cv < nv:
            sb["valid"].extend(c)
            cv += len(c)
        elif ct < nt:
            sb["test"].extend(c)
            ct += len(c)
        else:
            sb["train"].extend(c)
    evaluate_strategy("Strategy B: Spectral Fiedler Cut of GC + Non-GC (70/15/15)", sb, len(all_outfits))

    # Strategy C: Peripheral Min-Boundary BFS Balls from GC + Non-GC (70/15/15)
    gc_bfs = bfs_ball_partition_gc(gc, target_valid=int(round(0.165 * len(gc))), target_test=int(round(0.165 * len(gc))))
    sc = {k: list(v) for k, v in gc_bfs.items()}
    rng3 = random.Random(42)
    sh3 = list(non_gc)
    rng3.shuffle(sh3)
    cv = ct = 0
    for c in sh3:
        if cv < nv:
            sc["valid"].extend(c)
            cv += len(c)
        elif ct < nt:
            sc["test"].extend(c)
            ct += len(c)
        else:
            sc["train"].extend(c)
    evaluate_strategy("Strategy C: Min-Boundary BFS Balls from GC + Non-GC (70/15/15)", sc, len(all_outfits))

    # Strategy D: GC -> Train + Length-and-Category Stratified Non-GC allocation
    # Put shorter / outerwear-heavy non-GC components preferentially into train to offset GC skew!
    global_len = Counter(min(o["len"], 6) for o in all_outfits)
    global_len_p = {k: global_len[k] / len(all_outfits) for k in (2, 3, 4, 5, 6)}
    # Group non_gc by dominant length bucket (2,3,4,5,6+)
    sd = {"train": list(gc), "valid": [], "test": []}
    # Compute target counts per length bucket for valid (15%) and test (15%)
    target_v_len = {k: int(round(0.15 * global_len[k])) for k in (2, 3, 4, 5, 6)}
    target_t_len = {k: int(round(0.15 * global_len[k])) for k in (2, 3, 4, 5, 6)}
    cur_v_len: Counter = Counter()
    cur_t_len: Counter = Counter()
    rng4 = random.Random(42)
    sh4 = list(non_gc)
    rng4.shuffle(sh4)
    # Sort multi-outfit components first so singletons fine-tune bucket targets
    sh4.sort(key=len, reverse=True)
    for c in sh4:
        c_lens = Counter(min(o["len"], 6) for o in c)
        # Score how much valid or test needs this component's length profile
        def deficit(cur_c: Counter, tgt_c: Counter, cur_tot: int, tgt_tot: int) -> float:
            if cur_tot + len(c) > tgt_tot + 5:
                return -1e9
            score = 0.0
            for k, cnt in c_lens.items():
                rem = tgt_c[k] - cur_c[k]
                score += min(rem, cnt) - 2.0 * max(0, cnt - max(rem, 0))
            return score
        sv_score = deficit(cur_v_len, target_v_len, len(sd["valid"]), tv)
        st_score = deficit(cur_t_len, target_t_len, len(sd["test"]), tt)
        if max(sv_score, st_score) > 0:
            if sv_score >= st_score:
                sd["valid"].extend(c)
                cur_v_len.update(c_lens)
            else:
                sd["test"].extend(c)
                cur_t_len.update(c_lens)
        else:
            sd["train"].extend(c)
    evaluate_strategy("Strategy D: GC -> Train + Length-Stratified Non-GC (0% drop)", sd, len(all_outfits))


if __name__ == "__main__":
    main()
