"""Gate-0A analysis: stratification, cluster bootstrap, equivalence testing.

Place at: research/gate0/gate0a_analyze.py
Run:      python research/gate0/gate0a_analyze.py --table artifacts/gate0a/coco_smoke.csv

================================================================================
SCOPE, REPEATED BECAUSE IT IS EASY TO FORGET
================================================================================
The input table comes from a T=1 checkpoint, where mean(0) over time is the
identity. The geometric opinion pool and the veto hypothesis are VACUOUS in
this data and predict nothing. This script tests only

    H_A0 : at a single timestep, are small objects' DFL distributions worse
           than large objects'?

Whatever comes out, it must NOT be quoted for or against the T=4 veto
hypothesis. If a small-object deficit IS found, it becomes a CONFOUND that any
future T=4 claim has to rule out, not supporting evidence for it.

================================================================================
KNOWN LIMITATIONS OF THIS ESTIMAND. State them wherever results are reported.
================================================================================
1. SELECTION ON THE DEPENDENT VARIABLE.
   Locations were chosen by argmax IoU against the ground truth. Relative
   boundary error is a monotone transform of that same IoU, so for that metric
   we selected on the outcome. It therefore measures BEST-CASE localization
   error under oracle selection, not typical localization error.
   Direction of the bias: both size bands get their best candidate, which
   compresses any difference. A deficit that survives this is strong evidence;
   the absence of one is INCONCLUSIVE, never a refutation.
   target_nll, entropy and support_mass were not selected on and are less
   contaminated, though still correlated with IoU. This is why target_nll is
   the primary outcome and relative boundary error is secondary.

2. SIZE BANDS ARE BOX AREA, COCO'S ARE SEGMENTATION AREA.
   pycocotools derives AP_S/M/L from the annotation 'area' field, which is
   segmentation area. This table uses box area, which is larger. The bands here
   therefore do NOT partition objects identically to official AP_S/M/L. Fine
   for the internal small-vs-large contrast; NOT safe for attaching a
   conclusion directly to the AP_S number.

3. ORACLE-CONDITIONED POPULATION.
   Conditional results describe objects with I*_g >= IOU_FLOOR only. Exclusion
   is size-correlated by construction, so coverage by size is itself a result
   and is reported first.

4. NO PRE-REGISTERED EQUIVALENCE THRESHOLD FOR target_nll.
   delta_min = 0.067 was derived geometrically for relative boundary error
   only. There is no principled geometric mapping to a nats-scale threshold for
   NLL. Consequently target_nll can CONFIRM a deficit (lower CI above zero) but
   cannot be used to REJECT one. Rejection rests on relative boundary error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

IOU_FLOOR = 0.3
DELTA_MIN = 0.0669872981077807          # geometric, see gate0a_collect.py
COVERAGE_TAUS = (0.1, 0.3, 0.5, 0.75)
N_BOOT = 10000
RNG_SEED = 0                             # fixed: no seed shopping

# COCO thresholds, applied here to BOX area (see limitation 2)
SMALL_MAX = 32 ** 2
MEDIUM_MAX = 96 ** 2

PRIMARY = ["nll", "rel_boundary_error", "support", "absbin", "entropy"]
HIGHER_IS_WORSE = {"nll": True, "rel_boundary_error": True,
                   "support": False, "absbin": True, "entropy": True}


def size_band(a):
    if a < SMALL_MAX:
        return "small"
    if a <= MEDIUM_MAX:
        return "medium"
    return "large"


def cluster_bootstrap_diff(df, metric, group_col, a, b, n_boot=N_BOOT, seed=RNG_SEED):
    """Mean(metric | group==a) - Mean(metric | group==b), CI by IMAGE resampling.

    Objects inside one image are not independent, so the resampling unit is the
    image. All objects in a resampled image are kept, which uses more data than
    forcing equal per-image weight and is the standard cluster bootstrap.

    Implementation note: everything is precomputed into flat numpy arrays and
    the bootstrap only concatenates integer index arrays. Rebuilding a pandas
    frame per resample is roughly three orders of magnitude slower and made an
    earlier version of this script effectively non-terminating on 36k rows.
    """
    rng = np.random.default_rng(seed)
    vals = df[metric].to_numpy(dtype=np.float64)
    is_a = (df[group_col].to_numpy() == a)
    is_b = (df[group_col].to_numpy() == b)

    codes, imgs = pd.factorize(df.image_id.to_numpy())
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(len(imgs)))
    ends = np.searchsorted(codes[order], np.arange(len(imgs)), side="right")
    per_img = [order[s:e] for s, e in zip(starts, ends)]

    def stat(rows):
        va, vb = vals[rows][is_a[rows]], vals[rows][is_b[rows]]
        if va.size == 0 or vb.size == 0:
            return np.nan
        return va.mean() - vb.mean()

    point = stat(np.arange(len(df)))
    boots = np.empty(n_boot)
    n_img = len(imgs)
    for k in range(n_boot):
        pick = rng.integers(0, n_img, size=n_img)
        boots[k] = stat(np.concatenate([per_img[i] for i in pick]))
    boots = boots[~np.isnan(boots)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"point": point, "lo": lo, "hi": hi,
            "n_a": int(is_a.sum()), "n_b": int(is_b.sum()),
            "n_boot_valid": len(boots)}


def verdict(res, metric):
    """Pre-registered decision rule. Equivalence, not significance."""
    lo, hi = res["lo"], res["hi"]
    worse = HIGHER_IS_WORSE[metric]
    # orient so that positive always means 'small is worse'
    if not worse:
        lo, hi = -hi, -lo
    if lo > 0:
        base = "DEFICIT CONFIRMED (CI excludes zero, small is worse)"
    elif hi < 0:
        base = "REVERSED (small is BETTER, CI excludes zero)"
    else:
        base = "no directional effect (CI spans zero)"
    if metric == "rel_boundary_error":
        if hi < DELTA_MIN and lo > -DELTA_MIN:
            return base + f" | EQUIVALENT: |effect| bounded below delta_min={DELTA_MIN:.4f}"
        if lo > DELTA_MIN:
            return base + f" | effect EXCEEDS delta_min={DELTA_MIN:.4f}"
        return base + f" | INCONCLUSIVE: CI spans delta_min={DELTA_MIN:.4f}"
    return base + " | no pre-registered equivalence threshold; cannot reject"


def band_table(df, by, metrics):
    rows = []
    for k, g in df.groupby(by):
        r = {by: k, "n": len(g), "n_images": g.image_id.nunique()}
        for m in metrics:
            r[m] = g[m].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    p = Path(a.table)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    meta_p = p.with_suffix(".meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}

    print("=" * 78)
    print("Gate-0A analysis")
    print(f"  table   : {p}")
    print(f"  images  : {df.image_id.nunique()}   gt objects: {len(df)}")
    if meta:
        print(f"  T       : {meta.get('T')}   (T=1 => veto hypothesis vacuous)")
        print(f"  weights : {meta.get('weights')}")
    print("=" * 78)

    df["band"] = df.original_area.map(size_band)
    df["level"] = df.fpn_level.map({0: "P3", 1: "P4", 2: "P5"})

    # -------------------------------------------------- 1 localizability
    print("\n[1] LOCALIZABILITY. This is a result, not a filter.")
    print("    Exclusion below is size-correlated by construction.\n")
    cov = []
    for band, g in df.groupby("band"):
        r = {"band": band, "n": len(g)}
        for t in COVERAGE_TAUS:
            r[f"C({t})"] = (g.iou_star >= t).mean()
        cov.append(r)
    cov.append({"band": "ALL", "n": len(df),
                **{f"C({t})": (df.iou_star >= t).mean() for t in COVERAGE_TAUS}})
    print(pd.DataFrame(cov).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n    coverage by FPN level:")
    covl = []
    for lv, g in df.groupby("level"):
        covl.append({"level": lv, "n": len(g),
                     **{f"C({t})": (g.iou_star >= t).mean() for t in COVERAGE_TAUS}})
    print(pd.DataFrame(covl).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # -------------------------------------------------- 2 confound structure
    print("\n[2] CONFOUND STRUCTURE. Read before any size claim.\n")
    print("    size x FPN level counts:")
    print(pd.crosstab(df.band, df.level).to_string())
    print("\n    mean d* (feature units) by size band."
          "\n    Small objects sit near bin 0 where the distribution is boundary-"
          "\n    constrained and entropy is structurally lower. Size and target-bin"
          "\n    position are collinear; controlling d* is mandatory below.")
    print(band_table(df, "band", ["d_star_mean", "input_area_px2", "original_area"])
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n    DFL target clipped at the top bin: {df.any_edge_clipped.mean():.4f} "
          "of objects")
    if df.any_edge_clipped.any():
        print(pd.crosstab(df.band, df.any_edge_clipped, normalize="index")
              .to_string(float_format=lambda v: f"{v:.4f}"))

    dupl = 1 - df.groupby("image_id").loc_index.nunique().sum() / len(df)
    coll = df.groupby(["image_id", "loc_index"]).size()
    dup_gt = (coll[coll > 1].sum()) / len(df) if (coll > 1).any() else 0.0
    print(f"\n    duplicate-location rate : {dupl:.4f}")
    print(f"    ground truth in a collision: {dup_gt:.4f}")

    # -------------------------------------------------- 3 conditional analysis
    cond = df[df.iou_star >= IOU_FLOOR].copy()
    print(f"\n[3] CONDITIONAL ANALYSIS on I* >= {IOU_FLOOR}: "
          f"{len(cond)}/{len(df)} objects ({len(cond)/len(df):.2%})")
    print("    All statements below apply only to oracle-localizable objects.\n")
    print(band_table(cond, "band", PRIMARY)
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n    small minus large, image-cluster bootstrap, "
          f"{N_BOOT} resamples, seed {RNG_SEED}:")
    results = {}
    for m in PRIMARY:
        r = cluster_bootstrap_diff(cond, m, "band", "small", "large")
        results[m] = r
        print(f"\n      {m}")
        print(f"        point {r['point']:+.4f}   CI95 [{r['lo']:+.4f}, {r['hi']:+.4f}]"
              f"   n_small={r['n_a']} n_large={r['n_b']}")
        print(f"        {verdict(r, m)}")

    # -------------------------------------------------- 4 confound control A
    print("\n[4] CONTROL A: within-FPN-level size trend.")
    print("    If the size effect vanishes inside each level, it is a SCALE")
    print("    effect (which branch fired), not an object-size effect.\n")
    for lv in ["P3", "P4", "P5"]:
        sub = cond[cond.level == lv]
        ns, nl = (sub.band == "small").sum(), (sub.band == "large").sum()
        if ns < 20 or nl < 20:
            print(f"    {lv}: too few objects (small={ns}, large={nl}), skipped")
            continue
        r = cluster_bootstrap_diff(sub, "nll", "band", "small", "large", n_boot=2000)
        print(f"    {lv}: nll small-large {r['point']:+.4f} "
              f"CI95 [{r['lo']:+.4f}, {r['hi']:+.4f}]  (n={ns}/{nl})")

    # -------------------------------------------------- 5 confound control B
    print("\n[5] CONTROL B: matched on d* (target bin position).")
    print("    Small objects have small d*. If the size effect disappears once")
    print("    d* is matched, it is a bin-position effect, not a size effect.\n")
    cond["d_bin"] = pd.cut(cond.d_star_mean, bins=[-0.01, 1, 2, 4, 8, 16],
                           labels=["0-1", "1-2", "2-4", "4-8", "8-16"])
    print("    counts by d* stratum and size band:")
    print(pd.crosstab(cond.d_bin, cond.band).to_string())
    print()
    for db, sub in cond.groupby("d_bin", observed=True):
        ns, nl = (sub.band == "small").sum(), (sub.band == "large").sum()
        if ns < 20 or nl < 20:
            print(f"    d*={db}: too few (small={ns}, large={nl}), skipped")
            continue
        r = cluster_bootstrap_diff(sub, "nll", "band", "small", "large", n_boot=2000)
        print(f"    d*={db}: nll small-large {r['point']:+.4f} "
              f"CI95 [{r['lo']:+.4f}, {r['hi']:+.4f}]  (n={ns}/{nl})")

    # -------------------------------------------------- 6 all-GT sensitivity
    print("\n[6] ALL-GT SENSITIVITY: I* as a continuous covariate, no exclusion.")
    df["iou_bin"] = pd.cut(df.iou_star, bins=[0, .3, .5, .75, .9, 1.0])
    print(pd.crosstab(df.iou_bin, df.band).to_string())
    print("\n    mean nll by I* stratum and size band:")
    print(df.pivot_table(index="iou_bin", columns="band", values="nll",
                         aggfunc="mean", observed=True)
          .to_string(float_format=lambda v: f"{v:.4f}"))

    # -------------------------------------------------- 7 per-edge
    print("\n[7] PER-EDGE BREAKDOWN (mechanism detail; not a statistical unit).")
    edges = ["l", "t", "r", "b"]
    per = []
    for band, g in cond.groupby("band"):
        row = {"band": band}
        for e in edges:
            row[f"nll_{e}"] = g[f"nll_{e}"].mean()
        per.append(row)
    print(pd.DataFrame(per).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # -------------------------------------------------- summary
    print("\n" + "=" * 78)
    print("PRE-REGISTERED VERDICT")
    print("=" * 78)
    print(f"  primary   target_nll          : {verdict(results['nll'], 'nll')}")
    print(f"  secondary rel_boundary_error  : "
          f"{verdict(results['rel_boundary_error'], 'rel_boundary_error')}")
    print("\n  Reminders that must accompany any quotation of these numbers:")
    print("   - T=1: this says NOTHING about the T=4 veto hypothesis, either way.")
    print("   - locations were chosen by argmax IoU, so relative boundary error")
    print("     is a BEST-CASE figure selected on its own outcome variable.")
    print("   - size bands use BOX area, official AP_S uses SEGMENTATION area.")
    print("   - conclusions hold only for objects with I* >= "
          f"{IOU_FLOOR} (see section 1).")
    print("   - if sections 4 or 5 remove the effect, the correct claim is a")
    print("     scale-level or bin-position effect, not an object-size effect.")

    if a.out:
        Path(a.out).write_text(json.dumps(
            {k: {kk: float(vv) if isinstance(vv, (int, float, np.floating)) else vv
                 for kk, vv in v.items()} for k, v in results.items()}, indent=2))
        print(f"\n  bootstrap results -> {a.out}")


if __name__ == "__main__":
    main()
