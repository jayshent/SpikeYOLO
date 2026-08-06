"""Gate-0A: single-timestep localization baseline and pipeline validation.

Place at: research/gate0/gate0a_collect.py

================================================================================
SCOPE. READ THIS BEFORE INTERPRETING ANY OUTPUT.
================================================================================
This runs on a T=1 checkpoint. At T=1, mean(0) over the time axis is EXACTLY
the identity (verified: research/gate0/test_head_hooks.py, L1.T=1). Therefore:

    the geometric opinion pool is VACUOUS here
    single-step veto is VACUOUS here
    temporal disagreement does not exist here

This experiment tests only

    H_A0 : at a single timestep, are small objects' DFL distributions worse
           than large objects'?

and validates the data and decode pipeline. It CANNOT test

    H_A1 : at T=4, does timestep disagreement veto correct boundaries via
           geometric pooling?

A NEGATIVE Gate-0A RESULT MUST NOT BE USED TO REJECT H_A1.
A POSITIVE Gate-0A RESULT IS NOT EVIDENCE FOR H_A1 EITHER: it would instead
become a CONFOUND that any future H_A1 claim has to rule out, since it would
show the small-object deficit exists with no temporal dimension at all.

Testing H_A1 requires Gate-0B, which requires training a T=4 model first.

================================================================================
PRE-REGISTRATION. Fixed before the first run. Do not edit after seeing results.
================================================================================
MATCHING (primary, "oracle pre-NMS GT-to-location matching")
  reference boxes decoded from the POST-MEAN regression logits, once
  class-agnostic
  a*_g = argmax_a IoU(bhat_a, g) over all pre-NMS locations
  the chosen location is reused by every timestep and every pooling method
  no NMS, no confidence threshold, no class filter
  This is NOT the official Ultralytics matching. Every conclusion must be
  stated as "among oracle-localizable ground truth ...".

POPULATION
  I*_g is recorded for EVERY ground-truth object
  coverage C(tau) = mean(I*_g >= tau) for tau in {0.1, 0.3, 0.5, 0.75},
    reported stratified by size band AND by FPN level
  I*_g < 0.3 objects are EXCLUDED from the conditional distribution analysis
    but retained in coverage and in the all-GT sensitivity analysis
  Exclusion is size-correlated by construction, so coverage is itself a result

PRIMARY OUTCOMES, in order
  1. target_nll                 -q_y . log p
  2. relative_boundary_error    mean over 4 edges of |err_px| / (w or h of GT)
  3. target_support_mass        p(floor(d*)) + p(floor(d*)+1)
  4. abs_bin_error              |E[bin] - d*| in feature units
  5. entropy                    NEVER decisive on its own

MANDATORY COVARIATES (each is a known or suspected confound)
  fpn_level        small objects mostly match P3, large ones P4/P5. If the
                   size effect vanishes within a level it is a scale effect,
                   not a size effect.
  d_star per edge  small objects have small d*, so their DFL target sits near
                   bin 0 where the distribution is boundary-constrained and
                   entropy is structurally lower. Size and target-bin-position
                   are collinear and must be separated.
  original_area    COCO S/M/L thresholds are defined on ORIGINAL image
                   annotation area. Applying them in letterbox space would not
                   be official S/M/L.
  input_area_px2   what the network actually sees; the right variable for
                   mechanism, the wrong one for linking to official AP_S.
  target_clipped   DFL targets saturate near the top bin, which can inflate
                   large-object error and distort the small-vs-large contrast.
  iou_star         needed for the all-GT sensitivity analysis.

STATISTICAL UNIT
  four edges are NOT independent: aggregate edges within a ground-truth object,
  then objects within an image, then bootstrap over IMAGES (cluster bootstrap).

DECISION RULE (equivalence, not significance)
  delta_min = 0.067 for relative_boundary_error, derived geometrically in
  delta_min_from_geometry() below, with no reference to model predictions.
  weaken H_A0 only if UpperCI95(small - large) < delta_min on BOTH
    relative_boundary_error and target_nll (its own pre-set threshold)
  if the CI spans delta_min the result is INCONCLUSIVE
  "not significant" is NEVER evidence of absence

COORDINATE SYSTEM
  everything stays in LETTERBOXED PIXEL space. Decoded boxes are already there
  after `* strides`; ground truth is normalised xywh w.r.t. the same letterboxed
  image, so xywh2xyxy(bboxes) * (W, H) lands in the same space.
  ops.scale_boxes is NOT called and must NOT be added.
  Original-space area is recovered separately via ratio_pad gain, for the
  official S/M/L bands only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from head_hooks import (  # noqa: E402
    HeadLogitCapture, dfl_probs, decode_boxes, distribution_stats,
)

from ultralytics import YOLO  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.data import build_dataloader, build_yolo_dataset  # noqa: E402
from ultralytics.data.utils import check_det_dataset  # noqa: E402
from ultralytics.utils import DEFAULT_CFG  # noqa: E402
from ultralytics.utils.metrics import box_iou  # noqa: E402
from ultralytics.utils.ops import xywh2xyxy  # noqa: E402


COVERAGE_TAUS = (0.1, 0.3, 0.5, 0.75)
IOU_FLOOR = 0.3          # below this a ground-truth object is 'unlocalizable'
EDGE_NAMES = ("l", "t", "r", "b")


# --------------------------------------------------------------------------
# pre-registered threshold, derived from geometry alone
# --------------------------------------------------------------------------

def delta_min_from_geometry(target_iou: float = 0.75, verbose: bool = False) -> float:
    """Smallest relative_boundary_error that can push IoU below target_iou.

    Uses ONLY ground-truth geometry. No model prediction is involved, so this
    can be fixed before looking at any result.

    Coherent inward shrink of every edge by eps * side:
        predicted box is (1-2eps) x (1-2eps) of GT and contained in it
        IoU = (1-2eps)^2
        relative_boundary_error = eps  (four edges, each |eps*w| / w)
        IoU = 0.75  ->  eps = (1 - sqrt(0.75)) / 2 = 0.0670

    Pure translation by t*w in x only:
        IoU = (1-t)/(1+t), relative_boundary_error = t/2
        IoU = 0.75  ->  t = 1/7  ->  rel err = 0.0714

    Shrink is the more damaging mode per unit of relative error, so we take it
    as the conservative threshold.
    """
    eps_shrink = (1.0 - target_iou ** 0.5) / 2.0
    t = (1.0 - target_iou) / (1.0 + target_iou)
    eps_translate = t / 2.0
    if verbose:
        print(f"[delta_min] coherent shrink   : {eps_shrink:.4f}")
        print(f"[delta_min] pure translation  : {eps_translate:.4f}")
        print(f"[delta_min] adopted (min)     : {min(eps_shrink, eps_translate):.4f}")
    return min(eps_shrink, eps_translate)


DELTA_MIN = delta_min_from_geometry()  # 0.0670


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def make_loader(data_yaml: str, imgsz: int, batch: int, workers: int, split: str = "val"):
    """Build the val dataloader the same way DetectionValidator does.

    Prints the resolved configuration so the letterboxing can be checked against
    the AP run rather than assumed identical.
    """
    args = get_cfg(DEFAULT_CFG)
    args.data = data_yaml
    args.imgsz = imgsz
    args.batch = batch
    args.workers = workers
    args.task = "detect"
    args.mode = "val"

    data = check_det_dataset(data_yaml)
    img_path = data[split]

    ds = build_yolo_dataset(args, img_path, batch, data, mode="val", stride=32)
    dl = build_dataloader(ds, batch, workers, shuffle=False, rank=-1)

    print(f"[loader] split={split}  n={len(ds)}  imgsz={imgsz}  batch={batch}")
    print(f"[loader] rect={ds.rect}  augment={ds.augment}  "
          f"pad={getattr(ds, 'pad', None)}  stride={ds.stride}")
    print(f"[loader] nc={len(data['names'])}")
    return dl, data


# --------------------------------------------------------------------------
# per-image extraction
# --------------------------------------------------------------------------

def level_index_bounds(cap: HeadLogitCapture):
    """Location-index ranges per FPN level, matching SpikeDetect's concat order."""
    bounds, start = [], 0
    for i in range(cap.nl):
        n = cap.reg[i].shape[3] * cap.reg[i].shape[4]
        bounds.append((start, start + n))
        start += n
    return bounds


def process_image(reg_flat_b, ref_xyxy_b, gt_xyxy_b, gt_cls_b, anchors, strides,
                  reg_max, level_bounds, meta):
    """Extract one row per ground-truth object for a single image.

    reg_flat_b : (4*reg_max, N)  regression logits, post-mean, this image
    ref_xyxy_b : (4, N)          reference decoded boxes, letterbox px
    gt_xyxy_b  : (M, 4)          ground truth, letterbox px
    anchors    : (2, N)          feature-unit anchor points
    strides    : (1, N)
    """
    M = gt_xyxy_b.shape[0]
    if M == 0:
        return []

    # ---- oracle matching, class-agnostic, on the fixed reference boxes
    iou = box_iou(gt_xyxy_b, ref_xyxy_b.T)          # (M, N)
    iou_star, a_star = iou.max(dim=1)               # (M,), (M,)

    sel_logits = reg_flat_b[:, a_star].T            # (M, 4*reg_max)
    sel_anch = anchors[:, a_star].T                 # (M, 2) feature units
    sel_stride = strides[0, a_star]                 # (M,)

    # ---- true ltrb distance in FEATURE units (the DFL target domain)
    gx1, gy1, gx2, gy2 = gt_xyxy_b.unbind(1)
    s = sel_stride
    d_star = torch.stack((
        sel_anch[:, 0] - gx1 / s,   # left
        sel_anch[:, 1] - gy1 / s,   # top
        gx2 / s - sel_anch[:, 0],   # right
        gy2 / s - sel_anch[:, 1],   # bottom
    ), dim=1)                                        # (M, 4)

    top_bin = reg_max - 1
    clipped = (d_star > top_bin - 0.01) | (d_star < 0)
    d_clamped = d_star.clamp(0, top_bin - 0.01)  # matches bbox2dist(reg_max=15)

    # ---- distributions at the matched locations
    p = dfl_probs(sel_logits.unsqueeze(0).transpose(1, 2).reshape(1, 4 * reg_max, M),
                  reg_max)                           # (1, 4, reg_max, M)
    p = p.permute(0, 3, 1, 2).squeeze(0)             # (M, 4, reg_max)
    st = distribution_stats(p, d_clamped, reg_max)

    # ---- decoded box at the matched location, letterbox px
    dec = st["expectation"]                          # (M, 4) ltrb, feature units
    px1 = (sel_anch[:, 0] - dec[:, 0]) * s
    py1 = (sel_anch[:, 1] - dec[:, 1]) * s
    px2 = (sel_anch[:, 0] + dec[:, 2]) * s
    py2 = (sel_anch[:, 1] + dec[:, 3]) * s

    gw = (gx2 - gx1).clamp(min=1e-6)
    gh = (gy2 - gy1).clamp(min=1e-6)
    rel = 0.25 * ((px1 - gx1).abs() / gw + (px2 - gx2).abs() / gw +
                  (py1 - gy1).abs() / gh + (py2 - gy2).abs() / gh)

    # ---- FPN level of the matched location
    lvl = torch.zeros(M, dtype=torch.long)
    for li, (lo, hi) in enumerate(level_bounds):
        lvl[(a_star >= lo) & (a_star < hi)] = li

    gain = meta["gain"]
    input_area = (gw * gh)
    orig_area = input_area / (gain ** 2)

    rows = []
    for m in range(M):
        r = {
            "image_id": meta["image_id"],
            "image_file": meta["file"],
            "gt_index": m,
            "gt_class": int(gt_cls_b[m].item()),
            "iou_star": float(iou_star[m]),
            "loc_index": int(a_star[m]),
            "fpn_level": int(lvl[m]),
            "stride": float(s[m]),
            "input_w_px": float(gw[m]),
            "input_h_px": float(gh[m]),
            "input_area_px2": float(input_area[m]),
            "original_area": float(orig_area[m]),
            "letterbox_gain": gain,
            "rel_boundary_error": float(rel[m]),
            "any_edge_clipped": bool(clipped[m].any()),
        }
        for e in range(4):
            n = EDGE_NAMES[e]
            r[f"d_star_{n}"] = float(d_star[m, e])
            r[f"nll_{n}"] = float(st["target_nll"][m, e])
            r[f"support_{n}"] = float(st["target_support_mass"][m, e])
            r[f"absbin_{n}"] = float(st["abs_decode_error"][m, e])
            r[f"entropy_{n}"] = float(st["entropy"][m, e])
            r[f"maxprob_{n}"] = float(st["max_prob"][m, e])
            r[f"clipped_{n}"] = bool(clipped[m, e])
        # object-level aggregates over edges (edges are not independent)
        for k in ("nll", "support", "absbin", "entropy"):
            r[k] = float(np.mean([r[f"{k}_{n}"] for n in EDGE_NAMES]))
        r["d_star_mean"] = float(np.mean([r[f"d_star_{n}"] for n in EDGE_NAMES]))
        rows.append(r)
    return rows


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="stop after N images, 0 = all")
    ap.add_argument("--out", required=True, help="output .parquet or .csv")
    a = ap.parse_args()

    print("=" * 78)
    print("Gate-0A: single-timestep localization baseline")
    print("T=1 makes the temporal pool the identity. This CANNOT test the veto")
    print("hypothesis. A negative result here does not reject it.")
    print("=" * 78)
    delta_min_from_geometry(verbose=True)

    model = YOLO(a.weights)
    net = model.model.cuda().eval()
    head = net.model[-1]
    reg_max, nc = head.reg_max, head.nc
    print(f"[model] head={type(head).__name__} reg_max={reg_max} nc={nc} nl={head.nl}")

    dl, data = make_loader(a.data, a.imgsz, a.batch, a.workers, a.split)

    rows, seen, warned_T = [], 0, False
    with torch.no_grad():
        for batch in dl:
            img = batch["img"].cuda(non_blocking=True).float() / 255
            B, _, H, W = img.shape

            with HeadLogitCapture(head) as cap:
                net(img)
            cap.assert_captured()

            if not warned_T:
                print(f"[model] captured T={cap.T}")
                if cap.T == 1:
                    print("[model] T=1 confirmed: temporal aggregation is the identity")
                warned_T = True

            post = cap.reconstruct_head_output()          # list of (B, no, H_i, W_i)
            x_cat = torch.cat([xi.view(B, head.no, -1) for xi in post], 2)
            reg_flat, _ = x_cat.split((4 * reg_max, nc), 1)   # (B, 4*reg_max, N)
            ref = decode_boxes(reg_flat, head.anchors, head.strides, reg_max, xywh=False)
            lb = level_index_bounds(cap)

            for si in range(B):
                idx = batch["batch_idx"] == si
                gt_n = xywh2xyxy(batch["bboxes"][idx]).cuda()
                if gt_n.numel():
                    gt_px = gt_n * torch.tensor([W, H, W, H], device=gt_n.device,
                                                dtype=gt_n.dtype)
                else:
                    gt_px = gt_n.reshape(0, 4)
                rp = batch["ratio_pad"][si]
                gain = float(rp[0][0]) if rp is not None else float(
                    min(H / batch["ori_shape"][si][0], W / batch["ori_shape"][si][1]))
                meta = {"image_id": seen, "file": str(batch["im_file"][si]), "gain": gain}
                rows += process_image(reg_flat[si], ref[si], gt_px,
                                      batch["cls"][idx], head.anchors, head.strides,
                                      reg_max, lb, meta)
                seen += 1

            if seen % 200 < a.batch:
                print(f"  {seen} images, {len(rows)} ground-truth rows")
            if a.limit and seen >= a.limit:
                break

    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        df.to_parquet(out, index=False)
    else:
        df.to_csv(out, index=False)

    meta = {
        "weights": a.weights, "data": a.data, "split": a.split,
        "imgsz": a.imgsz, "batch": a.batch, "limit": a.limit,
        "images": seen, "gt_objects": len(df),
        "reg_max": reg_max, "nc": nc, "T": cap.T,
        "delta_min": DELTA_MIN, "iou_floor": IOU_FLOOR,
        "coverage_taus": list(COVERAGE_TAUS),
        "matching": "oracle pre-NMS, class-agnostic, reference = post-mean logits",
        "coordinate_space": "letterboxed pixels; no scale_boxes",
        "scope": "H_A0 only; T=1 makes the veto hypothesis vacuous",
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\n[done] {seen} images, {len(df)} ground-truth rows -> {out}")
    print(f"[done] run metadata -> {out.with_suffix('.meta.json')}")

    # a single sanity read, not an analysis
    if len(df):
        print("\n[sanity] coverage over ALL ground truth")
        for t in COVERAGE_TAUS:
            print(f"   C({t}) = {(df.iou_star >= t).mean():.4f}")
        nun = int((df.iou_star < IOU_FLOOR).sum())
        print(f"[sanity] unlocalizable (I* < {IOU_FLOOR}): {nun} "
              f"({nun / len(df):.2%}) -- excluded from conditional analysis, "
              "retained in coverage")
        dup = 1 - df.groupby("image_id").loc_index.nunique().sum() / len(df)
        print(f"[sanity] duplicate-location rate: {dup:.4f}")
        print("\nRun gate0a_analyze.py for the actual analysis. Do not read "
              "conclusions from the lines above.")


if __name__ == "__main__":
    main()
