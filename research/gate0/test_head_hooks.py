"""Self-verification for head_hooks.py. Run this BEFORE looking at any result.

Place at: research/gate0/test_head_hooks.py
Run:      python research/gate0/test_head_hooks.py

Uses random input only. No dataset, no checkpoint required. The point is to
verify the mechanism in isolation, so that when we later attach real data any
discrepancy is attributable to the data path and not to the decode path.

Requires a GPU: tasks.py:241 hardcodes .cuda() inside DetectionModel.__init__,
so full-model construction fails on CPU (research/CODE_FACTS.md section 6).

THREE LAYERS
------------
1. capture   the hooked tensors have the right shape and reconstruct the
             head's own output exactly
2. decode    our DFL and box decode are element-wise identical to the official
             SpikeDFL / dist2bbox path
3. semantics the channel layout, bin ordering and side ordering are what we
             think they are, checked with hand-built tensors

A failure in layer 1 means we hooked the wrong place and every downstream
number is meaningless.
"""

from __future__ import annotations

import sys
import traceback

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from head_hooks import (  # noqa: E402
    HeadLogitCapture, dfl_probs, dfl_expectation, decode_boxes,
    dfl_soft_target, distribution_stats,
)

from ultralytics.nn.tasks import DetectionModel  # noqa: E402
from ultralytics.utils.tal import dist2bbox  # noqa: E402


RESULTS = []


def check(name):
    def deco(fn):
        def run():
            try:
                fn()
                RESULTS.append((name, True, ""))
                print(f"  PASS  {name}")
            except Exception as e:
                RESULTS.append((name, False, f"{type(e).__name__}: {e}"))
                print(f"  FAIL  {name}")
                traceback.print_exc()
        run.__name__ = fn.__name__
        return run
    return deco


def build(cfg="snn_yolov8s.yaml", nc=80, imgsz=640, batch=2):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required: this fork hardcodes .cuda() in DetectionModel")
    m = DetectionModel(cfg, ch=3, nc=nc, verbose=False).cuda().eval()
    x = torch.randn(batch, 3, imgsz, imgsz, device="cuda")
    return m, x


# ---------------------------------------------------------------- layer 1

@check("L1.shapes: hooked tensors are 5D with dynamic channel counts")
def test_shapes():
    m, x = build()
    head = m.model[-1]
    with HeadLogitCapture(head) as cap, torch.no_grad():
        m(x)
    cap.assert_captured()
    assert cap.T >= 1
    for i in range(head.nl):
        Tt, B, C, H, W = cap.reg[i].shape
        assert C == 4 * head.reg_max, f"level {i}: {C} != {4 * head.reg_max}"
        assert cap.cls[i].shape[2] == head.nc
        assert cap.reg[i].shape[:2] == cap.cls[i].shape[:2]
        assert (H, W) == cap.cls[i].shape[3:]
    # never assume 8400 or 640
    n = sum(cap.reg[i].shape[3] * cap.reg[i].shape[4] for i in range(head.nl))
    print(f"        T={cap.T}  reg_max={head.reg_max}  nc={head.nc}  locations={n}")


@check("L1.reconstruction: cat(cv2,cv3,dim=2).mean(0) == head output")
def test_reconstruction():
    m, x = build()
    head = m.model[-1]
    with HeadLogitCapture(head) as cap, torch.no_grad():
        out = m(x)
    assert isinstance(out, (list, tuple)) and len(out) > 1, "eval mode should return (y, x)"
    official = out[1]
    ours = cap.reconstruct_head_output()
    assert len(ours) == len(official)
    for i, (a, b) in enumerate(zip(ours, official)):
        assert a.shape == b.shape, f"level {i}: {a.shape} vs {b.shape}"
        err = (a - b).abs().max().item()
        assert err < 1e-5, f"level {i}: max abs err {err:.3e}"
        print(f"        level {i}: shape {tuple(a.shape)}  max_err {err:.2e}")


@check("L1.T=1 identity: mean(0) equals squeeze(0) exactly")
def test_t1_identity():
    m, x = build()
    head = m.model[-1]
    with HeadLogitCapture(head) as cap, torch.no_grad():
        m(x)
    if cap.T != 1:
        print(f"        skipped, T={cap.T}")
        return
    for i in range(head.nl):
        t = torch.cat((cap.reg[i], cap.cls[i]), 2)
        err = (t.mean(0) - t.squeeze(0)).abs().max().item()
        assert err == 0.0, f"level {i}: mean(0) != squeeze(0), err {err}"
    print("        confirmed: at T=1 the geometric pool is vacuous")


# ---------------------------------------------------------------- layer 2

def _official_box_split(head, post_mean):
    """Rebuild the (B, 4*reg_max, N) box tensor exactly as line 217/222 does."""
    shape = post_mean[0].shape
    x_cat = torch.cat([xi.view(shape[0], head.no, -1) for xi in post_mean], 2)
    box, _cls = x_cat.split((head.reg_max * 4, head.nc), 1)
    return box


@check("L2.dfl: our dfl_expectation == official SpikeDFL.forward")
def test_dfl_matches():
    m, x = build()
    head = m.model[-1]
    with torch.no_grad():
        out = m(x)
    box = _official_box_split(head, out[1])
    with torch.no_grad():
        official = head.dfl(box)
        ours = dfl_expectation(box, head.reg_max)
    assert ours.shape == official.shape, f"{ours.shape} vs {official.shape}"
    err = (ours - official).abs().max().item()
    assert err < 1e-5, f"max abs err {err:.3e}"
    print(f"        shape {tuple(ours.shape)}  max_err {err:.2e}")


@check("L2.probs: dfl_probs rows sum to 1 and match softmax over the bin axis")
def test_probs_normalised():
    m, x = build()
    head = m.model[-1]
    with torch.no_grad():
        out = m(x)
    box = _official_box_split(head, out[1])
    p = dfl_probs(box, head.reg_max)  # (B, 4, reg_max, N)
    assert p.shape[1] == 4 and p.shape[2] == head.reg_max
    s = p.sum(2)
    err = (s - 1).abs().max().item()
    assert err < 1e-5, f"bins do not sum to 1, max dev {err:.3e}"
    # expectation from probs must equal dfl_expectation
    bins = torch.arange(head.reg_max, dtype=p.dtype, device=p.device).view(1, 1, -1, 1)
    e1 = (p * bins).sum(2)
    e2 = dfl_expectation(box, head.reg_max)
    assert (e1 - e2).abs().max().item() < 1e-6


@check("L2.decode: our decode_boxes == official dist2bbox * strides")
def test_decode_matches():
    m, x = build()
    head = m.model[-1]
    with torch.no_grad():
        out = m(x)
    box = _official_box_split(head, out[1])
    with torch.no_grad():
        d = head.dfl(box)
        official_xywh = dist2bbox(d, head.anchors.unsqueeze(0), xywh=True, dim=1) * head.strides
        ours_xywh = decode_boxes(box, head.anchors, head.strides, head.reg_max, xywh=True)
    err = (ours_xywh - official_xywh).abs().max().item()
    assert err < 1e-4, f"xywh max abs err {err:.3e}"
    # xyxy variant must be a consistent transform of the same box
    ours_xyxy = decode_boxes(box, head.anchors, head.strides, head.reg_max, xywh=False)
    cx, cy, w, h = official_xywh.unbind(1)
    ref = torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), 1)
    err2 = (ours_xyxy - ref).abs().max().item()
    assert err2 < 1e-3, f"xyxy max abs err {err2:.3e}"
    print(f"        xywh_err {err:.2e}  xyxy_err {err2:.2e}")


@check("L2.pixel space: decoded boxes lie inside the letterboxed image")
def test_decode_in_pixel_space():
    imgsz = 640
    m, x = build(imgsz=imgsz)
    head = m.model[-1]
    with torch.no_grad():
        out = m(x)
    box = _official_box_split(head, out[1])
    xyxy = decode_boxes(box, head.anchors, head.strides, head.reg_max, xywh=False)
    # untrained/random input, so only sanity-check the ORDER OF MAGNITUDE:
    # values must be pixel-scale, not feature-map-scale
    med = xyxy.abs().median().item()
    assert 1.0 < med < 4 * imgsz, f"median |coord| = {med:.2f}, not pixel scale"
    print(f"        median |coord| = {med:.1f} px (imgsz {imgsz})")


# ---------------------------------------------------------------- layer 3

@check("L3.layout: channel index == side * reg_max + bin")
def test_channel_layout():
    reg_max, n = 16, 5
    B = 1
    logits = torch.full((B, 4 * reg_max, n), -20.0)
    # put side s's mass on bin (3 * s + 1)
    want = []
    for s in range(4):
        b = 3 * s + 1
        logits[:, s * reg_max + b, :] = 20.0
        want.append(float(b))
    e = dfl_expectation(logits, reg_max)  # (B, 4, n)
    got = e[0, :, 0].tolist()
    for s in range(4):
        assert abs(got[s] - want[s]) < 1e-3, f"side {s}: got {got[s]:.4f} want {want[s]}"
    print(f"        expectations {['%.3f' % g for g in got]} == bins {want}")


@check("L3.sides: side order from dist2bbox chunk is 0=left 1=top 2=right 3=bottom")
def test_side_order():
    reg_max, n = 16, 1
    logits = torch.full((1, 4 * reg_max, n), -20.0)
    for s, b in enumerate([1, 2, 3, 4]):  # l=1, t=2, r=3, b=4
        logits[:, s * reg_max + b, :] = 20.0
    anchors = torch.tensor([[10.0], [20.0]])   # (2, N) = (x, y)
    strides = torch.ones(1, n)
    xyxy = decode_boxes(logits, anchors, strides, reg_max, xywh=False)[0, :, 0]
    # x1 = ax - l = 10 - 1 = 9 ; y1 = ay - t = 20 - 2 = 18
    # x2 = ax + r = 10 + 3 = 13; y2 = ay + b = 20 + 4 = 24
    exp = torch.tensor([9.0, 18.0, 13.0, 24.0])
    err = (xyxy - exp).abs().max().item()
    assert err < 1e-3, f"got {xyxy.tolist()} want {exp.tolist()}"
    print(f"        xyxy {['%.1f' % v for v in xyxy.tolist()]} == {exp.tolist()}")


@check("L3.stride: multiplying by stride scales feature units to pixels")
def test_stride_scaling():
    reg_max, n = 16, 1
    logits = torch.full((1, 4 * reg_max, n), -20.0)
    for s in range(4):
        logits[:, s * reg_max + 2, :] = 20.0  # every side = 2 feature units
    anchors = torch.tensor([[0.0], [0.0]])
    for st in (8.0, 16.0, 32.0):
        strides = torch.full((1, n), st)
        xyxy = decode_boxes(logits, anchors, strides, reg_max, xywh=False)[0, :, 0]
        exp = torch.tensor([-2 * st, -2 * st, 2 * st, 2 * st])
        assert (xyxy - exp).abs().max().item() < 1e-3, f"stride {st}: {xyxy.tolist()}"
    print("        strides 8/16/32 all scale linearly")


@check("L3.soft target: q_y puts (r-y) on floor(y) and (y-l) on floor(y)+1")
def test_soft_target():
    reg_max = 16
    y = torch.tensor([3.0, 3.25, 3.5, 3.75, 0.0, 14.9])
    q = dfl_soft_target(y, reg_max)
    assert (q.sum(-1) - 1).abs().max().item() < 1e-5, "soft target not normalised"
    # expectation of the soft target must return y
    bins = torch.arange(reg_max, dtype=q.dtype)
    back = (q * bins).sum(-1)
    err = (back - y.clamp(0, reg_max - 1 - 1e-6)).abs().max().item()
    assert err < 1e-4, f"E[q_y] != y, max err {err:.3e}"
    # exact bins for y=3.25
    assert abs(q[1, 3].item() - 0.75) < 1e-5 and abs(q[1, 4].item() - 0.25) < 1e-5
    print(f"        E[q_y] reproduces y, max err {err:.2e}")


@check("L3.stats: entropy and target terms behave as expected on hand cases")
def test_distribution_stats():
    reg_max = 16
    sharp = torch.full((1, reg_max), 1e-8)
    sharp[0, 4] = 1.0
    sharp = sharp / sharp.sum(-1, keepdim=True)
    flat = torch.full((1, reg_max), 1.0 / reg_max)
    y = torch.tensor([4.0])

    s = distribution_stats(sharp, y, reg_max)
    f = distribution_stats(flat, y, reg_max)

    assert s["entropy"].item() < f["entropy"].item(), "sharp must have lower entropy"
    assert abs(f["entropy"].item() - torch.tensor(float(reg_max)).log().item()) < 1e-3
    assert s["target_nll"].item() < f["target_nll"].item()
    assert s["target_support_mass"].item() > 0.99
    assert abs(s["abs_decode_error"].item()) < 1e-3

    # confidently WRONG: sharp but on the wrong bin. Entropy is low yet NLL is high.
    wrong = torch.full((1, reg_max), 1e-8)
    wrong[0, 12] = 1.0
    wrong = wrong / wrong.sum(-1, keepdim=True)
    w = distribution_stats(wrong, y, reg_max)
    assert w["entropy"].item() < f["entropy"].item(), "wrong-but-sharp still has low entropy"
    assert w["target_nll"].item() > f["target_nll"].item(), \
        "target_nll must expose confidently-wrong distributions"
    print("        entropy alone cannot distinguish sharp-correct from sharp-wrong; "
          "target_nll can")


# ---------------------------------------------------------------- run

def main():
    print("\n=== layer 1: capture ===")
    test_shapes(); test_reconstruction(); test_t1_identity()
    print("\n=== layer 2: decode ===")
    test_dfl_matches(); test_probs_normalised()
    test_decode_matches(); test_decode_in_pixel_space()
    print("\n=== layer 3: semantics ===")
    test_channel_layout(); test_side_order(); test_stride_scaling()
    test_soft_target(); test_distribution_stats()

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print("\n" + "=" * 60)
    for name, ok, msg in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
        if msg:
            print(f"      {msg}")
    print("=" * 60)
    print(f"{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    if n_fail:
        print("\nDO NOT PROCEED. Fix the failures before dumping any data.")
    else:
        print("\nDecode path verified. Safe to attach real data.")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
