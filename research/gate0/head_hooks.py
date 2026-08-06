"""Capture per-timestep DFL logits from SpikeYOLO's SpikeDetect head.

Place at: research/gate0/head_hooks.py

WHY THIS EXISTS
---------------
SpikeDetect averages over the time axis AFTER the per-timestep spiking
cv2/cv3 branches have already produced box/class logits. A forward hook on
SpikeDetect itself only sees the POST-mean output; the per-timestep tensor is
a local variable. To reach it we hook cv2[i] and cv3[i] directly.

VERIFIED CODE FACTS THIS DEPENDS ON (research/CODE_FACTS.md, upstream dc51f35)
-----------------------------------------------------------------------------
yolo_spikformer.py:201-202
    cv2 = ModuleList(Sequential(SpikeConv, SpikeConv, SpikeConvWithoutBN(c2, 4*reg_max, 1)))
    cv3 = ModuleList(Sequential(SpikeConv, SpikeConv, SpikeConvWithoutBN(c3, nc, 1)))
  Every layer is 5D in / 5D out, shape (T, B, C, H, W).

yolo_spikformer.py:209-210
    x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 2)   # dim 2 = channel (5D)
    x[i] = x[i].mean(0)                                          # time reduction

yolo_spikformer.py:181  (SpikeDFL.forward)
    conv(x.view(b, 4, c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)
  view(b,4,c1,a) splits 4*reg_max channels into (4 sides, reg_max bins), so
      channel index c = side * reg_max + bin
  transpose(2,1) moves bins to dim 1, therefore softmax(1) is OVER BINS.
  conv weight is a frozen arange(reg_max), so the op is E[bin].

yolo_spikformer.py:223
    dbox = dist2bbox(dfl(box), anchors.unsqueeze(0), xywh=True, dim=1) * strides

tal.py dist2bbox
    lt, rb = distance.chunk(2, dim)   ->  side order is 0=left 1=top 2=right 3=bottom

COORDINATE SYSTEM
-----------------
`* strides` puts decoded boxes in LETTERBOXED PIXEL space (the model input
space), not original-image space. Ground truth from the dataloader is
normalised xywh relative to the same letterboxed image, so

    gt_xyxy_px = xywh2xyxy(batch['bboxes']) * (w, h, w, h)
    with (h, w) = batch['img'].shape[2:]

lands in the SAME space. No ops.scale_boxes is needed, and none must be added.

NEVER HARDCODE
--------------
reg_max, nc, the number of prediction locations, or the image size. With
rect=True (the val default) the letterboxed size varies per batch, so the
location count varies too. Read everything from the head object and from the
tensors at runtime.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------
# capture
# --------------------------------------------------------------------------

class HeadLogitCapture:
    """Context manager capturing per-timestep cv2/cv3 outputs of SpikeDetect.

    Usage:
        with HeadLogitCapture(head) as cap:
            out = model(img)
        cap.reg[i]  -> (T, B, 4*reg_max, H_i, W_i)
        cap.cls[i]  -> (T, B, nc,        H_i, W_i)

    Tensors are detached and kept on their original device. The caller is
    responsible for moving or freeing them; on a full val run this is the
    dominant memory cost, so capture in small batches.
    """

    def __init__(self, head, keep_on_cpu: bool = False):
        if not hasattr(head, "cv2") or not hasattr(head, "cv3"):
            raise TypeError(
                f"expected a SpikeDetect-like head with cv2/cv3, got {type(head).__name__}"
            )
        self.head = head
        self.keep_on_cpu = keep_on_cpu
        self.nl = head.nl
        self.reg_max = head.reg_max
        self.nc = head.nc
        self.reg = [None] * self.nl
        self.cls = [None] * self.nl
        self._handles = []

    def _mk(self, store, idx):
        def hook(_module, _inp, out):
            t = out.detach()
            # ANN Detect uses analog Conv and emits 4D (B,C,H,W). Promote to a
            # degenerate T=1 axis so downstream code is shape-agnostic. This is
            # exactly what T=1 means for SpikeDetect, where mean(0) is the
            # identity, so the two paths become directly comparable.
            if t.ndim == 4:
                t = t.unsqueeze(0)
            store[idx] = t.cpu() if self.keep_on_cpu else t
        return hook

    def __enter__(self):
        for i in range(self.nl):
            self._handles.append(self.head.cv2[i].register_forward_hook(self._mk(self.reg, i)))
            self._handles.append(self.head.cv3[i].register_forward_hook(self._mk(self.cls, i)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False

    def assert_captured(self):
        for i in range(self.nl):
            if self.reg[i] is None or self.cls[i] is None:
                raise RuntimeError(f"level {i} not captured; did the forward pass run?")
            if self.reg[i].ndim != 5:
                raise RuntimeError(
                    f"level {i} reg is {self.reg[i].ndim}D, expected 5D (T,B,C,H,W). "
                    "The head is probably not SpikeDetect."
                )
            c = self.reg[i].shape[2]
            if c != 4 * self.reg_max:
                raise RuntimeError(f"level {i} reg has {c} channels, expected {4 * self.reg_max}")
            if self.cls[i].shape[2] != self.nc:
                raise RuntimeError(
                    f"level {i} cls has {self.cls[i].shape[2]} channels, expected {self.nc}"
                )

    @property
    def T(self) -> int:
        self.assert_captured()
        return self.reg[0].shape[0]

    def reconstruct_head_output(self):
        """Rebuild what SpikeDetect produced, per level: cat then mean over time.

        Reproduces lines 209-210 exactly. Comparing this against the head's own
        output is the single strongest check that we hooked the right place.
        """
        self.assert_captured()
        return [
            torch.cat((self.reg[i], self.cls[i]), 2).mean(0)  # (B, no, H, W)
            for i in range(self.nl)
        ]

    def flatten_reg(self, t_index=None):
        """Concatenate regression logits across levels into (T, B, 4*reg_max, N).

        Location order matches SpikeDetect line 217 (level-major, then row-major
        within a level), which is the order make_anchors produces. This is what
        head.anchors / head.strides are indexed by.
        """
        self.assert_captured()
        parts = []
        for i in range(self.nl):
            r = self.reg[i] if t_index is None else self.reg[i][t_index : t_index + 1]
            Tt, B, C, H, W = r.shape
            parts.append(r.reshape(Tt, B, C, H * W))
        return torch.cat(parts, dim=3)


# --------------------------------------------------------------------------
# decode: exact replicas of the official path
# --------------------------------------------------------------------------

def dfl_probs(reg_logits: torch.Tensor, reg_max: int) -> torch.Tensor:
    """(B, 4*reg_max, N) -> (B, 4, reg_max, N) softmax over bins.

    Replicates SpikeDFL.forward's view/transpose/softmax. Kept separate from
    the expectation so the distribution SHAPE is directly inspectable, which is
    the whole point of this module.
    """
    b, c, n = reg_logits.shape
    if c != 4 * reg_max:
        raise ValueError(f"expected {4 * reg_max} channels, got {c}")
    # (b, 4, reg_max, n) -> (b, reg_max, 4, n), softmax over dim 1 (bins)
    p = reg_logits.view(b, 4, reg_max, n).transpose(2, 1).softmax(1)
    return p.transpose(2, 1)  # back to (b, 4, reg_max, n) for readability


def dfl_expectation(reg_logits: torch.Tensor, reg_max: int) -> torch.Tensor:
    """(B, 4*reg_max, N) -> (B, 4, N) expected bin index, in FEATURE-MAP units.

    Numerically identical to SpikeDFL.forward.
    """
    p = dfl_probs(reg_logits, reg_max)  # (b, 4, reg_max, n)
    bins = torch.arange(reg_max, dtype=p.dtype, device=p.device).view(1, 1, reg_max, 1)
    return (p * bins).sum(2)


def decode_boxes(reg_logits: torch.Tensor, anchors: torch.Tensor,
                 strides: torch.Tensor, reg_max: int, xywh: bool = False) -> torch.Tensor:
    """(B, 4*reg_max, N) -> (B, 4, N) boxes in LETTERBOXED PIXEL space.

    Replicates SpikeDetect line 223. `anchors` and `strides` must be the head's
    own head.anchors (2, N) and head.strides (1, N), populated after a forward
    pass. Do NOT recompute them; using the head's avoids any drift in
    make_anchors' meshgrid convention.

    Returns xyxy by default because ground truth is compared in xyxy.
    """
    d = dfl_expectation(reg_logits, reg_max)  # (B, 4, N) ltrb in feature units
    lt, rb = d.chunk(2, 1)
    a = anchors.unsqueeze(0)  # (1, 2, N)
    x1y1 = a - lt
    x2y2 = a + rb
    if xywh:
        box = torch.cat(((x1y1 + x2y2) / 2, x2y2 - x1y1), 1)
    else:
        box = torch.cat((x1y1, x2y2), 1)
    return box * strides


# --------------------------------------------------------------------------
# distribution diagnostics
# --------------------------------------------------------------------------

def dfl_soft_target(y: torch.Tensor, reg_max: int) -> torch.Tensor:
    """Continuous target -> the two-adjacent-bin soft distribution used by DFL.

    q_y = (r - y) * delta_l + (y - l) * delta_r,  l = floor(y), r = l + 1

    y is in FEATURE-MAP units (i.e. pixel distance divided by stride), the same
    units dfl_expectation returns. Values are clamped into [0, reg_max - 1].
    """
    y = y.clamp(0, reg_max - 1 - 1e-6)
    l = y.floor().long()
    r = (l + 1).clamp(max=reg_max - 1)
    wr = y - l.to(y.dtype)
    wl = 1.0 - wr
    q = torch.zeros(*y.shape, reg_max, dtype=y.dtype, device=y.device)
    q.scatter_(-1, l.unsqueeze(-1), wl.unsqueeze(-1))
    q.scatter_add_(-1, r.unsqueeze(-1), wr.unsqueeze(-1))
    return q


def distribution_stats(p: torch.Tensor, y: torch.Tensor | None, reg_max: int,
                       eps: float = 1e-12) -> dict:
    """Sharpness and target-aware statistics for DFL distributions.

    p: (..., reg_max) probabilities over bins, last dim normalised.
    y: (...) continuous target in feature-map units, or None to skip
       target-aware terms.

    Entropy alone is NOT sufficient: a distribution can be confidently wrong.
    Every sharpness number here must be read alongside the target-aware ones.
    """
    logp = (p + eps).log()
    out = {
        "entropy": -(p * logp).sum(-1),
        "max_prob": p.max(-1).values,
        "argmax": p.argmax(-1),
    }
    bins = torch.arange(reg_max, dtype=p.dtype, device=p.device)
    mean = (p * bins).sum(-1)
    out["expectation"] = mean
    out["std"] = ((p * (bins - mean.unsqueeze(-1)) ** 2).sum(-1)).sqrt()

    if y is not None:
        q = dfl_soft_target(y, reg_max)
        out["target_nll"] = -(q * logp).sum(-1)
        l = y.clamp(0, reg_max - 1 - 1e-6).floor().long()
        r = (l + 1).clamp(max=reg_max - 1)
        out["target_support_mass"] = (
            p.gather(-1, l.unsqueeze(-1)) + p.gather(-1, r.unsqueeze(-1))
        ).squeeze(-1)
        out["decode_error"] = mean - y
        out["abs_decode_error"] = (mean - y).abs()
    return out


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Jensen-Shannon divergence over the last dim. Symmetric, bounded by ln 2."""
    m = 0.5 * (p + q)
    kl = lambda a, b: (a * ((a + eps).log() - (b + eps).log())).sum(-1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)
