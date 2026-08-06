# Gate-0A result: the small-object localization gap is grid geometry, not quantisation

Date: 2026-08-06  |  Machine: datascience-44, RTX A5000
Data: COCO val2017, 5000 images, T=1 checkpoints
Matching: oracle pre-NMS, class-agnostic, reference = post-mean logits
Population: conditional on I* >= 0.3 (35302 SNN / 35340 ANN objects)
Statistics: image-cluster bootstrap, 10000 resamples, seed 0
Threshold: delta_min = 0.0670, derived geometrically before any run

## Verdict

| model | absbin small/large | geometry explains | rel_small | rel_large |
|---|---:|---:|---:|---:|
| SpikeYOLO-s (SNN, 23.15M) | 1.234 | 96.5% | 0.1010 | 0.0164 |
| YOLOv8s (ANN, 11.17M) | 1.199 | 97.2% | 0.0969 | 0.0192 |

Small objects have 5 to 6 times the relative boundary error of large objects
in BOTH models, but 96 to 97 percent of that gap is predicted by

    E_rel ~ E_bin * stride / object_side

alone. In feature-map units the DFL head is nearly as accurate on small objects
as on large ones (absbin 0.194 vs 0.157 for the SNN). The deficit comes from
one P3 cell covering 8 pixels while the object is only a dozen or so wide.

## Hypothesis A is falsified

Hypothesis A predicted that spike quantisation flattens the DFL distribution
for small objects. The data show the opposite direction on every distribution
metric:

| metric (small minus large, SNN) | point | CI95 | direction |
|---|---:|---|---|
| target_nll | -0.0293 | [-0.0384, -0.0205] | small BETTER |
| target_support_mass | +0.0374 | [+0.0340, +0.0408] | small BETTER |
| entropy | -0.1618 | [-0.1685, -0.1551] | small SHARPER |
| abs bin error | +0.0368 | [+0.0309, +0.0426] | small slightly worse |
| rel boundary error | +0.0846 | [+0.0821, +0.0871] | small much worse |

Distributions are not flatter for small objects. They are sharper and put more
mass on the correct bins. Only the relative boundary error is worse, and that
is geometry.

## No spiking-specific deficit

SNN minus ANN within each band:

    small   absbin +0.0079   rel +0.0041   nll +0.0111
    medium  absbin +0.0161   rel -0.0015   nll +0.0302
    large   absbin +0.0020   rel -0.0028   nll +0.0499

If quantisation harmed small objects specifically, the absbin penalty would be
largest for small. It is largest for MEDIUM. The small-band rel penalty of
+0.0041 is 6 percent of delta_min.

Coverage is also nearly identical: for small objects C(0.75) is 0.5036 (SNN)
against 0.5137 (ANN). Half of all small ground truth has no pre-NMS location
reaching IoU 0.75 in either model.

## What this does NOT establish

- Nothing about the T=4 veto hypothesis. At T=1 mean(0) is the identity
  (CODE_FACTS section 14), so the geometric pool is vacuous here. This result
  neither supports nor refutes it.
- The two models are NOT architecture-matched: 11.17M vs 23.15M parameters,
  different backbone, different training recipe. Only the within-model RATIOS
  (small/large) and the geometry-explained fraction are safely comparable.
- Size bands use BOX area; official AP_S uses SEGMENTATION area, so these bands
  do not partition objects the same way pycocotools does.
- Relative boundary error was selected on: locations were chosen by argmax IoU,
  and rel error is a monotone transform of that IoU. It is therefore a BEST
  CASE figure. The bias compresses differences, so a surviving deficit is
  strong evidence and its absence is inconclusive.
- Size, FPN level and d* are almost perfectly collinear in this data (P3 holds
  9575 small vs 210 large objects; P5 holds zero small). CONTROL A and B
  therefore cannot separate them, and their signs disagree. No claim of the
  form "the effect survives controlling for X" is supported.

## Consequence for the research programme

The cheap T=1-testable alternative to the veto hypothesis is closed. The
small-object gap on COCO is a resolution problem shared with ordinary ANN
detectors, not a spiking one. Any remaining spiking-specific claim has to come
from Gate-0B, which requires training a T=4 model first.
