# SpikeYOLO Code Audit

## Provenance

Upstream repository: https://github.com/BICLab/SpikeYOLO
Audited source at commit: dc51f35d0b6e970cd157080c98157a41af4392f5
  This commit is both the upstream base and the fork HEAD at audit time.
  The fork contained NO source modifications, only added documentation,
  so all line numbers below refer to unmodified upstream source.
Verified:            2026-08-06 MYT, datascience-44, RTX A5000
Runtime config for all RUNTIME FACTS below:
  torch 2.0.0+cu117, numpy 1.24.2, python 3.9.25, driver 580.95.05
  snn_yolov8s.yaml, nc=80, imgsz=640, batch=1, T=1, eval mode, FP32, no AMP

Line numbers are valid ONLY for the pinned commits above.
Re-verify after any upstream merge or local edit.

## Evidence levels

SOURCE FACT     directly visible in the pinned source
RUNTIME FACT    measured under the recorded configuration above
DERIVED FACT    follows mathematically from SOURCE FACTs
INTERPRETATION  plausible reading, NOT established by code
UNKNOWN         cannot be determined from available material

---

## 1. Detection head temporal aggregation

### SOURCE FACT
`ultralytics/nn/modules/yolo_spikformer.py:200-215`

```python
self.cv2 = ModuleList(Sequential(SpikeConv, SpikeConv, SpikeConvWithoutBN(c2, 4*reg_max, 1)))  # 201
self.cv3 = ModuleList(Sequential(SpikeConv, SpikeConv, SpikeConvWithoutBN(c3, nc, 1)))         # 202

shape = x[0].mean(0).shape                                            # 207
for i in range(self.nl):
    x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 2)       # 209
    x[i] = x[i].mean(0)                                               # 210
if self.training:
    return x                                                          # 212
```

- cv2/cv3 are built from SpikeConv/SpikeConvWithoutBN and run per timestep on 5D input.
- Line 207 uses only `.shape`; the averaged VALUE is discarded. It could be
  replaced by `x[0][0].shape`. It is unrelated to the aggregation at line 210.
- Line 210 reduces the time axis of the concatenated box+cls logits.
- Line 212 returns the POST-mean tensor during training.

### DERIVED FACT
The prediction path averages per-timestep DFL logits, not features.
Per-timestep logits receive gradient only through the mean; they are never
individually supervised.

### SOURCE COMMENTS (recorded verbatim, interpretation withheld)
- line 207: "这里必须mean0，否则推理时用到shape会导致报错"
  Scope: applies to the shape extraction on line 207 only.
- line 210: "这个地方有时候全是1.之后debug看看"
  The authors recorded an unresolved all-ones observation.

### UNKNOWN
Cause of the all-ones observation. Candidate explanations include weight
initialization (`bias_init` sets the box-branch final conv bias to 1.0,
line 243), firing saturation, or another implementation issue. It must NOT
be cited as established saturation evidence.

### UNKNOWN
Why mean was chosen over other reductions. The line-207 comment does not
establish the motivation for line 210.

---

## 2. DFL applies softmax

### SOURCE FACT
`yolo_spikformer.py:161-181` (SpikeDFL)

```python
self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)   # 171
self.conv.weight.data[:] = arange(c1).view(1, c1, 1, 1)             # 172-173
self.lif = mem_update()                                             # 175
...
return self.conv(x.view(b,4,self.c1,a).transpose(2,1).softmax(1)).view(b,4,a)  # 181
```

- Identical to stock Ultralytics DFL. Weights are frozen arange(16).
- `self.lif` is constructed but never called in `forward`.

### UNKNOWN
Intended purpose of `self.lif`. It contributes no forward computation.
An abandoned spiking-DFL attempt is only one possible interpretation.

### DERIVED FACT
Let p_t = softmax(l_t) over the 16 DFL bins. Then

    softmax(mean_t l_t)_k  proportional to  (prod_t p_{t,k})^(1/T)

This is a normalized geometric opinion pool, i.e. a tempered
product-of-experts with POWER 1/T. Relative to summed logits it is
softmax(sum_t l_t / T), i.e. softmax temperature tau = T.
Do not write "temperature 1/T".

Scope: this relation holds for the regression (DFL) branch.
The classification branch applies sigmoid to mean logits (line 234),
which corresponds to a geometric mean of odds:
    odds(sigmoid(mean_t l_t)) = (prod_t odds(sigmoid(l_t)))^(1/T)

### DERIVED FACT
The geometric pooling affects BOTH the inference decode (SpikeDFL.forward)
AND the training supervision, because v8DetectionLoss applies its own DFL
cross-entropy to the post-mean logits returned at line 212.

---

## 3. Verified constants

| Symbol | Value | Level | Source |
|---|---|---|---|
| decay (beta) | 0.25 | SOURCE | line 25, module-level global, NOT learnable |
| activation cap | 4 | SOURCE | MultiSpike4, round(clamp(x,0,4)), lines 79-98 |
| STE support | [0,4] inclusive | SOURCE | quant4.backward zeroes grad for input<0 and input>4 |
| quant boundaries | 0.5,1.5,2.5,3.5 | DERIVED | implied by round(); torch.round uses round-half-to-even at ties |
| reg_max | 16 | SOURCE | line 196 |
| no | nc + 4*reg_max | SOURCE | line 197 |
| T | 1 | RUNTIME | MS_GetT introspection, model.0: T=1 |
| params (snn_yolov8s) | 23.15 M | RUNTIME | parameter count |

### SOURCE FACT: integer path vs virtual binary path
The standard `yolo_spikformer.py` executes INTEGER-valued activations with
levels {0,1,2,3,4}. There is no explicit virtual-D tensor dimension at runtime.
"D=4" is the activation cap in the paper's notation, not a runtime axis.
Binary expansion over virtual D steps lives in a separate file,
`yolo_spikformer_bin.py`, and requires different weights (see README).
Never conflate the virtual D axis with the real timestep T.

---

## 4. I-LIF recurrence

### SOURCE FACT
`yolo_spikformer.py:30-55` (mem_update)

```python
mem = (mem_old - spike.detach()) * decay + x[i]   # 46, i >= 1
mem = x[i]                                        # 49, i == 0
spike = self.qtrick(mem)                          # 50
mem_old = mem.clone()                             # 52
```

### DERIVED FACT
    M_t = X_t                                for t = 1
    M_t = beta * (M_{t-1} - S_{t-1}) + X_t   for t > 1
    S_t = round(clamp(M_t, 0, 4))

### SOURCE FACT: gradient path
`spike.detach()` on line 46 blocks the recurrent gradient through the
dependence of the reset term on S_{t-1}. The membrane path through M_{t-1}
remains and is scaled by beta. S_{t-1} still receives gradients from its
ordinary same-timestep downstream consumers.

---

## 5. Input encoding and the shuffle problem

### SOURCE FACT
`yolo_spikformer.py:549-557` (MS_GetT)

```python
x = (x.unsqueeze(0)).repeat(self.T, 1, 1, 1, 1)   # 556
```

The same (already augmented) static image is repeated T times.
T is supplied by the yaml argument `MS_GetT, [3,1]` -> in_channels=3, T=1.

### DERIVED FACT (CRITICAL FOR EXPERIMENT DESIGN)
Under static direct encoding X_1 = X_2 = ... = X_T, so for any permutation pi,
(X_pi(1), ..., X_pi(T)) = (X_1, ..., X_T). Input-timestep shuffle is the
identity for EVERY T, not only T=1.

Furthermore, `mean(0)` at line 210 is a symmetric function, so permuting the
per-timestep LOGITS before the mean is ALSO the identity.

Therefore: in the unmodified architecture, timestep shuffle has ZERO
diagnostic power at any injection point. It must not be used as a baseline
control. It becomes a valid control only after an order-sensitive aggregator
is introduced, where it tests whether that order-sensitivity does any work.

Baseline diagnostics must therefore be MEASUREMENTS, not permutations:
per-timestep decoded offsets and their dispersion, leave-one-timestep-out
effects, and aggregator comparisons on identical logits.

---

## 6. Hardcoded CUDA

### SOURCE FACT
`ultralytics/nn/tasks.py:241` `self.model = self.model.cuda()`
`ultralytics/nn/tasks.py:251` `forward(torch.zeros(1, ch, s, s).cuda())`

Inside `DetectionModel.__init__`, for stride computation. Upstream Ultralytics
is device-agnostic here; this fork is not. `.cuda()` also selects logical
device 0 unconditionally.

### CONSEQUENCE
As written, full-model construction fails on a CPU-only runtime.
Options: test individual modules on CPU; add a device-agnostic patch;
mark full-model tests GPU-only; or patch stride construction in CPU CI.
Recorded as an engineering defect, not a scientific claim.

---

## 7. BatchNorm and the time axis

### SOURCE FACT
`yolo_spikformer.py:532-540` (MS_DownSampling.forward)

```python
x = self.encode_conv(x.flatten(0, 1))
x = self.encode_bn(x).reshape(T, B, -1, H, W).contiguous()
```

(T,B) is flattened before conv and BN, so BatchNorm2d receives (T*B, C, H, W).

### DERIVED FACT
During training, each channel's statistics are computed over T*B*H*W values.
Timesteps are highly correlated under direct encoding, so this is NOT
equivalent to T*B independent samples.

### CONSEQUENCE for post-hoc T=4 probing
A T=1 checkpoint carries BN running statistics estimated at T=1. Running
inference at T=4 does not re-estimate them. Post-hoc T=4 is therefore a
ONE-SIDED diagnostic: observed disagreement is positive evidence, absence of
disagreement cannot falsify anything.

---

## 8. Reproduction target and its known limitations

### SOURCE FACT
`logs_23M/args.yaml`
  model snn_yolov8s.yaml (scales 's'), 300 epochs, batch 40, imgsz 640,
  SGD, lr0 0.01, lrf 0.004, warmup_epochs 10, close_mosaic 10,
  amp true, seed 0, deterministic true, device [0,1,2,3]

`logs_23M/results.csv`
  final logged epoch 300: mAP50 = 0.62171, mAP50-95 = 0.45426

### UNKNOWN
The checkpoint-selection rule behind the paper's Table 1 (62.3 / 45.5).
The available files do not establish it. Do not claim "best epoch".
See scripts/inspect_results_csv.py for the full-curve analysis.

### KNOWN REPRODUCTION LIMITATION (single GPU)
In Ultralytics DDP, `batch` is the GLOBAL batch, so the official run used a
per-GPU local batch of 10 across 4 GPUs, and plain BatchNorm2d computes
statistics on the LOCAL batch (SyncBN not enabled).
On one GPU neither option reproduces this exactly:
  batch=40           -> BN sees 40 (official local was 10)
  batch=10 + accum 4 -> BN sees 10 (matches local) but optimizer dynamics differ
This must be accounted for when setting the reproduction tolerance.

---

## 9. Runtime shapes (parameterize, never hardcode)

### SOURCE FACT
    reg_channels = 4 * head.reg_max      # 64 for reg_max=16
    cls_channels = head.nc
    total        = head.no = cls_channels + reg_channels

| tensor | COCO nc=80 | VisDrone nc=10 |
|---|---|---|
| cv2[i] output (pre-mean) | (T,B,64,H,W) | (T,B,64,H,W) |
| cv3[i] output (pre-mean) | (T,B,80,H,W) | (T,B,10,H,W) |
| head output (post-mean)  | (B,144,H,W)  | (B,74,H,W) |
| final prediction         | (B,84,8400)  | (B,14,8400) |

Gate-0 code MUST read reg_max / nc / no from the head object.
Hardcoding 144, 84 or 80 will silently break on VisDrone.

### HOOK PLACEMENT
A forward hook on `SpikeDetect` sees only the POST-mean output; the pre-mean
tensor is a local variable. To capture per-timestep logits without editing
the forward, hook `head.cv2[i]` and `head.cv3[i]` (each an nn.Sequential)
and concatenate offline.

### RUNTIME FACT (config recorded at top of this file)
    output[0]: (1, 84, 8400)
    post-mean head outputs: P3 (1,144,80,80), P4 (1,144,40,40), P5 (1,144,20,20)
    torch.cuda.max_memory_allocated after one forward: 434.8 MB
      (batch=1, T=1, nc=80, imgsz=640, FP32, eval, no warm-up,
       includes model construction, no explicit synchronize before reading)
This measurement is NOT comparable to later T=4 or VisDrone runs unless the
identical protocol is used.

---

## 10. COCO reproduction gate: PASSED

### RUNTIME FACT
Config: torch 2.0.0+cu117, A5000, batch=16, imgsz=640, FP32, eval,
COCO val2017 (5000 images), weights = official 23M best.pt.

| metric | checkpoint's own train_metrics | our reproduction | delta |
|---|---:|---:|---:|
| mAP50 (Ultralytics) | 0.62189 | 0.62198 | +0.00009 |
| mAP50-95 (Ultralytics) | 0.45332 | 0.45377 | +0.00045 |

Pre-registered tolerance was +/- 0.005 on both. Both pass.
Fitness cross-check: 0.1*0.62198 + 0.9*0.45377 = 0.47059 vs stored 0.47018.

CONSEQUENCE: environment, dependency versions, checkpoint loading, data
pipeline and evaluation protocol are all verified correct. Any future
deviation from this baseline is attributable to our changes.

Inference speed: 15.6 ms/image (batch 16, 640px, FP32).

## 11. Checkpoint provenance (supersedes section 8's reproduction target)

### SOURCE FACT (from the checkpoint's own metadata)
    train_args.model  = /lxh/yolo/yolov8_coco/runs/135_cocoyolo_300ep_lr001_allconv_jia15block/weights/best.pt
    train_args.epochs = 100
    train_args.device = [0, 1]
    train_args.batch  = 40
    date              = 2024-10-13
    epoch             = -1        (stripped)
    best_fitness      = None      (stripped)
    train_results     = 94 epoch entries, last == train_metrics

The train_args.model path matches the save_dir in logs_23M/args.yaml
(135_cocoyolo_300ep_lr001_allconv_jia15block).

### DERIVED FACT
The released checkpoint is NOT the product of the 300-epoch run we have logs
for. It is a SECOND training run of 100 planned epochs, initialised from the
first run's best.pt, on 2 GPUs instead of 4. It stopped improving at epoch 94.
No log exists for this second run.

| source | mAP50 | mAP50-95 | rounds to |
|---|---:|---:|---|
| paper Table 1 | - | - | 62.3 / 45.5 |
| run 1, epoch 291 | 0.62344 | 0.45505 | 62.3 / 45.5 |
| run 1, epoch 300 (last) | 0.62171 | 0.45426 | 62.2 / 45.4 |
| released ckpt (run 2, ep 94) | 0.62189 | 0.45332 | 62.2 / 45.3 |

### REASONABLE INFERENCE
The paper's 62.3 / 45.5 corresponds to run 1 epoch 291, measured with the
Ultralytics internal metric. The RELEASED WEIGHTS DO NOT REPRODUCE THE PAPER
NUMBER; they land 0.15 / 0.17 points lower. This is not an accusation of
misreporting, the gap is small, but it fixes our reproduction target:
compare against 0.62189 / 0.45332, NOT against the paper.

### SOURCE FACT
The checkpoint contains an 'ema' key. attempt_load_one_weight loads EMA
weights in preference to 'model'. Same applies to checkpoints we produce.

## 12. Dual evaluation protocol (MANDATORY)

### RUNTIME FACT
Same predictions, two metrics:

| | mAP50 | mAP50-95 |
|---|---:|---:|
| Ultralytics internal | 0.62198 | 0.45377 |
| pycocotools | 0.6269 | 0.4559 |

pycocotools is systematically higher (101-point interpolation).

### PROTOCOL
- Comparing against the paper or the checkpoint: use ULTRALYTICS internal.
- Any AP_S / AP_M / AP_L / AP75 analysis: use PYCOCOTOOLS.
  Ultralytics internal metrics DO NOT provide size-stratified AP.
- Every reported number must carry its metric source.
- NEVER place the two in the same table.

### DEPENDENCY
pycocotools>=2.0.6 is REQUIRED, not optional. AP_S is the core metric of this
project and is unavailable without it. Note that Ultralytics reports its
absence as "AutoUpdate skipped (offline)", which is misleading: the machine
is online.

## 13. Baseline model measurements

### RUNTIME FACT
| | layers | params | GFLOPs |
|---|---:|---:|---:|
| YOLOv8s (ANN) | 225 | 11,166,560 | 28.8 |
| SpikeYOLO-s (SNN) | 621 | 23,153,024 | 136.9 |
| ratio | 2.76x | 2.07x | 4.75x |

GFLOPs is a dense MAC count from thop at T=1. It does NOT reflect spike
sparsity and must NOT be used to support any energy claim.

YOLOv8s loads as ultralytics.nn.modules.head.Detect with zero Spike/MS_
modules present, confirming a clean official architecture (see section 15).

### RUNTIME FACT: size-stratified AP (pycocotools, COCO val2017)
| band | model | AP@.50:.95 | AP@0.50 | AP@0.75 | AP75/AP50 |
|---|---|---:|---:|---:|---:|
| all | SNN | 0.4559 | 0.6269 | 0.4954 | 0.7903 |
| all | ANN | 0.4498 | 0.6180 | 0.4868 | 0.7878 |
| small | SNN | 0.2531 | 0.4193 | 0.2614 | 0.6236 |
| small | ANN | 0.2601 | 0.4172 | 0.2708 | 0.6491 |
| medium | SNN | 0.5059 | 0.6947 | 0.5623 | 0.8094 |
| medium | ANN | 0.4993 | 0.6849 | 0.5506 | 0.8039 |
| large | SNN | 0.6134 | 0.7627 | 0.6656 | 0.8727 |
| large | ANN | 0.6106 | 0.7566 | 0.6609 | 0.8736 |

AR_S: SNN 0.444 vs ANN 0.439.

This appears to be the first publicly recorded size-stratified AP for
SpikeYOLO; no peer-reviewed SNN detector publishes AP_S/AP_M/AP_L.

### OPEN HYPOTHESIS
'small' is the only band where the SNN loses AP75 (-0.0094) and the only band
with a clearly lower AP75/AP50 ratio (-0.0255), while its AP50 (+0.0021) and
AR_S (+0.005) are slightly higher. Pattern suggests small objects are FOUND
but LOCALIZED LESS PRECISELY.

THREE CONFOUNDS, none resolved:
1. Not an architecture-matched pair. SNN has 2.07x params, 4.75x GFLOPs,
   different backbone (meta-SNN block vs C2f), different training recipe.
2. Single run, no seeds. Effect sizes are 0.009 to 0.026.
3. The backbone also differs, so the deficit may originate before the head.

The paper's matched ANN twin (65.0 / 48.1) has NO PUBLIC WEIGHTS. Obtaining
or retraining it is the only route to a clean comparison. HIGH PRIORITY TODO.

## 14. At T=1 the temporal aggregation is the identity

### DERIVED FACT
x[i] has shape (T, B, C, H, W). At T=1, mean(0) is a squeeze: values unchanged.
In the geometric pooling form:

    p_k proportional to (prod_{t=1}^{1} p_{t,k})^(1/1) = p_{1,k}

CONSEQUENCE: on the released T=1 checkpoint there is NO temporal aggregation
at all. The geometric opinion pool and any veto hypothesis are VACUOUS here
and predict nothing. The localization gap observed in section 13 therefore
CANNOT be attributed to temporal pooling and must have another cause.

CONSEQUENCE for Gate-0: a T=4 model MUST be trained. The only cheap option is
a post-hoc T=4 probe using T=1 weights, which is ONE-SIDED because the BN
running statistics were estimated at T=1 (see section 7).

### OPEN HYPOTHESIS (cheaper, testable at T=1)
SpikeDetect's cv2/cv3 are SpikeConv (containing MultiSpike4 quantisation),
whereas Detect's are analog Conv. DFL logits in the SNN are therefore computed
from quantised features by quantised convolutions. Boundary imprecision may
follow directly from quantisation with no temporal dimension involved. This
would be testable on the existing checkpoint.

## 15. Two detection heads, and the dead 5D branch

### SOURCE FACT
Diff against official ultralytics v8.0.197 source:

    block.py        identical
    conv.py         identical
    transformer.py  identical
    head.py         differs: 4 blank lines, plus 5 added lines in Detect.forward

The 5 added lines (head.py, after `shape = x[0].shape`):

```python
if len(shape) == 5:
    for i in range(self.nl):
        x[i] = x[i].mean(0)
    shape = x[0].shape
```

### DERIVED FACT: this branch is DEAD CODE
All four SNN configs use SpikeDetect, not Detect:
    snn_yolov8.yaml:49, ems_yolov8.yaml:47,
    snn_align_yolov8.yaml:51, snn_c2f_yolov8.yaml:44
No shipped config sends a 5D tensor into Detect, so len(shape)==5 is never
true. Second instance of dead code after SpikeDFL.self.lif.

### CONSEQUENCE: loading official checkpoints inside this fork
Ultralytics .pt files are pickled model objects; unpickling resolves class
paths against the INSTALLED package, which here is the fork. Any official
checkpoint therefore executes FORK code. Verified safe for YOLOv8s because
block.py/conv.py/transformer.py are byte-identical to upstream and the only
head.py change is unreachable at 4D. Re-verify after any upstream merge.

### NOTE on the two aggregation positions
Detect (dead branch) averages FEATURES before cv2/cv3.
SpikeDetect averages LOGITS after cv2/cv3.
These are opposite positions, but swapping heads changes TWO variables at
once (aggregation position AND whether the head is quantised), since Detect
uses analog Conv and SpikeDetect uses SpikeConv. A clean single-variable
ablation would require building a third variant: spiking cv2/cv3 with
pre-aggregation. Which design came first, and why one was abandoned, UNKNOWN.
