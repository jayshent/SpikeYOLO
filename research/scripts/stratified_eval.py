"""Re-evaluate saved predictions.json at separate IoU thresholds per size band.

No GPU, no inference. Operates on artifacts already produced by val(save_json=True).

Purpose: separate "found but poorly localized" from "found but mis-scored".
  If AP_S@0.50 is comparable but AP_S@0.75 is worse, the deficit is localization.
  If AP_S@0.50 is already worse, the deficit is detection or scoring.
"""
import argparse, contextlib, io
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

p = argparse.ArgumentParser()
p.add_argument('--pred', required=True)
p.add_argument('--gt', default='/home/student/cvpr2027/datasets/coco/annotations/instances_val2017.json')
p.add_argument('--label', default='model')
a = p.parse_args()

with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO(a.gt)
    dt = gt.loadRes(a.pred)
    e = COCOeval(gt, dt, 'bbox')
    e.evaluate(); e.accumulate()

# precision: [iou, recall, cls, area, maxdet]
P = e.eval['precision']
iou_idx = {0.50: 0, 0.75: 5}          # iouThrs = 0.50:0.05:0.95
area_idx = {'all': 0, 'small': 1, 'medium': 2, 'large': 3}
md = 2                                 # maxDets=100

def ap(iou, area):
    s = P[iou_idx[iou], :, :, area_idx[area], md] if iou else P[:, :, :, area_idx[area], md]
    s = s[s > -1]
    return float(np.mean(s)) if s.size else float('nan')

print(f'=== {a.label} ===')
print(f'{"band":8s} {"AP@.50:.95":>11s} {"AP@0.50":>9s} {"AP@0.75":>9s} {"AP75/AP50":>10s}')
for band in ['all', 'small', 'medium', 'large']:
    a5, a7 = ap(0.50, band), ap(0.75, band)
    print(f'{band:8s} {ap(None, band):11.4f} {a5:9.4f} {a7:9.4f} {a7/a5:10.4f}')
