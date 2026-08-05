"""Minimal smoke test: can we load the official checkpoint and run val()?

This does NOT verify mAP correctness. It only verifies that the checkpoint
loads, the data pipeline runs, and SpikeDetect forward completes end to end.
"""
import argparse
import os

os.environ['WANDB_DISABLED'] = 'true'

from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument('--weights', required=True)
p.add_argument('--data', default='coco128.yaml')
p.add_argument('--device', default='0')
p.add_argument('--batch', type=int, default=8)
p.add_argument('--imgsz', type=int, default=640)
p.add_argument('--save-json', action='store_true')
args = p.parse_args()

print(f'[smoke] weights = {args.weights}')
print(f'[smoke] data    = {args.data}')

model = YOLO(args.weights)

head = model.model.model[-1]
print(f'[smoke] head    = {type(head).__name__}')
print(f'[smoke] nc={head.nc} reg_max={head.reg_max} no={head.no} nl={head.nl}')

m = model.model
gett = [mod for mod in m.modules() if type(mod).__name__ == 'MS_GetT']
print(f'[smoke] MS_GetT T = {[g.T for g in gett]}')

metrics = model.val(data=args.data, device=args.device,
                    batch=args.batch, imgsz=args.imgsz, plots=False,
                    save_json=args.save_json)
print('[smoke] ---- results ----')
print(f'[smoke] mAP50    = {metrics.box.map50:.5f}')
print(f'[smoke] mAP50-95 = {metrics.box.map:.5f}')
