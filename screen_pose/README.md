# `screen_pose` — `yolo26n-pose` Training

Isolated training and evaluation setup for 4-keypoint screen pose estimation using the dataset in `../data`.

## Train

```bash
.venv/bin/python screen_pose/train.py
```

Common options:

```bash
.venv/bin/python screen_pose/train.py --epochs 100 --batch 16 --imgsz 640
```

Resume from a checkpoint:

```bash
.venv/bin/python screen_pose/train.py --resume screen_pose/runs/yolo26n-pose/weights/last.pt
```

## Evaluate & Predict

```bash
.venv/bin/python screen_pose/eval.py --weights screen_pose/runs/yolo26n-pose/weights/best.pt --predict-samples 5
```
