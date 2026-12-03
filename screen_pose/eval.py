"""Evaluate a trained yolo26n-pose model and optionally save sample predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODULE_DIR.parent
DEFAULT_DATA = REPO_ROOT / "data" / "data.yaml"
DEFAULT_VAL_IMAGES = REPO_ROOT / "data" / "images" / "val"
DEFAULT_PREDICT_PROJECT = MODULE_DIR / "runs"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained yolo26n-pose checkpoint."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to trained .pt checkpoint (e.g. screen_pose/runs/yolo26n-pose/weights/best.pt)",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help=f"Path to dataset YAML (default: {DEFAULT_DATA})",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Evaluation device (e.g. '0', 'cpu'). Falls back to 'cpu' if CUDA/ROCm unavailable.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate (default: val)",
    )
    parser.add_argument(
        "--predict-samples",
        type=int,
        default=0,
        help="If > 0, run prediction on N validation images and save overlays to screen_pose/runs/predict/",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    """Return requested device or fall back to CPU if GPU is unavailable."""
    if requested.lower() == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        print(
            f"[WARN] Requested device '{requested}', but torch.cuda.is_available() is False. "
            "Falling back to 'cpu'."
        )
        return "cpu"
    return requested


def main() -> None:
    """Run validation and optional sample prediction."""
    args = parse_args()
    weights_path = args.weights.resolve()
    data_path = args.data.resolve()

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    device = resolve_device(args.device)
    model = YOLO(str(weights_path))

    metrics = model.val(
        data=str(data_path),
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        split=args.split,
    )

    print("\n=== Validation Metrics ===")
    print(f"  Box  mAP50    : {metrics.box.map50:.4f}")
    print(f"  Box  mAP50-95 : {metrics.box.map:.4f}")
    if hasattr(metrics, "pose") and metrics.pose is not None:
        print(f"  Pose mAP50    : {metrics.pose.map50:.4f}")
        print(f"  Pose mAP50-95 : {metrics.pose.map:.4f}")

    if args.predict_samples > 0:
        if not DEFAULT_VAL_IMAGES.exists():
            raise FileNotFoundError(f"Validation images directory not found: {DEFAULT_VAL_IMAGES}")
        sample_images = sorted(DEFAULT_VAL_IMAGES.glob("*"))[: args.predict_samples]
        if not sample_images:
            print(f"[WARN] No images found in {DEFAULT_VAL_IMAGES}")
            return

        model.predict(
            source=[str(p) for p in sample_images],
            imgsz=args.imgsz,
            device=device,
            save=True,
            project=str(DEFAULT_PREDICT_PROJECT),
            name="predict",
            exist_ok=True,
        )
        print(f"Saved {len(sample_images)} sample predictions to: {DEFAULT_PREDICT_PROJECT / 'predict'}")


if __name__ == "__main__":
    main()
