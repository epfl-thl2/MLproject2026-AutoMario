"""Train a yolo26n-pose model on the AutoMario screen keypoint dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODULE_DIR.parent
DEFAULT_DATA = REPO_ROOT / "data" / "data.yaml"
DEFAULT_MODEL = "yolo26n-pose.pt"
DEFAULT_WEIGHTS_DIR = MODULE_DIR / "weights"
DEFAULT_PROJECT = MODULE_DIR / "runs"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for training."""
    parser = argparse.ArgumentParser(
        description="Train yolo26n-pose on the AutoMario screen pose dataset."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help=f"Path to dataset YAML (default: {DEFAULT_DATA})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=(
            f"Pretrained model name or path (default: {DEFAULT_MODEL}, "
            f"stored in {DEFAULT_WEIGHTS_DIR})"
        ),
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Training device (e.g. '0', 'cpu'). Falls back to 'cpu' if CUDA/ROCm unavailable.",
    )
    parser.add_argument("--workers", type=int, default=4, help="Number of dataloader workers")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--optimizer", type=str, default="auto", help="Optimizer choice")
    parser.add_argument(
        "--close-mosaic",
        type=int,
        default=10,
        help="Disable mosaic augmentation for final N epochs",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--project",
        type=Path,
        default=DEFAULT_PROJECT,
        help=f"Output project directory (default: {DEFAULT_PROJECT})",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="yolo26n-pose",
        help="Run name inside --project",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Fraction of training dataset to use (0.0-1.0, useful for smoke tests)",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable Automatic Mixed Precision (default: enabled)",
    )
    parser.add_argument(
        "--cache",
        type=str,
        default="",
        choices=["", "ram", "disk"],
        help="Dataset caching mode (default: disabled)",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to last.pt checkpoint to resume training",
    )
    parser.add_argument(
        "--exist-ok",
        action="store_true",
        help="Overwrite existing run directory if it exists",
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


def resolve_model_path(model_arg: str) -> str:
    """Store default pretrained weights in screen_pose/weights/ to keep repo root clean."""
    if model_arg == DEFAULT_MODEL:
        DEFAULT_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        return str(DEFAULT_WEIGHTS_DIR / DEFAULT_MODEL)
    return model_arg


def main() -> None:
    """Run yolo26n-pose training."""
    args = parse_args()
    device = resolve_device(args.device)

    if args.resume is not None:
        resume_path = args.resume.resolve()
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        print(f"Resuming training from: {resume_path} (device={device})")
        model = YOLO(str(resume_path))
        results = model.train(resume=True, device=device)
    else:
        data_path = args.data.resolve()
        if not data_path.exists():
            raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

        model_path = resolve_model_path(args.model)
        project_dir = args.project.resolve()

        print("=== yolo26n-pose Training ===")
        print(f"  Dataset : {data_path}")
        print(f"  Model   : {model_path}")
        print(f"  Device  : {device}")
        print(f"  Output  : {project_dir / args.name}")
        print(
            f"  Config  : epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, "
            f"amp={args.amp}, fraction={args.fraction}"
        )

        model = YOLO(model_path)
        results = model.train(
            data=str(data_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            workers=args.workers,
            patience=args.patience,
            lr0=args.lr0,
            optimizer=args.optimizer,
            close_mosaic=args.close_mosaic,
            seed=args.seed,
            project=str(project_dir),
            name=args.name,
            fraction=args.fraction,
            amp=args.amp,
            cache=args.cache if args.cache else False,
            exist_ok=args.exist_ok,
            flipud=0.0,
            fliplr=0.5,
        )

    save_dir = Path(results.save_dir) if results is not None else (args.project / args.name)
    print("\nTraining complete.")
    print(f"  Best weights : {save_dir / 'weights' / 'best.pt'}")
    print(f"  Last weights : {save_dir / 'weights' / 'last.pt'}")


if __name__ == "__main__":
    main()
