import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from object_detection.augmentation import train_tf, val_tf
from object_detection.load_arch import ObstacleMobileNet

# --- Config ---
TASK_DEFAULTS = {
    "obstacles": {
        "data_dir": ROOT / "dataset_obstacles",
        "save_path": ROOT / "trained_models" / "obst_detection" / "obstacle_mobilenet.pt",
        "metric": "f05",  # weights precision 2x over recall (avoids false voice alarms)
    },
    "ground": {
        "data_dir": ROOT / "dataset_ground",
        "save_path": ROOT / "trained_models" / "ground_detection" / "ground_mobilenet.pt",
        "metric": "f1",   # balanced precision/recall for both in_air and on_ground
    },
}
BATCH_SIZE = 64
WARMUP_EPOCHS = 3
FINETUNE_EPOCHS = 10


def parse_args():
    p = argparse.ArgumentParser(description="Train MobileNetV3 classifier (obstacles or ground)")
    p.add_argument("--task", choices=sorted(TASK_DEFAULTS), default="obstacles")
    p.add_argument("--data-dir", type=Path, default=None, help="override ImageFolder root (train/ & val/)")
    p.add_argument("--save-path", type=Path, default=None, help="override output .pt checkpoint path")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--warmup-epochs", type=int, default=WARMUP_EPOCHS)
    p.add_argument("--finetune-epochs", type=int, default=FINETUNE_EPOCHS)
    p.add_argument("--threads", type=int, default=None, help="limit PyTorch CPU threads (e.g. 2 or 4)")
    p.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes (0 = main process only)")
    return p.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    loss_sum, total = 0.0, 0
    tp = torch.zeros(num_classes)
    fp = torch.zeros(num_classes)
    fn = torch.zeros(num_classes)

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss_sum += criterion(logits, labels).item() * labels.size(0)
        preds = logits.argmax(1)
        total += labels.size(0)

        for c in range(num_classes):
            tp[c] += ((preds == c) & (labels == c)).sum().item()
            fp[c] += ((preds == c) & (labels != c)).sum().item()
            fn[c] += ((preds != c) & (labels == c)).sum().item()

    precision = tp / (tp + fp).clamp(min=1)
    recall = tp / (tp + fn).clamp(min=1)
    # F0.5 weights precision 2x more than recall (avoids false alarms without going silent)
    f05 = 1.25 * precision * recall / (0.25 * precision + recall).clamp(min=1e-8)
    f1 = 2.0 * precision * recall / (precision + recall).clamp(min=1e-8)
    return loss_sum / total, precision, recall, f05.mean().item(), f1.mean().item()


def format_per_class(classes, values):
    return " ".join(f"{c}={v:.2f}" for c, v in zip(classes, values.tolist()))


def main():
    args = parse_args()
    if args.threads is not None:
        torch.set_num_threads(max(1, args.threads))
    cfg = TASK_DEFAULTS[args.task]
    data_dir = args.data_dir or cfg["data_dir"]
    save_path = args.save_path or cfg["save_path"]
    metric_name = "F1" if cfg["metric"] == "f1" else "F0.5"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = ImageFolder(data_dir / "val", transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    num_classes = len(train_ds.classes)
    print(f"Task: {args.task} | Device: {device} | Classes: {train_ds.classes}")

    # Balance rare classes (e.g. hole) automatically
    counts = torch.bincount(torch.tensor(train_ds.targets)).float()
    weights = (counts.sum() / (len(counts) * counts.clamp(min=1))).clamp(max=10.0).to(device)

    model = ObstacleMobileNet(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = 0.0

    # Phase 1: warm up head only (backbone frozen)
    for p in model.features.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.head.parameters(), lr=1e-3, weight_decay=1e-4)

    for ep in range(1, args.warmup_epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, opt, device)
        va_loss, prec, rec, f05, f1 = evaluate(model, val_loader, criterion, device, num_classes)
        score = f1 if cfg["metric"] == "f1" else f05
        print(
            f"[P1 {ep}/{args.warmup_epochs}] tr_loss={tr_loss:.3f} va_loss={va_loss:.3f} "
            f"{metric_name}={score:.3f} | prec: {format_per_class(train_ds.classes, prec)} "
            f"| rec: {format_per_class(train_ds.classes, rec)}"
        )
        if score > best_score:
            best_score = score
            torch.save({"state_dict": model.state_dict(), "classes": train_ds.classes}, save_path)

    # Phase 2: unfreeze backbone & fine-tune everything
    for p in model.features.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": 1e-4},
        {"params": model.head.parameters(), "lr": 5e-4},
    ], weight_decay=1e-4)

    for ep in range(1, args.finetune_epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, opt, device)
        va_loss, prec, rec, f05, f1 = evaluate(model, val_loader, criterion, device, num_classes)
        score = f1 if cfg["metric"] == "f1" else f05
        print(
            f"[P2 {ep}/{args.finetune_epochs}] tr_loss={tr_loss:.3f} va_loss={va_loss:.3f} "
            f"{metric_name}={score:.3f} | prec: {format_per_class(train_ds.classes, prec)} "
            f"| rec: {format_per_class(train_ds.classes, rec)}"
        )
        if score > best_score:
            best_score = score
            torch.save({"state_dict": model.state_dict(), "classes": train_ds.classes}, save_path)

    print(f"Done! Best val {metric_name}={best_score:.3f} -> saved to {save_path}")


if __name__ == "__main__":
    main()
