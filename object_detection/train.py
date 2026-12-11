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
DATA_DIR = ROOT / "dataset_obstacles"  # expects train/{none,goomba,hole,pipe} & val/...
SAVE_PATH = ROOT / "trained_models" / "obst_detection" / "obstacle_mobilenet.pt"
BATCH_SIZE = 64
WARMUP_EPOCHS = 3
FINETUNE_EPOCHS = 10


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
    return loss_sum / total, precision, recall, f05.mean().item()


def format_per_class(classes, values):
    return " ".join(f"{c}={v:.2f}" for c, v in zip(classes, values.tolist()))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds = ImageFolder(DATA_DIR / "val", transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    num_classes = len(train_ds.classes)
    print(f"Device: {device} | Classes: {train_ds.classes}")

    # Balance rare classes (e.g. hole) automatically
    counts = torch.bincount(torch.tensor(train_ds.targets)).float()
    weights = (counts.sum() / (len(counts) * counts.clamp(min=1))).clamp(max=10.0).to(device)

    model = ObstacleMobileNet(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_score = 0.0

    # Phase 1: warm up head only (backbone frozen)
    for p in model.features.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.head.parameters(), lr=1e-3, weight_decay=1e-4)

    for ep in range(1, WARMUP_EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, opt, device)
        va_loss, prec, rec, f05 = evaluate(model, val_loader, criterion, device, num_classes)
        print(
            f"[P1 {ep}/{WARMUP_EPOCHS}] tr_loss={tr_loss:.3f} va_loss={va_loss:.3f} "
            f"F0.5={f05:.3f} | prec: {format_per_class(train_ds.classes, prec)}"
        )
        if f05 > best_score:
            best_score = f05
            torch.save({"state_dict": model.state_dict(), "classes": train_ds.classes}, SAVE_PATH)

    # Phase 2: unfreeze backbone & fine-tune everything
    for p in model.features.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": 1e-4},
        {"params": model.head.parameters(), "lr": 5e-4},
    ], weight_decay=1e-4)

    for ep in range(1, FINETUNE_EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, opt, device)
        va_loss, prec, rec, f05 = evaluate(model, val_loader, criterion, device, num_classes)
        print(
            f"[P2 {ep}/{FINETUNE_EPOCHS}] tr_loss={tr_loss:.3f} va_loss={va_loss:.3f} "
            f"F0.5={f05:.3f} | prec: {format_per_class(train_ds.classes, prec)}"
        )
        if f05 > best_score:
            best_score = f05
            torch.save({"state_dict": model.state_dict(), "classes": train_ds.classes}, SAVE_PATH)

    print(f"Done! Best val F0.5={best_score:.3f} -> saved to {SAVE_PATH}")


if __name__ == "__main__":
    main()
