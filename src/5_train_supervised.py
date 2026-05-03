from pathlib import Path
import csv
import json
import time

import torch
import torch.nn as nn
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import torchvision.transforms as T
from tqdm import tqdm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from importlib.machinery import SourceFileLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "cifar10"
OUTPUT_DIR = PROJECT_ROOT / "output" / "5"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = 100
BATCH_SIZE = 128
NUM_WORKERS = 4
LEARNING_RATE = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
NUM_CLASSES = 10

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


model_module = SourceFileLoader(
    "model_module",
    str(SRC_DIR / "2_model.py")
).load_module()

ResNet18Backbone = model_module.ResNet18Backbone


class SupervisedClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.encoder = ResNet18Backbone()
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        features = self.encoder(x)
        logits = self.classifier(features)
        return logits


def build_supervised_loaders(batch_size=128, num_workers=4):
    train_transform = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    test_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_dataset = ImageFolder(
        root=DATA_DIR / "train",
        transform=train_transform,
    )

    test_dataset = ImageFolder(
        root=DATA_DIR / "test",
        transform=test_transform,
    )

    print("Train classes:", train_dataset.classes)
    print("Test classes:", test_dataset.classes)
    print("Train class_to_idx:", train_dataset.class_to_idx)
    print("Test class_to_idx:", test_dataset.class_to_idx)

    if train_dataset.class_to_idx != test_dataset.class_to_idx:
        raise ValueError("Train/test class_to_idx mismatch.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc=f"Supervised train epoch {epoch}")

    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    accuracy = correct / total

    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes=10):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    pred_counts = torch.zeros(num_classes, dtype=torch.long)
    label_counts = torch.zeros(num_classes, dtype=torch.long)

    for images, labels in tqdm(loader, desc="Evaluate", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item()

        predictions = logits.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        pred_counts += torch.bincount(
            predictions.cpu(),
            minlength=num_classes,
        )
        label_counts += torch.bincount(
            labels.cpu(),
            minlength=num_classes,
        )

    avg_loss = total_loss / len(loader)
    accuracy = correct / total

    return avg_loss, accuracy, pred_counts.tolist(), label_counts.tolist()


def save_metrics(metrics):
    json_path = OUTPUT_DIR / "metrics.json"
    csv_path = OUTPUT_DIR / "metrics.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_accuracy",
                "test_loss",
                "test_accuracy",
                "learning_rate",
                "elapsed_seconds",
                "prediction_counts",
                "label_counts",
            ],
        )
        writer.writeheader()
        for row in metrics:
            writer.writerow(row)


def plot_curves(metrics):
    epochs = [row["epoch"] for row in metrics]

    plt.figure()
    plt.plot(epochs, [row["train_loss"] for row in metrics], marker="o", label="Train loss")
    plt.plot(epochs, [row["test_loss"] for row in metrics], marker="o", label="Test loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Supervised Learning Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "supervised_loss_curve.png", dpi=200)
    plt.close()

    plt.figure()
    plt.plot(epochs, [row["train_accuracy"] for row in metrics], marker="o", label="Train accuracy")
    plt.plot(epochs, [row["test_accuracy"] for row in metrics], marker="o", label="Test accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Supervised Learning Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "supervised_accuracy_curve.png", dpi=200)
    plt.close()


def save_checkpoint(model, optimizer, scheduler, epoch, metrics):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "metrics": metrics,
        "config": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "optimizer": "SGD",
            "learning_rate": LEARNING_RATE,
            "momentum": MOMENTUM,
            "weight_decay": WEIGHT_DECAY,
            "scheduler": "CosineAnnealingLR",
            "train_augmentation": "RandomCrop(32,padding=4)+RandomHorizontalFlip",
        },
    }

    torch.save(checkpoint, OUTPUT_DIR / "supervised_latest.pt")


def save_summary(metrics, total_time_seconds):
    best_row = max(metrics, key=lambda row: row["test_accuracy"])
    final_row = metrics[-1]

    summary = {
        "method": "Supervised Learning from Scratch",
        "model": "Modified ResNet18 + Linear(512 -> 10)",
        "pretrained_weights": False,
        "projector_used": False,
        "loss": "CrossEntropyLoss",
        "optimizer": "SGD",
        "learning_rate": LEARNING_RATE,
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "CosineAnnealingLR",
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "train_augmentation": "RandomCrop(32,padding=4)+RandomHorizontalFlip",
        "best_test_accuracy": best_row["test_accuracy"],
        "best_test_accuracy_epoch": best_row["epoch"],
        "final_test_accuracy": final_row["test_accuracy"],
        "final_train_accuracy": final_row["train_accuracy"],
        "final_prediction_counts": final_row["prediction_counts"],
        "label_counts": final_row["label_counts"],
        "total_time_seconds": total_time_seconds,
        "output_dir": str(OUTPUT_DIR),
    }

    with open(OUTPUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    return summary


def main():
    start_time = time.time()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_loader, test_loader = build_supervised_loaders(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    model = SupervisedClassifier(num_classes=NUM_CLASSES).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    metrics = []

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_accuracy = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            epoch=epoch,
        )

        test_loss, test_accuracy, pred_counts, label_counts = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            num_classes=NUM_CLASSES,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        elapsed_seconds = time.time() - epoch_start

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "learning_rate": current_lr,
            "elapsed_seconds": elapsed_seconds,
            "prediction_counts": pred_counts,
            "label_counts": label_counts,
        }

        metrics.append(row)

        save_metrics(metrics)
        save_checkpoint(model, optimizer, scheduler, epoch, metrics)
        plot_curves(metrics)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"lr={current_lr:.6f} | "
            f"train_acc={train_accuracy:.4f} | "
            f"test_acc={test_accuracy:.4f} | "
            f"train_loss={train_loss:.4f} | "
            f"test_loss={test_loss:.4f} | "
            f"time={elapsed_seconds:.1f}s"
        )
        print("Prediction counts:", pred_counts)
        print("Label counts:", label_counts)

    total_time = time.time() - start_time
    summary = save_summary(metrics, total_time)

    print("\nSupervised training finished.")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()