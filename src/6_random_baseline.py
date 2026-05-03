from pathlib import Path
import csv
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from importlib.machinery import SourceFileLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "output" / "6"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = 50
BATCH_SIZE = 128
FEATURE_BATCH_SIZE = 256
NUM_WORKERS = 4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-6
NUM_CLASSES = 10


model_module = SourceFileLoader(
    "model_module",
    str(SRC_DIR / "2_model.py")
).load_module()

data_module = SourceFileLoader(
    "data_module",
    str(SRC_DIR / "1_data.py")
).load_module()

ResNet18Backbone = model_module.ResNet18Backbone
build_eval_loaders = data_module.build_eval_loaders


@torch.no_grad()
def extract_random_features(encoder, loader, device):
    encoder.eval()

    all_features = []
    all_labels = []

    for images, labels in tqdm(loader, desc="Extract random features"):
        images = images.to(device, non_blocking=True)

        features = encoder(images)
        features = F.normalize(features, dim=1)

        all_features.append(features.cpu())
        all_labels.append(labels.cpu())

    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)

    return features, labels


def train_one_epoch(classifier, loader, optimizer, criterion, device, epoch):
    classifier.train()

    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc=f"Random baseline train epoch {epoch}")

    for features, labels in progress:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = classifier(features)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(classifier, loader, criterion, device):
    classifier.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for features, labels in tqdm(loader, desc="Evaluate", leave=False):
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = classifier(features)
        loss = criterion(logits, labels)

        total_loss += loss.item()

        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total


def save_metrics(metrics):
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    with open(OUTPUT_DIR / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_accuracy",
                "test_loss",
                "test_accuracy",
                "elapsed_seconds",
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
    plt.title("Random Frozen Backbone Linear Probe Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "random_baseline_loss_curve.png", dpi=200)
    plt.close()

    plt.figure()
    plt.plot(epochs, [row["train_accuracy"] for row in metrics], marker="o", label="Train accuracy")
    plt.plot(epochs, [row["test_accuracy"] for row in metrics], marker="o", label="Test accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Random Frozen Backbone Linear Probe Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "random_baseline_accuracy_curve.png", dpi=200)
    plt.close()


def save_summary(metrics, total_time_seconds):
    best_row = max(metrics, key=lambda row: row["test_accuracy"])
    final_row = metrics[-1]

    summary = {
        "method": "Random Frozen Backbone + Linear Probing",
        "model": "Random Modified ResNet18 + Linear(512 -> 10)",
        "pretrained_weights": False,
        "encoder_trained": False,
        "encoder_frozen": True,
        "feature_extraction": "offline",
        "feature_normalized": True,
        "classifier": "Linear(512 -> 10)",
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "best_test_accuracy": best_row["test_accuracy"],
        "best_test_accuracy_epoch": best_row["epoch"],
        "final_test_accuracy": final_row["test_accuracy"],
        "final_train_accuracy": final_row["train_accuracy"],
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

    raw_train_loader, raw_test_loader = build_eval_loaders(
        batch_size=FEATURE_BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    encoder = ResNet18Backbone().to(device)
    encoder.eval()

    for param in encoder.parameters():
        param.requires_grad = False

    print("Extracting frozen random train features...")
    train_features, train_labels = extract_random_features(
        encoder=encoder,
        loader=raw_train_loader,
        device=device,
    )

    print("Extracting frozen random test features...")
    test_features, test_labels = extract_random_features(
        encoder=encoder,
        loader=raw_test_loader,
        device=device,
    )

    print("Train features:", train_features.shape)
    print("Test features:", test_features.shape)

    train_dataset = TensorDataset(train_features, train_labels)
    test_dataset = TensorDataset(test_features, test_labels)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    classifier = nn.Linear(512, NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        classifier.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    metrics = []

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_accuracy = train_one_epoch(
            classifier=classifier,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            epoch=epoch,
        )

        test_loss, test_accuracy = evaluate(
            classifier=classifier,
            loader=test_loader,
            criterion=criterion,
            device=device,
        )

        elapsed_seconds = time.time() - epoch_start

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "elapsed_seconds": elapsed_seconds,
        }

        metrics.append(row)

        save_metrics(metrics)
        plot_curves(metrics)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"train_acc={train_accuracy:.4f} | "
            f"test_acc={test_accuracy:.4f} | "
            f"train_loss={train_loss:.4f} | "
            f"test_loss={test_loss:.4f} | "
            f"time={elapsed_seconds:.1f}s"
        )

    total_time = time.time() - start_time
    summary = save_summary(metrics, total_time)

    torch.save(
        {
            "classifier_state_dict": classifier.state_dict(),
            "summary": summary,
            "metrics": metrics,
        },
        OUTPUT_DIR / "random_baseline_model.pt",
    )

    print("\nRandom baseline finished.")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()