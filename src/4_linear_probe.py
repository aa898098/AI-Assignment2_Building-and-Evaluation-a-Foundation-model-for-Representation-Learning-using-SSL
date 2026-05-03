from pathlib import Path
import csv
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from tqdm import tqdm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from importlib.machinery import SourceFileLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "output" / "4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SSL_CHECKPOINT_PATH = PROJECT_ROOT / "output" / "3" / "simclr_latest.pt"

EPOCHS = 50
BATCH_SIZE = 128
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

SimCLRModel = model_module.SimCLRModel
build_eval_loaders = data_module.build_eval_loaders


class LinearProbe(nn.Module):
    def __init__(self, encoder, feature_dim=512, num_classes=10):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(feature_dim, num_classes)

        for param in self.encoder.parameters():
            param.requires_grad = False

    def forward(self, x):
        self.encoder.eval()

        with torch.no_grad():
            features = self.encoder(x)
            features = F.normalize(features, dim=1)

        logits = self.classifier(features)
        return logits


def load_ssl_encoder(device):
    simclr_model = SimCLRModel().to(device)

    checkpoint = torch.load(SSL_CHECKPOINT_PATH, map_location=device)
    simclr_model.load_state_dict(checkpoint["model_state_dict"])

    print(f"Loaded SSL checkpoint from: {SSL_CHECKPOINT_PATH}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")

    encoder = simclr_model.encoder
    encoder.eval()

    for param in encoder.parameters():
        param.requires_grad = False

    return encoder, checkpoint["epoch"]


def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    model.encoder.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc=f"Linear probe train epoch {epoch}")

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
def evaluate(model, loader, criterion, device):
    model.eval()
    model.encoder.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Evaluate", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item()

        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / len(loader)
    accuracy = correct / total

    return avg_loss, accuracy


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
                "elapsed_seconds",
            ],
        )
        writer.writeheader()
        for row in metrics:
            writer.writerow(row)


def plot_curves(metrics):
    epochs = [row["epoch"] for row in metrics]

    train_losses = [row["train_loss"] for row in metrics]
    test_losses = [row["test_loss"] for row in metrics]

    train_acc = [row["train_accuracy"] for row in metrics]
    test_acc = [row["test_accuracy"] for row in metrics]

    plt.figure()
    plt.plot(epochs, train_losses, marker="o", label="Train loss")
    plt.plot(epochs, test_losses, marker="o", label="Test loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Linear Probing Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "linear_probe_loss_curve.png", dpi=200)
    plt.close()

    plt.figure()
    plt.plot(epochs, train_acc, marker="o", label="Train accuracy")
    plt.plot(epochs, test_acc, marker="o", label="Test accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Linear Probing Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "linear_probe_accuracy_curve.png", dpi=200)
    plt.close()


def save_summary(metrics, ssl_epoch, total_time_seconds):
    best_row = max(metrics, key=lambda row: row["test_accuracy"])
    final_row = metrics[-1]

    summary = {
        "method": "SimCLR + Linear Probing",
        "ssl_checkpoint": str(SSL_CHECKPOINT_PATH),
        "ssl_checkpoint_epoch": ssl_epoch,
        "linear_probe_epochs": EPOCHS,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "encoder_frozen": True,
        "encoder_batchnorm_eval": True,
        "feature_normalized": True,
        "classifier": "Linear(512 -> 10)",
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

    if not SSL_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"SSL checkpoint not found: {SSL_CHECKPOINT_PATH}")

    train_loader, test_loader = build_eval_loaders(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    encoder, ssl_epoch = load_ssl_encoder(device)

    model = LinearProbe(
        encoder=encoder,
        feature_dim=512,
        num_classes=NUM_CLASSES,
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.classifier.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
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

        test_loss, test_accuracy = evaluate(
            model=model,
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
    summary = save_summary(metrics, ssl_epoch, total_time)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "summary": summary,
            "metrics": metrics,
        },
        OUTPUT_DIR / "linear_probe_model.pt",
    )

    print("\nLinear probing finished.")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()