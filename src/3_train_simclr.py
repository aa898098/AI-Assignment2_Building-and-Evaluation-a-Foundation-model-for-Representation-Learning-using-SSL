from pathlib import Path
import csv
import json
import time

import torch
import torch.nn.functional as F
from torch import optim
from importlib.machinery import SourceFileLoader
from tqdm import tqdm
#
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "output" / "3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = 100
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
NUM_WORKERS = 4

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-6
TEMPERATURE = 0.5

KNN_K = 20
KNN_EVERY = 10

RESUME = True
RESUME_PATH = OUTPUT_DIR / "simclr_latest.pt"


model_module = SourceFileLoader(
    "model_module",
    str(SRC_DIR / "2_model.py")
).load_module()

data_module = SourceFileLoader(
    "data_module",
    str(SRC_DIR / "1_data.py")
).load_module()

SimCLRModel = model_module.SimCLRModel
build_simclr_loader = data_module.build_simclr_loader
build_eval_loaders = data_module.build_eval_loaders


def nt_xent_loss(z1, z2, temperature=0.5):
    batch_size = z1.size(0)

    z = torch.cat([z1, z2], dim=0)
    z = F.normalize(z, dim=1)

    similarity = torch.matmul(z, z.T)

    self_mask = torch.eye(
        2 * batch_size,
        dtype=torch.bool,
        device=z.device,
    )
    similarity = similarity.masked_fill(self_mask, -1e9)

    logits = similarity / temperature

    labels = torch.arange(2 * batch_size, device=z.device)
    labels = (labels + batch_size) % (2 * batch_size)

    return F.cross_entropy(logits, labels)


def train_one_epoch(model, loader, optimizer, device, epoch):
    model.train()
    total_loss = 0.0

    progress = tqdm(loader, desc=f"Epoch {epoch}", leave=True)

    for x1, x2 in progress:
        x1 = x1.to(device, non_blocking=True)
        x2 = x2.to(device, non_blocking=True)

        _, z1 = model(x1)
        _, z2 = model(x2)

        loss = nt_xent_loss(z1, z2, temperature=TEMPERATURE)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader)


@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()

    all_features = []
    all_labels = []

    for images, labels in tqdm(loader, desc="Extract features", leave=False):
        images = images.to(device, non_blocking=True)

        features = model.encoder(images)
        features = F.normalize(features, dim=1)

        all_features.append(features.cpu())
        all_labels.append(labels)

    return torch.cat(all_features, dim=0), torch.cat(all_labels, dim=0)


@torch.no_grad()
def knn_monitor(model, train_loader, test_loader, device, k=20, num_classes=10):
    model.eval()

    train_features, train_labels = extract_features(model, train_loader, device)
    test_features, test_labels = extract_features(model, test_loader, device)

    train_features = train_features.to(device)
    train_labels = train_labels.to(device)
    test_labels = test_labels.to(device)

    correct = 0
    total = 0

    for start in tqdm(range(0, len(test_features), EVAL_BATCH_SIZE), desc="kNN monitor"):
        end = start + EVAL_BATCH_SIZE

        batch_features = test_features[start:end].to(device)
        batch_labels = test_labels[start:end]

        similarity = torch.matmul(batch_features, train_features.T)

        _, topk_indices = similarity.topk(k=k, dim=1)
        topk_labels = train_labels[topk_indices]

        votes = F.one_hot(topk_labels, num_classes=num_classes).sum(dim=1)
        predictions = votes.argmax(dim=1)

        correct += (predictions == batch_labels).sum().item()
        total += batch_labels.size(0)

    return correct / total


def save_metrics(metrics):
    json_path = OUTPUT_DIR / "metrics.json"
    csv_path = OUTPUT_DIR / "metrics.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "loss", "knn_accuracy", "elapsed_seconds"]
        )
        writer.writeheader()
        for row in metrics:
            writer.writerow(row)


def save_checkpoint(model, optimizer, epoch, metrics):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "config": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "eval_batch_size": EVAL_BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "temperature": TEMPERATURE,
            "knn_k": KNN_K,
            "knn_every": KNN_EVERY,
        },
    }

    latest_path = OUTPUT_DIR / "simclr_latest.pt"
    epoch_path = OUTPUT_DIR / f"simclr_epoch_{epoch}.pt"

    torch.save(checkpoint, latest_path)
    torch.save(checkpoint, epoch_path)


def plot_curves(metrics):
    epochs = [row["epoch"] for row in metrics]
    losses = [row["loss"] for row in metrics]

    plt.figure()
    plt.plot(epochs, losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("NT-Xent Loss")
    plt.title("SimCLR Training Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_curve.png", dpi=200)
    plt.close()

    knn_epochs = [
        row["epoch"]
        for row in metrics
        if row["knn_accuracy"] is not None
    ]

    knn_acc = [
        row["knn_accuracy"]
        for row in metrics
        if row["knn_accuracy"] is not None
    ]

    if len(knn_epochs) > 0:
        plt.figure()
        plt.plot(knn_epochs, knn_acc, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("kNN Accuracy")
        plt.title(f"kNN Monitor Accuracy (k={KNN_K})")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "knn_accuracy_curve.png", dpi=200)
        plt.close()


def save_summary(metrics, total_time_seconds):
    summary = {
        "total_time_seconds": total_time_seconds,
        "final_epoch": metrics[-1]["epoch"],
        "final_loss": metrics[-1]["loss"],
        "final_knn_accuracy": metrics[-1]["knn_accuracy"],
        "output_dir": str(OUTPUT_DIR),
    }

    with open(OUTPUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    return summary


def main():
    start_time = time.time()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = SimCLRModel().to(device)

    simclr_loader = build_simclr_loader(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    eval_train_loader, eval_test_loader = build_eval_loaders(
        batch_size=EVAL_BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    start_epoch = 1
    metrics = []

    if RESUME and RESUME_PATH.exists():
        checkpoint = torch.load(RESUME_PATH, map_location=device)

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = checkpoint["epoch"] + 1
        metrics = checkpoint.get("metrics", [])

        print(f"Resumed from epoch {checkpoint['epoch']}")
    else:
        print("Start training from scratch")

    if start_epoch > EPOCHS:
        print(f"Checkpoint is already at epoch {start_epoch - 1}. Nothing to train.")
        return

    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_start = time.time()

        avg_loss = train_one_epoch(
            model=model,
            loader=simclr_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
        )

        knn_accuracy = None

        if epoch % KNN_EVERY == 0 or epoch == EPOCHS:
            print(f"\nRunning kNN monitor at epoch {epoch}...")
            knn_accuracy = knn_monitor(
                model=model,
                train_loader=eval_train_loader,
                test_loader=eval_test_loader,
                device=device,
                k=KNN_K,
                num_classes=10,
            )
            print(f"kNN accuracy: {knn_accuracy:.4f}")

        elapsed_seconds = time.time() - epoch_start

        row = {
            "epoch": epoch,
            "loss": avg_loss,
            "knn_accuracy": knn_accuracy,
            "elapsed_seconds": elapsed_seconds,
        }

        metrics.append(row)

        save_metrics(metrics)
        save_checkpoint(model, optimizer, epoch, metrics)
        plot_curves(metrics)

        total_time = time.time() - start_time
        summary = save_summary(metrics, total_time)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"loss={avg_loss:.4f} | "
            f"knn={knn_accuracy} | "
            f"time={elapsed_seconds:.1f}s"
        )

    print("\nSimCLR training finished.")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()