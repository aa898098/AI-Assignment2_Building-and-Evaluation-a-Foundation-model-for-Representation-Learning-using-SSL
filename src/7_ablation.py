from pathlib import Path
import csv
import json
import time

import torch
import torch.nn.functional as F
from torch import optim
from tqdm import tqdm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from importlib.machinery import SourceFileLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_ROOT / "output" / "7"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

TEMPERATURES = [0.1, 5.0]   # baseline 0.5 already exists in output/3
EPOCHS = 30
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
NUM_WORKERS = 4

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-6
KNN_K = 20
KNN_EVERY = 10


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


def nt_xent_loss(z1, z2, temperature):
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


def train_one_epoch(model, loader, optimizer, device, epoch, temperature):
    model.train()
    total_loss = 0.0

    progress = tqdm(loader, desc=f"Temp {temperature} | Epoch {epoch}", leave=True)

    for x1, x2 in progress:
        x1 = x1.to(device, non_blocking=True)
        x2 = x2.to(device, non_blocking=True)

        _, z1 = model(x1)
        _, z2 = model(x2)

        loss = nt_xent_loss(z1, z2, temperature=temperature)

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
        all_labels.append(labels.cpu())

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


def save_metrics(metrics, output_dir):
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    with open(output_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "loss", "knn_accuracy", "elapsed_seconds"]
        )
        writer.writeheader()
        for row in metrics:
            writer.writerow(row)


def plot_curves(metrics, output_dir, temperature):
    epochs = [row["epoch"] for row in metrics]
    losses = [row["loss"] for row in metrics]

    plt.figure()
    plt.plot(epochs, losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("NT-Xent Loss")
    plt.title(f"SimCLR Loss (temperature={temperature})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=200)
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
        plt.title(f"kNN Monitor (temperature={temperature})")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(output_dir / "knn_accuracy_curve.png", dpi=200)
        plt.close()


def save_checkpoint(model, optimizer, epoch, metrics, output_dir, temperature):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "config": {
            "temperature": temperature,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "eval_batch_size": EVAL_BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "knn_k": KNN_K,
            "knn_every": KNN_EVERY,
        },
    }

    torch.save(checkpoint, output_dir / "simclr_latest.pt")


def run_temperature_experiment(
    temperature,
    simclr_loader,
    eval_train_loader,
    eval_test_loader,
    device,
):
    safe_temp_name = str(temperature).replace(".", "_")
    output_dir = OUTPUT_ROOT / f"temp_{safe_temp_name}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"Running temperature ablation: temperature = {temperature}")
    print("Output dir:", output_dir)
    print("=" * 80)

    start_time = time.time()

    model = SimCLRModel().to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    metrics = []

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        avg_loss = train_one_epoch(
            model=model,
            loader=simclr_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            temperature=temperature,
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

        save_metrics(metrics, output_dir)
        save_checkpoint(model, optimizer, epoch, metrics, output_dir, temperature)
        plot_curves(metrics, output_dir, temperature)

        print(
            f"Temp {temperature} | "
            f"Epoch {epoch}/{EPOCHS} | "
            f"loss={avg_loss:.4f} | "
            f"knn={knn_accuracy} | "
            f"time={elapsed_seconds:.1f}s"
        )

    total_time = time.time() - start_time

    final_knn = None
    for row in reversed(metrics):
        if row["knn_accuracy"] is not None:
            final_knn = row["knn_accuracy"]
            break

    summary = {
        "experiment": "temperature_ablation",
        "temperature": temperature,
        "epochs": EPOCHS,
        "final_loss": metrics[-1]["loss"],
        "final_knn_accuracy": final_knn,
        "total_time_seconds": total_time,
        "output_dir": str(output_dir),
    }

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\nTemperature experiment finished.")
    print(json.dumps(summary, indent=4))

    return summary


def save_overall_summary(summaries):
    output_path = OUTPUT_ROOT / "temperature_ablation_summary.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=4)

    csv_path = OUTPUT_ROOT / "temperature_ablation_summary.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "temperature",
                "epochs",
                "final_loss",
                "final_knn_accuracy",
                "total_time_seconds",
                "output_dir",
            ],
        )
        writer.writeheader()
        for row in summaries:
            writer.writerow(row)

    print("\nOverall ablation summary saved to:")
    print(output_path)
    print(csv_path)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    simclr_loader = build_simclr_loader(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    eval_train_loader, eval_test_loader = build_eval_loaders(
        batch_size=EVAL_BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    summaries = []

    for temperature in TEMPERATURES:
        summary = run_temperature_experiment(
            temperature=temperature,
            simclr_loader=simclr_loader,
            eval_train_loader=eval_train_loader,
            eval_test_loader=eval_test_loader,
            device=device,
        )
        summaries.append(summary)

    save_overall_summary(summaries)

    print("\nAll temperature ablation experiments finished.")


if __name__ == "__main__":
    main()