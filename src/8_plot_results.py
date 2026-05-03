from pathlib import Path
import json
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_3 = PROJECT_ROOT / "output" / "3"
OUTPUT_4 = PROJECT_ROOT / "output" / "4"
OUTPUT_5 = PROJECT_ROOT / "output" / "5"
OUTPUT_6 = PROJECT_ROOT / "output" / "6"
OUTPUT_7 = PROJECT_ROOT / "output" / "7"

OUTPUT_8 = PROJECT_ROOT / "output" / "8"
OUTPUT_8.mkdir(parents=True, exist_ok=True)


# ======================
# Color settings
# ======================

COLORS = {
    "random": "#93C5FD",      
    "simclr": "#2563EB",      
    "supervised": "#1E3A8A",  
    "temp_0_1": "#93C5FD",    
    "temp_0_5": "#2563EB",    
    "temp_5_0": "#1E3A8A",  
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ======================
# Main comparison bar chart
# ======================

def plot_main_comparison():
    linear_probe_summary = load_json(OUTPUT_4 / "summary.json")
    supervised_summary = load_json(OUTPUT_5 / "summary.json")
    random_summary = load_json(OUTPUT_6 / "summary.json")

    random_acc = random_summary["final_test_accuracy"]
    simclr_acc = linear_probe_summary["final_test_accuracy"]
    supervised_acc = supervised_summary["final_test_accuracy"]

    methods = [
        "Random\nFrozen Encoder",
        "SimCLR\nLinear Probe",
        "Supervised\nTraining",
    ]

    accuracies = [random_acc, simclr_acc, supervised_acc]

    colors = [
        COLORS["random"],
        COLORS["simclr"],
        COLORS["supervised"],
    ]

    plt.figure(figsize=(7, 5))

    bars = plt.bar(methods, accuracies, color=colors, width=0.6)

    for bar, acc in zip(bars, accuracies):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{acc:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    plt.ylim(0, 1.05)
    plt.ylabel("Test Accuracy")
    plt.title("Comparison of Representation Quality")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    #plt.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_8 / "main_comparison_bar.png", dpi=300)
    plt.close()

    print("Saved:", OUTPUT_8 / "main_comparison_bar.png")


# ======================
# Temperature ablation curve
# ======================

def get_knn_points(metrics):
    epochs = [
        row["epoch"]
        for row in metrics
        if row.get("knn_accuracy") is not None
    ]

    knn_acc = [
        row["knn_accuracy"]
        for row in metrics
        if row.get("knn_accuracy") is not None
    ]

    return epochs, knn_acc


def plot_ablation_knn():
    plt.figure(figsize=(7, 5))

    # ===== τ = 0.1 from output/7/temp_0_1 =====
    metrics_01 = load_json(OUTPUT_7 / "temp_0_1" / "metrics.json")
    epochs_01, knn_01 = get_knn_points(metrics_01)

    plt.plot(
        epochs_01,
        knn_01,
        marker="o",
        linewidth=2.5,
        label="τ = 0.1",
        color=COLORS["temp_0_1"],
    )

    # ===== τ = 0.5 baseline from output/3 =====
    metrics_05 = load_json(OUTPUT_3 / "metrics.json")
    epochs_05, knn_05 = get_knn_points(metrics_05)

    # Only show up to 30 epochs for fair comparison with ablation runs
    epochs_05_short = []
    knn_05_short = []

    for epoch, acc in zip(epochs_05, knn_05):
        if epoch <= 30:
            epochs_05_short.append(epoch)
            knn_05_short.append(acc)

    plt.plot(
        epochs_05_short,
        knn_05_short,
        marker="o",
        linewidth=2.5,
        label="τ = 0.5",
        color=COLORS["temp_0_5"],
    )

    # ===== τ = 5.0 from output/7/temp_5_0 =====
    metrics_50 = load_json(OUTPUT_7 / "temp_5_0" / "metrics.json")
    epochs_50, knn_50 = get_knn_points(metrics_50)

    plt.plot(
        epochs_50,
        knn_50,
        marker="o",
        linewidth=2.5,
        label="τ = 5.0",
        color=COLORS["temp_5_0"],
    )
    plt.xlabel("Epoch")
    plt.ylabel("kNN Accuracy")
    plt.title("Temperature Ablation on SimCLR")
    plt.legend()
    #plt.grid(True, linestyle="--", alpha=0.4)
    plt.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_8 / "ablation_knn_curve.png", dpi=300)
    plt.close()

    print("Saved:", OUTPUT_8 / "ablation_knn_curve.png")


# ======================
# Optional: write figure data summary
# ======================

def save_figure_summary():
    linear_probe_summary = load_json(OUTPUT_4 / "summary.json")
    supervised_summary = load_json(OUTPUT_5 / "summary.json")
    random_summary = load_json(OUTPUT_6 / "summary.json")

    metrics_01 = load_json(OUTPUT_7 / "temp_0_1" / "metrics.json")
    metrics_05 = load_json(OUTPUT_3 / "metrics.json")
    metrics_50 = load_json(OUTPUT_7 / "temp_5_0" / "metrics.json")

    _, knn_01 = get_knn_points(metrics_01)
    epochs_05, knn_05 = get_knn_points(metrics_05)
    _, knn_50 = get_knn_points(metrics_50)

    knn_05_epoch_30 = None
    for epoch, acc in zip(epochs_05, knn_05):
        if epoch == 30:
            knn_05_epoch_30 = acc
            break

    summary = {
        "main_comparison": {
            "random_frozen_encoder_final_test_accuracy": random_summary["final_test_accuracy"],
            "simclr_linear_probe_final_test_accuracy": linear_probe_summary["final_test_accuracy"],
            "supervised_final_test_accuracy": supervised_summary["final_test_accuracy"],
        },
        "temperature_ablation_epoch_30": {
            "temperature_0_1_final_knn_accuracy": knn_01[-1] if knn_01 else None,
            "temperature_0_5_knn_accuracy_epoch_30": knn_05_epoch_30,
            "temperature_5_0_final_knn_accuracy": knn_50[-1] if knn_50 else None,
        },
    }

    with open(OUTPUT_8 / "figure_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("Saved:", OUTPUT_8 / "figure_summary.json")


def main():
    plot_main_comparison()
    plot_ablation_knn()
    save_figure_summary()

    print("\nAll report figures saved to:")
    print(OUTPUT_8)


if __name__ == "__main__":
    main()