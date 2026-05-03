from pathlib import Path
import json
import csv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_7 = PROJECT_ROOT / "output" / "7"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    summaries = []

    # 你目前有的 temperature
    temp_dirs = [
        OUTPUT_7 / "temp_0_1",
        OUTPUT_7 / "temp_5_0",
    ]

    for d in temp_dirs:
        summary_path = d / "summary.json"
        if summary_path.exists():
            data = load_json(summary_path)
            summaries.append(data)
        else:
            print(f"Warning: {summary_path} not found")

    # ======================
    # save JSON
    # ======================
    json_path = OUTPUT_7 / "temperature_ablation_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=4)

    # ======================
    # save CSV
    # ======================
    csv_path = OUTPUT_7 / "temperature_ablation_summary.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "experiment",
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

    print("\nSaved:")
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()