Project 2: Building and Evaluation a Foundation model for Representation Learning using Self-Supervised Learning

Student ID: 414551032

This project focuses on representation learning using SimCLR (a self-supervised learning method) and compares its performance with supervised learning and a random baseline on image classification tasks.

The goal is to understand how well self-supervised learning can learn useful visual representations without labels, and how these representations perform when evaluated using linear probing. In addition, the project analyzes training behavior, compares different learning paradigms, and studies the effect of hyperparameters such as temperature.

Repository Structure
AIHW2/
│
├── src/
│   ├── 1_dataset.py
│   ├── 2_model.py
│   ├── 3_train_simclr.py          # Self-supervised training (SimCLR)
│   ├── 4_linear_probe.py          # Evaluate representations using linear classifier
│   ├── 5_train_supervised.py      # Supervised learning from scratch
│   ├── 6_random_baseline.py       # Random encoder baseline
│   ├── 7_ablation.py              # Temperature ablation study
│   └── 8_plot_results.py          # Generate plots for report
│
├── output/  (Once you excute the code in src, you'll get the output folder. The file is too large to upload.)
│   ├── 3/  (SimCLR training results: loss, kNN accuracy, checkpoints)
│   ├── 4/  (Linear probing results)
│   ├── 5/  (Supervised learning results)
│   ├── 6/  (Random baseline results)
│   ├── 7/  (Ablation study results)
│   └── 8/  (Final plots for report)
│
└── README.md

Notes

* The project includes self-supervised learning (SimCLR), linear probing, supervised learning, and ablation experiments.
* Output files and trained models may not be included due to file size limitations.
* All experiments are implemented using a consistent backbone (Modified ResNet18) for fair comparison.
