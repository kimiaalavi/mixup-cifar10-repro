# Mixup: Beyond Empirical Risk Minimization — PyTorch Reproduction

A clean, reproducible PyTorch implementation and experimental study of **Mixup** ([Zhang et al., ICLR 2018](https://arxiv.org/abs/1710.09412)) on **CIFAR-10** using a CIFAR-adapted **ResNet-18**.

This repository reproduces two core claims of the original paper under a controlled compute budget (30 epochs, mixed precision FP16):
1. **Generalization & Alpha Ablation:** Comparing Empirical Risk Minimization (ERM) against Mixup across $\alpha \in \{0.2, 0.4, 1.0\}$.
2. **Robustness to Corrupted Labels:** Evaluating resistance to label memorization under **20% random label noise** (Section 3.3 of the paper).

---

## Experimental Setup
* **Model:** ResNet-18 adapted for 32×32 inputs (`3×3` conv1 with stride 1, no initial max-pooling).
* **Dataset:** CIFAR-10 with standard augmentation (`RandomCrop(32, padding=4)`, `RandomHorizontalFlip`).
* **Training:** 30 epochs, Batch Size 256, SGD (lr=0.1, momentum=0.9, weight decay=5e-4), CosineAnnealingLR, AMP (FP16), fixed seed (`42`).

---

## Results

### 1. Clean CIFAR-10 (Alpha Ablation)

| Method | $\alpha$ | Final Train Acc (%) | Final Test Acc (%) | Best Test Acc (%) |
| :--- | :---: | :---: | :---: | :---: |
| ERM (Baseline) | `0.0` | 99.44 | 92.52 | 92.54 |
| **Mixup** | **`0.2`** | **89.61** | **93.34** | **93.34 (+0.80)** |
| Mixup | `0.4` | 80.86 | 92.61 | 92.76 (+0.22) |
| Mixup | `1.0` | 70.66 | 92.42 | 92.82 (+0.28) |

![Alpha Ablation](results/ablation_alpha.png)

**Key Observation:** Under a 30-epoch budget, ERM quickly memorizes the training set (99.44% train acc) and plateaus at 92.54% test accuracy. Mild Mixup ($\alpha=0.2$) achieves the best bias–variance tradeoff (**93.34%**), whereas stronger interpolation ($\alpha=1.0$) acts as heavier regularization and requires longer schedules to fully converge.

---

### 2. Robustness to 20% Corrupted Labels

| Method | $\alpha$ | Final Train Acc (%) | Final Test Acc (%) | Best Test Acc (%) |
| :--- | :---: | :---: | :---: | :---: |
| ERM | `0.0` | 83.40 | 87.52 | 88.04 |
| **Mixup** | **`1.0`** | **57.52** | **90.02** | **90.22 (+2.18)** |

![Label Noise Comparison](results/label_noise_comparison.png)

**Key Observation:** Under 20% uniform label corruption, ERM begins memorizing noisy labels in later epochs (train accuracy rises to 83.40% while clean test accuracy drops from 88.04% to 87.52%). Mixup ($\alpha=1.0$) significantly suppresses memorization, outperforming ERM by **+2.50%** in final clean test accuracy (**90.02%** vs. **87.52%**).

---

## Project Structure
```text
mixup_repro/
├── src/
│   ├── mixup.py        # Core Mixup data interpolation & loss
│   ├── model.py        # CIFAR-10 adapted ResNet-18
│   └── train.py        # Reproducible training & evaluation pipeline (AMP FP16)
├── results/
│   ├── ablation_alpha.png
│   ├── label_noise_comparison.png
│   └── history_*.json  # Raw epoch-level training/testing logs
├── requirements.txt
└── README.md
```

## How to Reproduce
```bash
pip install -r requirements.txt

# Clean CIFAR-10 (ERM vs. Mixup)
python src/train.py --alpha 0.0 --epochs 30 --save_dir results
python src/train.py --alpha 0.2 --epochs 30 --save_dir results

# 20% Label Noise Experiment
python src/train.py --alpha 0.0 --noise_rate 0.2 --epochs 30 --save_dir results
python src/train.py --alpha 1.0 --noise_rate 0.2 --epochs 30 --save_dir results
```
