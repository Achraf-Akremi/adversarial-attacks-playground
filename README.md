# Adversarial Attacks Playground

A lightweight PyTorch toolkit for experimenting with white-box $L_\infty$ adversarial perturbations on image classification models (MobileNetV3-Large by default).

## Project Structure

```text
adversarial-attacks-playground/
├── attacks.py          # Core FGSM, PGD, and selective universal attack implementations
├── run_demo.py         # CLI for single-image FGSM and PGD attacks
├── run_selective.py    # CLI for selective universal perturbations across two folders
├── requirements.txt    # Python dependencies
├── .gitignore          # Excludes local datasets and generated outputs
├── LICENSE             # MIT License
└── README.md           # Documentation
```

## Implemented Methods

- **FGSM** (Fast Gradient Sign Method): single-step untargeted perturbation under an $L_\infty$ budget.
- **PGD** (Projected Gradient Descent): iterative untargeted perturbation with gradient sign updates and $L_\infty$ projection.
- **Selective Universal Perturbation**: single shared noise tensor optimized to preserve predictions on one batch of images while misclassifying another.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1. Single-image attack (FGSM or PGD)

Place any RGB image in `data/` (git-ignored) and run:

```bash
python run_demo.py --image data/sample.jpg --attack pgd --epsilon 0.0157 --steps 10 --save outputs/adv_sample.png
```

### 2. Selective universal perturbation

Place two groups of RGB images in `data/preserve/` and `data/disrupt/`, then run:

```bash
python run_selective.py --preserve-dir data/preserve --disrupt-dir data/disrupt --epsilon 0.0157 --steps 10 --save-delta outputs/delta.pt
```

## Data Privacy & Licensing

- No third-party datasets or sample images are bundled in this repository. Use your own images locally inside `data/` (ignored by `.gitignore`).
- Perturbations are clamped so perturbed images remain within `[0, 1]`.
- Released under the MIT License.
