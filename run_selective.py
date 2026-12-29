import argparse
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torchvision.transforms import v2

from attacks import selective_universal_attack

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_model(device: torch.device):
    weights = torchvision.models.MobileNet_V3_Large_Weights.DEFAULT
    model = torchvision.models.mobilenet_v3_large(weights=weights).eval().to(device)
    categories = weights.meta["categories"]
    return model, categories


def get_transforms():
    preprocess = v2.Compose([
        v2.ToImage(),
        v2.Resize(232),
        v2.CenterCrop(224),
        v2.ToDtype(torch.float32, scale=True),
    ])
    normalize = v2.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    return preprocess, normalize


def load_folder(folder: Path, preprocess, device: torch.device) -> tuple[torch.Tensor, list[Path]]:
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise ValueError(f"No supported images found in {folder}")
    tensors = []
    for p in paths:
        with Image.open(p).convert("RGB") as im:
            tensors.append(preprocess(im))
    return torch.stack(tensors).to(device), paths


def avg_target_confidence(model, normalize, batch: torch.Tensor, labels: list[int]) -> float:
    with torch.no_grad():
        probs = torch.softmax(model(normalize(batch)), dim=1)
        idx = torch.tensor(labels, dtype=torch.long, device=batch.device)
        target_probs = probs[torch.arange(len(labels), device=batch.device), idx]
    return float(target_probs.mean().item())


def top1_labels(model, normalize, batch: torch.Tensor) -> list[int]:
    with torch.no_grad():
        logits = model(normalize(batch))
        return logits.argmax(dim=1).cpu().tolist()


def main():
    parser = argparse.ArgumentParser(
        description="Optimize a shared perturbation to preserve one image folder and disrupt another."
    )
    parser.add_argument("--preserve-dir", type=Path, required=True, help="Folder of images to preserve")
    parser.add_argument("--disrupt-dir", type=Path, required=True, help="Folder of images to misclassify")
    parser.add_argument("--epsilon", type=float, default=4 / 255, help="Max L_inf perturbation")
    parser.add_argument("--alpha", type=float, default=1 / 255, help="Step size")
    parser.add_argument("--steps", type=int, default=10, help="Optimization steps")
    parser.add_argument("--save-delta", type=Path, default=None, help="Optional path to save perturbation (.pt)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(device)
    preprocess, normalize = get_transforms()

    preserve_batch, _ = load_folder(args.preserve_dir, preprocess, device)
    disrupt_batch, _ = load_folder(args.disrupt_dir, preprocess, device)

    # Use the model's clean top-1 predictions as reference labels.
    preserve_labels = top1_labels(model, normalize, preserve_batch)
    disrupt_labels = top1_labels(model, normalize, disrupt_batch)

    clean_preserve = avg_target_confidence(model, normalize, preserve_batch, preserve_labels)
    clean_disrupt = avg_target_confidence(model, normalize, disrupt_batch, disrupt_labels)

    delta = selective_universal_attack(
        model=model,
        preserve_batch=preserve_batch,
        preserve_labels=preserve_labels,
        disrupt_batch=disrupt_batch,
        disrupt_labels=disrupt_labels,
        normalize=normalize,
        epsilon=args.epsilon,
        alpha=args.alpha,
        steps=args.steps,
    )

    adv_preserve = torch.clamp(preserve_batch + delta, 0.0, 1.0)
    adv_disrupt = torch.clamp(disrupt_batch + delta, 0.0, 1.0)

    new_preserve = avg_target_confidence(model, normalize, adv_preserve, preserve_labels)
    new_disrupt = avg_target_confidence(model, normalize, adv_disrupt, disrupt_labels)

    print(f"Device: {device}")
    print(f"Max |delta|: {delta.abs().max().item():.5f} (epsilon={args.epsilon:.5f})")
    print(f"Preserve group avg confidence: {clean_preserve * 100:.2f}% -> {new_preserve * 100:.2f}%")
    print(f"Disrupt group avg confidence:  {clean_disrupt * 100:.2f}% -> {new_disrupt * 100:.2f}%")

    if args.save_delta:
        args.save_delta.parent.mkdir(parents=True, exist_ok=True)
        torch.save(delta.cpu(), args.save_delta)
        print(f"Saved perturbation tensor to {args.save_delta}")


if __name__ == "__main__":
    main()
