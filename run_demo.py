import argparse
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torchvision.transforms import v2

from attacks import fgsm_attack, pgd_attack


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


def predict_prob(model, normalize, image: torch.Tensor, label: int) -> tuple[float, int]:
    with torch.no_grad():
        probs = torch.softmax(model(normalize(image)), dim=1)[0]
    top_idx = int(probs.argmax().item())
    return float(probs[label].item()), top_idx


def main():
    parser = argparse.ArgumentParser(description="Run FGSM or PGD on a single image.")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image")
    parser.add_argument(
        "--attack", choices=["fgsm", "pgd"], default="pgd", help="Attack method"
    )
    parser.add_argument(
        "--epsilon", type=float, default=4 / 255, help="Max L_inf perturbation"
    )
    parser.add_argument("--alpha", type=float, default=1 / 255, help="PGD step size")
    parser.add_argument("--steps", type=int, default=10, help="PGD iterations")
    parser.add_argument(
        "--save", type=Path, default=None, help="Optional path to save adversarial image"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, categories = load_model(device)
    preprocess, normalize = get_transforms()

    with Image.open(args.image).convert("RGB") as im:
        image = preprocess(im).unsqueeze(0).to(device)

    _, target_label = predict_prob(model, normalize, image, label=0)
    clean_prob, _ = predict_prob(model, normalize, image, target_label)

    if args.attack == "fgsm":
        delta = fgsm_attack(model, image, target_label, normalize, epsilon=args.epsilon)
    else:
        delta = pgd_attack(
            model,
            image,
            target_label,
            normalize,
            epsilon=args.epsilon,
            alpha=args.alpha,
            steps=args.steps,
        )

    adv_image = torch.clamp(image + delta, 0.0, 1.0)
    adv_prob, adv_top = predict_prob(model, normalize, adv_image, target_label)

    print(f"Device: {device}")
    print(f"Original top-1: {categories[target_label]} ({clean_prob * 100:.2f}%)")
    print(
        f"After {args.attack.upper()} (eps={args.epsilon:.4f}): "
        f"{categories[target_label]} dropped to {adv_prob * 100:.2f}% | "
        f"New top-1: {categories[adv_top]}"
    )

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        out_img = v2.ToPILImage()(adv_image.squeeze(0).cpu())
        out_img.save(args.save)
        print(f"Saved adversarial image to {args.save}")


if __name__ == "__main__":
    main()
