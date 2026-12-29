import torch
import torch.nn as nn
import torch.nn.functional as F


def fgsm_attack(
    model: nn.Module,
    image: torch.Tensor,
    target_label: int,
    normalize: nn.Module,
    epsilon: float = 4 / 255,
    clip_range: tuple[float, float] = (0.0, 1.0),
) -> torch.Tensor:
    """Generate a single-step untargeted FGSM perturbation (L_inf norm)."""
    device = image.device
    target = torch.tensor([target_label], dtype=torch.long, device=device)
    delta = torch.zeros_like(image, requires_grad=True)

    logits = model(normalize(torch.clamp(image + delta, *clip_range)))
    loss = F.cross_entropy(logits, target)
    loss.backward()

    with torch.no_grad():
        delta = epsilon * delta.grad.sign()
        adv_image = torch.clamp(image + delta, *clip_range)
        delta = adv_image - image

    return delta.detach()


def pgd_attack(
    model: nn.Module,
    image: torch.Tensor,
    target_label: int,
    normalize: nn.Module,
    epsilon: float = 4 / 255,
    alpha: float = 1 / 255,
    steps: int = 10,
    clip_range: tuple[float, float] = (0.0, 1.0),
) -> torch.Tensor:
    """Generate an iterative untargeted PGD perturbation (L_inf norm)."""
    device = image.device
    target = torch.tensor([target_label], dtype=torch.long, device=device)
    delta = torch.zeros_like(image, requires_grad=True)

    for _ in range(steps):
        if delta.grad is not None:
            delta.grad.zero_()

        logits = model(normalize(torch.clamp(image + delta, *clip_range)))
        # Maximize cross-entropy via gradient ascent.
        loss = F.cross_entropy(logits, target)
        loss.backward()

        with torch.no_grad():
            delta.add_(alpha * delta.grad.sign())
            delta.clamp_(-epsilon, epsilon)
            delta.copy_(torch.clamp(image + delta, *clip_range) - image)

    return delta.detach()


def selective_universal_attack(
    model: nn.Module,
    preserve_batch: torch.Tensor,
    preserve_labels: list[int],
    disrupt_batch: torch.Tensor,
    disrupt_labels: list[int],
    normalize: nn.Module,
    epsilon: float = 4 / 255,
    alpha: float = 1 / 255,
    steps: int = 10,
    preserve_weight: float = 1.0,
    disrupt_weight: float = 1.0,
    clip_range: tuple[float, float] = (0.0, 1.0),
) -> torch.Tensor:
    """
    Generate a single shared perturbation that preserves predictions on one batch
    of images while degrading predictions on another batch.
    """
    device = preserve_batch.device
    preserve_targets = torch.tensor(preserve_labels, dtype=torch.long, device=device)
    disrupt_targets = torch.tensor(disrupt_labels, dtype=torch.long, device=device)

    delta = torch.zeros_like(preserve_batch[0:1], requires_grad=True)

    for _ in range(steps):
        if delta.grad is not None:
            delta.grad.zero_()

        preserve_imgs = torch.clamp(preserve_batch + delta, *clip_range)
        disrupt_imgs = torch.clamp(disrupt_batch + delta, *clip_range)

        loss_preserve = F.cross_entropy(model(normalize(preserve_imgs)), preserve_targets)
        loss_disrupt = F.cross_entropy(model(normalize(disrupt_imgs)), disrupt_targets)

        # Minimize loss on preserved images, maximize loss on disrupted images.
        objective = preserve_weight * loss_preserve - disrupt_weight * loss_disrupt
        objective.backward()

        with torch.no_grad():
            delta.sub_(alpha * delta.grad.sign())
            delta.clamp_(-epsilon, epsilon)

    return delta.detach()
