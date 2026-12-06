
import math
import numpy as np
import torch


def binary_mask(mask, shape, device):
    if tuple(mask.shape) != tuple(shape):
        raise ValueError("Mask shape mismatch")

    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("Mask must be binary")

    return mask.to(device=device, dtype=torch.bool)


def validate_blocks(blocks, dimensions):
    indices = []

    for name, values in blocks.items():
        if not values:
            raise ValueError("Empty source block")

        indices.extend(values)

    if sorted(indices) != list(range(dimensions)):
        raise ValueError(
            "Source blocks must partition features exactly"
        )


def selected_errors(prediction, target, mask):
    if prediction.shape != target.shape:
        raise ValueError("Prediction-target shape mismatch")

    if prediction.ndim != 2:
        raise ValueError("Expected two-dimensional tensors")

    mask = binary_mask(
        mask, prediction.shape, prediction.device
    )

    if not mask.any():
        return None

    p = prediction[mask]
    t = target[mask]

    if not torch.isfinite(p).all():
        raise ValueError("Nonfinite scored prediction")

    if not torch.isfinite(t).all():
        raise ValueError("Nonfinite scored target")

    errors = p - t

    if not torch.isfinite(errors).all():
        raise ValueError("Nonfinite residual")

    return errors


def checked_mse(errors):
    result = errors.square().mean()

    if not torch.isfinite(result):
        raise ValueError("Nonfinite MSE")

    return result


def training_loss(
    prediction,
    target,
    original_mask,
    source_blocks,
    ablation
):
    if prediction.shape != target.shape:
        raise ValueError("Shape mismatch")

    if prediction.ndim != 2:
        raise ValueError("Expected two-dimensional tensors")

    if ablation not in ("A0", "A1", "A2", "A3"):
        raise ValueError("Unknown ablation")

    observed = binary_mask(
        original_mask,
        prediction.shape,
        prediction.device
    )

    validate_blocks(
        source_blocks, prediction.shape[1]
    )

    if ablation == "A0":
        safe_target = torch.where(
            observed,
            target,
            torch.zeros_like(target)
        )

        errors = selected_errors(
            prediction,
            safe_target,
            torch.ones_like(observed)
        )

        if errors is None:
            return None

        return checked_mse(errors)

    if ablation in ("A1", "A2"):
        errors = selected_errors(
            prediction, target, observed
        )

        if errors is None:
            return None

        return checked_mse(errors)

    losses = []

    for indices in source_blocks.values():
        errors = selected_errors(
            prediction[:, indices],
            target[:, indices],
            observed[:, indices]
        )

        if errors is not None:
            losses.append(checked_mse(errors))

    if not losses:
        return None

    return torch.stack(losses).mean()


def reconstruction_metrics(
    prediction,
    target,
    original_mask,
    score_mask,
    source_blocks
):
    if prediction.shape != target.shape:
        raise ValueError("Shape mismatch")

    if prediction.ndim != 2:
        raise ValueError("Expected two-dimensional tensors")

    observed = binary_mask(
        original_mask,
        prediction.shape,
        prediction.device
    )

    scored = binary_mask(
        score_mask,
        prediction.shape,
        prediction.device
    )

    if torch.any(scored & ~observed):
        raise ValueError(
            "Naturally missing target cannot be scored"
        )

    validate_blocks(
        source_blocks, prediction.shape[1]
    )

    result = {
        "status": "not_evaluable",
        "macro_source_standardized_mse": None,
        "micro_mse": None,
        "micro_mae": None,
        "target_count": int(scored.sum().item()),
        "nonempty_sources": 0,
        "sources": {}
    }

    all_errors = selected_errors(
        prediction, target, scored
    )

    source_means = []

    for name, indices in source_blocks.items():
        errors = selected_errors(
            prediction[:, indices],
            target[:, indices],
            scored[:, indices]
        )

        if errors is None:
            result["sources"][name] = {
                "mse": None,
                "mae": None,
                "target_count": 0
            }
            continue

        errors = errors.detach().to(torch.float64)

        mse = checked_mse(errors).item()
        mae = errors.abs().mean().item()

        result["sources"][name] = {
            "mse": mse,
            "mae": mae,
            "target_count": errors.numel()
        }

        source_means.append(mse)

    if all_errors is None:
        return result

    all_errors = all_errors.detach().to(torch.float64)

    result.update({
        "status": "evaluable",
        "macro_source_standardized_mse": (
            math.fsum(source_means) / len(source_means)
        ),
        "micro_mse": checked_mse(all_errors).item(),
        "micro_mae": all_errors.abs().mean().item(),
        "nonempty_sources": len(source_means)
    })

    return result
