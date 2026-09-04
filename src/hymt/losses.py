"""Squared earth-mover distance and the HyMT multitask objective."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hymt.constants import APPEAL_BINS, AUX_LOSS_WEIGHT, BIN_CENTERS


def squared_emd(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Hou et al. (2016) EMD^2 between two 7-bin histograms.

    ``pred`` is a softmax distribution. ``target`` is a non-negative histogram
    that is renormalised per row. Returns a (B,) tensor.
    """
    if pred.shape[-1] != APPEAL_BINS or target.shape[-1] != APPEAL_BINS:
        raise ValueError(f"expected {APPEAL_BINS} bins, got {pred.shape} / {target.shape}")
    target = target.clamp_min(0)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    cdf_p = pred.cumsum(dim=-1)
    cdf_t = target.cumsum(dim=-1)
    return ((cdf_p - cdf_t) ** 2).mean(dim=-1)


def expected_score(prob: torch.Tensor) -> torch.Tensor:
    centers = prob.new_tensor(BIN_CENTERS)
    return (prob * centers).sum(dim=-1)


def mos_to_histogram(mos: torch.Tensor, sd: torch.Tensor | None = None) -> torch.Tensor:
    """Soft 7-bin histogram centred on a mean opinion score.

    Used when the empirical rating histogram is missing. The mass is a
    discretised Gaussian on {1..7} with s.d. equal to the per-image rater s.d.,
    falling back to 0.85 scale points.
    """
    centers = mos.new_tensor(BIN_CENTERS).view(1, -1)
    sigma = 0.85 * mos.new_ones(mos.shape)
    if sd is not None:
        sigma = sd.clamp_min(0.35)
    z = -0.5 * ((centers - mos.unsqueeze(-1)) / sigma.unsqueeze(-1)) ** 2
    hist = torch.exp(z)
    return hist / hist.sum(dim=-1, keepdim=True)


def rater_weights(appeal_sd: torch.Tensor) -> torch.Tensor:
    """w_i = (1 + s_i)^{-1}, renormalised to unit mean."""
    raw = 1.0 / (1.0 + appeal_sd.clamp_min(0))
    return raw / raw.mean().clamp_min(1e-8)


def hymt_loss(
    appeal_prob: torch.Tensor,
    appeal_hist: torch.Tensor,
    pred_dims: torch.Tensor,
    target_dims: torch.Tensor,
    appeal_sd: torch.Tensor,
    aux_weight: float = AUX_LOSS_WEIGHT,
    weight_by_consistency: bool = True,
    appeal_as_mse: bool = False,
    appeal_mos: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Full HyMT loss, with the two ablations used in Table 3.

    ``appeal_as_mse`` replaces EMD^2 by MSE on the MOS (ablation row).
    ``weight_by_consistency=False`` drops the per-image (1+s_i)^{-1} factor.
    """
    if appeal_as_mse:
        if appeal_mos is None:
            raise ValueError("appeal_mos is required when appeal_as_mse=True")
        appeal_term = F.mse_loss(expected_score(appeal_prob), appeal_mos, reduction="none")
    else:
        appeal_term = squared_emd(appeal_prob, appeal_hist)

    dim_term = F.mse_loss(pred_dims, target_dims, reduction="none").mean(dim=-1)
    per_image = appeal_term + aux_weight * dim_term
    if weight_by_consistency:
        w = rater_weights(appeal_sd)
        per_image = per_image * w
    loss = per_image.mean()
    return {
        "loss": loss,
        "emd": appeal_term.mean().detach(),
        "mse_dims": dim_term.mean().detach(),
    }
