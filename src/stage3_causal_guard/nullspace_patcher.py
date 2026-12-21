"""Orthogonal projection of a measured shortcut-sensitive latent subspace.

The subspace is estimated from paired clean/corrupted *training inputs*.
This is a controlled-intervention method, not a general causal guarantee.
"""

import torch

__all__ = ["NullSpacePatcher"]


class NullSpacePatcher:
    def __init__(self, eps: float = 1e-7):
        self.eps = eps

    def fit_from_interventions(
        self, z_clean: torch.Tensor, z_corrupted: torch.Tensor, rank: int = 1
    ) -> torch.Tensor:
        """Return ``I - U U.T`` in the forecast latent coordinate system."""
        if z_clean.shape != z_corrupted.shape or z_clean.ndim != 3:
            raise ValueError("paired latent tensors must have equal [B, T, d_inv] shape")
        d_inv = z_clean.shape[-1]
        if not 0 <= rank <= d_inv:
            raise ValueError("rank must be between zero and d_inv")
        difference = (z_corrupted - z_clean).reshape(-1, d_inv).float()
        if not torch.isfinite(difference).all():
            raise ValueError("non-finite latent difference")
        if rank == 0:
            return torch.eye(d_inv, device=difference.device, dtype=difference.dtype)
        if torch.linalg.vector_norm(difference) <= self.eps:
            raise ValueError("no measurable intervention effect")
        _, singular_values, vh = torch.linalg.svd(difference, full_matrices=False)
        if singular_values[rank - 1] <= self.eps:
            raise ValueError("requested rank exceeds measured intervention rank")
        basis = vh[:rank].T.contiguous()
        projector = torch.eye(d_inv, device=difference.device) - basis @ basis.T
        return 0.5 * (projector + projector.T)

    @staticmethod
    def validate_projection(projector: torch.Tensor, atol: float = 1e-4) -> None:
        if projector.ndim != 2 or projector.shape[0] != projector.shape[1]:
            raise ValueError("projector must be square")
        if not torch.isfinite(projector).all():
            raise ValueError("projector contains non-finite values")
        if not torch.allclose(projector, projector.T, atol=atol, rtol=0):
            raise ValueError("projector is not symmetric")
        if not torch.allclose(projector @ projector, projector, atol=atol, rtol=0):
            raise ValueError("projector is not idempotent")

    def project_latent_trajectory(self, z_pred: torch.Tensor, p_inv: torch.Tensor) -> torch.Tensor:
        self.validate_projection(p_inv)
        if z_pred.shape[-1] != p_inv.shape[0]:
            raise ValueError("latent and projector dimensions differ")
        return z_pred @ p_inv
