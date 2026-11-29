"""Orthonormal block DCT and controlled attenuation of AC frequency bands."""
import math

import torch

BANDS = ("low", "mid", "high")
BLOCK_SIZE = 8


class BlockDCT:
    def __init__(self, *, device="cpu"):
        frequencies = torch.arange(BLOCK_SIZE, device=device)
        grid = frequencies[:, None] + frequencies[None, :]
        self.masks = {
            "low": (grid > 0) & (grid <= 5),
            "mid": (grid > 5) & (grid <= 8),
            "high": grid > 8,
        }
        self.basis = math.sqrt(2 / BLOCK_SIZE) * torch.cos(
            (math.pi / BLOCK_SIZE)
            * frequencies[:, None] * (frequencies[None, :] + 0.5)
        )
        self.basis[0] /= math.sqrt(2)

    def forward(self, images):
        """Map NCHW images to [N, C, block row, block col, u, v]."""
        size = BLOCK_SIZE
        if images.ndim != 4 or any(d % size for d in images.shape[-2:]):
            raise ValueError("Expected NCHW images with height and width divisible by 8")
        blocks = images.unfold(-2, size, size).unfold(-2, size, size)
        return self.basis @ blocks @ self.basis.T

    def inverse(self, coefficients):
        blocks = self.basis.T @ coefficients @ self.basis
        return blocks.transpose(-3, -2).flatten(-4, -3).flatten(-2)

    def attenuate(self, coefficients, band, strength):
        """Return reconstructed images, removed AC energy and clipping fraction."""
        mask = self.masks[band]
        region_energy = coefficients.square().masked_fill(~mask, 0).sum()
        total_ac = coefficients.square().reshape(*coefficients.shape[:-2], -1)[..., 1:].sum()
        # Parseval. Reducing amplitude by s removes (2s - s²) of band energy.
        removed_ac = (2 * strength - strength ** 2) * region_energy
        reconstructed = self.inverse(coefficients * (1 - strength * mask))
        clipped = (reconstructed < 0) | (reconstructed > 1)
        return reconstructed.clamp(0, 1), removed_ac, total_ac, clipped.sum()
