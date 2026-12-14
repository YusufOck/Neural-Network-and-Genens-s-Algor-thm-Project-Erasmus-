"""Source-only H&E optical-density perturbations; no fitted target/template statistics.

Inspired by Tellez et al., Medical Image Analysis 58 (2019), 101544.
This fixed-basis implementation and its ranges are a project adaptation, not a
reproduction or a stain measurement. Geometry and spatial coordinates are retained.
"""
from __future__ import annotations

import random

import numpy as np
from PIL import Image

# Rows are approximate hematoxylin, eosin and residual/DAB RGB OD directions.
# No image, validation set or external cohort was used to estimate this matrix.
STAIN_BASIS = np.array([[.650, .704, .286], [.072, .990, .105], [.268, .570, .776]], dtype=np.float64)
STAIN_BASIS /= np.linalg.norm(STAIN_BASIS, axis=1, keepdims=True)
INVERSE_BASIS = np.linalg.inv(STAIN_BASIS)


def perturb_stain(image: Image.Image, gains=(1., 1.), biases=(0., 0.)) -> Image.Image:
    """Change H/E concentrations, preserving signed residuals and near-white/black background.

    OD=-log((RGB+1)/256); C=OD @ inv(B); OD'=C' @ B.
    Each H/E C'=gain*C+bias; the third coordinate stays unchanged.
    Only OD-sum>.15 and max(RGB)>20 pixels are changed. This intensity mask is
    a background heuristic, not a pathology annotation or tissue segmentation.
    """
    gains, biases = np.asarray(gains, dtype=float), np.asarray(biases, dtype=float)
    if gains.shape != (2,) or biases.shape != (2,) or not np.isfinite([gains, biases]).all() or (gains <= 0).any():
        raise ValueError("Two finite positive gains and two finite biases are required")
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    od = -np.log((rgb.astype(np.float64) + 1.) / 256.)
    concentrations = od @ INVERSE_BASIS
    concentrations[..., :2] = concentrations[..., :2] * gains + biases
    transformed_od = concentrations @ STAIN_BASIS
    # Clipping OD is equivalent to saturating the reconstructed RGB endpoints.
    rebuilt = np.rint(256. * np.exp(-np.clip(transformed_od, 0., np.log(256.))) - 1.)
    mask = (od.sum(axis=2) > .15) & (rgb.max(axis=2) > 20)
    result = rgb.copy()
    result[mask] = np.clip(rebuilt[mask], 0, 255).astype(np.uint8)
    return Image.fromarray(result)


def random_stain(image: Image.Image, rng: random.Random, config: dict) -> Image.Image:
    policy = config["stain_policy"]
    gains = [rng.uniform(*policy["gain_range"]) for _ in range(2)]
    biases = [rng.uniform(*policy["bias_range"]) for _ in range(2)]
    return perturb_stain(image, gains, biases)
