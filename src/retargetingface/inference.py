"""Inference from a pair of renders or from precomputed CLS feature differences."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .models import DIMENSIONS, ExpressionProjector, RigPredictor
from .weights import load_weights


class RetargetingFace:
    """Load the shared projector once and cache each requested rig predictor."""

    def __init__(
        self, weights_dir: str | Path = "weights", *, device: str = "cpu"
    ) -> None:
        self.weights_dir = Path(weights_dir).expanduser().resolve()
        self.device = torch.device(device)
        self.projector = ExpressionProjector()
        load_weights(self.projector, self.weights_dir, "projector")
        self.projector.to(self.device)
        self.predictors: dict[str, RigPredictor] = {}

    def _batch(self, values: np.ndarray | Tensor, width: int) -> Tensor:
        x = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != width or x.shape[0] == 0:
            raise ValueError(f"Expected [N, {width}], got {tuple(x.shape)}")
        if not torch.isfinite(x).all():
            raise ValueError("Input must contain only finite values")
        return x

    @torch.inference_mode()
    def encode_residual(self, residual: np.ndarray | Tensor) -> Tensor:
        """Encode expressive minus neutral DINOv3 CLS features into [N, 128]."""
        code = self.projector(self._batch(residual, 768))
        if not torch.isfinite(code).all():
            raise FloatingPointError("Non-finite expression code")
        return code

    @torch.inference_mode()
    def predict(self, code: np.ndarray | Tensor, target: str) -> Tensor:
        """Decode one batch of codes into native target controls."""
        if target not in DIMENSIONS:
            raise ValueError(f"Choose a target from {', '.join(DIMENSIONS)}")
        values = self._batch(code, 128)
        if target not in self.predictors:
            predictor = RigPredictor(target)
            load_weights(predictor, self.weights_dir, target)
            self.predictors[target] = predictor.to(self.device)
        controls = self.predictors[target](values)
        if not torch.isfinite(controls).all():
            raise FloatingPointError(f"Non-finite {target} prediction")
        return controls

    def infer_residual(self, residual: np.ndarray | Tensor, target: str) -> np.ndarray:
        """Return a float32 NumPy array with one row per input."""
        return self.predict(self.encode_residual(residual), target).cpu().numpy()


@torch.inference_mode()
def dino_residual(
    expression: str | Path,
    neutral: str | Path,
    model_dir: str | Path,
    device: str = "cpu",
) -> np.ndarray:
    """Compute CLS(expression) - CLS(neutral) with a local DINOv3 ViT-B/16."""
    try:
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModel
    except ImportError as exc:
        raise ImportError(
            "Install image support with pip install -e '.[images]'"
        ) from exc

    processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    )
    images = []
    for filename in (expression, neutral):
        with Image.open(filename) as image:
            images.append(image.convert("RGB"))
    pixels = processor(
        images=images, return_tensors="pt", size={"height": 384, "width": 384}
    )["pixel_values"].to(device)
    cls = model(pixel_values=pixels).last_hidden_state[:, 0]
    if tuple(cls.shape) != (2, 768):
        raise ValueError(f"Expected two 768-D CLS tokens, got {tuple(cls.shape)}")
    return (cls[0] - cls[1]).cpu().numpy()
