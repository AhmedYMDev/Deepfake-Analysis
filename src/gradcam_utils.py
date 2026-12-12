"""Grad-CAM visual explanation helper and RGB heatmap overlay utilities."""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
from PIL import Image


def overlay_heatmap_on_rgb(
    face_rgb: np.ndarray,
    heatmap_01: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Blend a `[0, 1]` 2D spatial importance map onto an `(H, W, 3)` uint8 RGB face image
    using a crisp blue-green-yellow-red colormap (pure NumPy/PIL, no matplotlib runtime dependency).
    """
    if face_rgb.ndim != 3 or face_rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got {face_rgb.shape}")
    if heatmap_01.ndim != 2:
        raise ValueError(f"Expected 2D heatmap, got {heatmap_01.shape}")

    h, w = face_rgb.shape[:2]
    cam = np.asarray(heatmap_01, dtype=np.float32)
    cam = cam - float(cam.min())
    denom = float(cam.max())
    if denom > 1e-8:
        cam = cam / denom
    else:
        cam = np.zeros_like(cam)

    if cam.shape != (h, w):
        resample = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
        cam_img = Image.fromarray((cam * 255.0).astype(np.uint8)).resize((w, h), resample=resample)
        cam = np.asarray(cam_img, dtype=np.float32) / 255.0

    # Jet-like RGB ramp in [0, 255]
    r = np.clip(1.5 - np.abs(4.0 * cam - 3.0), 0.0, 1.0) * 255.0
    g = np.clip(1.5 - np.abs(4.0 * cam - 2.0), 0.0, 1.0) * 255.0
    b = np.clip(1.5 - np.abs(4.0 * cam - 1.0), 0.0, 1.0) * 255.0
    jet = np.stack([r, g, b], axis=-1).astype(np.float32)

    base = face_rgb.astype(np.float32)
    blended = (1.0 - float(alpha)) * base + float(alpha) * jet
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def compute_gradcam_map(
    model,
    target_layer,
    input_tensor,
    target_class: Optional[int] = None,
) -> Tuple[np.ndarray, float]:
    """
    Compute 2D Grad-CAM `[0, 1]` map and predicted fake probability for a `(1, 3, H, W)` tensor.

    Supports both 1-logit binary classifiers (`shape == (1,)` or `(1, 1)`) and
    2-logit classifiers (`shape == (1, 2)` where index 1 = FAKE).
    """
    import torch

    activations = []
    gradients = []

    def fwd_hook(_module, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        if logits.ndim == 1 or (logits.ndim == 2 and logits.shape[1] == 1):
            logit = logits.view(-1)[0]
            prob_fake = float(torch.sigmoid(logit).item())
            score = logit
        else:
            probs = torch.softmax(logits, dim=-1)[0]
            cls_idx = 1 if target_class is None else int(target_class)
            prob_fake = float(probs[1].item())
            score = logits[0, cls_idx]

        score.backward()
        act = activations[0][0]   # (C, h, w)
        grad = gradients[0][0]    # (C, h, w)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        if cam.max() > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)
        return cam.astype(np.float32), prob_fake
    finally:
        h_fwd.remove()
        h_bwd.remove()
