"""Face branch inference (SBI EfficientNet-B4 or ResNet-18 baseline) + Grad-CAM.

Uses exactly the preprocessing of notebook 02 (same functions from `src/face_crop_utils.py`):
YuNet detection -> SBI-style crop 380x380 -> SBI input in [0, 1] (ResNet: resize 224 + ImageNet norm)
-> video score = mean frame P(fake) over frames with a detected face.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

from src.face_crop_utils import (
    YUNET_FILENAME,
    aggregate_frame_probs,
    crops_to_tensor01,
    extract_face_crops_from_frames,
    make_haar_detector,
    make_yunet_detector,
    read_video_frames,
    to_resnet_input,
)
from src.gradcam_utils import compute_gradcam_map, overlay_heatmap_on_rgb

SBI_SIZE = 380


def _select_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_state_dict(path: Path):
    import torch

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)  # own / official checkpoint
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}
    return {(k[len("net."):] if k.startswith("net.") else k): v for k, v in sd.items()}


class FaceDetectorPipeline:
    """Load SBI (`mode='sbi'`) or the Celeb-DF ResNet-18 baseline (`mode='resnet18'`) and score videos."""

    def __init__(self, checkpoint_path: Optional[Path], mode: str = "sbi", checkpoint_dir: Optional[Path] = None):
        self.mode = mode
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.model = None
        self.device = None
        self.loaded = False
        self.status_msg = "Checkpoint visage absent (mode démonstration)."

        yunet = Path(checkpoint_dir or ".") / YUNET_FILENAME
        self.detector = make_yunet_detector(str(yunet)) if yunet.is_file() else None
        self.detector_name = "YuNet" if self.detector is not None else "Haar (YuNet absent de checkpoints/)"
        if self.detector is None:
            self.detector = make_haar_detector()

        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            self._load_model()

    def _load_model(self) -> None:
        import torch.nn as nn

        self.device = _select_device()
        sd = _load_state_dict(self.checkpoint_path)
        if self.mode == "sbi":
            from efficientnet_pytorch import EfficientNet

            model = EfficientNet.from_name("efficientnet-b4", num_classes=2)
            model.load_state_dict(sd, strict=True)
            model.set_swish(memory_efficient=False)
            self.target_layer = model._conv_head
        else:
            from torchvision import models

            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, 1)
            model.load_state_dict(sd, strict=True)
            self.target_layer = model.layer4[-1]

            class ResNetOnSbiCrops(nn.Module):
                """ResNet-18 fed with [0, 1] SBI crops: resize 224 + ImageNet norm inside (as in notebook 02)."""

                def __init__(self, net):
                    super().__init__()
                    self.net = net

                def forward(self, x01):
                    return self.net(to_resnet_input(x01))

            model = ResNetOnSbiCrops(model)
        self.model = model.to(self.device).eval()
        self.loaded = True
        self.status_msg = f"Visage : {self.mode.upper()} chargé ({self.checkpoint_path.name}), détecteur {self.detector_name}"

    def _forward(self, x01):
        """x01: (T, 3, 380, 380) in [0, 1] -> logits/probabilities of the selected model."""
        import torch

        if self.mode == "sbi":
            logits = self.model(x01)
            return logits, torch.softmax(logits, dim=1)[:, 1]
        logits = self.model(x01)
        return logits, torch.sigmoid(logits.view(-1))

    def predict_video(self, video_path: str, num_frames: int = 16) -> Dict[str, object]:
        frames = read_video_frames(video_path, num_frames)
        if not frames:
            raise RuntimeError("Impossible de décoder la vidéo.")
        crops, found = extract_face_crops_from_frames(frames, self.detector, target_size=SBI_SIZE)

        if not self.loaded or self.model is None:
            mid = crops[len(crops) // 2]
            return {
                "p_face": 0.5, "frame_probs": [], "faces_detected": int(found.sum()), "num_frames": len(crops),
                "rep_face": mid, "gradcam_overlay": mid, "model_loaded": False, "status": self.status_msg,
            }

        import torch

        x01 = crops_to_tensor01(crops, self.device)
        with torch.no_grad():
            _, probs_t = self._forward(x01)
        probs = probs_t.float().cpu().numpy()
        p_face = aggregate_frame_probs(probs, found)

        candidates = np.flatnonzero(found) if found.any() else np.arange(len(probs))
        peak = int(candidates[np.argmax(probs[candidates])])
        cam, _ = compute_gradcam_map(self.model, self.target_layer, x01[peak:peak + 1],
                                     target_class=1 if self.mode == "sbi" else None)
        return {
            "p_face": p_face,
            "frame_probs": [round(float(p), 4) for p in probs],
            "faces_detected": int(found.sum()),
            "num_frames": len(crops),
            "rep_face": crops[peak],
            "gradcam_overlay": overlay_heatmap_on_rgb(crops[peak], cam, alpha=0.45),
            "model_loaded": True,
            "status": self.status_msg,
        }
