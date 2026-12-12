"""Load the validation-calibrated fusion config exported by notebook 04 and apply the deployed OR rule."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from src.fusion_utils import predict_multimodal_verdict

IDENTITY = {"a": 1.0, "b": 0.0}


def load_fusion_config(config_path: Optional[Path]) -> Dict[str, object]:
    """Read `fusion_config.json` (Platt parameters + thresholds fitted on validation) or neutral defaults."""
    cfg: Dict[str, object] = {
        "face_threshold": 0.5, "voice_threshold": 0.5,
        "face_calib": dict(IDENTITY), "voice_calib": dict(IDENTITY), "calibrated": False,
    }
    if config_path is not None and Path(config_path).is_file():
        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        cfg["face_threshold"] = float(data.get("face_threshold", 0.5))
        cfg["voice_threshold"] = float(data.get("voice_threshold", 0.5))
        for key in ("face_calib", "voice_calib"):
            if isinstance(data.get(key), dict):
                cfg[key] = {"a": float(data[key]["a"]), "b": float(data[key]["b"])}
        cfg["calibrated"] = True
        cfg["test_summary"] = data.get("test_summary")
    return cfg


def run_fusion(p_face: float, p_voice: Optional[float], config: Dict[str, object]) -> Dict[str, object]:
    return predict_multimodal_verdict(
        p_face=p_face,
        p_voice=p_voice,
        face_threshold=float(config["face_threshold"]),
        voice_threshold=float(config["voice_threshold"]),
        face_calib=config["face_calib"],
        voice_calib=config["voice_calib"],
    )
