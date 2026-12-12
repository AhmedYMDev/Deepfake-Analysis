"""Voice branch inference (Wav2Vec 2.0, fully offline) + Log-Mel display.

Same preprocessing as notebook 03 (functions from `src/audio_utils.py`): FFmpeg 16 kHz mono ->
silence trimming -> up to 4 evaluation windows of 4 s -> per-window CMVN -> mean P(fake).
The encoder is rebuilt from `wav2vec2_config.json` (no internet / Hugging Face download needed).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from src.audio_utils import (
    DEFAULT_DURATION_SEC,
    DEFAULT_SAMPLE_RATE,
    clip_to_cmvn_logmel,
    cmvn_normalize,
    extract_waveform_ffmpeg,
    make_eval_windows,
    trim_silence,
    waveform_to_logmel,
)


def _select_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class VoiceDetectorPipeline:
    """Extract audio, preprocess exactly as in training, and compute the voice fake probability."""

    def __init__(self, checkpoint_path: Optional[Path], config_path: Optional[Path] = None,
                 encoder_config_path: Optional[Path] = None):
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.encoder_config_path = Path(encoder_config_path) if encoder_config_path else None
        self.config = {"backbone": "wav2vec2", "sample_rate": DEFAULT_SAMPLE_RATE, "duration_sec": DEFAULT_DURATION_SEC,
                       "max_windows": 4, "trim_top_db": 40.0}
        if config_path is not None and Path(config_path).is_file():
            self.config.update(json.loads(Path(config_path).read_text(encoding="utf-8")))
        self.model = None
        self.device = None
        self.loaded = False
        self.status_msg = "Checkpoint voix absent (mode démonstration)."
        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            self._load_model()

    def _load_model(self) -> None:
        import torch

        from src.voice_models import MAudioCNN, Wav2Vec2Deepfake

        self.device = _select_device()
        backbone = self.config.get("backbone", "wav2vec2")
        if backbone == "wav2vec2":
            from transformers import Wav2Vec2Config, Wav2Vec2Model

            if self.encoder_config_path is None or not self.encoder_config_path.is_file():
                self.status_msg = "wav2vec2_config.json manquant dans checkpoints/ (exporté par le notebook 03)."
                return
            encoder = Wav2Vec2Model(Wav2Vec2Config.from_json_file(str(self.encoder_config_path)))
            model = Wav2Vec2Deepfake(encoder)
        else:
            model = MAudioCNN()
        sd = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        self.model = model.to(self.device).eval()
        self.loaded = True
        self.status_msg = f"Voix : {backbone} chargé ({self.checkpoint_path.name})"

    def predict_media(self, media_path: str) -> Dict[str, object]:
        sr = int(self.config.get("sample_rate", DEFAULT_SAMPLE_RATE))
        dur = float(self.config.get("duration_sec", DEFAULT_DURATION_SEC))

        wav, status = extract_waveform_ffmpeg(media_path, sample_rate=sr)
        if status != "ok" or wav is None or float(np.sqrt(np.mean(np.square(wav)))) < 1e-5:
            return {"audio_available": False, "p_voice": None, "window_probs": [], "log_mel": None,
                    "status": f"Audio indisponible ({status})", "model_loaded": self.loaded}

        wav = trim_silence(wav, sr, top_db=float(self.config.get("trim_top_db", 40.0)))
        windows = make_eval_windows(wav, sr, dur, int(self.config.get("max_windows", 4)))
        log_mel = waveform_to_logmel(windows[0], sample_rate=sr, duration_sec=dur)[0]

        if not self.loaded or self.model is None:
            return {"audio_available": True, "p_voice": 0.5, "window_probs": [], "log_mel": log_mel,
                    "status": self.status_msg, "model_loaded": False}

        import torch

        if self.config.get("backbone", "wav2vec2") == "wav2vec2":
            x = np.stack([cmvn_normalize(w) for w in windows])
        else:
            x = np.stack([clip_to_cmvn_logmel(w, sr) for w in windows])
        with torch.no_grad():
            probs = torch.sigmoid(self.model(torch.from_numpy(x.astype(np.float32)).to(self.device)).float().view(-1)).cpu().numpy()
        return {
            "audio_available": True,
            "p_voice": float(probs.mean()),
            "window_probs": [round(float(p), 4) for p in probs],
            "log_mel": log_mel,
            "status": self.status_msg,
            "model_loaded": True,
        }
