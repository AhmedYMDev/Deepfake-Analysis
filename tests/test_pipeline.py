"""Unit and integration tests for anti-leakage splits, preprocessing, fusion, Grad-CAM, and notebooks."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import importlib.util

from app.fusion import load_fusion_config, run_fusion
from src.audio_utils import apply_spec_augment, cmvn_normalize, extract_waveform_ffmpeg, make_eval_windows, slice_audio_window
from src.face_crop_utils import crop_face_region, crop_face_sbi_style, expand_and_clip_box, sample_frame_indices
from src.fusion_utils import (
    bootstrap_ci_by_group,
    compute_eer,
    compute_roc_auc,
    evaluate_binary_predictions,
    logit,
    noisy_or_fusion,
    or_margin_score,
    platt_calibrate,
    predict_multimodal_verdict,
)

HAS_LIBROSA = importlib.util.find_spec("librosa") is not None
HAS_TORCH_STACK = all(importlib.util.find_spec(m) is not None for m in ("torch", "torchvision", "efficientnet_pytorch", "transformers", "cv2", "librosa"))
from src.gradcam_utils import overlay_heatmap_on_rgb
from src.split_utils import (
    assert_identity_disjoint_splits,
    assert_prediction_alignment,
    extract_celebdf_identity,
    parse_celebdf_test_list,
)


class TestSplitUtils(unittest.TestCase):
    def test_disjoint_splits_pass_and_leakage_raises(self):
        tr = [{"source": "id1", "video_id": "v1"}, {"source": "id1", "video_id": "v2"}]
        va = [{"source": "id2", "video_id": "v3"}]
        te = [{"source": "id3", "video_id": "v4"}]
        res = assert_identity_disjoint_splits(tr, va, te)
        self.assertEqual(res["n_train"], 2)
        self.assertEqual(res["n_val_groups"], 1)

        with self.assertRaises(AssertionError):
            assert_identity_disjoint_splits(tr, [{"source": "id1", "video_id": "v5"}], te)

        with self.assertRaises(AssertionError):
            assert_identity_disjoint_splits(tr, va, [{"source": "id4", "video_id": "v1"}])

    def test_prediction_alignment(self):
        f = [{"video_id": "v1"}, {"video_id": "v2"}]
        v = [{"video_id": "v2"}, {"video_id": "v1"}]
        self.assertEqual(assert_prediction_alignment(f, v), {"v1", "v2"})
        with self.assertRaises(AssertionError):
            assert_prediction_alignment(f, [{"video_id": "v1"}])

    def test_celebdf_parser_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            txt = Path(tmp) / "List_of_testing_videos.txt"
            txt.write_text("1 Celeb-real/id42_0002.mp4\n0 Celeb-synthesis/id1_id0_0007.mp4\n", encoding="utf-8")
            parsed = parse_celebdf_test_list(txt)
            # 1 (Real) -> 0, 0 (Fake) -> 1
            self.assertEqual(parsed, [("Celeb-real/id42_0002.mp4", 0), ("Celeb-synthesis/id1_id0_0007.mp4", 1)])
        self.assertEqual(extract_celebdf_identity("Celeb-real/id42_0002.mp4"), "id42")
        self.assertEqual(extract_celebdf_identity("Celeb-synthesis/id1_id0_0007.mp4"), "id1")


class TestFaceCropUtils(unittest.TestCase):
    def test_sampling_and_box_expansion(self):
        self.assertEqual(sample_frame_indices(100, 5), [0, 25, 50, 74, 99])
        self.assertEqual(sample_frame_indices(10, 1), [5])

        nx1, ny1, nx2, ny2 = expand_and_clip_box((10, 10, 50, 50), img_width=100, img_height=100, margin=1.5)
        self.assertEqual((nx1, ny1, nx2, ny2), (0, 0, 60, 60))

    def test_crop_face_region_with_and_without_box(self):
        img = np.random.randint(0, 255, size=(300, 400, 3), dtype=np.uint8)
        crop, found = crop_face_region(img, box=(100, 50, 220, 170), margin=1.3, target_size=380)
        self.assertTrue(found)
        self.assertEqual(crop.shape, (380, 380, 3))
        self.assertEqual(crop.dtype, np.uint8)

        fallback_crop, found_fb = crop_face_region(img, box=None, target_size=224)
        self.assertFalse(found_fb)
        self.assertEqual(fallback_crop.shape, (224, 224, 3))

    def test_sbi_style_crop_expands_box_by_25_percent_per_side(self):
        img = np.zeros((400, 400, 3), dtype=np.uint8)
        img[150:250, 100:300] = 255  # 200x100 white rectangle = the "face box"
        crop, found = crop_face_sbi_style(img, (100, 150, 300, 250), target_size=300)
        self.assertTrue(found)
        self.assertEqual(crop.shape, (300, 300, 3))
        # Expanded region = x 50..350, y 125..275 -> the box covers 2/3 of each dimension of the crop
        white_fraction = float((crop[..., 0] > 127).mean())
        self.assertAlmostEqual(white_fraction, (2 / 3) ** 2, delta=0.02)


class TestAudioUtils(unittest.TestCase):
    def test_slice_cmvn_specaugment(self):
        rng = np.random.default_rng(0)
        long_wav = rng.normal(0.0, 0.2, size=80000).astype(np.float32)
        c1 = slice_audio_window(long_wav, sample_rate=16000, duration_sec=4.0, random_offset=False)
        self.assertEqual(c1.shape, (64000,))

        short_wav = np.ones(16000, dtype=np.float32)
        c2 = slice_audio_window(short_wav, sample_rate=16000, duration_sec=4.0, random_offset=True, rng=np.random.default_rng(7))
        self.assertEqual(c2.shape, (64000,))

        norm = cmvn_normalize(c1)
        self.assertAlmostEqual(float(norm.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(norm.std()), 1.0, places=4)

        spec = rng.normal(0.0, 1.0, size=(1, 80, 400)).astype(np.float32)
        aug = apply_spec_augment(spec, rng=np.random.default_rng(1))
        self.assertEqual(aug.shape, (1, 80, 400))

    def test_eval_windows_cover_clip(self):
        self.assertEqual(make_eval_windows(np.ones(16000, np.float32)).shape, (1, 64000))
        long_wav = np.arange(16000 * 20, dtype=np.float32)
        wins = make_eval_windows(long_wav, max_windows=4)
        self.assertEqual(wins.shape, (4, 64000))
        self.assertEqual(wins[0, 0], 0.0)
        self.assertEqual(wins[-1, -1], long_wav[-1])

    @unittest.skipUnless(HAS_LIBROSA, "librosa required")
    def test_trim_silence_removes_leading_silence(self):
        from src.audio_utils import trim_silence

        tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
        wav = np.concatenate([np.zeros(32000, np.float32), tone, np.zeros(8000, np.float32)])
        trimmed = trim_silence(wav)
        self.assertLess(len(trimmed), 20000)
        self.assertGreater(len(trimmed), 15000)

    @unittest.skipUnless(shutil.which("ffmpeg") is not None, "ffmpeg required")
    def test_ffmpeg_extract_audio_and_missing_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            av_mp4 = Path(tmp) / "av.mp4"
            v_only_mp4 = Path(tmp) / "video_only.mp4"

            # Synthesize a tiny 1.5s video+audio clip and a video-only clip
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1.5",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
                    "-c:v", "mpeg4", "-c:a", "aac", str(av_mp4),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1.0",
                    "-c:v", "mpeg4", str(v_only_mp4),
                ],
                check=True,
            )

            wav, status = extract_waveform_ffmpeg(str(av_mp4), sample_rate=16000)
            self.assertEqual(status, "ok")
            self.assertIsNotNone(wav)
            self.assertGreater(len(wav), 20000)
            self.assertTrue(np.isfinite(wav).all())

            wav_missing, status_missing = extract_waveform_ffmpeg(str(v_only_mp4), sample_rate=16000)
            self.assertIsNone(wav_missing)
            self.assertNotEqual(status_missing, "ok")


class TestFusionAndMetrics(unittest.TestCase):
    def test_four_categories_and_missing_audio(self):
        self.assertAlmostEqual(noisy_or_fusion(0.0, 0.0), 0.0)
        self.assertAlmostEqual(noisy_or_fusion(0.5, 0.5), 0.75)

        v_a = predict_multimodal_verdict(0.1, 0.1)
        self.assertEqual((v_a["predicted_category"], v_a["global_verdict"]), (0, "REAL"))

        v_b = predict_multimodal_verdict(0.1, 0.9)
        self.assertEqual((v_b["predicted_category"], v_b["global_verdict"]), (1, "FAKE"))

        v_c = predict_multimodal_verdict(0.9, 0.1)
        self.assertEqual((v_c["predicted_category"], v_c["global_verdict"]), (2, "FAKE"))

        v_d = predict_multimodal_verdict(0.9, 0.9)
        self.assertEqual((v_d["predicted_category"], v_d["global_verdict"]), (3, "FAKE"))

        v_no_aud = predict_multimodal_verdict(0.8, None)
        self.assertFalse(v_no_aud["audio_available"])
        self.assertEqual(v_no_aud["global_verdict"], "FAKE")

    def test_metrics_and_fusion_config(self):
        y = [0, 0, 1, 1]
        s = [0.1, 0.2, 0.8, 0.9]
        self.assertAlmostEqual(compute_roc_auc(y, s), 1.0)
        self.assertAlmostEqual(compute_eer(y, s), 0.0)
        m = evaluate_binary_predictions(y, s, threshold=0.5)
        self.assertEqual(m["balanced_accuracy"], 1.0)
        self.assertEqual(m["macro_f1"], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "fusion_config.json"
            cfg_p.write_text(json.dumps({
                "rule": "or_margin", "face_threshold": 0.4, "voice_threshold": 0.7,
                "face_calib": {"a": 2.0, "b": -0.5}, "voice_calib": {"a": 1.0, "b": 0.0},
            }), encoding="utf-8")
            cfg = load_fusion_config(cfg_p)
            self.assertTrue(cfg["calibrated"])
            res = run_fusion(0.3, 0.6, cfg)
            pf = platt_calibrate(0.3, 2.0, -0.5)
            self.assertAlmostEqual(res["p_face"], round(pf, 4))
            expected_fake = (pf >= 0.4) or (0.6 >= 0.7)
            self.assertEqual(res["global_verdict"], "FAKE" if expected_fake else "REAL")
            self.assertEqual(res["global_verdict"] == "FAKE", res["p_global"] >= 0.5)

    def test_or_margin_equals_or_rule_and_calibration(self):
        rng = np.random.default_rng(3)
        pf, pv = rng.uniform(0.01, 0.99, 500), rng.uniform(0.01, 0.99, 500)
        tf, tv = 0.37, 0.62
        margin = or_margin_score(pf, pv, tf, tv)
        np.testing.assert_array_equal(margin >= 0, (pf >= tf) | (pv >= tv))
        self.assertAlmostEqual(platt_calibrate(0.73), 0.73, places=6)
        self.assertAlmostEqual(float(logit(0.5)), 0.0, places=9)

    def test_identity_bootstrap_ci(self):
        rng = np.random.default_rng(0)
        groups = np.repeat([f"id{i}" for i in range(30)], 10)
        y = rng.integers(0, 2, len(groups))
        s = y * 0.6 + rng.uniform(0, 0.5, len(groups))
        ci = bootstrap_ci_by_group(y, s, groups, compute_roc_auc, n_boot=200)
        self.assertLessEqual(ci["ci_low"], ci["value"])
        self.assertGreaterEqual(ci["ci_high"], ci["value"])


class TestGradcamAndRepositoryIntegrity(unittest.TestCase):
    def test_gradcam_overlay(self):
        img = np.full((380, 380, 3), 128, dtype=np.uint8)
        cam = np.linspace(0.0, 1.0, 144, dtype=np.float32).reshape(12, 12)
        out = overlay_heatmap_on_rgb(img, cam, alpha=0.45)
        self.assertEqual(out.shape, (380, 380, 3))
        self.assertEqual(out.dtype, np.uint8)

        zero_out = overlay_heatmap_on_rgb(img, np.zeros((12, 12), dtype=np.float32), alpha=0.45)
        self.assertEqual(zero_out.shape, (380, 380, 3))

    def test_all_python_modules_parse(self):
        py_files = list((PROJECT_ROOT / "src").glob("*.py")) + list((PROJECT_ROOT / "app").glob("*.py"))
        self.assertGreaterEqual(len(py_files), 9)
        for p in py_files:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    def test_app_modules_really_import(self):
        """Parsing is not enough: an ImportError (e.g. a renamed helper) would crash `streamlit run`."""
        import importlib

        for mod in ("app.fusion", "app.face_pipeline", "app.voice_pipeline", "src.split_utils", "src.gradcam_utils"):
            importlib.import_module(mod)

    def test_notebook_copies_match_src(self):
        """Every function a notebook shares with src/ must be byte-for-byte the same AST (no silent divergence)."""
        src_defs = {}
        for p in (PROJECT_ROOT / "src").glob("*.py"):
            for node in ast.parse(p.read_text(encoding="utf-8")).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    src_defs[node.name] = ast.dump(node)
        shared_total = 0
        for nb_path in sorted((PROJECT_ROOT / "notebooks").glob("0[234]_*.ipynb")):
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            for cell in nb["cells"]:
                if cell["cell_type"] != "code":
                    continue
                for node in ast.parse("".join(cell["source"])).body:
                    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in src_defs:
                        shared_total += 1
                        self.assertEqual(ast.dump(node), src_defs[node.name],
                                         f"{nb_path.name}: {node.name} differs from src/ -> run tools/build_notebooks.py")
        self.assertGreaterEqual(shared_total, 15)

    def test_all_notebooks_valid_json_and_python_syntax(self):
        nb_files = sorted((PROJECT_ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(
            [p.name for p in nb_files],
            [
                "01_fakeavceleb_extraction.ipynb",
                "02_face_baseline_and_sbi.ipynb",
                "03_voice_generalizable.ipynb",
                "04_multimodal_fusion_eval.ipynb",
            ],
        )
        for nb_path in nb_files:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            for idx, cell in enumerate(nb["cells"]):
                if cell.get("cell_type") == "code":
                    src = "".join(cell.get("source", []))
                    if src.strip():
                        ast.parse(src, filename=f"{nb_path.name}#cell{idx}")


@unittest.skipUnless(HAS_TORCH_STACK and shutil.which("ffmpeg") is not None, "torch/efficientnet/transformers/cv2/librosa + ffmpeg required")
class TestEndToEndDemo(unittest.TestCase):
    """Run the real app pipelines on a synthetic video with randomly initialised checkpoints."""

    def test_face_voice_fusion_end_to_end(self):
        import torch
        from efficientnet_pytorch import EfficientNet
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        from app.face_pipeline import FaceDetectorPipeline
        from app.voice_pipeline import VoiceDetectorPipeline
        from src.voice_models import Wav2Vec2Deepfake

        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            video = tmp / "clip.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x120:d=2:r=8",
                            "-f", "lavfi", "-i", "sine=frequency=300:duration=2", "-shortest",
                            "-c:v", "mpeg4", "-c:a", "aac", str(video)], check=True)

            sbi = EfficientNet.from_name("efficientnet-b4", num_classes=2)
            torch.save({"model": {"net." + k: v for k, v in sbi.state_dict().items()}}, tmp / "face_sbi_effb4.pth")
            face = FaceDetectorPipeline(tmp / "face_sbi_effb4.pth", mode="sbi", checkpoint_dir=tmp).predict_video(str(video), num_frames=2)
            self.assertTrue(face["model_loaded"])
            self.assertTrue(0.0 <= face["p_face"] <= 1.0)
            self.assertEqual(face["gradcam_overlay"].shape, (380, 380, 3))

            enc_cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                                     conv_dim=(32,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2)
            (tmp / "wav2vec2_config.json").write_text(enc_cfg.to_json_string())
            torch.save(Wav2Vec2Deepfake(Wav2Vec2Model(enc_cfg)).state_dict(), tmp / "best_voice_model.pt")
            (tmp / "voice_config.json").write_text(json.dumps({"backbone": "wav2vec2"}))
            voice = VoiceDetectorPipeline(tmp / "best_voice_model.pt", tmp / "voice_config.json", tmp / "wav2vec2_config.json").predict_media(str(video))
            self.assertTrue(voice["model_loaded"] and voice["audio_available"])
            self.assertTrue(0.0 <= voice["p_voice"] <= 1.0)

            verdict = run_fusion(face["p_face"], voice["p_voice"], load_fusion_config(None))
            self.assertIn(verdict["global_verdict"], {"REAL", "FAKE"})


if __name__ == "__main__":
    unittest.main()
