"""Streamlit demo — Sujet 21 : Analyse de contenus audio-visuels pour détecter les deepfakes (Visage + Voix)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.face_pipeline import FaceDetectorPipeline  # noqa: E402
from app.fusion import load_fusion_config, run_fusion  # noqa: E402
from app.voice_pipeline import VoiceDetectorPipeline  # noqa: E402

CKPT_DIR = ROOT_DIR / "checkpoints"


def first_existing(*names):
    for n in names:
        if (CKPT_DIR / n).is_file():
            return CKPT_DIR / n
    return None


@st.cache_resource
def get_face_pipeline(mode: str) -> FaceDetectorPipeline:
    ckpt = first_existing("face_sbi_effb4.pth", "face_sbi_effb4.tar", "FFraw.pth") if mode == "sbi" else first_existing("face_resnet18_celebdf.pt")
    return FaceDetectorPipeline(ckpt, mode=mode, checkpoint_dir=CKPT_DIR)


@st.cache_resource
def get_voice_pipeline() -> VoiceDetectorPipeline:
    return VoiceDetectorPipeline(first_existing("best_voice_model.pt"), CKPT_DIR / "voice_config.json", CKPT_DIR / "wav2vec2_config.json")


def main() -> None:
    st.set_page_config(page_title="Détecteur Deepfake Audio-Visuel", layout="wide")
    st.title("Analyse de contenus audio-visuels pour détecter les deepfakes")
    st.caption("Sujet #21 — Visage : SBI EfficientNet-B4 + Grad-CAM · Voix : Wav2Vec 2.0 · Fusion : règle OU calibrée sur validation")

    fusion_cfg = load_fusion_config(CKPT_DIR / "fusion_config.json")
    with st.sidebar:
        st.header("Modèles")
        face_choice = st.radio("Détecteur visage", ["sbi", "resnet18"],
                               format_func=lambda x: "SBI EfficientNet-B4 (généralisable)" if x == "sbi" else "ResNet-18 Celeb-DF (baseline)")
        num_frames = st.slider("Frames analysées", 4, 16, 8, 2, help="16 = protocole d'évaluation ; 8 = plus rapide sur CPU")
        face_pipe, voice_pipe = get_face_pipeline(face_choice), get_voice_pipeline()
        st.markdown("---")
        st.write("**État**")
        st.info(face_pipe.status_msg)
        st.info(voice_pipe.status_msg)
        if fusion_cfg["calibrated"]:
            st.success(f"Fusion calibrée sur validation · seuil visage {fusion_cfg['face_threshold']:.2f} · seuil voix {fusion_cfg['voice_threshold']:.2f}")
            if face_choice != "sbi":
                st.warning("La calibration de la fusion a été apprise pour SBI : avec ResNet-18, le verdict visage est indicatif.")
        else:
            st.warning("fusion_config.json absent : seuils neutres 0,5 (non calibrés).")

    uploaded = st.file_uploader("Importer une vidéo (.mp4, .mov, .avi, .mkv)", type=["mp4", "mov", "avi", "mkv"])
    if uploaded is None:
        st.info("Importez une vidéo pour lancer l'analyse Visage + Voix.")
        return

    with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix, delete=False) as tmp:
        tmp.write(uploaded.read())
        tmp_path = Path(tmp.name)
    try:
        with st.spinner("Détection des visages, extraction audio et inférence..."):
            face_res = face_pipe.predict_video(str(tmp_path), num_frames=num_frames)
            voice_res = voice_pipe.predict_media(str(tmp_path))
            verdict = run_fusion(float(face_res["p_face"]), voice_res["p_voice"] if voice_res["audio_available"] else None, fusion_cfg)

        if not face_res["model_loaded"] or not voice_res["model_loaded"]:
            st.warning("Mode démonstration : au moins un checkpoint manque dans `checkpoints/` (scores fixés à 0,5).")

        c1, c2, c3 = st.columns(3)
        c1.metric("Visage", verdict["face_verdict"], f"P(fake) calibrée = {verdict['p_face']:.0%}", delta_color="off")
        if verdict["audio_available"]:
            c2.metric("Voix", verdict["voice_verdict"], f"P(fake) calibrée = {verdict['p_voice']:.0%}", delta_color="off")
        else:
            c2.metric("Voix", "INDISPONIBLE", voice_res["status"], delta_color="off")
        c3.metric("Verdict global", verdict["global_verdict"], verdict["diagnosis"], delta_color="off")
        st.caption("Règle déployée (identique au notebook 04) : FAKE si le visage OU la voix dépasse son seuil de validation.")

        st.markdown("---")
        col_vis, col_aud = st.columns(2)
        with col_vis:
            st.subheader("Visage : recadrage SBI & Grad-CAM")
            v1, v2 = st.columns(2)
            v1.image(face_res["rep_face"], caption="Frame la plus suspecte (recadrage SBI)", width="stretch")
            v2.image(face_res["gradcam_overlay"], caption="Grad-CAM : zones qui font pencher vers FAKE", width="stretch")
            st.caption(f"Visages détectés : {face_res['faces_detected']}/{face_res['num_frames']} frames")
            if face_res.get("frame_probs"):
                fig, ax = plt.subplots(figsize=(6, 2))
                ax.plot(face_res["frame_probs"], marker="o"); ax.set_ylim(0, 1)
                ax.set_xlabel("Frame"); ax.set_ylabel("P(fake) brute"); ax.grid(alpha=0.3)
                st.pyplot(fig); plt.close(fig)
        with col_aud:
            st.subheader("Voix : spectrogramme Log-Mel")
            if voice_res["log_mel"] is not None:
                fig, ax = plt.subplots(figsize=(6, 3))
                ax.imshow(voice_res["log_mel"], origin="lower", aspect="auto", cmap="magma")
                ax.set_xlabel("Temps (trames de 10 ms)"); ax.set_ylabel("Bandes Mel"); ax.set_title("Première fenêtre de 4 s (silence retiré)")
                st.pyplot(fig); plt.close(fig)
                if voice_res.get("window_probs"):
                    st.caption("P(fake) par fenêtre de 4 s : " + ", ".join(f"{p:.2f}" for p in voice_res["window_probs"]))
            else:
                st.write(voice_res["status"])
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
