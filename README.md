# Sujet 21 — Analyse de contenus audio-visuels pour détecter les deepfakes

Détecteur **Visage + Voix** pensé pour **généraliser hors de son dataset d'entraînement**, sans fuite de données, avec des métriques honnêtes. **Tout l'entraînement se fait sur Kaggle (GPU T4)** ; seule la démo Streamlit tourne sur le Mac le jour J.

| Branche | Modèle déployé | Baseline (« avant ») | Preuve de généralisation |
|---|---|---|---|
| Visage (Binôme 1) | **SBI EfficientNet-B4**, poids officiels, **zéro-shot** | ResNet-18 entraîné sur Celeb-DF v2 | Celeb-DF → FakeAVCeleb (jamais vu), AUC par méthode |
| Voix (Binôme 2) | **Wav2Vec 2.0** fine-tuné sur FakeAVCeleb + ASVspoof 2019 LA | MAudioCNN sur FakeAVCeleb seul | ASVspoof eval (attaques inconnues) + In-the-Wild |
| Fusion (commun) | **Règle OU calibrée** sur validation (identique dans l'app) | même règle avec les baselines | tableau A/B/C/D + IC 95 % par identité |

## Ordre d'exécution sur Kaggle

Importez chaque `.ipynb` dans Kaggle (*Create → New Notebook → File → Import Notebook*), ajoutez les Inputs indiqués en tête du notebook, puis **Save Version → Save & Run All**.

| # | Notebook | Qui | Accélérateur | Durée | Produit |
|---|---|---|---|---|---|
| 1 | `01_fakeavceleb_extraction.ipynb` | Binôme 2 | CPU ou GPU | ~45 min | splits `train/validation/test.csv` → **Output → New Dataset** `fakeavceleb-preprocessed-v1` |
| 2a | `02_face_baseline_and_sbi.ipynb` | Binôme 1 | GPU T4, Internet On | ~1 h 30 | `face_outputs/` (préds visage, ResNet, SBI, YuNet, Grad-CAM) |
| 2b | `03_voice_generalizable.ipynb` | Binôme 2 | GPU T4, Internet On | ~2 h | `voice_outputs/` (préds voix, Wav2Vec2, configs) |
| 3 | `04_multimodal_fusion_eval.ipynb` | ensemble | CPU | ~5 min | `fusion_config.json`, tableaux et figures du jury |

2a et 2b tournent **en parallèle** sur les deux comptes Kaggle. Le notebook 04 prend en Input les sorties (*Notebook Output*) de 02 et 03.

**Points de contrôle intégrés** (le notebook s'arrête ou affiche l'alerte) :
- 01 : zéro identité partagée entre train / validation / test (assertions).
- 02 : SBI doit retrouver ~0,93 d'AUC sur le test officiel Celeb-DF, sinon le prétraitement est faux et on s'arrête.
- 03 : chaque dataset d'entraînement contient REAL et FAKE ; audios identiques entre train et val/test retirés ; sélection du modèle sur validation mixte.
- 04 : prédictions visage/voix alignées 1-pour-1, test jamais vu pendant la calibration.

## Démo le jour J (Mac, CPU)

Téléchargez dans `checkpoints/` (voir `checkpoints/README.md`) :
`face_sbi_effb4.pth`, `face_detection_yunet_2023mar.onnx`, `face_resnet18_celebdf.pt` (optionnel), `best_voice_model.pt`, `wav2vec2_config.json`, `voice_config.json`, `fusion_config.json`.

```bash
cd <dossier-du-dépôt>
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
streamlit run app/app.py
```

L'app fonctionne **hors ligne** (aucun téléchargement au lancement). Sans checkpoints, elle démarre en mode démonstration.

## Principe « un seul prétraitement »

`src/` contient l'unique définition du recadrage visage, du prétraitement audio, des modèles voix et de la règle de fusion. Les notebooks Kaggle en embarquent des **copies conformes** générées par `tools/build_notebooks.py` ; le test `test_notebook_copies_match_src` échoue si une copie diverge. Après toute modification de `src/` ou de `tools/nb_cells_*.py` :

```bash
python3 tools/build_notebooks.py
```

## Structure

```text
./
├── notebooks/            # 01 (splits) · 02 visage · 03 voix · 04 fusion — à importer dans Kaggle
├── src/                  # source unique : face_crop_utils, audio_utils, voice_models, fusion_utils, gradcam_utils, split_utils
├── app/                  # Streamlit : app.py, face_pipeline.py, voice_pipeline.py, fusion.py
├── tools/                # build_notebooks.py + modèles de cellules nb_cells_02/03/04.py
├── checkpoints/          # poids exportés de Kaggle (non versionnés)
└── tests/test_pipeline.py
```

## Limites à annoncer au jury
- FakeAVCeleb : toutes les fausses voix viennent de RTVC/SV2TTS → le score voix *in-domain* est presque parfait et ne prouve rien seul ; ASVspoof eval et In-the-Wild sont les vrais tests.
- Le graphe des identités FakeAVCeleb (source ↔ cibles) est connexe : une identité *cible* peut réapparaître entre splits (taux mesuré dans le notebook 01).
- Le test FakeAVCeleb ne contient qu'environ 75 vidéos 100 % réelles → intervalles de confiance larges, affichés.
- Le test officiel Celeb-DF n'est pas disjoint en identités (protocole officiel) → chiffre *in-domain* optimiste, signalé.
