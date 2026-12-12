# Checkpoints pour l'application (`app/app.py`)

Téléchargez depuis l'onglet *Output* des notebooks Kaggle (sauvegardés avec *Save Version*) :

| Fichier | Notebook | Obligatoire |
|---|---|---|
| `face_sbi_effb4.pth` | 02 → `face_outputs/checkpoints/` | oui |
| `face_detection_yunet_2023mar.onnx` | 02 → `face_outputs/checkpoints/` | oui (sinon repli Haar, moins précis) |
| `face_resnet18_celebdf.pt` | 02 → `face_outputs/checkpoints/` | non (mode comparatif baseline) |
| `best_voice_model.pt` | 03 → `voice_outputs/checkpoints/` | oui |
| `wav2vec2_config.json` | 03 → `voice_outputs/checkpoints/` | oui (reconstruit l'encodeur hors ligne) |
| `voice_config.json` | 03 → `voice_outputs/checkpoints/` | oui |
| `fusion_config.json` | 04 → `fusion_outputs/` | oui (calibration + seuils de validation) |
