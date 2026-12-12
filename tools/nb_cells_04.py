"""Cells of notebooks/04_multimodal_fusion_eval.ipynb (commun — fusion & tableaux jury, Kaggle CPU)."""

from nb_common import KAGGLE_FINDERS

CELLS = [
("md", r'''
# 04 — Fusion audio-visuelle calibrée & tableaux pour le jury (commun)

**À lancer sur Kaggle (CPU suffit)** après les notebooks 02 et 03 : *Add Input → Notebook Output* → sortie du notebook 02 **et** sortie du notebook 03, puis **Run All**.

### Règle de fusion déployée (identique dans l'app)
1. **Calibration de Platt** de chaque modalité sur la *validation* : visage vs `video_label`, voix vs `audio_label`.
2. **Seuils** de chaque modalité choisis sur la *validation* (Youden = meilleure balanced accuracy).
3. **Règle OU** : la vidéo est FAKE si le visage **ou** la voix est FAKE. C'est exactement la définition de `binary_label` (B, C, D sont fakes) et elle reste interprétable (on sait *quelle* modalité a déclenché l'alerte).
   Score continu associé : `max(logit(p_visage) − logit(seuil_visage), logit(p_voix) − logit(seuil_voix))`, ≥ 0 ⇔ FAKE → ROC-AUC/EER de la décision réellement déployée.
4. Ablations : régression logistique sur les deux scores, Noisy-OR non calibré, et la même règle OU avec les **baselines** (ResNet-18 + MAudioCNN) pour le « avant / après ».

Le **test** n'est utilisé qu'une fois, pour le tableau final. IC 95 % par bootstrap sur les **identités** (le test ne contient que ~75 vidéos 100 % réelles : les intervalles sont larges, c'est normal et honnête de les montrer).
'''),
("code", r'''
# 01 - CHARGEMENT DES PRÉDICTIONS ET CONTRÔLES ANTI-FUITE
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve

OUT_DIR = Path("/kaggle/working/fusion_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)
''' + KAGGLE_FINDERS + r'''


def locate(name):
    hit = find_first([name]) or find_first([name], Path("/kaggle/working"))
    assert hit is not None, f"{name} introuvable : ajoutez les sorties des notebooks 02 et 03 en Input."
    return hit


vf, tf = pd.read_csv(locate("val_face_preds.csv")), pd.read_csv(locate("test_face_preds.csv"))
vv, tv = pd.read_csv(locate("val_voice_preds.csv")), pd.read_csv(locate("test_voice_preds.csv"))
for d in (vf, tf, vv, tv):
    d["video_id"] = d["video_id"].astype(str)

assert vf["video_id"].is_unique and vv["video_id"].is_unique and tf["video_id"].is_unique and tv["video_id"].is_unique
assert set(vf["video_id"]) == set(vv["video_id"]), "Désalignement validation visage/voix !"
assert set(tf["video_id"]) == set(tv["video_id"]), "Désalignement test visage/voix !"
assert set(vf["video_id"]).isdisjoint(tf["video_id"]), "Fuite video_id entre validation et test !"
assert set(vf["source"]).isdisjoint(tf["source"]), "Fuite d'identité entre validation et test !"

VOICE_COLS = ["video_id", "audio_label", "p_voice_cnn", "p_voice_gen"]
val = vf.merge(vv[VOICE_COLS], on="video_id", suffixes=("", "_v"))
test = tf.merge(tv[VOICE_COLS], on="video_id", suffixes=("", "_v"))
for d in (val, test):
    if "audio_label_v" in d:
        assert (d["audio_label"] == d["audio_label_v"]).all(); d.drop(columns="audio_label_v", inplace=True)
    d["binary_label"] = ((d["video_label"] == 1) | (d["audio_label"] == 1)).astype(int)
    assert (d["class_label"] == 2 * d["video_label"] + d["audio_label"]).all()

print(f"Validation : {len(val)} vidéos / {val['source'].nunique()} identités | Test : {len(test)} vidéos / {test['source'].nunique()} identités")
print("Test par catégorie :", test["class_label"].value_counts().sort_index().to_dict(),
      "| vidéos 100 % réelles :", int((test["binary_label"] == 0).sum()))
print("Vidéos sans audio (voix NaN) : val", int(val["p_voice_gen"].isna().sum()), "| test", int(test["p_voice_gen"].isna().sum()))
'''),
("code", r'''
# 02 - CALIBRATION ET SEUILS SUR VALIDATION UNIQUEMENT
# @@EMBED src/fusion_utils.py: sigmoid, logit, platt_calibrate, or_margin_score, compute_eer, bootstrap_ci_by_group


def fit_platt(p, y, name=""):
    """Platt sur validation. Garde-fou : une pente <= 0 voudrait dire « inverser le modèle » d'après la
    validation (modèle pire que le hasard ou scores constants) -> on refuse et on garde l'identité."""
    m = ~np.isnan(p)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p[m]).reshape(-1, 1), y[m])
    a, b = float(lr.coef_[0][0]), float(lr.intercept_[0])
    if not a > 1e-3:
        print(f"ATTENTION {name}: pente de Platt {a:.3g} <= 0 (AUC val <= 0,5 ?) -> calibration identité conservée. "
              "Vérifiez ce modèle avant la soutenance.")
        return {"a": 1.0, "b": 0.0}
    return {"a": a, "b": b}


def youden_raw(y, s):
    """Seuil maximisant TPR - FPR (= meilleure balanced accuracy) ; NaN ignorés."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    m = ~np.isnan(s)
    fpr, tpr, thr = roc_curve(y[m], s[m])
    return float(thr[int(np.argmax(tpr - fpr))])


def youden_threshold(y, s):
    return float(np.clip(youden_raw(y, s), 1e-6, 1 - 1e-6))


def build_branch(face_col, voice_col):
    """Calibration + seuils (validation), puis scores calibrés et marge OU pour val et test."""
    fc = fit_platt(val[face_col].values, val["video_label"].values, face_col)
    vc = fit_platt(val[voice_col].values, val["audio_label"].values, voice_col)
    out = {"face_col": face_col, "voice_col": voice_col, "face_calib": fc, "voice_calib": vc}
    for name, d in (("val", val), ("test", test)):
        pf = platt_calibrate(d[face_col].values, fc["a"], fc["b"])
        pv = np.where(d[voice_col].isna(), np.nan, platt_calibrate(d[voice_col].fillna(0.5).values, vc["a"], vc["b"]))
        out[f"pf_{name}"], out[f"pv_{name}"] = pf, pv
    out["face_threshold"] = youden_threshold(val["video_label"].values, out["pf_val"])
    out["voice_threshold"] = youden_threshold(val["audio_label"].values, out["pv_val"])
    for name in ("val", "test"):
        mf = logit(out[f"pf_{name}"]) - logit(out["face_threshold"])
        mv = logit(np.nan_to_num(out[f"pv_{name}"], nan=0.5)) - logit(out["voice_threshold"])
        has_v = ~np.isnan(out[f"pv_{name}"])
        out[f"margin_{name}"] = np.where(has_v, np.maximum(mf, mv), mf)   # sans audio -> visage seul (comme l'app)
        out[f"face_margin_{name}"], out[f"voice_margin_{name}"] = mf, np.where(has_v, mv, np.nan)
    return out


main = build_branch("p_face_sbi", "p_voice_gen")
base = build_branch("p_face_resnet", "p_voice_cnn")

# Vérification : la marge vectorisée = la fonction de src/ utilisée par l'app
i = int(np.flatnonzero(~np.isnan(main["pv_test"]))[0])
assert abs(main["margin_test"][i] - or_margin_score(main["pf_test"][i], main["pv_test"][i], main["face_threshold"], main["voice_threshold"])) < 1e-9

# Ablations (apprises sur validation)
Xv = np.c_[logit(main["pf_val"]), logit(np.nan_to_num(main["pv_val"], nan=0.5))]
Xt = np.c_[logit(main["pf_test"]), logit(np.nan_to_num(main["pv_test"], nan=0.5))]
lr_fusion = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Xv, val["binary_label"])
s_lr_val, s_lr_test = lr_fusion.decision_function(Xv), lr_fusion.decision_function(Xt)
thr_lr = youden_raw(val["binary_label"].values, s_lr_val)
nor_val = 1 - (1 - val["p_face_sbi"]) * (1 - val["p_voice_gen"].fillna(0))
nor_test = 1 - (1 - test["p_face_sbi"]) * (1 - test["p_voice_gen"].fillna(0))
thr_nor = youden_threshold(val["binary_label"].values, nor_val.values)

print(json.dumps({k: main[k] for k in ["face_calib", "voice_calib", "face_threshold", "voice_threshold"]}, indent=2))
'''),
("code", r'''
# 03 - TABLEAUX DU JURY SUR TEST (une seule fois)
def evaluate(y, score, decision_thr, groups):
    y, score = np.asarray(y, int), np.asarray(score, float)
    m = ~np.isnan(score); y, score, g = y[m], score[m], np.asarray(groups)[m]
    auc = bootstrap_ci_by_group(y, score, g, roc_auc_score)
    eer = bootstrap_ci_by_group(y, score, g, compute_eer)
    bacc = bootstrap_ci_by_group(y, score, g, lambda a, b: balanced_accuracy_score(a, b >= decision_thr))
    pred = (score >= decision_thr).astype(int)
    return {"N": int(len(y)),
            "ROC-AUC [IC95]": f"{auc['value']:.3f} [{auc['ci_low']:.3f}-{auc['ci_high']:.3f}]",
            "EER": round(eer["value"], 4),
            "Bal. Acc [IC95]": f"{bacc['value']:.3f} [{bacc['ci_low']:.3f}-{bacc['ci_high']:.3f}]",
            "Macro-F1": round(float(f1_score(y, pred, average="macro")), 4)}


G = test["source"].values
# (a) Chaque modalité sur SA tâche (visage -> video_label, voix -> audio_label)
uni = pd.DataFrame([
    {"Modèle": "Visage — ResNet-18 Celeb-DF (baseline)", **evaluate(test["video_label"], base["face_margin_test"], 0.0, G)},
    {"Modèle": "Visage — SBI EfficientNet-B4 (zéro-shot)", **evaluate(test["video_label"], main["face_margin_test"], 0.0, G)},
    {"Modèle": "Voix — MAudioCNN (baseline)", **evaluate(test["audio_label"], base["voice_margin_test"], 0.0, G)},
    {"Modèle": "Voix — Wav2Vec2 généralisable", **evaluate(test["audio_label"], main["voice_margin_test"], 0.0, G)},
])
print("(a) Détection par modalité, chacune sur son propre label"); display(uni)

# (b) Tâche globale : la vidéo est-elle manipulée (binary_label) ?
Y = test["binary_label"]
glob = pd.DataFrame([
    {"Système": "Visage seul (SBI)", **evaluate(Y, main["face_margin_test"], 0.0, G)},
    {"Système": "Voix seule (Wav2Vec2)", **evaluate(Y, main["voice_margin_test"], 0.0, G)},
    {"Système": "Fusion OU — baselines (ResNet-18 + MAudioCNN)", **evaluate(Y, base["margin_test"], 0.0, G)},
    {"Système": "★ Fusion OU calibrée (SBI + Wav2Vec2) — déployée", **evaluate(Y, main["margin_test"], 0.0, G)},
    {"Système": "Ablation : régression logistique", **evaluate(Y, s_lr_test, thr_lr, G)},
    {"Système": "Ablation : Noisy-OR non calibré", **evaluate(Y, nor_test.values, thr_nor, G)},
])
print("(b) Détection globale (binary_label)"); display(glob)
uni.to_csv(OUT_DIR / "table_unimodal.csv", index=False)
glob.to_csv(OUT_DIR / "table_global.csv", index=False)
'''),
("code", r'''
# 04 - DIAGNOSTIC PAR CATÉGORIE A/B/C/D ET PAR MÉTHODE (complémentarité des modalités)
test["pred_face"] = (main["face_margin_test"] >= 0).astype(int)
test["pred_voice"] = (np.nan_to_num(main["voice_margin_test"], nan=-1) >= 0).astype(int)
test["pred_fusion"] = (main["margin_test"] >= 0).astype(int)
CAT = {0: "A (RealV-RealA)", 1: "B (RealV-FakeA)", 2: "C (FakeV-RealA)", 3: "D (FakeV-FakeA)"}
cat_rows = []
for c, g in test.groupby("class_label"):
    cat_rows.append({"Catégorie": CAT[int(c)], "N": len(g),
                     "Visage correct (vs video_label)": round(float((g["pred_face"] == g["video_label"]).mean()), 3),
                     "Voix correcte (vs audio_label)": round(float((g["pred_voice"] == g["audio_label"]).mean()), 3),
                     "Fusion correcte (vs binary_label)": round(float((g["pred_fusion"] == g["binary_label"]).mean()), 3)})
cat_df = pd.DataFrame(cat_rows); display(cat_df)
cat_df.to_csv(OUT_DIR / "table_categories_ABCD.csv", index=False)

meth_df = pd.DataFrame([{
    "méthode": meth, "N": len(g), "taux FAKE (fusion)": round(float(g["pred_fusion"].mean()), 3),
    "taux FAKE (visage)": round(float(g["pred_face"].mean()), 3), "taux FAKE (voix)": round(float(g["pred_voice"].mean()), 3)}
    for meth, g in test.groupby("method")])
display(meth_df); meth_df.to_csv(OUT_DIR / "table_methods.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
for name, score in [("Visage seul (SBI)", main["face_margin_test"]), ("Voix seule (Wav2Vec2)", main["voice_margin_test"]),
                    ("Fusion OU baselines", base["margin_test"]), ("Fusion OU calibrée", main["margin_test"])]:
    m = ~np.isnan(score)
    fpr, tpr, _ = roc_curve(Y[m], score[m])
    axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(Y[m], score[m]):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4); axes[0].set_xlabel("Taux de faux positifs"); axes[0].set_ylabel("Taux de vrais positifs")
axes[0].set_title("ROC — détection globale (test, identités inédites)"); axes[0].legend(fontsize=8, loc="lower right")
xs = np.arange(len(cat_df)); w = 0.27
for k, col in enumerate(["Visage correct (vs video_label)", "Voix correcte (vs audio_label)", "Fusion correcte (vs binary_label)"]):
    axes[1].bar(xs + (k - 1) * w, cat_df[col], w, label=col.split(" (")[0])
axes[1].set_xticks(xs); axes[1].set_xticklabels(cat_df["Catégorie"], fontsize=8); axes[1].set_ylim(0, 1.05)
axes[1].set_title("Taux de bonnes décisions par catégorie"); axes[1].legend(fontsize=8)
cm = confusion_matrix(Y, test["pred_fusion"])
axes[2].imshow(cm, cmap="Blues")
for (r, c), v in np.ndenumerate(cm):
    axes[2].text(c, r, str(v), ha="center", va="center", fontsize=12)
axes[2].set_xticks([0, 1]); axes[2].set_xticklabels(["Prédit REAL", "Prédit FAKE"])
axes[2].set_yticks([0, 1]); axes[2].set_yticklabels(["Vrai REAL", "Vrai FAKE"]); axes[2].set_title("Matrice de confusion — fusion")
plt.tight_layout(); plt.savefig(OUT_DIR / "jury_figures.png", dpi=150); plt.show()
'''),
("code", r'''
# 05 - EXPORT DE fusion_config.json (lu tel quel par l'app Streamlit)
fusion_cfg = {
    "rule": "or_margin", "face_model": "sbi", "voice_model": "wav2vec2",
    "face_calib": main["face_calib"], "voice_calib": main["voice_calib"],
    "face_threshold": round(main["face_threshold"], 6), "voice_threshold": round(main["voice_threshold"], 6),
    "fitted_on": "FakeAVCeleb validation (74 identités, disjointes du test)",
    "test_summary": glob.to_dict("records"),
}
(OUT_DIR / "fusion_config.json").write_text(json.dumps(fusion_cfg, indent=2, ensure_ascii=False))
print(json.dumps({k: v for k, v in fusion_cfg.items() if k != "test_summary"}, indent=2, ensure_ascii=False))
print("\nTéléchargez fusion_outputs/fusion_config.json + les checkpoints des notebooks 02/03 dans checkpoints/ pour l'app.")
'''),
]
