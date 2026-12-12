"""Cells of notebooks/02_face_baseline_and_sbi.ipynb (Binôme 1 — branche Visage, Kaggle GPU)."""

from nb_common import KAGGLE_FINDERS

CELLS = [
("md", r'''
# 02 — Branche Visage (Binôme 1) : SBI généralisable (zéro-shot) vs baseline ResNet-18 (Celeb-DF v2)

**À lancer sur Kaggle** : *Settings → Accelerator = GPU T4 x2*, *Internet = On* (téléchargement du détecteur YuNet), puis **Save Version → Save & Run All**.

### Données à ajouter (*Add Input*)
| Input | Contenu attendu | Rôle |
|---|---|---|
| sortie du notebook 01 (`fakeavceleb-preprocessed-v1`) | `train.csv`, `validation.csv`, `test.csv` | splits par identité (zéro fuite) |
| `wahbmohamed/deepfakevidsdataset` | `FakeAVCeleb_v1.2/…/*.mp4` | vidéos brutes (évaluation zéro-shot) |
| `reubensuju/celeb-df-v2` | `Celeb-real/`, `Celeb-synthesis/`, `YouTube-real/`, `List_of_testing_videos.txt` | baseline + contrôle SBI |
| votre dataset `sbi-weights` | `FFraw.pth` (ou `FFc23.pth`) | poids officiels SBI |

**Poids SBI** : téléchargez `FFraw.tar` depuis le README de `github.com/mapooon/SelfBlendedImages`, **renommez-le en `FFraw.pth`** (sinon Kaggle tente de le décompresser comme une archive), puis *Create Dataset* → `sbi-weights`.

### Protocole (zéro fuite, zéro raccourci)
1. **Même recadrage partout** (Celeb-DF, FakeAVCeleb, app) : détecteur YuNet + recadrage SBI officiel (boîte élargie de 25 % par côté), code copié de `src/face_crop_utils.py`.
2. **Contrôle obligatoire** : SBI doit retrouver sur le test officiel Celeb-DF v2 une AUC proche du papier (~0,93). Sinon, le prétraitement est faux → le notebook s'arrête.
3. Baseline **ResNet-18** entraînée sur Celeb-DF (split par identité) → montre la chute cross-dataset sur FakeAVCeleb.
4. Évaluation **zéro-shot** sur FakeAVCeleb `validation` / `test` (identités jamais vues), métriques déséquilibre-compatibles + **AUC par méthode** + IC bootstrap par identité.
5. Export de `val_face_preds.csv` / `test_face_preds.csv` (pour le notebook 04) et des checkpoints pour l'app.

Durée indicative : ~1 h 30 sur T4.
'''),
("code", r'''
# 01 - CONFIGURATION, GRAINES, DÉCOUVERTE AUTOMATIQUE DES INPUTS KAGGLE
import json
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEVICE.type == "cuda"
NUM_WORKERS = min(4, os.cpu_count() or 2)

NUM_FRAMES_EVAL = 16      # frames uniformément réparties sur toute la vidéo (évaluation)
NUM_FRAMES_TRAIN = 8      # frames par vidéo Celeb-DF pour entraîner la baseline
SBI_SIZE = 380            # entrée EfficientNet-B4 / SBI
ENFORCE_SBI_GATE = True   # arrêter si SBI ne reproduit pas Celeb-DF (prétraitement faux)
SBI_GATE_MIN_AUC = 0.85   # papier : ~0,93 ; marge pour la différence de détecteur

OUT_DIR = Path("/kaggle/working/face_outputs")
for sub in ["preds", "checkpoints", "metrics", "figures"]:
    (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
''' + KAGGLE_FINDERS + r'''

SPLIT_DIR = find_split_dir()
assert SPLIT_DIR is not None, "Ajoutez la sortie du notebook 01 (train/validation/test.csv) en Input."
fav_val = pd.read_csv(SPLIT_DIR / "validation.csv", low_memory=False)
fav_test = pd.read_csv(SPLIT_DIR / "test.csv", low_memory=False)
FAV_ROOT = resolve_fav_root(fav_val)
assert FAV_ROOT is not None, "Vidéos brutes FakeAVCeleb_v1.2 introuvables : ajoutez wahbmohamed/deepfakevidsdataset."

cdf_list = find_first(["List_of_testing_videos.txt"])
CELEBDF_ROOT = cdf_list.parent if cdf_list is not None else None
SBI_WEIGHTS = find_first(["FFraw.pth", "FFraw.tar", "FFc23.pth", "FFc23.tar"])

print("Device       :", DEVICE, "| GPUs:", torch.cuda.device_count())
print("SPLIT_DIR    :", SPLIT_DIR)
print("FAV_ROOT     :", FAV_ROOT)
print("CELEBDF_ROOT :", CELEBDF_ROOT)
print("SBI_WEIGHTS  :", SBI_WEIGHTS)
assert CELEBDF_ROOT is not None, "Ajoutez reubensuju/celeb-df-v2 en Input."
assert SBI_WEIGHTS is not None, "Ajoutez votre dataset sbi-weights (FFraw.pth)."
'''),
("code", r'''
# 02 - DÉPENDANCES : efficientnet_pytorch (architecture SBI) + détecteur YuNet (OpenCV)
try:
    from efficientnet_pytorch import EfficientNet
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "efficientnet-pytorch"], check=True)
    from efficientnet_pytorch import EfficientNet

# @@EMBED src/face_crop_utils.py: YUNET_FILENAME, YUNET_URL

YUNET_PATH = OUT_DIR / "checkpoints" / YUNET_FILENAME
if not YUNET_PATH.is_file():
    local = find_first([YUNET_FILENAME])
    if local is not None:
        shutil.copy(local, YUNET_PATH)
    else:
        urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
print("OpenCV", cv2.__version__, "| YuNet :", YUNET_PATH, YUNET_PATH.stat().st_size, "octets")
'''),
("md", r'''
## 1. Prétraitement visage unique (copie conforme de `src/`)
'''),
("code", r'''
# 03 - FONCTIONS PARTAGÉES AVEC L'APP (recadrage SBI, détection, agrégation, Grad-CAM, métriques)
# @@EMBED src/face_crop_utils.py: sample_frame_indices, crop_face_sbi_style, make_yunet_detector, make_haar_detector, read_video_frames, extract_face_crops_from_frames, aggregate_frame_probs, crops_to_tensor01, to_resnet_input

# @@EMBED src/gradcam_utils.py: overlay_heatmap_on_rgb, compute_gradcam_map

# @@EMBED src/fusion_utils.py: compute_eer, bootstrap_ci_by_group

_WORKER_DETECTOR = None


def get_detector():
    """Un détecteur par processus (les objets OpenCV ne se partagent pas entre workers)."""
    global _WORKER_DETECTOR
    if _WORKER_DETECTOR is None:
        cv2.setNumThreads(1)
        _WORKER_DETECTOR = make_yunet_detector(str(YUNET_PATH)) or make_haar_detector()
    return _WORKER_DETECTOR


class VideoFaceDataset(Dataset):
    """Décodage + détection + recadrage sur CPU (workers) ; le GPU ne fait que l'inférence."""

    def __init__(self, paths, num_frames):
        self.paths = [str(p) for p in paths]
        self.num_frames = int(num_frames)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        frames = read_video_frames(self.paths[i], self.num_frames)
        crops, found = extract_face_crops_from_frames(frames, get_detector(), target_size=SBI_SIZE)
        return i, crops, found


def iterate_crops(paths, num_frames):
    loader = DataLoader(VideoFaceDataset(paths, num_frames), batch_size=1, shuffle=False,
                        num_workers=NUM_WORKERS, collate_fn=lambda b: b[0])
    yield from loader


def youden_threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return float(np.clip(thr[int(np.argmax(tpr - fpr))], 1e-6, 1 - 1e-6))


def metrics_with_ci(y, s, groups, thr):
    y, s = np.asarray(y, int), np.asarray(s, float)
    auc = bootstrap_ci_by_group(y, s, groups, roc_auc_score)
    eer = bootstrap_ci_by_group(y, s, groups, compute_eer)
    pred = (s >= thr).astype(int)
    return {
        "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
        "roc_auc": round(auc["value"], 4), "auc_ci95": [round(auc["ci_low"], 4), round(auc["ci_high"], 4)],
        "eer": round(eer["value"], 4), "eer_ci95": [round(eer["ci_low"], 4), round(eer["ci_high"], 4)],
        "balanced_acc": round(float(balanced_accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "threshold_from_val": round(float(thr), 4),
    }


# Vérification visuelle rapide du recadrage sur 4 vidéos FakeAVCeleb
det_parent = make_yunet_detector(str(YUNET_PATH)) or make_haar_detector()
fig_crops = []
for rel in fav_val["effective_relative_path"].sample(4, random_state=SEED):
    fr = read_video_frames(str(FAV_ROOT / rel), 1)
    c, ok = extract_face_crops_from_frames(fr, det_parent, target_size=SBI_SIZE)
    fig_crops.append(c[0])
Image.fromarray(np.concatenate(fig_crops, axis=1)).resize((4 * 190, 190)).save(OUT_DIR / "figures" / "crop_check.jpg")
display(Image.open(OUT_DIR / "figures" / "crop_check.jpg"))
'''),
("md", r'''
## 2. SBI EfficientNet-B4 (poids officiels) + contrôle de reproduction sur Celeb-DF v2

Entrée SBI officielle : pixels dans **[0, 1], sans normalisation ImageNet**, visage recadré 380×380 ; score vidéo = moyenne des frames.
'''),
("code", r'''
# 04 - CHARGEMENT SBI + LISTES CELEB-DF (test officiel, train/val groupés par identité)
def load_sbi(weights_path):
    model = EfficientNet.from_name("efficientnet-b4", num_classes=2)
    try:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)  # fichier officiel de confiance
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}
    sd = {(k[len("net."):] if k.startswith("net.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.set_swish(memory_efficient=False)  # nécessaire pour Grad-CAM
    return model.to(DEVICE).eval()


sbi_model = load_sbi(SBI_WEIGHTS)
print("SBI chargé :", SBI_WEIGHTS.name)


def celebdf_identities(rel_path):
    stem = Path(rel_path).stem
    parts = stem.split("_")
    ids = [p for p in parts if p.startswith("id")]
    return ids if ids else [f"{Path(rel_path).parent.name}_{stem}"]


test_rows = []
for line in cdf_list.read_text(encoding="utf-8").splitlines():
    parts = line.strip().split()
    if len(parts) >= 2:
        rel = parts[1].lstrip("/")
        if (CELEBDF_ROOT / rel).is_file():
            test_rows.append({"rel": rel, "label": 0 if int(parts[0]) == 1 else 1})  # fichier officiel : 1 = réel
cdf_test = pd.DataFrame(test_rows)
test_set = set(cdf_test["rel"])

pool = []
for folder, lbl in [("Celeb-real", 0), ("YouTube-real", 0), ("Celeb-synthesis", 1)]:
    for mp4 in sorted((CELEBDF_ROOT / folder).glob("*.mp4")):
        rel = f"{folder}/{mp4.name}"
        if rel not in test_set:
            pool.append({"rel": rel, "label": lbl, "ids": celebdf_identities(rel)})
cdf_pool = pd.DataFrame(pool)

# Groupe = identité propriétaire de la vidéo (1er idX du nom ; idX_idY = visage de idY collé sur la vidéo de idX).
# (Un union-find sur les paires idX_idY relierait quasiment toutes les célébrités en un seul bloc -> split impossible.)
cdf_pool["group"] = [ids[0] for ids in cdf_pool["ids"]]
cdf_test["group"] = [celebdf_identities(r)[0] for r in cdf_test["rel"]]

test_ids = {i for r in cdf_test["rel"] for i in celebdf_identities(r) if i.startswith("id")}
pool_ids = {i for ids in cdf_pool["ids"] for i in ids if i.startswith("id")}
print(f"Celeb-DF : test officiel={len(cdf_test)} | pool train/val={len(cdf_pool)} | groupes={cdf_pool['group'].nunique()}")
print(f"Transparence : {len(test_ids & pool_ids)}/{len(test_ids)} célébrités du test officiel apparaissent aussi dans le pool "
      "(protocole officiel Celeb-DF : le test n'est pas disjoint en identité -> chiffre 'in-domain' optimiste).")
'''),
("code", r'''
# 05 - INFÉRENCE GÉNÉRIQUE (SBI et/ou ResNet sur les mêmes crops) + CONTRÔLE SBI SUR CELEB-DF TEST
@torch.no_grad()
def score_videos(paths, models, num_frames=NUM_FRAMES_EVAL, log_every=500):
    """Retourne un DataFrame : p_<modèle> (moyenne des frames avec visage) + n_faces par vidéo."""
    out = {name: np.full(len(paths), np.nan) for name in models}
    n_faces = np.zeros(len(paths), dtype=int)
    t0 = time.time()
    for k, (i, crops, found) in enumerate(iterate_crops(paths, num_frames), start=1):
        n_faces[i] = int(found.sum())
        if len(crops) == 0:
            for name in models:
                out[name][i] = 0.5
            continue
        x01 = crops_to_tensor01(crops, DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=AMP):
            for name, m in models.items():
                if name == "sbi":
                    probs = torch.softmax(m(x01).float(), dim=1)[:, 1]
                else:
                    probs = torch.sigmoid(m(to_resnet_input(x01)).float().view(-1))
                out[name][i] = aggregate_frame_probs(probs.cpu().numpy(), found)
        if k % log_every == 0 or k == len(paths):
            print(f"  {k}/{len(paths)} vidéos | {k / (time.time() - t0):.1f} vid/s")
    df = pd.DataFrame({f"p_{name}": v for name, v in out.items()})
    df["n_faces"] = n_faces
    return df


cdf_sbi = score_videos([CELEBDF_ROOT / r for r in cdf_test["rel"]], {"sbi": sbi_model})
SBI_CDF_AUC = float(roc_auc_score(cdf_test["label"], cdf_sbi["p_sbi"]))
print(f"\nSBI sur Celeb-DF v2 test officiel : AUC vidéo = {SBI_CDF_AUC:.4f} (papier SBI : ~0,93)")
print(f"Vidéos sans aucun visage détecté : {(cdf_sbi['n_faces'] == 0).sum()}")
if ENFORCE_SBI_GATE and SBI_CDF_AUC < SBI_GATE_MIN_AUC:
    raise RuntimeError(
        f"STOP : AUC SBI {SBI_CDF_AUC:.3f} < {SBI_GATE_MIN_AUC}. Le prétraitement ne reproduit pas SBI "
        "(poids, normalisation [0,1], recadrage ou détecteur). Ne pas continuer : les chiffres seraient faux."
    )
'''),
("md", r'''
## 3. Baseline ResNet-18 entraînée sur Celeb-DF v2 (split par identité)

Crops extraits **une seule fois** (pas de détection à chaque epoch), même recadrage que SBI puis redimensionnement 224 + normalisation ImageNet (`to_resnet_input`).
'''),
("code", r'''
# 06 - EXTRACTION DES CROPS CELEB-DF (train/val) PUIS ENTRAÎNEMENT RESNET-18
from torchvision import models as tv_models

real_pool = cdf_pool[cdf_pool["label"] == 0]
fake_pool = cdf_pool[cdf_pool["label"] == 1]
# Autant de vidéos fake que de réelles, en piochant équitablement dans les identités
# (les vidéos du test officiel ont déjà été exclues du pool)
fake_pool = fake_pool.sample(frac=1.0, random_state=SEED)
fake_pool = (fake_pool.assign(_rank=fake_pool.groupby("group").cumcount())
             .sort_values("_rank", kind="stable").head(len(real_pool)).drop(columns="_rank"))
cdf_bal = pd.concat([real_pool, fake_pool]).reset_index(drop=True)

gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
tr_idx, va_idx = next(gss.split(cdf_bal, cdf_bal["label"], groups=cdf_bal["group"]))
cdf_tr, cdf_va = cdf_bal.iloc[tr_idx].reset_index(drop=True), cdf_bal.iloc[va_idx].reset_index(drop=True)
assert set(cdf_tr["group"]).isdisjoint(cdf_va["group"]), "Fuite d'identité Celeb-DF train/val !"
assert cdf_tr["label"].nunique() == 2 and cdf_va["label"].nunique() == 2, "Split Celeb-DF sans les deux classes !"
print(f"ResNet-18 : train={len(cdf_tr)} vidéos ({cdf_tr['label'].mean():.0%} fake) | val={len(cdf_va)} vidéos")


def extract_crop_bank(df, num_frames):
    crops_all, labels, vids = [], [], []
    for i, crops, found in iterate_crops([CELEBDF_ROOT / r for r in df["rel"]], num_frames):
        keep = crops[found] if found.any() else crops
        crops_all.append(keep); labels += [int(df["label"].iloc[i])] * len(keep); vids += [i] * len(keep)
    return np.concatenate(crops_all), np.asarray(labels, np.float32), np.asarray(vids)


t0 = time.time()
Xtr, Ytr, _ = extract_crop_bank(cdf_tr, NUM_FRAMES_TRAIN)
Xva, Yva, Vva = extract_crop_bank(cdf_va, NUM_FRAMES_TRAIN)
print(f"Crops : train={len(Xtr)} | val={len(Xva)} | {time.time() - t0:.0f}s | RAM ~{(Xtr.nbytes + Xva.nbytes) / 1e9:.1f} Go")


def augment(x01):
    flip = torch.rand(x01.shape[0], device=x01.device) < 0.5
    x01 = torch.where(flip.view(-1, 1, 1, 1), x01.flip(3), x01)
    b = 1.0 + 0.3 * (torch.rand(x01.shape[0], 1, 1, 1, device=x01.device) - 0.5)
    c = 1.0 + 0.3 * (torch.rand(x01.shape[0], 1, 1, 1, device=x01.device) - 0.5)
    mean = x01.mean(dim=(1, 2, 3), keepdim=True)
    return ((x01 - mean) * c + mean * b).clamp(0, 1)


resnet = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
resnet.fc = nn.Linear(resnet.fc.in_features, 1)
resnet = resnet.to(DEVICE)
EPOCHS, BS = 8, 64
opt = torch.optim.AdamW(resnet.parameters(), lr=1e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=EPOCHS * int(np.ceil(len(Xtr) / BS)))
scaler = torch.amp.GradScaler("cuda", enabled=AMP)
crit = nn.BCEWithLogitsLoss()
RESNET_CKPT = OUT_DIR / "checkpoints" / "face_resnet18_celebdf.pt"
best_auc = -1.0

for ep in range(1, EPOCHS + 1):
    resnet.train()
    perm = np.random.permutation(len(Xtr))
    for s in range(0, len(perm), BS):
        idx = perm[s:s + BS]
        xb = augment(crops_to_tensor01(Xtr[idx], DEVICE))
        yb = torch.from_numpy(Ytr[idx]).to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=AMP):
            loss = crit(resnet(to_resnet_input(xb)).view(-1).float(), yb)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    resnet.eval(); probs = []
    with torch.no_grad(), torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=AMP):
        for s in range(0, len(Xva), 128):
            probs.append(torch.sigmoid(resnet(to_resnet_input(crops_to_tensor01(Xva[s:s + 128], DEVICE))).float().view(-1)).cpu().numpy())
    pv = pd.DataFrame({"v": Vva, "p": np.concatenate(probs), "y": Yva}).groupby("v").mean()
    auc = roc_auc_score(pv["y"], pv["p"])
    print(f"[ResNet-18] epoch {ep}/{EPOCHS} | loss={loss.item():.4f} | val AUC vidéo={auc:.4f}")
    if auc > best_auc:
        best_auc = auc
        torch.save(resnet.state_dict(), RESNET_CKPT)

resnet.load_state_dict(torch.load(RESNET_CKPT, map_location=DEVICE))
resnet.eval()
del Xtr, Xva
'''),
("md", r'''
## 4. Évaluation : Celeb-DF test (in-domain) et FakeAVCeleb val/test (zéro-shot, identités inédites)
'''),
("code", r'''
# 07 - SCORES SUR CELEB-DF TEST ET FAKEAVCELEB VAL/TEST (une passe, deux modèles, mêmes crops)
both = {"sbi": sbi_model, "resnet": resnet}
cdf_scores = score_videos([CELEBDF_ROOT / r for r in cdf_test["rel"]], both)
cdf_res = pd.concat([cdf_test.reset_index(drop=True), cdf_scores], axis=1)

META = ["video_id", "source", "class_label", "method", "video_label", "audio_label", "binary_label"]
fav_preds = {}
for name, df in [("val", fav_val), ("test", fav_test)]:
    print(f"FakeAVCeleb {name} : {len(df)} vidéos")
    sc = score_videos([FAV_ROOT / str(r).lstrip("/") for r in df["effective_relative_path"]], both)
    fav_preds[name] = pd.concat([df[META].reset_index(drop=True), sc], axis=1).rename(
        columns={"p_sbi": "p_face_sbi", "p_resnet": "p_face_resnet"})
    fav_preds[name].to_csv(OUT_DIR / "preds" / f"{name}_face_preds.csv", index=False)
print("Vidéos sans visage (test FakeAVCeleb) :", int((fav_preds["test"]["n_faces"] == 0).sum()))
'''),
("code", r'''
# 08 - MÉTRIQUES : seuils choisis sur VALIDATION uniquement, IC 95 % bootstrap par identité
vp, tp = fav_preds["val"], fav_preds["test"]
results = {"sbi_celebdf_gate_auc": round(SBI_CDF_AUC, 4), "resnet_celebdf_val_auc": round(best_auc, 4)}
rows = []
for col, label in [("p_face_resnet", "ResNet-18 (Celeb-DF)"), ("p_face_sbi", "SBI EfficientNet-B4 (zéro-shot)")]:
    thr = youden_threshold(vp["video_label"], vp[col])
    m_cdf = metrics_with_ci(cdf_res["label"], cdf_res[col.replace("p_face_", "p_")], cdf_res["group"], 0.5)
    m_fav = metrics_with_ci(tp["video_label"], tp[col], tp["source"], thr)
    results[col] = {"celebdf_test": m_cdf, "fakeavceleb_test": m_fav}
    rows.append({"Modèle": label,
                 "Celeb-DF test AUC": f"{m_cdf['roc_auc']:.3f} [{m_cdf['auc_ci95'][0]:.3f}-{m_cdf['auc_ci95'][1]:.3f}]",
                 "FakeAVCeleb test AUC": f"{m_fav['roc_auc']:.3f} [{m_fav['auc_ci95'][0]:.3f}-{m_fav['auc_ci95'][1]:.3f}]",
                 "FakeAVCeleb EER": m_fav["eer"], "Bal. Acc": m_fav["balanced_acc"], "Macro-F1": m_fav["macro_f1"]})
table = pd.DataFrame(rows)
display(table)
table.to_csv(OUT_DIR / "metrics" / "face_benchmark_table.csv", index=False)

# AUC par méthode de manipulation : vidéos fake de la méthode m vs toutes les vidéos réelles (video_label = 0)
per_method = []
real_mask = tp["video_label"] == 0
for meth in sorted(tp.loc[tp["video_label"] == 1, "method"].unique()):
    mask = real_mask | ((tp["video_label"] == 1) & (tp["method"] == meth))
    row = {"méthode": meth, "n_fake": int(((tp["method"] == meth) & (tp["video_label"] == 1)).sum())}
    for col in ["p_face_resnet", "p_face_sbi"]:
        row[f"AUC {col.replace('p_face_', '')}"] = round(float(roc_auc_score(tp.loc[mask, "video_label"], tp.loc[mask, col])), 4)
    per_method.append(row)
per_method = pd.DataFrame(per_method)
display(per_method)
per_method.to_csv(OUT_DIR / "metrics" / "face_auc_per_method.csv", index=False)
results["per_method"] = per_method.to_dict("records")
(OUT_DIR / "metrics" / "face_metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
'''),
("code", r'''
# 09 - GRAD-CAM SBI : une vidéo de test tirée AU HASARD par méthode (pas de sélection flatteuse)
panels, titles = [], []
for meth in sorted(tp["method"].unique()):
    row = tp[tp["method"] == meth].sample(1, random_state=SEED).iloc[0]
    rel = fav_test.loc[fav_test["video_id"] == row["video_id"], "effective_relative_path"].iloc[0]
    frames = read_video_frames(str(FAV_ROOT / str(rel).lstrip("/")), 8)
    crops, found = extract_face_crops_from_frames(frames, det_parent, target_size=SBI_SIZE)
    x01 = crops_to_tensor01(crops, DEVICE)
    with torch.no_grad():
        k = int(torch.softmax(sbi_model(x01), 1)[:, 1].argmax())
    cam, p = compute_gradcam_map(sbi_model, sbi_model._conv_head, x01[k:k + 1], target_class=1)
    panels.append(np.concatenate([crops[k], overlay_heatmap_on_rgb(crops[k], cam)], axis=0))
    titles.append(f"{meth}\nP(fake)={p:.2f}")

import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 5.4))
for ax, img, t in zip(np.atleast_1d(axes), panels, titles):
    ax.imshow(img); ax.set_title(t, fontsize=9); ax.axis("off")
plt.suptitle("SBI — visage recadré (haut) et Grad-CAM (bas), FakeAVCeleb test")
plt.tight_layout(); plt.savefig(OUT_DIR / "figures" / "gradcam_per_method.png", dpi=150); plt.show()
'''),
("code", r'''
# 10 - EXPORT POUR LE NOTEBOOK 04 ET POUR L'APP
shutil.copy(SBI_WEIGHTS, OUT_DIR / "checkpoints" / "face_sbi_effb4.pth")
face_cfg = {
    "crop": "sbi_style_margin_0.25", "detector": "yunet_2023mar (fallback haar)", "sbi_input": "rgb_[0,1]_380",
    "resnet_input": "sbi_crop_resized_224_imagenet_norm", "num_frames_eval": NUM_FRAMES_EVAL,
    "aggregation": "mean_over_frames_with_face",
    "threshold_sbi_val_youden": youden_threshold(vp["video_label"], vp["p_face_sbi"]),
    "threshold_resnet_val_youden": youden_threshold(vp["video_label"], vp["p_face_resnet"]),
    "sbi_celebdf_test_auc": round(SBI_CDF_AUC, 4),
}
(OUT_DIR / "checkpoints" / "face_config.json").write_text(json.dumps(face_cfg, indent=2))
for p in sorted(OUT_DIR.rglob("*")):
    if p.is_file():
        print(f"{p.relative_to(OUT_DIR)}  ({p.stat().st_size / 1e6:.1f} Mo)")
print("\nÉtape suivante : Save Version (Run All) puis utilisez la sortie de ce notebook comme Input du notebook 04.")
'''),
]
