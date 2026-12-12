"""Cells of notebooks/03_voice_generalizable.ipynb (Binôme 2 — branche Voix, Kaggle GPU)."""

from nb_common import KAGGLE_FINDERS

CELLS = [
("md", r'''
# 03 — Branche Voix (Binôme 2) : baseline MAudioCNN vs Wav2Vec 2.0 généralisable

**À lancer sur Kaggle** : *Accelerator = GPU T4 x2*, *Internet = On* (poids `facebook/wav2vec2-base`), puis **Save Version → Save & Run All**.

### Données à ajouter (*Add Input*)
| Input | Contenu attendu | Rôle |
|---|---|---|
| sortie du notebook 01 (`fakeavceleb-preprocessed-v1`) | `train.csv`, `validation.csv`, `test.csv` | splits par identité |
| `wahbmohamed/deepfakevidsdataset` | `FakeAVCeleb_v1.2/…/*.mp4` | audio brut (piste des vidéos) |
| un dataset Kaggle **ASVspoof 2019 LA** (ex. recherche « asvspoof 2019 ») | `ASVspoof2019.LA.cm.{train.trn,dev.trl,eval.trl}.txt` + `flac/` | 2ᵉ source d'entraînement + test « attaques inconnues » |
| un dataset Kaggle **In-the-Wild** (`release_in_the_wild`) | `meta.csv` (`file, speaker, label`) + `.wav` | test externe zéro-shot |

### Pourquoi ce protocole est défendable
- **FakeAVCeleb seul ne prouve rien sur la généralisation** : toutes ses fausses voix viennent d'un seul outil (RTVC/SV2TTS). On ajoute ASVspoof 2019 LA (19 systèmes TTS/VC, splits officiels **disjoints en locuteurs**, les attaques A07–A19 de l'éval sont absentes du train ; A16/A19 réutilisent A04/A06 et sont signalées).
- **Aucun biais de dataset** : chaque dataset d'entraînement contient `REAL` *et* `FAKE`, et un échantillonneur équilibre les 4 cases (dataset × label).
- **Aucun raccourci silence/durée/volume** : suppression du silence de début/fin (raccourci connu d'ASVspoof), fenêtre aléatoire de 4 s, normalisation par fenêtre (CMVN), bruit léger, ré-encodage AAC/MP3 (la démo reçoit des mp4).
- **Zéro fuite** : splits FakeAVCeleb par identité (notebook 01), contrôle par empreinte audio (doublons exacts retirés du train), sélection du modèle sur une **validation mixte** (FakeAVCeleb val + ASVspoof dev), test lancé une seule fois.
- **Baseline équitable** : MAudioCNN utilise exactement le même prétraitement que le modèle généralisable.

Durée indicative : ~2 h sur T4 (dont ~15 min de cache audio).
'''),
("code", r'''
# 01 - CONFIGURATION ET DÉCOUVERTE DES DATASETS
import copy
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEVICE.type == "cuda"
NUM_WORKERS = min(4, os.cpu_count() or 2)

SR, DUR, MAX_WINDOWS, TRIM_TOP_DB, MAX_CACHE_SEC = 16000, 4.0, 4, 40.0, 12.0
N_ASV_DEV_PER_CLASS, N_ASV_EVAL_PER_CLASS, N_ITW_PER_CLASS = 2500, 4000, 2500
CODEC_AUG_FRACTION = 0.35

OUT_DIR = Path("/kaggle/working/voice_outputs")
CACHE = Path("/tmp/audio_cache")
for d in [OUT_DIR / "preds", OUT_DIR / "checkpoints", OUT_DIR / "metrics", CACHE]:
    d.mkdir(parents=True, exist_ok=True)
''' + KAGGLE_FINDERS + r'''

SPLIT_DIR = find_split_dir()
assert SPLIT_DIR is not None, "Ajoutez la sortie du notebook 01 (train/validation/test.csv) en Input."
fav = {s: pd.read_csv(SPLIT_DIR / f"{s}.csv", low_memory=False) for s in ["train", "validation", "test"]}
FAV_ROOT = resolve_fav_root(fav["validation"])
assert FAV_ROOT is not None, "Vidéos brutes FakeAVCeleb introuvables : ajoutez wahbmohamed/deepfakevidsdataset."
for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
    assert set(fav[a]["source"]).isdisjoint(fav[b]["source"]), f"Fuite d'identité {a}/{b} !"

ASV_PROTO = {s: find_first([f"ASVspoof2019.LA.cm.{s}.{ext}.txt" for ext in ("trn", "trl")]) for s in ["train", "dev", "eval"]}
ITW_META = next((p for p in find_paths("meta.csv")
                 if {"file", "label"}.issubset(pd.read_csv(p, nrows=2).columns)), None)

import shutil
assert shutil.which("ffmpeg"), "ffmpeg introuvable dans l'image Kaggle."
print("Device   :", DEVICE)
print("FAV_ROOT :", FAV_ROOT)
print("ASVspoof :", ASV_PROTO)
print("ITW meta :", ITW_META)
assert all(ASV_PROTO.values()), "Ajoutez un dataset ASVspoof 2019 LA (protocoles cm + flac) en Input."
'''),
("code", r'''
# 02 - FONCTIONS PARTAGÉES AVEC L'APP (copie conforme de src/)
# @@EMBED src/audio_utils.py: DEFAULT_SAMPLE_RATE, DEFAULT_DURATION_SEC, extract_waveform_ffmpeg, slice_audio_window, cmvn_normalize, apply_spec_augment, trim_silence, make_eval_windows, clip_to_cmvn_logmel

# @@EMBED src/voice_models.py: MAudioCNN, Wav2Vec2Deepfake

# @@EMBED src/fusion_utils.py: compute_eer, bootstrap_ci_by_group
'''),
("md", r'''
## 1. Tables d'échantillons (FakeAVCeleb, ASVspoof 2019 LA, In-the-Wild)
'''),
("code", r'''
# 03 - CONSTRUCTION DES TABLES
def fav_rows(df, split):
    return pd.DataFrame({
        "key": "fav_" + df["video_id"].astype(str),
        "path": [str(FAV_ROOT / str(r).lstrip("/")) for r in df["effective_relative_path"]],
        "label": df["audio_label"].astype(int).values, "dataset": "fakeavceleb", "split": split,
        "group": df["source"].astype(str).values, "attack": df["method"].astype(str).values,
        "video_id": df["video_id"].astype(str).values,
    })


def asv_audio_dir(split, proto):
    d = proto.parent.parent / f"ASVspoof2019_LA_{split}" / "flac"
    if d.is_dir():
        return d
    hit = find_first([f"ASVspoof2019_LA_{split}"])
    return hit / "flac" if hit is not None else None


def asv_rows(split):
    proto = ASV_PROTO[split]
    adir = asv_audio_dir(split, proto)
    rows = []
    for line in proto.read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            rows.append({"key": f"asv_{p[1]}", "path": str(adir / f"{p[1]}.flac"), "label": 0 if p[4] == "bonafide" else 1,
                         "dataset": "asvspoof2019la", "split": split, "group": p[0],
                         "attack": "bonafide" if p[4] == "bonafide" else p[3], "video_id": p[1]})
    return pd.DataFrame(rows)


def balanced_sample(df, n_per_class, seed=SEED):
    """Tous les réels jusqu'à n ; faux répartis équitablement entre les systèmes d'attaque."""
    real = df[df["label"] == 0]
    real = real.sample(min(n_per_class, len(real)), random_state=seed)
    fake = df[df["label"] == 1]
    n_att = fake["attack"].nunique()
    k = int(np.ceil(len(real) / n_att))
    fake = pd.concat([g.sample(min(len(g), k), random_state=seed) for _, g in fake.groupby("attack")])
    return pd.concat([real, fake.sample(min(len(fake), len(real)), random_state=seed)]).reset_index(drop=True)


tables = {
    "fav_train": fav_rows(fav["train"], "train"),
    "fav_val": fav_rows(fav["validation"], "validation"),
    "fav_test": fav_rows(fav["test"], "test"),
}
asv_train_full = asv_rows("train")
tables["asv_train"] = balanced_sample(asv_train_full, int((asv_train_full["label"] == 0).sum()))
tables["asv_dev"] = balanced_sample(asv_rows("dev"), N_ASV_DEV_PER_CLASS)
tables["asv_eval"] = balanced_sample(asv_rows("eval"), N_ASV_EVAL_PER_CLASS)
assert set(tables["asv_train"]["group"]).isdisjoint(tables["asv_eval"]["group"]), "Locuteurs partagés ASVspoof train/eval !"

if ITW_META is not None:
    meta = pd.read_csv(ITW_META)
    itw = pd.DataFrame({
        "key": "itw_" + meta["file"].astype(str).str.replace(".wav", "", regex=False),
        "path": [str(ITW_META.parent / f) for f in meta["file"].astype(str)],
        "label": meta["label"].astype(str).str.lower().str.contains("spoof").astype(int).values,
        "dataset": "in_the_wild", "split": "external_test",
        "group": meta["speaker"].astype(str).values if "speaker" in meta else "unknown",
        "attack": meta["label"].astype(str).values, "video_id": meta["file"].astype(str).values,
    })
    tables["itw"] = balanced_sample(itw, N_ITW_PER_CLASS)

for name, t in tables.items():
    print(f"{name:10s} n={len(t):6d} | réels={int((t['label'] == 0).sum()):6d} | faux={int((t['label'] == 1).sum()):6d} | groupes={t['group'].nunique()}")
'''),
("code", r'''
# 04 - CACHE AUDIO UNIQUE : FFmpeg 16 kHz mono -> suppression du silence -> float16 (+ variantes AAC/MP3 du train)
def cache_one(row):
    out = CACHE / f"{row['key']}.npy"
    if out.is_file():
        arr = np.load(out)
    else:
        wav, status = extract_waveform_ffmpeg(row["path"], sample_rate=SR, timeout_sec=60)
        if wav is None or float(np.sqrt(np.mean(np.square(wav)))) < 1e-5:
            return row["key"], False, 0.0, None
        wav = trim_silence(wav, SR, top_db=TRIM_TOP_DB)
        max_n = int(MAX_CACHE_SEC * SR)
        if len(wav) > max_n:
            start = (len(wav) - max_n) // 2
            wav = wav[start:start + max_n]
        arr = wav.astype(np.float16)
        np.save(out, arr)
    return row["key"], True, len(arr) / SR, hashlib.md5(arr.tobytes()).hexdigest()


def codec_roundtrip(wav, rng):
    codec, fmt, br = [("aac", "adts", "48k"), ("aac", "adts", "96k"), ("libmp3lame", "mp3", "32k"), ("libmp3lame", "mp3", "64k")][rng.integers(4)]
    enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
                          "-c:a", codec, "-b:a", br, "-f", fmt, "pipe:1"], input=wav.astype(np.float32).tobytes(),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
                         input=enc.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    n = len(dec.stdout) - len(dec.stdout) % 4
    return np.frombuffer(dec.stdout[:n], dtype=np.float32).copy() if enc.returncode == 0 and dec.returncode == 0 and n > 0 else None


t0 = time.time()
for name, t in tables.items():
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(cache_one, t.to_dict("records")))
    info = pd.DataFrame(res, columns=["key", "ok", "dur_sec", "md5"])
    tables[name] = t.merge(info, on="key")
    print(f"{name:10s} décodés={int(info['ok'].sum())}/{len(info)} | durée médiane={info.loc[info['ok'], 'dur_sec'].median():.2f}s | {time.time() - t0:.0f}s")

# Contrôle de fuite par empreinte : un audio identique ne peut pas être à la fois en train et en val/test
held_out_md5 = set(tables["fav_val"]["md5"].dropna()) | set(tables["fav_test"]["md5"].dropna())
tr = tables["fav_train"][tables["fav_train"]["ok"]]
n0 = len(tr)
tr = tr[~tr["md5"].isin(held_out_md5)]
n_cross = n0 - len(tr)
tr = tr.drop_duplicates("md5")
print(f"FakeAVCeleb train : {n0} -> {len(tr)} clips (retirés : {n_cross} identiques à val/test, {n0 - n_cross - len(tr)} doublons exacts internes)")
tables["fav_train"] = tr.reset_index(drop=True)
# (fav_val / fav_test gardent toutes les vidéos : une vidéo sans audio aura p_voice = NaN -> visage seul au notebook 04)
for name in ["asv_train", "asv_dev", "asv_eval", "itw"]:
    if name in tables:
        tables[name] = tables[name][tables[name]["ok"]].reset_index(drop=True)

# Variantes ré-encodées (AAC / MP3) pour une fraction du train : robustesse aux codecs des vidéos uploadées
train_all = pd.concat([tables["fav_train"], tables["asv_train"]], ignore_index=True)
chosen = train_all.sample(frac=CODEC_AUG_FRACTION, random_state=SEED)["key"].tolist()
def make_codec_variant(key):
    out = CACHE / f"{key}__codec.npy"
    if out.is_file():
        return True
    y = codec_roundtrip(np.load(CACHE / f"{key}.npy").astype(np.float32), np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[:8], 16)))
    if y is None or len(y) < SR // 2:
        return False
    np.save(out, y.astype(np.float16)); return True
with ThreadPoolExecutor(max_workers=16) as ex:
    ok_codec = list(ex.map(make_codec_variant, chosen))
print(f"Variantes codec créées : {sum(ok_codec)}/{len(chosen)} | cache total {sum(f.stat().st_size for f in CACHE.glob('*.npy')) / 1e9:.1f} Go")
'''),
("md", r'''
## 2. Datasets PyTorch, échantillonneur équilibré et boucle d'entraînement commune
'''),
("code", r'''
# 05 - DATASETS ET UTILITAIRES D'ENTRAÎNEMENT / D'INFÉRENCE
class TrainClipDataset(Dataset):
    """Fenêtre aléatoire 4 s, bruit léger, variante codec 1 fois sur 2 si disponible ; kind = 'w2v' ou 'mel'."""

    def __init__(self, df, kind):
        self.keys = df["key"].tolist()
        self.labels = df["label"].astype(np.float32).tolist()
        self.kind = kind

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        rng = np.random.default_rng([torch.initial_seed() % 2**32, i])
        key = self.keys[i]
        codec_path = CACHE / f"{key}__codec.npy"
        path = codec_path if (codec_path.is_file() and rng.random() < 0.5) else CACHE / f"{key}.npy"
        wav = np.load(path).astype(np.float32)
        clip = slice_audio_window(wav, SR, DUR, random_offset=True, rng=rng)
        if rng.random() < 0.3:
            snr_db = rng.uniform(15.0, 40.0)
            power = float(np.mean(clip ** 2)) + 1e-10
            clip = clip + rng.normal(0.0, np.sqrt(power / 10 ** (snr_db / 10)), size=clip.shape).astype(np.float32)
        if self.kind == "w2v":
            x = cmvn_normalize(clip)
        else:
            x = apply_spec_augment(clip_to_cmvn_logmel(clip, SR), rng=rng)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), torch.tensor(self.labels[i])


class EvalWindowsDataset(Dataset):
    """Fenêtres déterministes (jusqu'à 4 x 4 s) : score du clip = moyenne des fenêtres (identique à l'app)."""

    def __init__(self, keys, kind):
        self.keys, self.kind = list(keys), kind

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        f = CACHE / f"{self.keys[i]}.npy"
        if not f.is_file():
            return i, None
        wins = make_eval_windows(np.load(f).astype(np.float32), SR, DUR, MAX_WINDOWS)
        if self.kind == "w2v":
            x = np.stack([cmvn_normalize(w) for w in wins])
        else:
            x = np.stack([clip_to_cmvn_logmel(w, SR) for w in wins])
        return i, x.astype(np.float32)


@torch.no_grad()
def predict(model, keys, kind, batch_clips=8):
    model.eval()
    keys = list(keys)
    out = np.full(len(keys), np.nan)
    loader = DataLoader(EvalWindowsDataset(keys, kind), batch_size=batch_clips, shuffle=False,
                        num_workers=NUM_WORKERS, collate_fn=lambda b: b)
    for batch in loader:
        batch = [(i, x) for i, x in batch if x is not None]
        if not batch:
            continue
        counts = [len(x) for _, x in batch]
        X = torch.from_numpy(np.concatenate([x for _, x in batch])).to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=AMP):
            p = torch.sigmoid(model(X).float().view(-1)).cpu().numpy()
        for (i, _), chunk in zip(batch, np.split(p, np.cumsum(counts)[:-1])):
            out[i] = float(chunk.mean())
    return out


def balanced_sampler(df, num_samples):
    cell = df["dataset"].astype(str) + "_" + df["label"].astype(str)
    w = 1.0 / cell.map(cell.value_counts()).values
    print("Échantillonnage équilibré par case :", cell.value_counts().to_dict())
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=num_samples, replacement=True)


def auc_on(model, table, kind):
    p = predict(model, table["key"], kind)
    m = ~np.isnan(p)
    return float(roc_auc_score(table["label"].values[m], p[m]))


def train_model(model, train_df, kind, param_groups, epochs, epoch_samples, batch_size, select_fn, ckpt_path, patience=2):
    loader = DataLoader(TrainClipDataset(train_df, kind), batch_size=batch_size, sampler=balanced_sampler(train_df, epoch_samples),
                        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    total = epochs * len(loader)
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    crit = nn.BCEWithLogitsLoss()
    best, best_ep, history = -1.0, 0, []
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); losses = []
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=AMP):
                logits = model(xb).view(-1)
            loss = crit(logits.float(), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())
        score, info = select_fn(model)
        history.append({"epoch": ep, "loss": float(np.mean(losses)), "select_score": score, **info})
        print(f"epoch {ep}/{epochs} | loss={np.mean(losses):.4f} | sélection={score:.4f} {info} | {time.time() - t0:.0f}s")
        if score > best:
            best, best_ep = score, ep
            torch.save(model.state_dict(), ckpt_path)
        elif ep - best_ep >= patience:
            print("Arrêt anticipé (pas d'amélioration).")
            break
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    return model, pd.DataFrame(history)
'''),
("md", r'''
## 3. Baseline MAudioCNN (FakeAVCeleb seul, même prétraitement)
'''),
("code", r'''
# 06 - BASELINE MAUDIOCNN : entraînée sur FakeAVCeleb uniquement (protocole "naïf")
cnn = MAudioCNN().to(DEVICE)
CNN_CKPT = OUT_DIR / "checkpoints" / "audio_cnn_baseline.pt"
cnn, cnn_hist = train_model(
    cnn, tables["fav_train"], "mel", [{"params": cnn.parameters(), "lr": 1e-3}],
    epochs=8, epoch_samples=8000, batch_size=64, ckpt_path=CNN_CKPT,
    select_fn=lambda m: (auc_on(m, tables["fav_val"], "mel"), {}),
)
cnn_hist.to_csv(OUT_DIR / "metrics" / "cnn_history.csv", index=False)
'''),
("md", r'''
## 4. Modèle généralisable : Wav2Vec 2.0 (FakeAVCeleb + ASVspoof 2019 LA)

Sélection du meilleur epoch sur la **moyenne** AUC(FakeAVCeleb val) / AUC(ASVspoof dev) : la validation FakeAVCeleb seule sature (un seul synthétiseur) et ne mesure pas la généralisation.
'''),
("code", r'''
# 07 - ENTRAÎNEMENT WAV2VEC 2.0
from transformers import Wav2Vec2Model

encoder = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
try:
    encoder.freeze_feature_encoder()
except AttributeError:
    encoder.feature_extractor._freeze_parameters()
w2v = Wav2Vec2Deepfake(encoder).to(DEVICE)

train_gen = pd.concat([tables["fav_train"], tables["asv_train"]], ignore_index=True)
assert all(set(g["label"]) == {0, 1} for _, g in train_gen.groupby("dataset")), "Chaque dataset doit contenir REAL et FAKE !"


def select_w2v(m):
    a_fav = auc_on(m, tables["fav_val"], "w2v")
    a_asv = auc_on(m, tables["asv_dev"], "w2v")
    return 0.5 * (a_fav + a_asv), {"auc_fav_val": round(a_fav, 4), "auc_asv_dev": round(a_asv, 4)}


W2V_CKPT = OUT_DIR / "checkpoints" / "best_voice_model.pt"
w2v, w2v_hist = train_model(
    w2v, train_gen, "w2v",
    [{"params": [p for p in w2v.encoder.parameters() if p.requires_grad], "lr": 3e-5},
     {"params": w2v.head.parameters(), "lr": 1e-3}],
    epochs=6, epoch_samples=12000, batch_size=16, ckpt_path=W2V_CKPT, select_fn=select_w2v,
)
w2v_hist.to_csv(OUT_DIR / "metrics" / "w2v_history.csv", index=False)
'''),
("md", r'''
## 5. Évaluation finale (test lancé une seule fois) : FakeAVCeleb test, ASVspoof eval (attaques inconnues), In-the-Wild
'''),
("code", r'''
# 08 - PRÉDICTIONS ET MÉTRIQUES (seuils fixés sur validation, IC 95 % bootstrap par identité / locuteur)
def youden_threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return float(np.clip(thr[int(np.argmax(tpr - fpr))], 1e-6, 1 - 1e-6))


preds = {}
for name in [n for n in ["fav_val", "fav_test", "asv_dev", "asv_eval", "itw"] if n in tables]:
    t = tables[name].copy()
    t["p_voice_cnn"] = predict(cnn, t["key"], "mel")
    t["p_voice_gen"] = predict(w2v, t["key"], "w2v")
    preds[name] = t
    print(f"{name}: {len(t)} clips, sans audio = {int(t['p_voice_gen'].isna().sum())}")

val_combined = pd.concat([preds["fav_val"], preds["asv_dev"]]).dropna(subset=["p_voice_gen"])
thr = {
    "cnn_fav_val": youden_threshold(preds["fav_val"].dropna()["label"], preds["fav_val"].dropna()["p_voice_cnn"]),
    "gen_fav_val": youden_threshold(preds["fav_val"].dropna()["label"], preds["fav_val"].dropna()["p_voice_gen"]),
    "gen_combined_val": youden_threshold(val_combined["label"], val_combined["p_voice_gen"]),
    "cnn_combined_val": youden_threshold(val_combined["label"], val_combined["p_voice_cnn"]),
}


def metrics_with_ci(df, col, threshold):
    d = df.dropna(subset=[col])
    y, s = d["label"].values.astype(int), d[col].values
    auc = bootstrap_ci_by_group(y, s, d["group"], roc_auc_score)
    eer = bootstrap_ci_by_group(y, s, d["group"], compute_eer)
    pred = (s >= threshold).astype(int)
    return {"n": int(len(d)), "roc_auc": round(auc["value"], 4), "auc_ci95": [round(auc["ci_low"], 4), round(auc["ci_high"], 4)],
            "eer": round(eer["value"], 4), "eer_ci95": [round(eer["ci_low"], 4), round(eer["ci_high"], 4)],
            "balanced_acc": round(float(balanced_accuracy_score(y, pred)), 4),
            "macro_f1": round(float(f1_score(y, pred, average="macro")), 4), "threshold": round(threshold, 4)}


plan = [("fav_test", "FakeAVCeleb test (in-domain, RTVC)", "fav_val"),
        ("asv_eval", "ASVspoof 2019 LA eval (attaques inconnues)", "combined_val"),
        ("itw", "In-the-Wild (externe, zéro-shot)", "combined_val")]
results, rows = {"thresholds": thr}, []
for name, label, thr_key in plan:
    if name not in preds:
        print(f"{name} absent : ignoré"); continue
    for col, model_name in [("p_voice_cnn", "MAudioCNN (FakeAVCeleb seul)"), ("p_voice_gen", "Wav2Vec2 (FakeAVCeleb + ASVspoof)")]:
        key = ("cnn_" if col == "p_voice_cnn" else "gen_") + thr_key
        m = metrics_with_ci(preds[name], col, thr[key])
        results[f"{name}/{col}"] = m
        rows.append({"Test": label, "Modèle": model_name,
                     "AUC [IC95]": f"{m['roc_auc']:.3f} [{m['auc_ci95'][0]:.3f}-{m['auc_ci95'][1]:.3f}]",
                     "EER": m["eer"], "Bal. Acc": m["balanced_acc"], "Macro-F1": m["macro_f1"]})
table = pd.DataFrame(rows)
display(table)
table.to_csv(OUT_DIR / "metrics" / "voice_benchmark_table.csv", index=False)

# EER par système d'attaque inconnu (ASVspoof eval) : réels vs attaque k
ae = preds["asv_eval"].dropna(subset=["p_voice_gen"])
per_attack = []
for att in sorted(ae.loc[ae["label"] == 1, "attack"].unique()):
    sub = ae[(ae["label"] == 0) | (ae["attack"] == att)]
    per_attack.append({"attaque": att + (" (= A04/A06 vu)" if att in ("A16", "A19") else ""),
                       "EER cnn": round(compute_eer(sub["label"], sub["p_voice_cnn"]), 4),
                       "EER wav2vec2": round(compute_eer(sub["label"], sub["p_voice_gen"]), 4)})
per_attack = pd.DataFrame(per_attack)
display(per_attack)
per_attack.to_csv(OUT_DIR / "metrics" / "asvspoof_eer_per_attack.csv", index=False)
(OUT_DIR / "metrics" / "voice_metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
'''),
("code", r'''
# 09 - EXPORT POUR LE NOTEBOOK 04 ET POUR L'APP (modèle utilisable HORS LIGNE le jour J)
META = ["video_id", "source", "class_label", "method", "audio_label"]
for split, name in [("validation", "fav_val"), ("test", "fav_test")]:
    out = fav[split][META].astype({"video_id": str}).merge(
        preds[name][["video_id", "p_voice_cnn", "p_voice_gen"]], on="video_id", how="left")
    assert len(out) == len(fav[split]), "Désalignement des prédictions voix !"
    out.to_csv(OUT_DIR / "preds" / f"{'val' if split == 'validation' else 'test'}_voice_preds.csv", index=False)

(OUT_DIR / "checkpoints" / "wav2vec2_config.json").write_text(w2v.encoder.config.to_json_string())
voice_cfg = {
    "backbone": "wav2vec2", "sample_rate": SR, "duration_sec": DUR, "max_windows": MAX_WINDOWS,
    "trim_top_db": TRIM_TOP_DB, "threshold_combined_val": thr["gen_combined_val"],
    "trained_datasets": sorted(train_gen["dataset"].unique().tolist()),
    "fakeavceleb_test_auc": results.get("fav_test/p_voice_gen", {}).get("roc_auc"),
    "asvspoof_eval_auc": results.get("asv_eval/p_voice_gen", {}).get("roc_auc"),
    "in_the_wild_auc": results.get("itw/p_voice_gen", {}).get("roc_auc"),
}
(OUT_DIR / "checkpoints" / "voice_config.json").write_text(json.dumps(voice_cfg, indent=2))
for p in sorted(OUT_DIR.rglob("*")):
    if p.is_file():
        print(f"{p.relative_to(OUT_DIR)}  ({p.stat().st_size / 1e6:.1f} Mo)")
print("\nÉtape suivante : Save Version (Run All) puis utilisez la sortie de ce notebook comme Input du notebook 04.")
'''),
]
