"""Anti-leakage split verification and Celeb-DF / FakeAVCeleb metadata helpers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple


def load_csv_rows(csv_path: str | Path) -> List[Dict[str, str]]:
    """Load CSV rows as a list of dictionaries using stdlib csv (no heavy deps required)."""
    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def assert_identity_disjoint_splits(
    train_rows: Iterable[Dict[str, str]],
    val_rows: Iterable[Dict[str, str]],
    test_rows: Iterable[Dict[str, str]],
    group_key: str = "source",
    id_key: str = "video_id",
) -> Dict[str, int]:
    """Verify zero group/identity overlap and zero sample overlap across train/val/test."""
    train_list = list(train_rows)
    val_list = list(val_rows)
    test_list = list(test_rows)

    train_groups = {r[group_key] for r in train_list}
    val_groups = {r[group_key] for r in val_list}
    test_groups = {r[group_key] for r in test_list}

    if train_groups & val_groups:
        raise AssertionError(f"Group leakage ({group_key}) between train and validation: {len(train_groups & val_groups)}")
    if train_groups & test_groups:
        raise AssertionError(f"Group leakage ({group_key}) between train and test: {len(train_groups & test_groups)}")
    if val_groups & test_groups:
        raise AssertionError(f"Group leakage ({group_key}) between validation and test: {len(val_groups & test_groups)}")

    train_ids = {r[id_key] for r in train_list if id_key in r}
    val_ids = {r[id_key] for r in val_list if id_key in r}
    test_ids = {r[id_key] for r in test_list if id_key in r}

    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise AssertionError(f"Sample ID leakage ({id_key}) across splits.")

    return {
        "n_train": len(train_list),
        "n_val": len(val_list),
        "n_test": len(test_list),
        "n_train_groups": len(train_groups),
        "n_val_groups": len(val_groups),
        "n_test_groups": len(test_groups),
    }


def assert_prediction_alignment(
    face_rows: Iterable[Dict[str, str]],
    voice_rows: Iterable[Dict[str, str]],
    id_key: str = "video_id",
) -> Set[str]:
    """Verify face and voice prediction tables match 1-to-1 on unique sample IDs."""
    face_ids = [r[id_key] for r in face_rows]
    voice_ids = [r[id_key] for r in voice_rows]

    if len(face_ids) != len(set(face_ids)):
        raise AssertionError("Duplicate IDs found in face predictions.")
    if len(voice_ids) != len(set(voice_ids)):
        raise AssertionError("Duplicate IDs found in voice predictions.")

    face_set, voice_set = set(face_ids), set(voice_ids)
    if face_set != voice_set:
        missing_in_voice = len(face_set - voice_set)
        missing_in_face = len(voice_set - face_set)
        raise AssertionError(
            f"Prediction ID mismatch: missing_in_voice={missing_in_voice}, missing_in_face={missing_in_face}"
        )
    return face_set


def parse_celebdf_test_list(test_list_path: str | Path) -> List[Tuple[str, int]]:
    """
    Parse Celeb-DF v2 List_of_testing_videos.txt.

    Official format per line: `<label> <relative_video_path>`
    where Celeb-DF uses `1` for Real and `0` for Fake in the official file.
    We normalize to project convention: 0 = REAL, 1 = FAKE.
    """
    entries: List[Tuple[str, int]] = []
    with open(test_list_path, mode="r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) < 2:
                raise ValueError(f"Malformed line in Celeb-DF test list: {line!r}")
            raw_label = int(parts[0])
            rel_path = parts[1].lstrip("/")
            # Celeb-DF convention: 1=real -> 0 (REAL), 0=fake -> 1 (FAKE)
            binary_fake_label = 0 if raw_label == 1 else 1
            entries.append((rel_path, binary_fake_label))
    return entries


def extract_celebdf_identity(rel_path: str) -> str:
    """
    Extract celebrity identity group from a Celeb-DF relative path to prevent identity leakage.

    Examples:
    - `Celeb-real/id0_0001.mp4` -> `id0`
    - `Celeb-synthesis/id0_id1_0001.mp4` -> `id0` (target person depicted in video)
    - `YouTube-real/00001.mp4` -> `yt_00001`
    """
    path_obj = Path(rel_path)
    stem = path_obj.stem
    parent = path_obj.parent.name
    if stem.startswith("id") and "_" in stem:
        return stem.split("_", 1)[0]
    return f"{parent}_{stem}"
