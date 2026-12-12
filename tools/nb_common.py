"""Code snippets shared by several generated Kaggle notebooks."""

KAGGLE_FINDERS = r'''
INPUT_ROOT = Path("/kaggle/input")


def find_paths(name: str, root: Path = INPUT_ROOT, max_depth: int = 7):
    """Depth-limited search (fast even with 20k+ video files deeper in the tree)."""
    hits = []
    if not root.exists():
        return hits
    for depth in range(0, max_depth + 1):
        pattern = "/".join(["*"] * depth + [name]) if depth else name
        hits.extend(sorted(root.glob(pattern)))
    return hits


def find_first(names, root: Path = INPUT_ROOT, max_depth: int = 7):
    for n in names:
        hits = find_paths(n, root, max_depth)
        if hits:
            return hits[0]
    return None


def find_split_dir(root: Path = INPUT_ROOT):
    """Folder holding train.csv / validation.csv / test.csv produced by notebook 01."""
    for csv in find_paths("validation.csv", root, max_depth=6):
        d = csv.parent
        if (d / "train.csv").is_file() and (d / "test.csv").is_file():
            head = pd.read_csv(d / "validation.csv", nrows=3)
            if {"source", "video_id", "class_label"}.issubset(head.columns):
                return d
    work = Path("/kaggle/working/deepfake_project")
    return work if (work / "validation.csv").is_file() else None


def resolve_fav_root(df: pd.DataFrame, root: Path = INPUT_ROOT):
    """Folder such that folder / effective_relative_path exists (raw FakeAVCeleb_v1.2 mp4 files)."""
    rels = df["effective_relative_path"].astype(str).str.lstrip("/").head(8).tolist()
    cands = []
    if "full_path" in df.columns:
        for fp, rel in zip(df["full_path"].astype(str).head(8), rels):
            if fp.endswith(rel):
                cands.append(Path(fp[: -len(rel)]))
    for depth in range(1, 6):
        cands.extend(p for p in root.glob("/".join(["*"] * depth)) if p.is_dir() and "fakeavceleb" in p.name.lower())
    for c in cands:
        if all((c / r).is_file() for r in rels):
            return c
    return None
'''
