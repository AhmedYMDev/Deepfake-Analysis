"""Generate the Kaggle notebooks 02-04 from cell templates + verbatim copies of `src/` functions.

Why: Kaggle notebooks must be self-contained (upload the .ipynb, Run All), but training, evaluation
and the Streamlit demo must share *exactly* the same preprocessing. Lines of the form

    # @@EMBED src/module.py: name1, name2

are replaced by the source code of those top-level functions/constants taken from `src/`.
`tests/test_pipeline.py` fails if a notebook function ever diverges from its `src/` original.

Usage (from the project root):  python3 tools/build_notebooks.py
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from nb_cells_02 import CELLS as CELLS_02  # noqa: E402
from nb_cells_03 import CELLS as CELLS_03  # noqa: E402
from nb_cells_04 import CELLS as CELLS_04  # noqa: E402

EMBED_RE = re.compile(r"^# @@EMBED (?P<path>\S+): (?P<names>.+)$", re.MULTILINE)


def extract_definitions(rel_path: str, names: list[str]) -> str:
    src_path = ROOT / rel_path
    text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    found = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            found[node.name] = ast.get_source_segment(text, node)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    found[tgt.id] = ast.get_source_segment(text, node)
    missing = [n for n in names if n not in found]
    if missing:
        raise KeyError(f"{missing} not found in {rel_path}")
    header = f"# --- copie conforme de {rel_path} (générée par tools/build_notebooks.py, ne pas modifier ici) ---"
    return header + "\n" + "\n\n\n".join(found[n] for n in names) + "\n# --- fin de la copie ---"


def expand(code: str) -> str:
    def _sub(m: re.Match) -> str:
        names = [n.strip() for n in m.group("names").split(",") if n.strip()]
        return extract_definitions(m.group("path"), names)

    return EMBED_RE.sub(_sub, code)


def to_source_lines(text: str) -> list[str]:
    lines = text.strip("\n").split("\n")
    return [ln + "\n" for ln in lines[:-1]] + [lines[-1]]


def build(cells, out_path: Path, gpu: bool) -> None:
    nb_cells = []
    for kind, text in cells:
        if kind == "md":
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": to_source_lines(text)})
        else:
            code = expand(text)
            ast.parse(code)  # fail fast on syntax errors
            nb_cells.append({
                "cell_type": "code", "execution_count": None, "metadata": {},
                "outputs": [], "source": to_source_lines(code),
            })
    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "kaggle": {"accelerator": "nvidiaTeslaT4" if gpu else "none", "isGpuEnabled": gpu, "isInternetEnabled": True},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out_path.relative_to(ROOT)} ({len(nb_cells)} cells)")


if __name__ == "__main__":
    build(CELLS_02, ROOT / "notebooks" / "02_face_baseline_and_sbi.ipynb", gpu=True)
    build(CELLS_03, ROOT / "notebooks" / "03_voice_generalizable.ipynb", gpu=True)
    build(CELLS_04, ROOT / "notebooks" / "04_multimodal_fusion_eval.ipynb", gpu=False)
