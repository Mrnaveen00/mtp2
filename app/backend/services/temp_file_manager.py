from __future__ import annotations

import uuid
from pathlib import Path


def save_structure_to_temp(temp_dir: Path, structure_text: str, suffix: str = ".pdb") -> Path:
    temp_dir.mkdir(parents=True, exist_ok=True)
    out_path = temp_dir / f"structure_{uuid.uuid4().hex}{suffix}"
    out_path.write_text(structure_text, encoding="utf-8")
    return out_path


def safe_remove(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass
