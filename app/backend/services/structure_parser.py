from __future__ import annotations


def _extract_from_structures_with_scores(payload: dict) -> str | None:
    items = payload.get("structures_with_scores")
    if not isinstance(items, list) or not items:
        return None

    first = items[0]
    if not isinstance(first, dict):
        return None

    for key in ("structure", "pdb", "cif", "mmcif", "content"):
        value = first.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def extract_structure_text(payload: dict) -> str:
    if not isinstance(payload, dict):
        raise ValueError("Structure response must be a JSON object")

    for key in ("structure", "pdb", "cif", "mmcif", "structure_content"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value

    from_scores = _extract_from_structures_with_scores(payload)
    if from_scores:
        return from_scores

    raise ValueError("Unable to locate structure content in NVIDIA response")
