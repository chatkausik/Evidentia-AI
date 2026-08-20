"""Gold dataset loading (design doc §20)."""

from __future__ import annotations

import json
from pathlib import Path

from evidentia.models.evaluation import GoldDataset, GoldQuestion


class DatasetError(ValueError):
    """The gold file is missing or malformed."""


def load_dataset(path: Path) -> GoldDataset:
    """Load a gold dataset from `.json` (object or array) or `.jsonl`.

    Validation is strict and reports the offending record: a silently dropped gold
    question would quietly change every metric that depends on it.
    """
    if not path.exists():
        raise DatasetError(f"gold dataset not found: {path}")

    raw = path.read_text(encoding="utf-8")
    records: list[dict[str, object]]
    name = path.stem
    description = ""

    if path.suffix == ".jsonl":
        records = []
        for line_number, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise DatasetError(f"{path}:{line_number} is not valid JSON: {error}") from error
    else:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as error:
            raise DatasetError(f"{path} is not valid JSON: {error}") from error
        if isinstance(payload, dict):
            name = str(payload.get("name", name))
            description = str(payload.get("description", ""))
            records = list(payload.get("questions", []))
        else:
            records = list(payload)

    questions: list[GoldQuestion] = []
    for index, record in enumerate(records):
        try:
            questions.append(GoldQuestion.model_validate(record))
        except Exception as error:
            identifier = record.get("id", f"index {index}") if isinstance(record, dict) else index
            raise DatasetError(f"{path}: invalid gold question '{identifier}': {error}") from error

    if not questions:
        raise DatasetError(f"{path} contains no gold questions")

    duplicates = {q.id for q in questions if [x.id for x in questions].count(q.id) > 1}
    if duplicates:
        raise DatasetError(f"{path}: duplicate question ids: {', '.join(sorted(duplicates))}")

    return GoldDataset(name=name, description=description, questions=questions)


def load_default_dataset(root: Path = Path("datasets/gold")) -> GoldDataset:
    candidates = sorted(root.glob("*.json")) + sorted(root.glob("*.jsonl"))
    if not candidates:
        raise DatasetError(f"no gold dataset found under {root}")
    return load_dataset(candidates[0])
