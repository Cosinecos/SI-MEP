from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List

from .data import QAExample


def read_jsonl(path: str | Path) -> List[QAExample]:
    examples: List[QAExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                ex = QAExample.from_json(row)
                if not ex.id:
                    ex = QAExample(
                        id=str(line_no),
                        question=ex.question,
                        context=ex.context,
                        options=ex.options,
                        answer_index=ex.answer_index,
                        metadata=ex.metadata,
                    )
                examples.append(ex)
            except Exception as exc:
                raise ValueError(f"Failed to parse {path}:{line_no}: {exc}") from exc
    return examples


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
