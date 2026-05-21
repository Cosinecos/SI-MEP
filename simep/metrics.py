from __future__ import annotations

from typing import Iterable, Mapping


def accuracy(rows: Iterable[Mapping]) -> float | None:
    total = 0
    correct = 0
    for row in rows:
        if "correct" not in row:
            continue
        total += 1
        correct += int(row["correct"])
    if total == 0:
        return None
    return 100.0 * correct / total
