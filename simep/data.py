from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class QAExample:
    """A multiple-choice knowledge-conflict QA instance.

    Attributes:
        id: Stable example id.
        question: Question text.
        context: Retrieved context/evidence text.
        options: Candidate answer strings. The j-th option is rendered as OPT_j.
        answer_index: Optional zero-based gold answer index.
        metadata: Extra fields retained for analysis.
    """

    id: str
    question: str
    context: str
    options: List[str]
    answer_index: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, row: Dict[str, Any]) -> "QAExample":
        options = row.get("options") or row.get("choices")
        if not isinstance(options, list) or not options:
            raise ValueError("Each example must contain a non-empty 'options' list.")
        answer_index = row.get("answer_index", row.get("label", None))
        if isinstance(answer_index, str):
            # Supports labels like "OPT_2" or "2".
            if answer_index.upper().startswith("OPT_"):
                answer_index = int(answer_index.split("_", 1)[1]) - 1
            elif answer_index.isdigit():
                answer_index = int(answer_index)
        return cls(
            id=str(row.get("id", row.get("qid", ""))),
            question=str(row["question"]),
            context=str(row.get("context", row.get("retrieved_context", ""))),
            options=[str(x) for x in options],
            answer_index=answer_index,
            metadata={k: v for k, v in row.items() if k not in {"id", "qid", "question", "context", "retrieved_context", "options", "choices", "answer_index", "label"}},
        )

    @property
    def option_ids(self) -> List[str]:
        return [f"OPT_{i + 1}" for i in range(len(self.options))]


@dataclass
class Prediction:
    example_id: str
    pred_index: int
    pred_option_id: str
    pred_option: str
    scores: Dict[str, float]
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_json(self, gold_index: Optional[int] = None) -> Dict[str, Any]:
        row: Dict[str, Any] = {
            "id": self.example_id,
            "prediction": self.pred_option_id,
            "pred_index": self.pred_index,
            "pred_option": self.pred_option,
            "scores": self.scores,
            "diagnostics": self.diagnostics,
        }
        if gold_index is not None:
            row["answer_index"] = gold_index
            row["correct"] = int(self.pred_index == gold_index)
        return row
