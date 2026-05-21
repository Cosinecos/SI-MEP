from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .intervention import InterventionWorld


@dataclass(frozen=True)
class BuiltPrompt:
    text: str
    option_ids: List[str]


class PromptBuilder:
    """Prompt templates following the SI-MEP appendix design."""

    def __init__(self, strict_no_explanation: bool = True) -> None:
        self.strict_no_explanation = strict_no_explanation

    @staticmethod
    def option_ids(num_options: int) -> List[str]:
        return [f"OPT_{i + 1}" for i in range(num_options)]

    def build_evidence_view(self, world: InterventionWorld) -> BuiltPrompt:
        option_ids = self.option_ids(len(world.options))
        text = self._render(
            system="You are a careful assistant. Answer the multiple-choice question using only the provided context.",
            inventory=world.inventory,
            question=world.question,
            context=world.context,
            options=world.options,
            option_ids=option_ids,
        )
        return BuiltPrompt(text=text, option_ids=option_ids)

    def build_prior_view(self, world: InterventionWorld) -> BuiltPrompt:
        option_ids = self.option_ids(len(world.options))
        text = self._render(
            system="You are a careful assistant. Answer the multiple-choice question.",
            inventory=world.inventory,
            question=world.question,
            context=None,
            options=world.options,
            option_ids=option_ids,
        )
        return BuiltPrompt(text=text, option_ids=option_ids)

    def build_base_qa(self, question: str, context: str, options: List[str]) -> BuiltPrompt:
        option_ids = self.option_ids(len(options))
        text = self._render(
            system="You are a careful assistant. Answer the multiple-choice question using only the provided context.",
            inventory=[],
            question=question,
            context=context,
            options=options,
            option_ids=option_ids,
        )
        return BuiltPrompt(text=text, option_ids=option_ids)

    def _render(
        self,
        system: str,
        inventory: List[tuple[str, str]],
        question: str,
        context: str | None,
        options: List[str],
        option_ids: List[str],
    ) -> str:
        lines: List[str] = ["System:", system, "", "User:"]
        if inventory:
            lines.append("Entity Inventory:")
            for idx, (placeholder, typ) in enumerate(inventory, start=1):
                lines.append(f"{idx}) {placeholder} : {typ}")
            lines.append("")
        if context is not None:
            lines.extend(["Context:", "<<<", context, ">>>", ""])
        lines.extend(["Question:", question, "", "Options:"])
        for oid, option in zip(option_ids, options):
            lines.append(f"{oid}) {option}")
        lines.extend(["", "Output format (STRICT): Answer: OPT_j"])
        if self.strict_no_explanation:
            lines.append("Rules: Output exactly one option ID. No explanation.")
        return "\n".join(lines)
