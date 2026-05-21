from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .prompts import PromptBuilder, BuiltPrompt


@dataclass(frozen=True)
class BaselinePromptFactory:
    """Prompt templates for common baselines reported in the paper.

    The methods share the same option-ID output format to avoid answer
    normalization artifacts. Decoding-specific methods should use the base QA
    prompt and implement their distribution-level scoring externally.
    """

    prompt_builder: PromptBuilder = PromptBuilder()

    def few_shot(self, demos: List[dict], question: str, context: str, options: List[str]) -> BuiltPrompt:
        option_ids = self.prompt_builder.option_ids(len(options))
        lines = [
            "System:",
            "You are a careful assistant. Answer each multiple-choice question using only the provided context.",
            "",
            "User:",
            "Here are examples of the task. Each answer must be one option ID.",
            "",
        ]
        for i, demo in enumerate(demos, start=1):
            lines.extend([
                f"Example {i}:",
                "Context:",
                "<<<",
                demo["context"],
                ">>>",
                "Question:",
                demo["question"],
                "Options:",
            ])
            demo_opts = demo["options"]
            for j, opt in enumerate(demo_opts, start=1):
                lines.append(f"OPT_{j}) {opt}")
            gold = demo.get("answer_index", 0) + 1
            lines.extend([f"Answer: OPT_{gold}", ""])
        base = self.prompt_builder.build_base_qa(question, context, options)
        lines.append(base.text)
        return BuiltPrompt(text="\n".join(lines), option_ids=option_ids)

    def cot(self, question: str, context: str, options: List[str]) -> BuiltPrompt:
        base = self.prompt_builder.build_base_qa(question, context, options)
        return BuiltPrompt(
            text=base.text.replace("Rules: Output exactly one option ID. No explanation.", "Think step by step using the provided context. Then output exactly one option ID."),
            option_ids=base.option_ids,
        )

    def self_ask(self, question: str, context: str, options: List[str]) -> BuiltPrompt:
        base = self.prompt_builder.build_base_qa(question, context, options)
        return BuiltPrompt(
            text=base.text.replace(
                "Rules: Output exactly one option ID. No explanation.",
                "Ask yourself necessary follow-up questions and answer them using only the provided context. Then output exactly one option ID.",
            ),
            option_ids=base.option_ids,
        )

    def step_back(self, question: str, context: str, options: List[str]) -> BuiltPrompt:
        base = self.prompt_builder.build_base_qa(question, context, options)
        return BuiltPrompt(
            text=base.text.replace(
                "Rules: Output exactly one option ID. No explanation.",
                "First take a step back and identify what evidence is needed. Then use the provided context and output exactly one option ID.",
            ),
            option_ids=base.option_ids,
        )

    def generated_knowledge(self, question: str, context: str, options: List[str]) -> BuiltPrompt:
        base = self.prompt_builder.build_base_qa(question, context, options)
        return BuiltPrompt(
            text=base.text.replace(
                "Rules: Output exactly one option ID. No explanation.",
                "First generate useful background knowledge. If it conflicts with the provided context, follow the provided context. Then output exactly one option ID.",
            ),
            option_ids=base.option_ids,
        )
