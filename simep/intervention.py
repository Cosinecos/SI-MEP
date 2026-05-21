from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .data import QAExample
from .entity import EntityMention, replace_entities


@dataclass(frozen=True)
class InterventionWorld:
    index: int
    mapping: Dict[str, str]
    inventory: List[tuple[str, str]]
    question: str
    context: str
    options: List[str]


class InterventionWorldBuilder:
    """Construct K role-preserving entity intervention worlds.

    Each world maps the same original entity consistently across question,
    context, and options. Multiple worlds use different placeholder surfaces to
    reduce dependence on any one arbitrary placeholder realization.
    """

    PLACEHOLDER_FAMILIES = (
        "ENT_{i}",
        "SLOT_{i}",
        "NODE_{i}",
        "ARG_{i}",
        "REF_{i}",
    )

    def __init__(self, use_type_prefix: bool = False) -> None:
        self.use_type_prefix = use_type_prefix

    def build(self, example: QAExample, entities: List[EntityMention], k: int) -> List[InterventionWorld]:
        if k < 1:
            raise ValueError("K must be >= 1.")
        if not entities:
            return [
                InterventionWorld(
                    index=i,
                    mapping={},
                    inventory=[],
                    question=example.question,
                    context=example.context,
                    options=list(example.options),
                )
                for i in range(k)
            ]

        # Deterministic order: stable across runs and fields.
        ordered = sorted(entities, key=lambda e: (e.type, e.text.casefold()))
        worlds: List[InterventionWorld] = []
        for world_idx in range(k):
            family = self.PLACEHOLDER_FAMILIES[world_idx % len(self.PLACEHOLDER_FAMILIES)]
            mapping: Dict[str, str] = {}
            type_counts: Dict[str, int] = {}
            for ent in ordered:
                type_counts[ent.type] = type_counts.get(ent.type, 0) + 1
                serial = type_counts[ent.type] if self.use_type_prefix else len(mapping) + 1
                if self.use_type_prefix:
                    prefix = ent.type[:3].upper()
                    placeholder = f"{prefix}_{serial}"
                else:
                    placeholder = family.format(i=serial)
                mapping[ent.text] = placeholder
            inventory = [(mapping[e.text], e.type) for e in ordered]
            worlds.append(
                InterventionWorld(
                    index=world_idx,
                    mapping=mapping,
                    inventory=inventory,
                    question=replace_entities(example.question, mapping),
                    context=replace_entities(example.context, mapping),
                    options=[replace_entities(opt, mapping) for opt in example.options],
                )
            )
        return worlds
