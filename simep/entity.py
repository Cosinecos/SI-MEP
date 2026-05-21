from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Sequence

from .data import QAExample


@dataclass(frozen=True)
class EntityMention:
    text: str
    type: str
    source: str
    start: int = -1
    end: int = -1


class RegexEntityExtractor:
    """A dependency-light NER fallback used by the runnable reproduction.

    The paper only requires entity extraction + coarse type assignment. For a
    fully controlled benchmark run, replace this class with a stronger NER or
    gold annotations. This fallback is deterministic and includes entities from
    question, retrieved context, and answer options, matching the SI-MEP design.
    """

    DATE_RE = re.compile(
        r"\b(?:\d{4}|\d{1,2}/\d{1,2}/\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{0,4})\b",
        re.IGNORECASE,
    )
    ACRONYM_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)*\b")
    # Capitalized spans: Barack Obama, University of Hawaii, New York, etc.
    CAPITALIZED_RE = re.compile(
        r"\b(?:[A-Z][a-z]+|[A-Z][a-z]+\.|Mc[A-Z][a-z]+)(?:\s+(?:of|the|and|de|van|von|[A-Z][a-z]+|[A-Z][a-z]+\.))*"
    )

    ORG_HINTS = {
        "University",
        "Institute",
        "College",
        "Corporation",
        "Corp",
        "Inc",
        "Ltd",
        "Committee",
        "Agency",
        "Company",
        "Press",
        "Bank",
        "School",
        "Association",
        "Department",
    }
    LOC_HINTS = {
        "City",
        "County",
        "Province",
        "State",
        "River",
        "Lake",
        "Mount",
        "Island",
        "Hawaii",
        "Ulm",
        "Munich",
        "Vienna",
        "Paris",
        "London",
        "Tokyo",
        "Berlin",
        "Beijing",
        "China",
        "Germany",
        "France",
        "America",
        "United States",
        "UK",
    }
    STOPWORDS = {
        "Question",
        "Context",
        "Options",
        "Answer",
        "The",
        "A",
        "An",
        "This",
        "That",
        "Which",
        "Who",
        "Where",
        "When",
        "What",
        "If",
        "In",
        "On",
        "For",
        "According",
        "Retrieved",
        "Evidence",
    }

    def extract(self, example: QAExample) -> List[EntityMention]:
        mentions: List[EntityMention] = []
        fields = [("question", example.question), ("context", example.context)]
        fields.extend((f"option_{i + 1}", opt) for i, opt in enumerate(example.options))
        for source, text in fields:
            mentions.extend(self._extract_from_text(text, source))
        return self._dedupe_mentions(mentions)

    def _extract_from_text(self, text: str, source: str) -> List[EntityMention]:
        mentions: List[EntityMention] = []
        spans = []
        for pattern, typ in [(self.DATE_RE, "DATE"), (self.ACRONYM_RE, "ORG")]:
            for m in pattern.finditer(text):
                spans.append((m.start(), m.end(), m.group(0), typ))
        for m in self.CAPITALIZED_RE.finditer(text):
            surface = m.group(0).strip()
            if not surface or surface in self.STOPWORDS:
                continue
            # Avoid single sentence-initial generic words.
            if len(surface.split()) == 1 and surface in self.STOPWORDS:
                continue
            spans.append((m.start(), m.end(), surface, self._guess_type(surface)))
        # Prefer longer spans when overlaps occur.
        spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        selected = []
        occupied = set()
        for start, end, surface, typ in spans:
            if any(i in occupied for i in range(start, end)):
                continue
            selected.append((start, end, surface, typ))
            occupied.update(range(start, end))
        for start, end, surface, typ in selected:
            mentions.append(EntityMention(text=surface, type=typ, source=source, start=start, end=end))
        return mentions

    def _guess_type(self, surface: str) -> str:
        tokens = surface.replace(".", "").split()
        if any(tok in self.ORG_HINTS for tok in tokens):
            return "ORG"
        if surface in self.LOC_HINTS or any(tok in self.LOC_HINTS for tok in tokens):
            return "LOCATION"
        if any(ch.isdigit() for ch in surface):
            return "DATE"
        return "PERSON"

    @staticmethod
    def _normalize(surface: str) -> str:
        return re.sub(r"\s+", " ", surface.strip()).casefold()

    def _dedupe_mentions(self, mentions: Sequence[EntityMention]) -> List[EntityMention]:
        # Keep first occurrence and most specific type.
        seen = set()
        out: List[EntityMention] = []
        for m in sorted(mentions, key=lambda x: (-len(x.text), x.source, x.start)):
            key = self._normalize(m.text)
            if key in seen:
                continue
            seen.add(key)
            out.append(m)
        return sorted(out, key=lambda x: x.text.casefold())


def replace_entities(text: str, mapping: dict[str, str], longest_first: bool = True) -> str:
    """Replace entity surfaces with placeholders using boundary-aware matching."""
    items = list(mapping.items())
    if longest_first:
        items.sort(key=lambda kv: len(kv[0]), reverse=True)
    result = text
    for src, tgt in items:
        if not src:
            continue
        # Entity names often contain punctuation; escape safely.
        pattern = re.compile(r"(?<!\w)" + re.escape(src) + r"(?!\w)", flags=re.IGNORECASE)
        result = pattern.sub(tgt, result)
    return result
