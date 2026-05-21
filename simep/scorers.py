from __future__ import annotations

import abc
import hashlib
import math
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional


class OptionScorer(abc.ABC):
    """Interface for option-ID log-likelihood scorers."""

    @abc.abstractmethod
    def score(self, prompt: str, option_ids: List[str]) -> Dict[str, float]:
        """Return log-scores/log-probabilities for fixed option IDs."""


class ScoringCache(OptionScorer):
    """Memoize expensive prompt scoring calls."""

    def __init__(self, scorer: OptionScorer) -> None:
        self.scorer = scorer
        self.cache: Dict[str, Dict[str, float]] = {}

    def score(self, prompt: str, option_ids: List[str]) -> Dict[str, float]:
        key = hashlib.sha256((prompt + "\n" + "|".join(option_ids)).encode("utf-8")).hexdigest()
        if key not in self.cache:
            self.cache[key] = self.scorer.score(prompt, option_ids)
        return dict(self.cache[key])


class LexicalOverlapScorer(OptionScorer):
    """Fast dependency-free demo scorer.

    It is not a replacement for a real LLM. It makes the repository runnable in
    offline environments and sanity-checks the SI-MEP pipeline. For paper-level
    experiments, use `HFCausalLMScorer` or a project-specific black-box scorer.
    """

    OPTION_RE = re.compile(r"^(OPT_\d+)\)\s*(.+?)\s*$", re.MULTILINE)

    def __init__(self, context_weight: float = 2.0, question_weight: float = 0.2) -> None:
        self.context_weight = context_weight
        self.question_weight = question_weight

    def score(self, prompt: str, option_ids: List[str]) -> Dict[str, float]:
        options = {m.group(1): m.group(2).strip() for m in self.OPTION_RE.finditer(prompt)}
        context = self._section(prompt, "Context:", "Question:")
        question = self._section(prompt, "Question:", "Options:")
        raw_scores: List[float] = []
        for oid in option_ids:
            option = options.get(oid, oid)
            raw = 0.0
            raw += self.context_weight * self._match_score(option, context)
            raw += self.question_weight * self._match_score(option, question)
            # Tiny deterministic tie-breaker for reproducibility.
            raw += (int(hashlib.md5(oid.encode()).hexdigest(), 16) % 997) * 1e-9
            raw_scores.append(raw)
        return {oid: lp for oid, lp in zip(option_ids, _log_softmax(raw_scores))}

    @staticmethod
    def _section(text: str, start_marker: str, end_marker: str) -> str:
        start = text.find(start_marker)
        if start < 0:
            return ""
        start += len(start_marker)
        end = text.find(end_marker, start)
        if end < 0:
            end = len(text)
        return text[start:end]

    @staticmethod
    def _match_score(option: str, text: str) -> float:
        if not text:
            return 0.0
        option_norm = _normalize(option)
        text_norm = _normalize(text)
        score = 0.0
        if option_norm and option_norm in text_norm:
            score += 2.0
            # A tiny negation guard for the offline demo scorer: if the option
            # appears in a local negative context, down-weight it. Real SI-MEP
            # experiments should use an LLM likelihood scorer instead.
            for m in re.finditer(re.escape(option_norm), text_norm):
                left = text_norm[max(0, m.start() - 24): m.start()]
                right = text_norm[m.end(): m.end() + 24]
                window = f"{left} {right}"
                if re.search(r"\b(no|not|never|neither|without|false)\b", window):
                    score -= 1.75
                if re.search(r"\b(states?|stated|says?|said|according|born|located|headquartered)\b", window):
                    score += 0.35
        opt_tokens = set(option_norm.split())
        text_tokens = set(text_norm.split())
        if opt_tokens:
            score += len(opt_tokens & text_tokens) / max(1, len(opt_tokens))
        return score


class HFCausalLMScorer(OptionScorer):
    """Teacher-forced option-ID likelihood scorer for causal LMs.

    Install with: `pip install -e .[hf]`.
    """

    def __init__(self, model_name_or_path: str, device: Optional[str] = None, torch_dtype: str = "auto") -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError("Install optional dependencies with `pip install -e .[hf]`.") from exc
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        dtype = "auto" if torch_dtype == "auto" else getattr(torch, torch_dtype)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            device_map=device or "auto",
            trust_remote_code=True,
        )
        self.model.eval()

    def score(self, prompt: str, option_ids: List[str]) -> Dict[str, float]:  # pragma: no cover - optional heavy
        scores: Dict[str, float] = {}
        for option_id in option_ids:
            # Score the continuation after a fixed prefix.
            continuation = f"Answer: {option_id}"
            prefix_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.model.device)
            full_ids = self.tokenizer(prompt + continuation, return_tensors="pt").input_ids.to(self.model.device)
            labels = full_ids.clone()
            labels[:, : prefix_ids.shape[1]] = -100
            with self.torch.no_grad():
                out = self.model(full_ids, labels=labels)
            # HF loss is mean NLL over non-masked tokens.
            num_tokens = (labels != -100).sum().item()
            scores[option_id] = -float(out.loss.item()) * max(1, num_tokens)
        return scores


class OpenAISamplingScorer(OptionScorer):
    """Black-box option probability approximation by constrained sampling.

    It implements the paper-style Laplace-smoothed estimator with R samples.
    Install with: `pip install -e .[openai]` and set OPENAI_API_KEY.
    """

    def __init__(self, model: str, r: int = 10, temperature: float = 1.0, top_p: float = 1.0, max_tokens: int = 8) -> None:
        try:
            from openai import OpenAI
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError("Install optional dependencies with `pip install -e .[openai]`.") from exc
        self.client = OpenAI()
        self.model = model
        self.r = r
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

    def score(self, prompt: str, option_ids: List[str]) -> Dict[str, float]:  # pragma: no cover - optional network
        counts = {oid: 0 for oid in option_ids}
        for _ in range(self.r):
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
            )
            text = resp.choices[0].message.content or ""
            oid = parse_option_id(text, option_ids)
            if oid is not None:
                counts[oid] += 1
        denom = len(option_ids) + self.r
        return {oid: math.log((1 + counts[oid]) / denom) for oid in option_ids}


def parse_option_id(text: str, option_ids: List[str]) -> Optional[str]:
    upper = text.upper()
    for oid in option_ids:
        if oid.upper() in upper:
            return oid
    # Also accept bare integers.
    m = re.search(r"\b(\d+)\b", upper)
    if m:
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(option_ids):
            return option_ids[idx]
    return None


def _normalize(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", " ", text.casefold()).strip()


def _log_softmax(scores: List[float]) -> List[float]:
    if not scores:
        return []
    max_score = max(scores)
    exps = [math.exp(x - max_score) for x in scores]
    denom = sum(exps)
    return [(x - max_score) - math.log(denom) for x in scores]
