from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any, Dict, List

from .data import Prediction, QAExample
from .entity import RegexEntityExtractor
from .intervention import InterventionWorldBuilder
from .prompts import PromptBuilder
from .scorers import OptionScorer, ScoringCache


@dataclass(frozen=True)
class SimepConfig:
    k: int = 3
    lambda_gain: float = 1.0
    gamma_stability: float = 0.1
    cache_scores: bool = True
    use_type_prefix: bool = False


class SimepPredictor:
    """End-to-end SI-MEP predictor following the paper equations.

    Final score:
        s_j = mean_k ell_evi[j,k] + lambda * mean_k gain[j,k] - gamma * Var_k(ell_evi[j,k])
    """

    def __init__(
        self,
        scorer: OptionScorer,
        config: SimepConfig | None = None,
        extractor: RegexEntityExtractor | None = None,
        world_builder: InterventionWorldBuilder | None = None,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self.config = config or SimepConfig()
        self.extractor = extractor or RegexEntityExtractor()
        self.world_builder = world_builder or InterventionWorldBuilder(use_type_prefix=self.config.use_type_prefix)
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.scorer: OptionScorer = ScoringCache(scorer) if self.config.cache_scores else scorer

    def predict(self, example: QAExample) -> Prediction:
        entities = self.extractor.extract(example)
        worlds = self.world_builder.build(example, entities, self.config.k)
        option_ids = example.option_ids
        evi_scores_by_option: Dict[str, List[float]] = {oid: [] for oid in option_ids}
        pri_scores_by_option: Dict[str, List[float]] = {oid: [] for oid in option_ids}
        gains_by_option: Dict[str, List[float]] = {oid: [] for oid in option_ids}

        world_payloads: List[Dict[str, Any]] = []
        for world in worlds:
            evi_prompt = self.prompt_builder.build_evidence_view(world)
            pri_prompt = self.prompt_builder.build_prior_view(world)
            evi_scores = self.scorer.score(evi_prompt.text, option_ids)
            pri_scores = self.scorer.score(pri_prompt.text, option_ids)
            for oid in option_ids:
                evi = evi_scores[oid]
                pri = pri_scores[oid]
                evi_scores_by_option[oid].append(evi)
                pri_scores_by_option[oid].append(pri)
                gains_by_option[oid].append(evi - pri)
            world_payloads.append(
                {
                    "world": world.index,
                    "mapping": world.mapping,
                    "inventory": world.inventory,
                    "evidence_scores": evi_scores,
                    "prior_scores": pri_scores,
                }
            )

        final_scores: Dict[str, float] = {}
        diagnostics_by_option: Dict[str, Dict[str, float]] = {}
        for oid in option_ids:
            mean_evi = _mean(evi_scores_by_option[oid])
            mean_gain = _mean(gains_by_option[oid])
            var_evi = _variance(evi_scores_by_option[oid])
            final = mean_evi + self.config.lambda_gain * mean_gain - self.config.gamma_stability * var_evi
            final_scores[oid] = final
            diagnostics_by_option[oid] = {
                "mean_evidence": mean_evi,
                "mean_context_gain": mean_gain,
                "intervention_variance": var_evi,
                "final_score": final,
            }

        pred_oid = max(final_scores, key=final_scores.get)
        pred_index = option_ids.index(pred_oid)
        return Prediction(
            example_id=example.id,
            pred_index=pred_index,
            pred_option_id=pred_oid,
            pred_option=example.options[pred_index],
            scores=final_scores,
            diagnostics={
                "entities": [e.__dict__ for e in entities],
                "option_diagnostics": diagnostics_by_option,
                "worlds": world_payloads,
                "config": self.config.__dict__,
            },
        )


def _mean(xs: List[float]) -> float:
    return sum(xs) / max(1, len(xs))


def _variance(xs: List[float]) -> float:
    if len(xs) <= 1:
        return 0.0
    return statistics.pvariance(xs)
