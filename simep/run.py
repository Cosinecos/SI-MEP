from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List

from tqdm import tqdm

from .data import QAExample
from .io import read_jsonl, write_jsonl
from .metrics import accuracy
from .scorers import HFCausalLMScorer, LexicalOverlapScorer, OpenAISamplingScorer
from .simep import SimepConfig, SimepPredictor


def build_scorer(args):
    if args.scorer == "lexical":
        return LexicalOverlapScorer()
    if args.scorer == "hf":
        if not args.model:
            raise ValueError("--model is required when --scorer hf")
        return HFCausalLMScorer(args.model, torch_dtype=args.torch_dtype)
    if args.scorer == "openai-sampling":
        if not args.model:
            raise ValueError("--model is required when --scorer openai-sampling")
        return OpenAISamplingScorer(model=args.model, r=args.r, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens)
    raise ValueError(f"Unknown scorer: {args.scorer}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SI-MEP on JSONL multiple-choice QA data.")
    parser.add_argument("--data", required=True, help="Input JSONL file.")
    parser.add_argument("--output", default="outputs/predictions.jsonl", help="Output JSONL path.")
    parser.add_argument("--scorer", choices=["lexical", "hf", "openai-sampling"], default="lexical")
    parser.add_argument("--model", default=None, help="HF model path/name or OpenAI model name.")
    parser.add_argument("--k", type=int, default=3, help="Number of role-preserving intervention worlds.")
    parser.add_argument("--lambda-gain", type=float, default=1.0)
    parser.add_argument("--gamma-stability", type=float, default=0.1)
    parser.add_argument("--no-cache", action="store_true", help="Disable prompt-score memoization.")
    parser.add_argument("--type-prefix", action="store_true", help="Use type-specific placeholder prefixes.")
    parser.add_argument("--torch-dtype", default="auto")
    parser.add_argument("--r", type=int, default=10, help="Sampling budget for black-box scorer.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--pretty", action="store_true", help="Print a compact result table.")
    args = parser.parse_args()

    examples = read_jsonl(args.data)
    scorer = build_scorer(args)
    predictor = SimepPredictor(
        scorer=scorer,
        config=SimepConfig(
            k=args.k,
            lambda_gain=args.lambda_gain,
            gamma_stability=args.gamma_stability,
            cache_scores=not args.no_cache,
            use_type_prefix=args.type_prefix,
        ),
    )

    rows: List[dict] = []
    start = time.time()
    for ex in tqdm(examples, desc="SI-MEP", unit="ex"):
        pred = predictor.predict(ex)
        rows.append(pred.to_json(gold_index=ex.answer_index))
    elapsed = time.time() - start
    write_jsonl(args.output, rows)

    acc = accuracy(rows)
    summary = {"num_examples": len(rows), "elapsed_sec": round(elapsed, 3), "output": args.output}
    if acc is not None:
        summary["accuracy"] = round(acc, 2)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.pretty:
        for row in rows[:10]:
            mark = "✅" if row.get("correct") == 1 else "❌" if "correct" in row else "•"
            print(f"{mark} {row['id']}: {row['prediction']} -> {row['pred_option']}")


if __name__ == "__main__":
    main()
