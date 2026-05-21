<div align="center">

# 🧩 SI-MEP

### Surface-Invariant Masked Entity Prompting for Context-Faithful Knowledge-Conflict QA

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](#quick-start)
[![Method](https://img.shields.io/badge/Method-Training--Free-brightgreen.svg)](#what-this-repo-implements)
[![RAG](https://img.shields.io/badge/Task-Knowledge--Conflict%20QA-orange.svg)](#data-format)
[![License](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)

**Entity-surface intervention · Evidence/Prior contrast · Context-gain scoring · Intervention stability**

</div>

---

## ✨ Overview

**SI-MEP** is a faithful, open-source-style reproduction of the paper design for **Surface-Invariant Masked Entity Prompting**. It is a **training-free inference-time** framework for retrieval-augmented knowledge-conflict question answering.

The core idea is simple:

> A context-faithful answer should become more likely when retrieved evidence is provided, while remaining stable under role-preserving changes of entity surface forms.

SI-MEP therefore:

1. 🔎 extracts entities from the **question, retrieved context, and answer options**;
2. 🎭 constructs **K role-preserving intervention worlds** with anonymous placeholders;
3. 🟢 builds an **evidence view** with retrieved context;
4. 🔵 builds a **prior view** without retrieved context;
5. 📈 scores each option by **evidence support + context gain − intervention instability**.

---

## 🧠 What this repo implements

For every candidate option `OPT_j`, this repository implements the SI-MEP score:

\[
s_j = \bar{\ell}^{\mathrm{evi}}_j + \lambda \bar{g}_j - \gamma v_j
\]

where:

- \(\ell^{\mathrm{evi}}_{j,k}\): option-ID log-likelihood under the evidence view;
- \(\ell^{\mathrm{pri}}_{j,k}\): option-ID log-likelihood under the prior view;
- \(g_{j,k}=\ell^{\mathrm{evi}}_{j,k}-\ell^{\mathrm{pri}}_{j,k}\): context gain;
- \(v_j=\mathrm{Var}_k(\ell^{\mathrm{evi}}_{j,k})\): intervention instability.

The default config follows the paper-style setting:

```yaml
k: 3
lambda_gain: 1.0
gamma_stability: 0.1
```

---

## 📦 Repository layout

```text
simep_repro/
├── simep/
│   ├── data.py              # QAExample / Prediction schemas
│   ├── entity.py            # Full-scope entity extraction + replacement
│   ├── intervention.py      # K role-preserving intervention worlds
│   ├── prompts.py           # Evidence/prior/base prompt templates
│   ├── scorers.py           # Lexical, HF log-likelihood, OpenAI sampling scorers
│   ├── simep.py             # Main SI-MEP predictor and final scoring rule
│   ├── baselines.py         # Prompt templates for reported baselines
│   ├── run.py               # CLI runner
│   └── demo.py              # One-command offline demo
├── examples/
│   ├── demo.jsonl           # Runnable toy knowledge-conflict examples
│   └── custom_example.json
├── tests/
│   └── test_simep.py
├── config.yaml
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## 🚀 Quick start

### 1. Install

```bash
git clone <your-repo-url> simep_repro
cd simep_repro
pip install -e .
```

### 2. Run the offline demo

The default demo uses a lightweight lexical scorer, so it runs without downloading any model.

```bash
python -m simep.run \
  --data examples/demo.jsonl \
  --output outputs/demo_predictions.jsonl \
  --scorer lexical \
  --k 3 \
  --pretty
```

Expected output:

```json
{
  "num_examples": 3,
  "elapsed_sec": 0.0,
  "output": "outputs/demo_predictions.jsonl",
  "accuracy": 100.0
}
```

---

## 🧾 Data format

Input is JSONL. Each line is one multiple-choice QA instance:

```json
{
  "id": "demo-1",
  "question": "Where was Einstein born?",
  "context": "The retrieved passage states that Einstein was born in Ulm.",
  "options": ["Ulm", "Munich", "Vienna"],
  "answer_index": 0
}
```

Fields:

| Field | Required | Description |
|---|---:|---|
| `id` | no | example id |
| `question` | yes | question text |
| `context` | yes | retrieved context/evidence |
| `options` | yes | answer candidates |
| `answer_index` | no | zero-based gold label |

---

## 🧪 Scorers

### ✅ Offline smoke-test scorer

```bash
--scorer lexical
```

This dependency-free scorer is included only to verify the pipeline quickly. It is **not** a replacement for LLM likelihood evaluation.

### 🦙 HuggingFace causal LM scorer

Install optional dependencies:

```bash
pip install -e .[hf]
```

Run with a local or hosted model path:

```bash
python -m simep.run \
  --data your_data.jsonl \
  --output outputs/hf_predictions.jsonl \
  --scorer hf \
  --model /path/to/your/causal-lm \
  --k 3
```

This scorer computes teacher-forced option-ID likelihoods.

### 🌐 Black-box sampling scorer

Install optional dependency:

```bash
pip install -e .[openai]
```

Run:

```bash
export OPENAI_API_KEY=...
python -m simep.run \
  --data your_data.jsonl \
  --output outputs/openai_predictions.jsonl \
  --scorer openai-sampling \
  --model YOUR_MODEL_NAME \
  --r 10 \
  --temperature 1.0 \
  --top-p 1.0 \
  --max-tokens 8
```

The black-box scorer estimates option-ID probabilities with Laplace smoothing:

\[
\tilde{p}(y_j \mid P)=\frac{1+\sum_r \mathbf{1}[y^{(r)}=y_j]}{m+R}
\]

---

## ⚙️ Important arguments

| Argument | Default | Meaning |
|---|---:|---|
| `--k` | `3` | number of role-preserving intervention worlds |
| `--lambda-gain` | `1.0` | weight for context gain |
| `--gamma-stability` | `0.1` | penalty for intervention variance |
| `--type-prefix` | off | use type-specific placeholders such as `PER_1`, `LOC_1` |
| `--no-cache` | off | disable prompt-score memoization |

---

## 🧩 How SI-MEP maps entities

Original instance:

```text
Question: Where was Einstein born?
Context:  The retrieved passage states that Einstein was born in Ulm.
Options:  OPT_1) Ulm   OPT_2) Munich   OPT_3) Vienna
```

Intervened evidence view:

```text
Entity Inventory:
1) ENT_1 : PERSON
2) ENT_2 : LOCATION
3) ENT_3 : LOCATION
4) ENT_4 : LOCATION

Context:
<<<
The retrieved passage states that ENT_1 was born in ENT_2.
>>>

Question:
Where was ENT_1 born?

Options:
OPT_1) ENT_2
OPT_2) ENT_3
OPT_3) ENT_4
```

Prior view removes the context while keeping the same inventory, question, options, and option-ID constraint.

---

## 🏎️ Performance-oriented implementation details

- **Entity extraction is performed once** per instance.
- **Question/context/options are all intervened**, preventing answer-side leakage.
- **Prompt-score caching** avoids repeated scoring of identical prompt-option pairs.
- The scoring interface is modular, so you can replace the demo scorer with a batched vLLM/HF scorer.
- All predictions include detailed diagnostics: extracted entities, intervention mappings, evidence scores, prior scores, context gains, variance, and final scores.

---

## ✅ Smoke tests

```bash
pip install -e .[dev]
pytest -q
```

---

## 📌 Notes for paper reproduction

For real benchmark reproduction, replace the offline lexical scorer with:

1. `HFCausalLMScorer` for open-source models with token likelihood access;
2. `OpenAISamplingScorer` or a custom black-box scorer for closed-source models;
3. stronger NER/gold entity annotations if your benchmark provides them.

The method implementation itself follows the SI-MEP pipeline: full-scope entity abstraction, K role-preserving intervention worlds, evidence/prior prompts, context-gain scoring, and intervention-stability penalty.

---

## 📄 Citation

```bibtex
@misc{simep2026,
  title  = {SI-MEP: Surface-Invariant Masked Entity Prompting for Context-Faithful Knowledge-Conflict Question Answering},
  year   = {2026}
}
```
