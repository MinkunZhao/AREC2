# AREC^2

Agentic Retrieval-Enrichment for Context-Aware Generative Recommendation

This repository implements **AREC^2**, as described in the [TIST submission](<TIST_AREC_2 (9).pdf>). Built on OpenOneRec/OneRec, it organizes user profiles, recent intent, labeled behavior, cross-domain signals, collaborative neighbors, and retrieved text into structured context cards for generative recommendation.

The pipeline covers offline stores, agentic retrieval-enrichment, TextGrad prompt optimization, RecIF SFT, DPO/RecPO preference alignment, RecIF evaluation, and Amazon transfer experiments. The paper evaluates OneRec-1.7B and OneRec-8B backbones.

## Directory Structure

```text
AREC^2/
├── arec2/
│   ├── agents/          # planner / executor / LLM planner / LLM compiler
|   |-- enrichment/      # evidence graph and context card compiler
|   |-- retrieval/       # profile, label, collaborative, and text stores
|   |-- training/        # RecIF + General_SFT data preparation
|   |-- rl/              # preference pair generation and DPO trainer
|   |-- eval/            # RecIF evaluation wrapper
│   ├── textgrad/        # prompt optimization
|   `-- amazon/          # Amazon transfer experiments
|-- configs/             # SFT, DPO, TextGrad, and Amazon configs
|-- scripts/             # data preparation, training, evaluation, and ablations
|-- data/                # RecIF, General_SFT, Amazon, cards, and preferences
|-- caches/              # offline stores and LLM cache
|-- models/              # local OneRec weights
|-- prompts/             # initial and optimized planner/compiler prompts
`-- tests/               # basic tests for stores, tools, and compiler
```

## Installation

Use Python 3.10+ and install a PyTorch build compatible with your CUDA version first. The paper uses Python 3.12, PyTorch 2.7.0, and CUDA 12.8 on Ubuntu 22.04.

```bash
pip install -r requirements.txt
```

For model or dataset downloads, optionally configure Hugging Face caching and a mirror:

```bash
export HF_HOME=/path/to/hf_cache
export HF_DATASETS_CACHE=/path/to/hf_cache/datasets
export HF_ENDPOINT=https://hf-mirror.com
```

In Windows PowerShell, use the syntax `$env:HF_HOME="..."`.

## Data and Models

Default paths:

```text
models/1.7B/                                      # local weights; a Hugging Face model ID also works
data/recif/onerec_bench_release.parquet           # RecIF release data
data/recif/benchmark_data/{task}/{task}_test.parquet
data/recif/video_ad_pid2sid.parquet
data/recif/product_pid2sid.parquet
caches/profile_store.pkl
caches/label_behavior_store.pkl
caches/collaborative_store.*
caches/item_text_store.pkl
```

RecIF training samples are reconstructed from `onerec_bench_release.parquet`; evaluation reads test sets under `benchmark_data/`. Amazon transfer experiments use ten Amazon-2014 category parquet files under `data/amazon14/`.

## Main Pipeline

### 1. Build Offline Stores

```bash
python scripts/01_build_offline_stores.py
```

This builds profile, label behavior, collaborative, and item text stores for retrieval-enrichment, SFT, preference generation, and evaluation enrichment.

### 2. Check Agentic Enrichment

```bash
python tests/test_stores.py
python tests/test_tools_and_compiler.py
python scripts/02_test_agentic_pipeline.py
```

`PlannerAgent` selects profile, recent intent, label behavior, cross-domain, and collaborative tools. `ExecutorAgent` retrieves evidence and compiles a context card. The paper uses a 1,024-token card budget and preserves SID strings verbatim.

### 3. SFT Training

```bash
python scripts/03_train_sft.py \
  --config configs/training_config.yaml \
  --card_source heuristic
```

`configs/training_config.yaml` defaults to `OpenOneRec/OneRec-1.7B`, with `video`, `ad`, `product`, `label_cond`, and `label_pred` tasks and an 80% RecIF / 20% General_SFT mixture.

Supported `--card_source` values:

- `heuristic`: generate heuristic context cards during training.
- `llm_optimized`: load precomputed LLM-optimized cards from `data/cards_v2/`.
- `none`: disable context enrichment for ablation.

Default output:

```text
checkpoints/arec2-lora-r16-v2/
```

### 4. TextGrad Optimization and Card Precomputation

```bash
python scripts/05_run_textgrad.py --config configs/textgrad_config.yaml
python scripts/05b_precompute_cards.py --config configs/textgrad_config.yaml
```

TextGrad optimizes planner/compiler prompts and saves them to `prompts/optimized/`. The paper retains **gpt-4o-mini** for this offline optimizer (15 proposals, four accepted). Precomputed cards are saved to:

```text
data/cards_v2/
```

### 5. DPO / RecPO Preference Alignment

Generate preference pairs:

```bash
python scripts/06_generate_preferences.py \
  --config configs/dpo_config.yaml \
  --tasks video ad product label_cond label_pred \
  --max-pairs 100000
```

Then train with DPO:

```bash
python scripts/07_train_dpo.py --config configs/dpo_config.yaml
```

Default DPO output:

```text
checkpoints/arec2-dpo-r16/
```

Preference pairs primarily use on-policy hard negatives. For SID tasks, rejected candidates are canonicalized and length-matched. `label_pred` uses binary preference pairs to preserve next-token yes/no probabilities.

## Evaluation

RecIF ranking and binary evaluation with context cards:

```bash
python scripts/08_eval_recif.py \
  --model ./models/1.7B \
  --adapter ./checkpoints/arec2-dpo-r16/final \
  --tasks video ad product label_cond interactive label_pred \
  --batch-size 64 \
  --num-beams 128 \
  --num-return-sequences 128 \
  --enrich true
```

Quick smoke test:

```bash
python scripts/08_eval_recif.py \
  --model ./models/1.7B \
  --adapter "" \
  --tasks video \
  --max-samples 100 \
  --batch-size 2 \
  --num-beams 2 \
  --num-return-sequences 2 \
  --judge false \
  --enrich false
```

Tasks and metrics:

- `video`, `ad`, `product`, `label_cond`, `interactive`: Pass@1, Pass@32, and Recall@32 over SID candidates.
- `label_pred`: AUC from next-token yes/no scores.
- `item_understand`: mean double-weighted information-point F1 using Gemini-2.5-Flash-Lite for extraction/alignment and BERTScore for match quality.
- `rec_reason`: Gemini-2.5-Flash-Lite at temperature 0.01 rates accuracy, relevance, completeness, and coherence. The paper uses benchmark references generated by Gemini-2.5-Pro with full item metadata; the script reads supplied references.

Set `api_key` in `configs/judge_llm_config.json` to your Gemini API key. The default judge is `gemini-2.5-flash-lite`, using Google's [OpenAI-compatible endpoint](https://ai.google.dev/gemini-api/docs/openai). TextGrad retains its separate configuration. Item Understanding reuses the [official OpenOneRec WIP primitives](https://github.com/Kuaishou-OneRec/OpenOneRec/blob/a969edcadd579a06c1966ae1db5984e02f48beff/benchmarks/benchmark/tasks/v1_0/item_understand/utils.py), with `bert-base-chinese` (layer 9). Install the updated requirements; BERTScore downloads this model on first use.

```bash
python scripts/08_eval_recif.py \
  --model ./models/1.7B \
  --adapter ./checkpoints/arec2-dpo-r16/final \
  --tasks item_understand rec_reason \
  --judge true --judge-model gemini-2.5-flash-lite \
  --enrich true
```

Use `--enrich true` for AREC^2 context cards and `--enrich false` for the backbone or a no-card ablation. Keep the adapted checkpoint and decoding settings fixed for the no-card ablation.

Ablation entry point:

```bash
python scripts/09_run_ablations.py
```

## Amazon Transfer

Amazon transfer experiments retain three-level itemic tokens and append five metadata keywords for semantic disambiguation. The paper trains a joint adapter across categories, keeps user histories separate by category, and reports equal-weight category averages.

```bash
# Build Amazon item artifacts
python scripts/A1_build_amazon_tokens.py --embed-model Qwen/Qwen3-Embedding-0.6B

# Joint training across categories
python scripts/A2_train_amazon.py --regime joint \
  --base-model OpenOneRec/OneRec-8B \
  --sft-adapter ./full_lora_8b

# Evaluate Recall@{5,10}, NDCG@{5,10}
python scripts/A3_eval_amazon.py \
  --base-model OpenOneRec/OneRec-8B \
  --sft-adapter ./full_lora_8b \
  --adapter ./checkpoints/amazon/strategy3_joint/final
```

## Common Checks

```bash
python scripts/00_smoke_test.py
python scripts/test_data_pipeline.py
python scripts/sanity_check.py --config configs/training_config.yaml
pytest tests
```
