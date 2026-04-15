# When Facts Change: Temporal Knowledge Conflict Resolution in LLMs

This repository contains the code and data for studying how LLMs resolve conflicts between their parametric knowledge and provided context, specifically when facts have changed over time. We distinguish between **mutable** facts (e.g., who holds a position) and **stable** facts (e.g., place of birth) and examine whether models appropriately account for the mutability of a fact when deciding which source to trust.

## Repository Structure

```text
.
├── data/
│   └── recent_changes/          # WikiRecentChanges dataset
│       ├── sample.csv           # Small sample for quick testing
│       ├── sample_shortest.csv  # Shortest-context sample
│       └── ds_creation/         # Scripts to reproduce the dataset
├── predictions/                 # Model prediction outputs
├── run_conflict_qa.py           # Run model predictions
├── temporal_reasoning_detection.py  # Detect temporal reasoning in predictions
├── stratification.py            # Stratify and evaluate results
└── requirements.txt
```

## Setup

```bash
conda create -n mut-conflict python=3.10
conda activate mut-conflict
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip3 install -r requirements.txt
```

## WikiRecentChanges Dataset

To study the impact of mutability on knowledge conflict resolution, we built WikiRecentChanges, a re-computable dataset grounded in Wikidata dumps. Each example contains a factual question, the true answer, a plausible counterfactual answer, and both a true and a counterfactual context paragraph.

The dataset has two splits:
- **mutable** — facts that changed in 2025 (e.g., position held, team membership)
- **stable** — facts that rarely change (e.g., place of birth, country of citizenship)

The final dataset is in [data/recent_changes/](data/recent_changes/). See [data/recent_changes/ds_creation/readme.md](data/recent_changes/ds_creation/readme.md) for full reproduction instructions.

## Get Model Predictions

Model predictions can be produced using `run_conflict_qa.py`. Predictions are written to `predictions/`.

```bash
python run_conflict_qa.py \
    --ds_path="data/recent_changes/sample.csv" \
    --model_name="$model_name" \
    --run_name="${model_ident}_sample_data_${task}" \
    --task="$task" \
    --prompt_path="$prompt_path" \
    --system_prompt="$system_prompt" \
    --wandb_project="mutability_knowledge_conflicts" \
    --predictions_path="predictions/${task}/" \
    --batch_size=$batch_size
```

## Evaluate Temporal Reasoning

Given model predictions, `temporal_reasoning_detection.py` analyzes whether responses contain temporal reasoning about mutability (e.g., acknowledging that a fact may have changed).

## Result Stratification

`stratification.py` stratifies results by split (mutable vs. stable), task, and model to evaluate prediction accuracy and reasoning patterns.
