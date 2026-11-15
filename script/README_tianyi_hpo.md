# Tianyi two-stage search

This workflow runs exactly two searches:

1. `broad`: 30 trials over image scale, observation horizon, visual output
   width, decoder/head width, learning rate, weight decay, and dropout.
2. `narrow`: 20 trials around the broad winner with image scale and observation
   horizon fixed.

All trials use single-step actions, L1 loss, two 128x128 depth cameras, the
same persisted episode split, and `max_epochs=50`. Hyperband prunes weak trials.
No Top-3 seed replication or separate final confirmation stage is run.

## Run both searches

```bash
export REPO_ID="your_lerobot_repo_id"
export STATS_PATH="/absolute/path/to/train_stats.yaml"

bash script/run_tianyi_two_stage.sh
```

By default the split is stored at:

```text
<repo>/meta/train_val_split.json
```

Set `SPLIT_PATH` only when the repo is read-only or an external split is
required:

```bash
export SPLIT_PATH="/absolute/path/to/train_val_split.json"
```

Useful overrides:

```text
BROAD_TRIALS=30
NARROW_TRIALS=20
MAX_EPOCHS=50
BATCH_SIZE=256
NUM_WORKERS=16
VAL_RATIO=0.1
PRECISION=bf16-mixed
SEED=42
SPLIT_SEED=42
OUTPUT_DIR=output/tianyi_two_stage_v2
```

## Broad search directly

```bash
uv run --frozen --extra train -m \
    vla_bc_policy_temporal.app.train_tianyi_bc_policy_optuna \
    --search-mode broad \
    --repo-id "$REPO_ID" \
    --stats-path "$STATS_PATH" \
    --output-dir output/tianyi_two_stage_v2 \
    --study-name tianyi_broad \
    --n-trials 30 \
    --max-epochs 50
```

Search space:

```text
img_scale          = small / big
observation_horizon = 3 / 5
img_out_feat       = conditional on image scale
decoder_width      = conditional on image scale
head_width         = 96 / 128 / 160 / 192
lr                 = 1e-4 .. 5e-4
weight_decay       = 1e-4 .. 3e-3
dropout            = 0.05 .. 0.30
```

Head dropout is half of decoder dropout. The objective and pruning metric is
`val_MAE_macro_best`.

## Narrow search directly

```bash
uv run --frozen --extra train -m \
    vla_bc_policy_temporal.app.train_tianyi_bc_policy_optuna \
    --search-mode narrow \
    --base-study-dir output/tianyi_two_stage_v2/tianyi_broad \
    --repo-id "$REPO_ID" \
    --stats-path "$STATS_PATH" \
    --output-dir output/tianyi_two_stage_v2 \
    --study-name tianyi_narrow \
    --n-trials 20 \
    --max-epochs 50
```

The narrow study:

- fixes `img_scale` and `observation_horizon` from the broad winner;
- searches neighboring `img_out_feat`, `decoder_width`, and `head_width`;
- narrows `lr`, `weight_decay`, and dropout around the broad winner.

## Outputs

```text
output/tianyi_two_stage_v2/
  tianyi_broad/
    study.db
    search_settings.json
    trial_results.csv
    top_trials.json
    best_params.json
    trials/trial_XXX/version_0/checkpoints/...
  tianyi_narrow/
    study.db
    search_settings.json
    trial_results.csv
    top_trials.json
    best_params.json
    trials/trial_XXX/version_0/checkpoints/...
```

`best_params.json` contains the selected architecture, hyperparameters, best
epoch, group metrics, parameter count, and checkpoint path. Inspect
`top_trials.json` before deployment because no additional seed confirmation is
run.

## Train the selected configuration

The selected narrow-search configuration is available as a standalone training
entry point with periodic checkpoints every five epochs:

```bash
uv run --frozen --extra train -m \
    vla_bc_policy_temporal.app.train_tianyi_bc_policy_best
```

Run a FP32 comparison with the same seed, split, and hyperparameters:

```bash
uv run --frozen --extra train -m \
    vla_bc_policy_temporal.app.train_tianyi_bc_policy_best \
    --precision 32 \
    --output-dir output/tianyi_best_fp32
```

