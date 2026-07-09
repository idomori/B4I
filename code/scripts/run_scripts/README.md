# Modular Pipeline Scripts

This folder contains stage-based shell entrypoints for the scorer and item-level classifier pipeline.

Shared behavior lives in `common.sh` and `pipeline_config.sh`. The config file provides defaults, and every variable can be overridden from the shell for quick experiments.

## Common Usage

Run the default scorer-plus-attention pipeline:

```bash
scripts/run_pipeline_inference.sh
```

Run only one stage:

```bash
scripts/run_scripts/stage_train_scorer.sh
scripts/run_scripts/stage_score_split.sh train
scripts/run_scripts/stage_score_split.sh dev
scripts/run_scripts/stage_aggregate_attention.sh
scripts/run_scripts/stage_aggregate_stacking.sh
scripts/run_scripts/stage_vote_wm.sh
```

Run selected stages through the orchestrator:

```bash
scripts/run_pipeline_inference.sh train-scorer
scripts/run_pipeline_inference.sh prep validate-splits score attention
scripts/run_pipeline_inference.sh score-test
scripts/run_pipeline_inference.sh stacking
```

Override config without editing the scripts:

```bash
DATASET=bytedance_1_month \
CHECKPOINT=/path/to/checkpoint.pt \
INFERENCE_USER_CHUNK_SIZE=2048 \
scripts/run_scripts/stage_score_split.sh test
```

Use every user from `user_meta.csv` during scoring instead of a generated pool file:

```bash
INFERENCE_ALL_USERS_FROM_META=1 \
scripts/run_scripts/stage_score_split.sh test
```

Run ipinyou end-to-end for scorer training plus interaction scores and rulesets (no ID features):

```bash
bash scripts/run_ipinyou_scorer_rules.sh
```

Optional overrides for this wrapper:

```bash
DATASET=ipinyou \
USER_SUFFIX=train_pair_global_982 \
SCORER_EPOCHS=10 \
CHECKPOINT=/path/to/existing_or_fresh_checkpoint.pt \
bash scripts/run_ipinyou_scorer_rules.sh
```

## Stage Summary

- `stage_train_scorer.sh`: train the scorer model with `main.py` using the shared scorer config
- `stage_prepare_entities.sh`: build user and item entity tables with `make_mlp_data.py`
- `stage_validate_item_splits.sh`: verify train/dev/test item files are disjoint
- `stage_score_split.sh`: run scorer inference for one split or one item file
- `stage_score_all.sh`: run scorer inference for train, dev, and test item sets
- `stage_aggregate_attention.sh`: train and evaluate the attention aggregator
- `stage_aggregate_stacking.sh`: train and evaluate the stacking aggregator
- `stage_vote_wm.sh`: run the weighted-voting baseline
- `pipeline_inference.sh`: compose the above stages in sequence

## Training the Scorer

Run the scorer training stage directly:

```bash
scripts/run_scripts/stage_train_scorer.sh
```

Override training defaults without editing files:

```bash
DATASET=bytedance_1_month_ug \
SCORER_EPOCHS=10 \
SCORER_BATCH_SIZE=64 \
SCORER_LR=5e-4 \
scripts/run_scripts/stage_train_scorer.sh
```

The training stage uses the same shared feature flags and scorer defaults as the inference stages. Extra `main.py` arguments can be appended directly to the command.