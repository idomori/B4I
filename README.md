# B4I

#### [B4I: Interpret Blackbox for Trending Item with Distillation and Aggregation](https://openreview.net/forum?noteId=HgDWRgjLfW)

## 1) Environment

From the B4I root:

```bash
conda env create -f environment.yml
conda activate <env_name>
```

## 2) Data Location

Recommended layout:

```text
B4I/
	code/
	data/
```

Pipeline scripts default to a sibling data directory (`../data/<dataset>`). If your data is under `B4I/data`, set `DATA_DIR` explicitly when running stages.

## 3) Baselines

Run from B4I root:

```bash
bash code/scripts/run_baseline.sh
```

Example override:

```bash
bash code/scripts/run_baseline.sh --seed 42 --min-freq 1
```

Outputs: `baseline_results/`

## 4) Two-Stage Pipeline

Stage 1 (Scorer Training): trains the scorer with `code/scripts/main.py` and writes a checkpoint.

Stage 2 (Aggregation Network): uses Stage 1 checkpoint to generate score files with `code/scripts/main.py`, then trains the aggregator with `code/scripts/item_voting_mlp.py`.

Typical run sequence from B4I root:

```bash
bash code/scripts/run_scripts/pipeline_inference.sh train-scorer
bash code/scripts/run_scripts/pipeline_inference.sh score
bash code/scripts/run_scripts/pipeline_inference.sh attention
bash code/scripts/run_scripts/pipeline_inference.sh stacking
```

Optional helper stages:

```bash
bash code/scripts/run_scripts/pipeline_inference.sh prep
bash code/scripts/run_scripts/pipeline_inference.sh validate-splits
```

Example override for dataset/checkpoint:

```bash
DATASET=<dataset_key> \
DATA_DIR=$PWD/data/<dataset_key> \
CHECKPOINT=code/scripts/checkpoints/<your_checkpoint>.pt \
bash code/scripts/run_scripts/stage_score_split.sh test
```

## 5) Files Read Per Stage

- Stage 1 (`train-scorer`):
	- Dataset directory: `$DATA_DIR`
	- Main split files via loader in `code/src/data_utils.py`: `train.csv`, `train_agg.csv`, `dev.csv`, `test.csv`
	- Feature/label side files when enabled: `item_label.csv`, `item_meta.csv`, `item_insights.csv`, `item_packing.csv`, `user_meta.csv`
- Stage 2 (`score` + `attention`/`stacking`):
	- Checkpoint from Stage 1: `$CHECKPOINT`
	- Score input files: `train_items.csv`, `dev_items.csv`, `test_items.csv`, and `users_*.csv` (unless all users from meta)
	- Aggregation input files: score CSVs produced by the score step, plus `item_label.csv`
	- Optional side features for aggregation: `item_meta.csv`, `item_insights.csv`, `item_packing.csv`, `user_meta.csv`

## 6) Seed Tracking Notebook

Notebook: `notebooks/seed_experiment_tracking.ipynb`

Main outputs:

- `code/scripts/artifacts/paper_seed_tracking/seed_runs_tracking.csv`
- `code/scripts/artifacts/paper_seed_tracking/seed_runs_summary.csv`
- `code/scripts/artifacts/paper_seed_tracking/seed_runs_latex_table.csv`

## 7) Troubleshooting

- `GLIBCXX` import errors: ensure your active conda env `lib` is first in `LD_LIBRARY_PATH`.
- CUDA memory instability during stacking/TabM: reduce chunk and batch sizes, or run on CPU.

```bash
export INFERENCE_USER_CHUNK_SIZE=256
export INFERENCE_ITEM_CHUNK_SIZE=4
export AGG_BATCH_SIZE=32
export AGG_DEVICE=cpu
```
