import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import TrainingConfig
from data_utils import unroll_negatives


def _strip_feature_name(name: str) -> str:
    """
    Remove suffix segments after the last underscore. Only drop the leading segment if the name
    does not start with prefixes we want to preserve (e.g., 'insight_', 'packing_').
    """
    preserve_prefixes = ("insight_", "packing_")
    base = name
    for prefix in preserve_prefixes:
        if name.startswith(prefix):
            base = name
            break
    else:
        base = name.split('_', 1)[-1] if '_' in name else name

    if '_' in base:
        return base.rsplit('_', 1)[0]
    return base


def _group_boundaries_from_labels(labels: np.ndarray, group_size: Optional[int]) -> List[Tuple[int, int]]:
    """Return (start, end) offsets for each candidate group based on labels or fixed group size."""
    boundaries: List[Tuple[int, int]] = []
    labels = np.asarray(labels)
    if labels.size == 0:
        return boundaries

    if group_size is None:
        # Variable-size groups are separated by label == -1 when present.
        if np.any(labels == -1):
            start = 0
            for idx, label in enumerate(labels):
                if label == -1:
                    boundaries.append((start, idx))
                    start = idx + 1
            if start < labels.size:
                boundaries.append((start, labels.size))
            return boundaries
        # Candidate-set format: each group starts with a positive label.
        pos_idx = np.flatnonzero(labels == 1)
        if pos_idx.size == 0:
            return boundaries
        ends = np.concatenate([pos_idx[1:], [labels.size]])
        return [(int(start), int(end)) for start, end in zip(pos_idx, ends)]

    group_size = int(group_size)
    if group_size <= 0:
        return boundaries

    n = labels.size
    if n % group_size == 0:
        fixed = [(i, i + group_size) for i in range(0, n, group_size)]
        if all(labels[start] == 1 for start, _ in fixed):
            return fixed

    pos_idx = np.flatnonzero(labels == 1)
    if pos_idx.size:
        ends = np.concatenate([pos_idx[1:], [n]])
        return [(int(start), int(end)) for start, end in zip(pos_idx, ends)]

    for start in range(0, n, group_size):
        end = min(start + group_size, n)
        boundaries.append((start, end))
    import pdb; pdb.set_trace()
    return boundaries


def save_feature_importance_json(dataset: str, model_type: str, split_name: str,
                                 ranked_pairs: List[Tuple[str, float]]) -> str:
    """
    Persist feature-importance rankings in {split_name: [feature names...]} form,
    aggregating multiple runs into the same file.
    """
    safe_dataset = str(dataset).replace("/", "_").replace("\\", "_").replace(" ", "_")
    safe_model = str(model_type).replace("/", "_").replace("\\", "_").replace(" ", "_")
    base_split = split_name if split_name in {"train", "val", "test"} else "test"
    safe_base_split = base_split.replace("/", "_").replace("\\", "_").replace(" ", "_")
    out_dir = Path("feature_importance")
    out_dir.mkdir(parents=True, exist_ok=True)
    file_path = out_dir / f"{safe_model}_{safe_dataset}_{safe_base_split}.json"
    ordered_features = [_strip_feature_name(name) for name, _ in ranked_pairs]

    existing: Dict[str, List[str]] = {}
    if file_path.exists():
        try:
            with file_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                existing = {str(k): list(v) if isinstance(v, list) else [] for k, v in data.items()}
        except Exception:
            existing = {}
    existing[split_name] = ordered_features
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
    return str(file_path)


def save_feature_importance_records(
    config: TrainingConfig,
    split_name: str,
    feature_names: Sequence[str],
    detail: Optional[Dict[str, np.ndarray]],
    out_dir: str = "feature_importance",
) -> Optional[str]:
    """Persist raw per-interaction feature importances (optionally with user/item ids)."""
    if detail is None:
        return None
    values = detail.get("values")
    if values is None or not isinstance(values, np.ndarray) or values.size == 0:
        return None
    n_rows, n_cols = values.shape
    if n_cols <= 0:
        return None
    columns = list(feature_names)
    if len(columns) != n_cols:
        columns = [f"feature_{idx}" for idx in range(n_cols)]
    df = pd.DataFrame(values, columns=columns)
    user_ids = detail.get("user_id")
    item_ids = detail.get("item_id")
    insert_offset = 0
    if isinstance(user_ids, np.ndarray) and user_ids.shape[0] == n_rows:
        df.insert(0, "user_id", user_ids.astype(np.int64, copy=False))
        insert_offset = 1
    if isinstance(item_ids, np.ndarray) and item_ids.shape[0] == n_rows:
        df.insert(insert_offset, "item_id", item_ids.astype(np.int64, copy=False))
    safe_dataset = str(config.dataset).replace("/", "_").replace("\\", "_").replace(" ", "_")
    safe_model = str(config.model_type).replace("/", "_").replace("\\", "_").replace(" ", "_")
    safe_split = str(split_name).replace("/", "_").replace("\\", "_").replace(" ", "_")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    file_base = out_path / f"{safe_model}_{safe_dataset}_{safe_split}_ui_importance"
    parquet_path = file_base.with_suffix(".parquet")
    try:
        df.to_parquet(parquet_path, index=False)
        return str(parquet_path)
    except Exception:
        csv_path = file_base.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        print(f"[feature_importance] Wrote CSV fallback to {csv_path}")
        return str(csv_path)


def _resolve_output_dir(config: TrainingConfig, subdir: str = "log") -> str:
    """Resolve output dir."""
    model_dir = str(getattr(config, "model_type", "model"))
    dataset = str(getattr(config, "dataset", "dataset"))
    safe_dataset = dataset.replace('/', '_').replace('\\', '_').replace(' ', '_')
    output_root = "artifacts"
    extras: List[str] = []
    if getattr(config, "use_clip", False):
        extras.append("clip")
    if getattr(config, "use_insights", False):
        extras.append("insights")
    if getattr(config, "use_packing", False):
        extras.append("packing")
    if extras:
        base = os.path.join(output_root, f"{model_dir}/{safe_dataset}_{'_'.join(extras)}")
    else:
        base = os.path.join(output_root, f"{model_dir}/{safe_dataset}")
    if subdir:
        base = os.path.join(base, subdir)
    return base


def _resolve_pointwise_filename(config: TrainingConfig, split: str) -> str:
    """Resolve pointwise filename."""
    test_name = os.path.splitext(config.test_file)[0]
    suffix = f"{split}-{test_name}" if split == 'test' else split
    if getattr(config, "test_only_run", False):
        suffix = f"{suffix}-testonly"
    return f"pointwise-{config.model_type}-{suffix}.csv"


def _next_available_output_path(path: Path) -> Path:
    """Return a non-existing output path by appending __runN when needed."""
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    run_idx = 1
    while True:
        candidate = parent / f"{stem}__run{run_idx}{suffix}"
        if not candidate.exists():
            return candidate
        run_idx += 1


def _prepare_output_path(config: TrainingConfig) -> Path:
    """Prepare output path."""
    out_dir = _resolve_output_dir(config)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fname = _resolve_pointwise_filename(config, "test")
    return _next_available_output_path(Path(out_dir) / fname)


def apply_pointwise_rank_output(config: TrainingConfig, df: pd.DataFrame) -> pd.DataFrame:
    """Optionally replace pointwise scores with per-user item rank features.

    The exported score column remains higher-is-better for downstream compatibility.
    Raw ordinal rank is emitted separately as ``rank`` when rank output is enabled.
    """
    if getattr(config, "rank_output", "none") != "user_item_rank":
        return df

    out = df.copy()
    out["score"] = out["score"].astype(np.float32)
    if getattr(config, "preserve_raw_score", True):
        out["raw_score"] = out["score"]

    group_sizes = out.groupby("user_id")["item_id"].transform("size").astype(np.int32)
    ranks = out.groupby("user_id")["score"].rank(method="first", ascending=False).astype(np.int32)
    out["rank"] = ranks

    if getattr(config, "rank_encoding", "percentile") == "percentile":
        denom = np.maximum(group_sizes.to_numpy(dtype=np.float32) - 1.0, 1.0)
        rank_pct = 1.0 - ((ranks.to_numpy(dtype=np.float32) - 1.0) / denom)
        rank_pct[group_sizes.to_numpy() <= 1] = 1.0
        out["rank_pct"] = rank_pct.astype(np.float32)
        out["score"] = out["rank_pct"]
    else:
        ordinal_score = (group_sizes - ranks + 1).to_numpy(dtype=np.float32)
        out["score"] = ordinal_score

    return out


def save_pointwise_predictions(
    config: TrainingConfig,
    df: pd.DataFrame,
    preds: np.ndarray,
    split: str = 'test',
    out_dir: str = None,
) -> str:
    """Save pointwise predictions."""
    if getattr(config, "skip_output_saving", False):
        print(f"[skip_output_saving] Skipping saving {split} pointwise predictions.")
        return ""
    if len(df) != len(preds):
        raise ValueError(f"Length mismatch: df={len(df)} vs preds={len(preds)}")

    out = pd.DataFrame({
        'user_id': df['user_id'].astype(int),
        'item_id': df['item_id'].astype(int),
        'score': preds.astype(np.float32),
    })
    out = apply_pointwise_rank_output(config, out)

    if out_dir is None:
        out_dir = _resolve_output_dir(config)
    os.makedirs(out_dir, exist_ok=True)
    fname = _resolve_pointwise_filename(config, split)
    target_path = _next_available_output_path(Path(out_dir) / fname)
    out.to_csv(target_path, sep='\t', index=False)
    print(f"Saved pointwise predictions to: {target_path} (rows={len(out)})")
    return str(target_path)


def save_rec_results_like_rechorus(config: TrainingConfig, split: str, preds: np.ndarray, out_dir: str = None) -> str:
    """Save rec results like rechorus."""
    if getattr(config, "skip_output_saving", False):
        print(f"[skip_output_saving] Skipping saving {split} recommendations.")
        return ""
    from data_utils import prepare_data

    _, dev_df, test_df, _ = prepare_data(config, load_test=True)
    if split == "test":
        df = test_df
        group_size_hint = None if config.allow_variable_negatives else 1 + int(config.test_neg)
    else:
        df = dev_df
        group_size_hint = None if config.allow_variable_negatives else 1 + int(config.dev_neg)

    if len(df) != len(preds) and "neg_items" in df.columns:
        expected_negs = None if config.allow_variable_negatives else (config.test_neg if split == "test" else config.dev_neg)
        df = unroll_negatives(
            df,
            expected_negatives=expected_negs,
            split_name=split,
            allow_variable_negatives=config.allow_variable_negatives,
            max_negatives=config.eval_max_neg,
        )

    if len(df) != len(preds):
        raise ValueError(f"Length mismatch: df={len(df)} vs preds={len(preds)}. Ensure eval ordering matches.")

    out = df[["user_id", "item_id", "label"]].copy()
    out["item_id"] = out["item_id"].astype(int)
    out["pred"] = preds

    users, true_items, rec_items, rec_scores = [], [], [], []
    boundaries = _group_boundaries_from_labels(out["label"].to_numpy(), group_size_hint)
    max_k = 0
    for start, end in boundaries:
        group = out.iloc[start:end].copy()
        label_arr = group["label"].to_numpy()
        valid_mask = label_arr >= 0
        if not valid_mask.any():
            continue
        group = group[valid_mask]
        if group.empty:
            continue
        label_arr = group["label"].to_numpy()
        pos_indices = np.flatnonzero(label_arr == 1)
        if pos_indices.size == 0:
            continue
        pos_idx = int(pos_indices[0])
        true_item = int(group.iloc[pos_idx]["item_id"])

        g_sorted = group.sort_values("pred", ascending=False)
        top_items = [int(x) for x in g_sorted["item_id"].tolist()]
        top_scores = [float(x) for x in g_sorted["pred"].tolist()]

        users.append(int(group.iloc[0]["user_id"]))
        true_items.append(true_item)
        rec_items.append(top_items)
        rec_scores.append(top_scores)
        max_k = max(max_k, len(top_items))

    rec_df = pd.DataFrame(
        {
            "user_id": users,
            "true_item": true_items,
            "rec_items": rec_items,
            "rec_predictions": rec_scores,
        }
    )
    try:
        rec_df["user_id"] = rec_df["user_id"].astype(int)
        rec_df["true_item"] = rec_df["true_item"].astype(int)
    except Exception:
        pass

    if out_dir is None:
        out_dir = _resolve_output_dir(config)
    os.makedirs(out_dir, exist_ok=True)
    suffix = split
    if getattr(config, "test_only_run", False) and split == "test":
        suffix = f"{suffix}-testonly"
    fname = f"rec-{config.model_type}-{suffix}.csv"
    fpath = os.path.join(out_dir, fname)
    rec_df.to_csv(fpath, sep='\t', index=False)
    print(f"Saved {split} recommendations to: {fpath} (rows={len(rec_df)}, k={max_k})")
    return fpath


__all__ = [
    "_group_boundaries_from_labels",
    "_prepare_output_path",
    "save_feature_importance_json",
    "save_feature_importance_records",
    "save_pointwise_predictions",
    "save_rec_results_like_rechorus",
]
