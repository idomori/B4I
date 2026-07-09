#!/usr/bin/env python3
"""
Train an MLP stack to convert user-item pointwise scores into item-level
predictions of ad quality labels.

The script constructs feature vectors per item by summarizing all user scores,
then fits a feed-forward network (summary or attention-based) to predict either
the original 10-class fine labels or the 4-class coarse labels. In fine-label
mode, evaluation can report both the native 10-class view and a mapped 4-class
view where both predictions and ground-truth labels are collapsed during
evaluation only. You provide separate score tables for
training and testing plus a shared item label file; an optional validation
split is carved from the training set.
"""


from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "configs"))


import argparse
import copy
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from metrics import evaluate_predictions
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm.auto import tqdm
import os
import json


from data_utils import BYTEDANCE_TO_DROP
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'


_LOG_FH = None
_INLINE_ACTIVE = False


def init_logging(log_path: Optional[Path]) -> None:
    """Initialize optional file logging."""
    global _LOG_FH
    if log_path is None:
        return
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _LOG_FH = log_path.open("a", encoding="utf-8")


def log(msg: str, inline: bool = False) -> None:
    """Lightweight logger that prefixes messages for easier tracing."""
    global _INLINE_ACTIVE
    line = f"[item_voting_mlp] {msg}"

    if inline:
        # Keep epoch updates on a single terminal/notebook output line.
        print(f"\r{line}", end="", flush=True)
        _INLINE_ACTIVE = True
    else:
        if _INLINE_ACTIVE:
            print()
            _INLINE_ACTIVE = False
        print(line)

    if _LOG_FH is not None:
        _LOG_FH.write(line + "\n")
        _LOG_FH.flush()


def _log_file_only(msg: str) -> None:
    """Write a message to the optional log file without printing to stdout."""
    if _LOG_FH is None:
        return
    _LOG_FH.write(f"[item_voting_mlp] {msg}\n")
    _LOG_FH.flush()


def close_logging() -> None:
    """Close optional file logger handle."""
    global _LOG_FH, _INLINE_ACTIVE
    if _INLINE_ACTIVE:
        print()
        _INLINE_ACTIVE = False
    if _LOG_FH is not None:
        _LOG_FH.close()
        _LOG_FH = None


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Seed every RNG used in the pipeline to reproduce experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
def parse_hidden_dims(spec: str) -> Tuple[int, ...]:
    """Convert a comma separated string like '128,64' into a tuple of ints."""
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("Hidden layer specification must contain at least one size.")
    dims: List[int] = []
    for token in parts:
        try:
            value = int(token)
        except ValueError as exc:
            raise ValueError(f"Invalid hidden dimension '{token}' in '{spec}'") from exc
        if value <= 0:
            raise ValueError(f"Hidden layer sizes must be positive; got {value}.")
        dims.append(value)
    return tuple(dims)

def load_run_config(path: Optional[Path]) -> Dict[str, Any]:
    """Load optional JSON/YAML run config into a flat argparse-style dict."""
    if path is None:
        return {}
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found at '{path}'.")

    suffix = path.suffix.lower()
    with path.open("r", encoding="utf-8") as fh:
        if suffix == ".json":
            config = json.load(fh)
        elif suffix in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise ImportError(
                    "YAML config files require PyYAML. Use JSON or install pyyaml."
                ) from exc
            config = yaml.safe_load(fh)
        else:
            raise ValueError("Config files must use .json, .yaml, or .yml suffixes.")

    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError("Run config must be a JSON/YAML object at the top level.")
    return {str(key).replace("-", "_"): value for key, value in config.items()}

def _coerce_config_value(action: argparse.Action, value: Any) -> Any:
    """Coerce config values through argparse action types where needed."""
    if value is None:
        return None
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return bool(value)
    if action.nargs in {"+", "*"}:
        if isinstance(value, str):
            raw_values = [token for token in value.replace(",", " ").split() if token]
        elif isinstance(value, (list, tuple)):
            raw_values = list(value)
        else:
            raw_values = [value]
        if action.type is None:
            return raw_values
        return [item if isinstance(item, action.type) else action.type(item) for item in raw_values]
    if action.type is not None and not isinstance(value, action.type):
        return action.type(value)
    return value

def apply_config_defaults(parser: argparse.ArgumentParser, config: Dict[str, Any]) -> None:
    """Apply config values as parser defaults after validating known destinations."""
    if not config:
        return
    actions = {action.dest: action for action in parser._actions if action.dest != argparse.SUPPRESS}
    unknown = sorted(key for key in config if key not in actions)
    if unknown:
        raise ValueError(f"Unknown config option(s): {unknown}")
    parser.set_defaults(**{
        key: _coerce_config_value(actions[key], value)
        for key, value in config.items()
    })

def json_safe_config_value(value: Any) -> Any:
    """Convert argparse values into JSON-serializable forms for run artifacts."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [json_safe_config_value(item) for item in value]
    if isinstance(value, list):
        return [json_safe_config_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_safe_config_value(item) for key, item in value.items()}
    return value

def save_resolved_config(args: argparse.Namespace) -> None:
    """Persist fully resolved runtime arguments when requested."""
    output_path = getattr(args, "resolved_config_output", None)
    if output_path is None:
        return
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        key: json_safe_config_value(value)
        for key, value in sorted(vars(args).items())
        if key != "resolved_config_output"
    }
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    log(f"Saved resolved run config to {output_path}")

def parse_clip_range(spec: Optional[str]) -> Optional[Tuple[float, float]]:
    """Parse an optional 'lo,hi' string into a numeric tuple used for clipping."""
    if spec is None:
        return None
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"clip range must be 'lo,hi'; received '{spec}'")
    lo, hi = float(parts[0]), float(parts[1])
    if lo >= hi:
        raise ValueError(f"clip range requires lo < hi; received {lo} >= {hi}")
    return (lo, hi)

def compute_normalized_scores(
    df: pd.DataFrame,
    strategy: str,
    clip_range: Optional[Tuple[float, float]],
) -> pd.Series:
    """Normalize raw user scores per user according to the requested strategy."""
    def _normalize(series: pd.Series) -> pd.Series:
        """Apply the selected normalization to a single user's scores."""
        s = series.astype(float)
        if strategy == "none":
            return s

        if strategy == "zscore":
            mean = s.mean()
            std = s.std(ddof=0)
            if std and not math.isclose(std, 0.0):
                return (s - mean) / std
            return s - mean

        if strategy == "minmax":
            lo, hi = s.min(), s.max()
            if lo == hi:
                midpoint = 0.5
                if clip_range is not None:
                    midpoint = sum(clip_range) / 2.0
                return pd.Series(np.full_like(s, midpoint, dtype=float), index=s.index)
            scaled = (s - lo) / (hi - lo)
            if clip_range is not None:
                mn, mx = clip_range
                scaled = scaled * (mx - mn) + mn
            return scaled

        if strategy == "robust":
            med = s.median()
            mad = (s - med).abs().median()
            if mad and not math.isclose(mad, 0.0):
                return (s - med) / (1.4826 * mad)
            return s - med

        raise ValueError(f"Unsupported normalization strategy: '{strategy}'")

    return df.groupby("user_id")["score"].transform(_normalize)


def load_score_splits(
    train_path: Path,
    test_path: Path,
    val_path: Optional[Path],
    sep: str,
    skip_scores: bool,
    score_column: str,
    split_kind: str,
    skip_scores_log_msg: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """Load train/test/(optional) val score-like tables with consistent checks."""
    required_cols = {"user_id", "item_id"}

    def _load(path: Path, split_name: str) -> pd.DataFrame:
        log(f"Loading {split_name} {split_kind} from {path}")
        frame = pd.read_csv(path, sep=sep)
        missing = required_cols - set(frame.columns)
        if missing:
            raise KeyError(f"{split_name.capitalize()} {split_kind} file is missing required columns: {missing}")
        if score_column not in frame.columns:
            if skip_scores:
                frame["score"] = 0.0
            else:
                raise KeyError(
                    f"{split_name.capitalize()} {split_kind} file must include '{score_column}' "
                    f"unless --skip-scores is set. Available columns: {sorted(frame.columns.tolist())}"
                )
        elif score_column != "score":
            frame["score"] = frame[score_column]
        return frame

    train_scores = _load(train_path, "training")
    test_scores = _load(test_path, "test")
    val_scores = _load(val_path, "validation") if val_path is not None else None

    if skip_scores:
        train_scores["score"] = 0.0
        test_scores["score"] = 0.0
        if val_scores is not None:
            val_scores["score"] = 0.0
        if skip_scores_log_msg:
            log(skip_scores_log_msg)

    for frame in (train_scores, test_scores, val_scores):
        if frame is None:
            continue
        frame["score"] = frame["score"].astype(float, copy=False)
        frame["user_id"] = frame["user_id"].astype(int, copy=False)
        frame["item_id"] = frame["item_id"].astype(int, copy=False)

    return train_scores, test_scores, val_scores


def sample_validation_item_ids(train_scores: pd.DataFrame, val_ratio: float, seed: int) -> set[int]:
    """Sample validation item ids from training items using a deterministic seed."""
    unique_train_items = sorted(train_scores["item_id"].unique())
    if val_ratio > 0 and len(unique_train_items) > 1:
        rng = np.random.default_rng(seed)
        val_count = max(1, int(round(len(unique_train_items) * val_ratio)))
        if val_count >= len(unique_train_items):
            val_count = len(unique_train_items) - 1
        return set(rng.choice(unique_train_items, size=val_count, replace=False))
    return set()


def normalize_score_split(
    frame: Optional[pd.DataFrame],
    strategy: str,
    clip_range: Optional[Tuple[float, float]],
    split_name: str,
    log_prefix: str,
) -> Optional[pd.DataFrame]:
    """Apply per-user score normalization to one split (no-op on empty/None)."""
    if frame is None or frame.empty:
        return frame
    normalized = frame.copy()
    normalized["score"] = compute_normalized_scores(normalized, strategy, clip_range)
    log(f"{log_prefix} Applied {strategy} normalization to {split_name} scores")
    return normalized

def load_feature_importance(path: Optional[Path], sep: str) -> Optional[pd.DataFrame]:
    # Load per-interaction FI table (must include user_id/item_id).
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(f"Feature-importance file not found at '{path}'.")
    if path.suffix.lower() == ".parquet":
        # Parquet is the default FI storage format.
        fi_df = pd.read_parquet(path)
    else:
        # CSV fallback for FI.
        fi_df = pd.read_csv(path, sep=sep)
    if "user_id" not in fi_df.columns or "item_id" not in fi_df.columns:
        raise KeyError("Feature-importance file must contain 'user_id' and 'item_id' columns.")
    return fi_df

def merge_feature_importance(
    scores_df: pd.DataFrame,
    fi_df: Optional[pd.DataFrame],
) -> Tuple[pd.DataFrame, List[str]]:
    """Merge per-interaction feature importance onto scores; returns merged frame + FI columns."""
    if fi_df is None:
        return scores_df, []
    # Collect FI feature columns (excluding id columns).
    fi_cols = [c for c in fi_df.columns if c not in ("user_id", "item_id")]
    if not fi_cols:
        return scores_df, []
    # Keep only id + FI columns and prefix to avoid name collisions.
    fi_df = fi_df[["user_id", "item_id"] + fi_cols].copy()
    fi_df = fi_df.rename(columns={c: f"fi_{c}" for c in fi_cols})
    # Left-join FI onto score rows by interaction keys.
    merged = scores_df.merge(fi_df, on=["user_id", "item_id"], how="left")
    # Track prefixed FI columns for downstream gating.
    fi_prefixed = [f"fi_{c}" for c in fi_cols]
    for col in fi_prefixed:
        if col not in merged.columns:
            merged[col] = 1.0
    # Fill missing FI with neutral weight 1.0.
    merged[fi_prefixed] = merged[fi_prefixed].fillna(1.0)
    return merged, fi_prefixed


def apply_feature_importance_to_splits(
    train_scores: pd.DataFrame,
    test_scores: pd.DataFrame,
    val_scores: Optional[pd.DataFrame],
    fi_train_path: Optional[Path],
    fi_test_path: Optional[Path],
    fi_val_path: Optional[Path],
    sep: str,
    log_prefix: str,
    gate_scores: bool,
    log_stats: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], List[str], Optional[str]]:
    """Apply FI merge/gating consistently across train/test/(optional) val splits."""
    fi_cols: List[str] = []
    score_weight_col: Optional[str] = None
    use_fi = any([fi_train_path, fi_test_path, fi_val_path])
    if not use_fi:
        log(f"{log_prefix} No fi-* files provided; FI gating disabled.")
        return train_scores, test_scores, val_scores, fi_cols, score_weight_col

    fi_train = load_feature_importance(fi_train_path, sep)
    fi_test = load_feature_importance(fi_test_path, sep)
    fi_val = load_feature_importance(fi_val_path, sep) if val_scores is not None else None

    train_scores, fi_cols = merge_feature_importance(train_scores, fi_train)
    test_scores, _ = merge_feature_importance(test_scores, fi_test)
    if val_scores is not None:
        val_scores, _ = merge_feature_importance(val_scores, fi_val)

    if not fi_cols:
        log(f"{log_prefix} FI provided but no matching fi_* columns; score gating skipped.")
        return train_scores, test_scores, val_scores, fi_cols, score_weight_col

    for col in fi_cols:
        if col not in test_scores.columns:
            test_scores[col] = 1.0
    if val_scores is not None:
        for col in fi_cols:
            if col not in val_scores.columns:
                val_scores[col] = 1.0

    score_weight_col = "fi_score_weight"
    train_scores[score_weight_col] = train_scores[fi_cols].mean(axis=1)
    test_scores[score_weight_col] = test_scores[fi_cols].mean(axis=1)
    if val_scores is not None:
        val_scores[score_weight_col] = val_scores[fi_cols].mean(axis=1)

    if gate_scores:
        train_scores["score"] = train_scores["score"] * train_scores[score_weight_col]
        test_scores["score"] = test_scores["score"] * test_scores[score_weight_col]
        if val_scores is not None:
            val_scores["score"] = val_scores["score"] * val_scores[score_weight_col]

    if log_stats:
        def _log_fi_stats(tag: str, frame: pd.DataFrame) -> None:
            if frame.empty:
                return
            sample = frame
            if len(frame) > 200000:
                sample = frame.sample(n=200000, random_state=0)
            fi_sample = sample[fi_cols]
            non_default_frac = (fi_sample != 1.0).any(axis=1).mean()
            score_stats = sample[score_weight_col].agg(["mean", "std", "min", "max"]).to_dict()
            log(
                f"[fi] {tag}: rows={len(frame):,}, fi_cols={len(fi_cols)}, "
                f"non_default_frac={non_default_frac:.4f}, "
                f"score_weight(mean/std/min/max)="
                f"{score_stats['mean']:.4f}/{score_stats['std']:.4f}/"
                f"{score_stats['min']:.4f}/{score_stats['max']:.4f}"
            )

        _log_fi_stats("train", train_scores)
        _log_fi_stats("test", test_scores)
        if val_scores is not None:
            _log_fi_stats("val", val_scores)

    return train_scores, test_scores, val_scores, fi_cols, score_weight_col

def load_item_feature_table(
    item_meta: Optional[Path],
    item_insights: Optional[Path],
    item_packing: Optional[Path],
    sep: str,
    use_id_features: bool = False,
) -> Tuple[Optional[pd.DataFrame], List[str]]:
    frames: List[pd.DataFrame] = []
    for path in (item_meta, item_insights, item_packing):
        if path is None:
            continue
        if not path.exists():
            raise FileNotFoundError(f"Item feature file not found at '{path}'.")
        df = pd.read_csv(path, sep=sep)
        if "item_id" not in df.columns:
            raise KeyError(f"Item feature file '{path}' must contain 'item_id'.")
        df = df.drop_duplicates(subset=["item_id"], keep="first").copy()
        feature_cols = [c for c in df.columns if c != "item_id"]
        if not use_id_features:
            dropped_cols = [c for c in feature_cols if c in BYTEDANCE_TO_DROP]
            if dropped_cols:
                log(
                    f"[item_features] Dropping {len(dropped_cols)} configured columns from {path.name}: "
                    f"{', '.join(dropped_cols[:10])}{'...' if len(dropped_cols) > 10 else ''}"
                )
                df = df.drop(columns=dropped_cols)
                feature_cols = [c for c in feature_cols if c not in dropped_cols]
        for col in feature_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df[feature_cols] = df[feature_cols].fillna(0.0)
        frames.append(df)
    if not frames:
        return None, []
    merged = frames[0]
    for df in frames[1:]:
        merged = merged.merge(df, on="item_id", how="outer")
    merged = merged.fillna(0.0)
    feature_cols = [c for c in merged.columns if c != "item_id"]
    return merged, feature_cols

def build_item_feature_weights(
    interactions_df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> Tuple[Optional[pd.DataFrame], List[str]]:
    if not feature_cols:
        return None, []
    # Build per-item FI weights by averaging FI over all interactions for each item.
    fi_cols = [f"fi_{col}" for col in feature_cols if f"fi_{col}" in interactions_df.columns]
    if not fi_cols:
        return None, []
    # Aggregate FI columns to per-item weights.
    weights = interactions_df.groupby("item_id", sort=False)[fi_cols].mean().reset_index()
    # Rename back to original feature names for later alignment.
    rename_map = {f"fi_{col}": col for col in feature_cols if f"fi_{col}" in weights.columns}
    weights = weights.rename(columns=rename_map)
    for col in feature_cols:
        if col not in weights.columns:
            # Default to neutral weights when FI is missing.
            weights[col] = 1.0
    return weights, list(feature_cols)

# ---------------------------------------------------------------------------
# Rule-Set Embedding Loader
# ---------------------------------------------------------------------------

@dataclass
class RuleEmbeddingLookup:
    index: pd.MultiIndex
    embeddings: np.ndarray

def _compute_rule_topn_gate(rule_scores: np.ndarray, rule_topn: int) -> np.ndarray:
    """Build a per-row binary gate that keeps only top-N rules by score."""
    scores = np.asarray(rule_scores, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError(f"rule score matrix must be 2D; got {scores.shape}")
    n_rows, n_rules = scores.shape
    if n_rows == 0:
        return np.zeros((0, n_rules), dtype=np.float32)
    if rule_topn is None or int(rule_topn) <= 0 or n_rules == 0:
        return np.ones((n_rows, n_rules), dtype=np.float32)
    k = min(int(rule_topn), n_rules)
    gate = np.zeros((n_rows, n_rules), dtype=np.float32)
    top_idx = np.argpartition(scores, -k, axis=1)[:, -k:]
    np.put_along_axis(gate, top_idx, 1.0, axis=1)
    return gate


def _get_rule_symbol_codes(rule_symbols: np.ndarray, n_rules: int) -> np.ndarray:
    """Return per-rule logical type codes: AND=1.0, OR=0.0."""
    symbols = np.asarray(rule_symbols).reshape(-1)
    if symbols.size < n_rules:
        raise ValueError(
            f"rule_symbols has fewer entries than rules: {symbols.size} < {n_rules}"
        )
    symbols = symbols[:n_rules].astype(str)
    allowed = {"AND", "OR"}
    unknown = sorted({sym for sym in symbols.tolist() if sym not in allowed})
    if unknown:
        raise ValueError(
            f"Unsupported rule_symbols entries for neural-logical signals: {unknown}. "
            "Expected only AND/OR."
        )
    return (symbols == "AND").astype(np.float32)


def _build_ruleset_matrix(
    rule_values: np.ndarray,
    mask: np.ndarray,
    include_symbols: bool,
    rule_symbols: Optional[np.ndarray],
    rule_activity: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Expand per-rule values over mask and optionally append per-rule logic slots."""
    if rule_values.ndim != 2 or mask.ndim != 2:
        raise ValueError("rule_values and mask must be 2D")
    if rule_values.shape[1] != mask.shape[0]:
        raise ValueError("rule_values size mismatch vs rule_feature_mask")

    base = (rule_values[:, :, None] * mask[None, :, :]).reshape(rule_values.shape[0], -1)
    if not include_symbols:
        return base.astype(np.float32, copy=False)

    if rule_symbols is None:
        raise KeyError("rule_symbols is required when --rule-include-symbols is enabled")
    logic_codes = _get_rule_symbol_codes(rule_symbols, mask.shape[0])
    logic = np.broadcast_to(logic_codes.reshape(1, -1), (rule_values.shape[0], logic_codes.shape[0])).astype(np.float32, copy=True)
    if rule_activity is not None:
        activity = np.asarray(rule_activity, dtype=np.float32)
        if activity.shape != logic.shape:
            raise ValueError("rule_activity size mismatch vs logic slots")
        logic = logic * activity
    return np.concatenate([base, logic], axis=1).astype(np.float32, copy=False)


def _load_rule_embeddings_npz(
    path: Path,
    agg: str,
    rule_topn: int = 0,
    rule_include_symbols: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    required = {"user_id", "item_id"}
    if agg in {"mean", "flatten", "logit-weighted", "top1"}:
        required.add("rule_embeddings")
    elif agg == "rule-score":
        required.add("rule_scores")
    elif agg == "rule-weight":
        required.add("rule_weights")
    elif agg in {"ruleset-mask", "ruleset-weighted", "ruleset-scored"}:
        required.add("rule_feature_mask")
        if agg == "ruleset-weighted":
            required.add("rule_weights")
        if agg == "ruleset-scored":
            required.add("rule_scores")
    if not required.issubset(data.files):
        missing = required - set(data.files)
        raise KeyError(f"Rule output npz is missing required arrays: {missing}")
    if agg == "logit-weighted" and "rule_logits" not in data.files:
        raise KeyError("rule_logits is required for --rule-embed-agg=logit-weighted")
    user_ids = np.asarray(data["user_id"]).reshape(-1)
    item_ids = np.asarray(data["item_id"]).reshape(-1)
    if agg == "rule-score":
        mat = np.asarray(data["rule_scores"], dtype=np.float32)
        if mat.ndim == 3 and mat.shape[1] == 1:
            mat = mat.squeeze(1)
        if mat.ndim != 2:
            raise ValueError(f"Unsupported rule_scores shape: {mat.shape}")
        if int(rule_topn) > 0:
            mat = mat * _compute_rule_topn_gate(mat, rule_topn)
        return user_ids.astype(np.int64, copy=False), item_ids.astype(np.int64, copy=False), mat
    if agg == "rule-weight":
        mat = np.asarray(data["rule_weights"], dtype=np.float32)
        if mat.ndim == 3 and mat.shape[1] == 1:
            mat = mat.squeeze(1)
        if mat.ndim != 2:
            raise ValueError(f"Unsupported rule_weights shape: {mat.shape}")
        if int(rule_topn) > 0:
            if "rule_scores" not in data.files:
                raise KeyError("rule_scores is required for --rule-topn with --rule-embed-agg=rule-weight")
            score_mat = np.asarray(data["rule_scores"], dtype=np.float32)
            if score_mat.ndim == 3 and score_mat.shape[1] == 1:
                score_mat = score_mat.squeeze(1)
            if score_mat.ndim != 2 or score_mat.shape != mat.shape:
                raise ValueError("rule_scores size mismatch vs rule_weights for --rule-topn")
            mat = mat * _compute_rule_topn_gate(score_mat, rule_topn)
        return user_ids.astype(np.int64, copy=False), item_ids.astype(np.int64, copy=False), mat
    if agg in {"ruleset-mask", "ruleset-weighted", "ruleset-scored"}:
        mask = np.asarray(data["rule_feature_mask"], dtype=np.float32)
        if mask.ndim != 2:
            raise ValueError(f"Unsupported rule_feature_mask shape: {mask.shape}")
        rule_symbols = np.asarray(data["rule_symbols"], dtype=object) if "rule_symbols" in data.files else None
        gate = None
        if int(rule_topn) > 0:
            if "rule_scores" not in data.files:
                raise KeyError(f"rule_scores is required for --rule-topn with --rule-embed-agg={agg}")
            score_mat = np.asarray(data["rule_scores"], dtype=np.float32)
            if score_mat.ndim == 3 and score_mat.shape[1] == 1:
                score_mat = score_mat.squeeze(1)
            if score_mat.ndim != 2 or score_mat.shape[0] != len(user_ids) or score_mat.shape[1] != mask.shape[0]:
                raise ValueError("rule_scores size mismatch vs rule_feature_mask for --rule-topn")
            gate = _compute_rule_topn_gate(score_mat, rule_topn)
        if agg == "ruleset-mask":
            if gate is None:
                rule_values = np.ones((len(user_ids), mask.shape[0]), dtype=np.float32)
            else:
                rule_values = gate.astype(np.float32, copy=False)
        else:
            key = "rule_weights" if agg == "ruleset-weighted" else "rule_scores"
            rule_values = np.asarray(data[key], dtype=np.float32)
            if rule_values.ndim == 3 and rule_values.shape[1] == 1:
                rule_values = rule_values.squeeze(1)
            if rule_values.ndim != 2 or rule_values.shape[1] != mask.shape[0]:
                raise ValueError(f"{key} size mismatch vs rule_feature_mask")
            if gate is not None:
                rule_values = rule_values * gate
        mat = _build_ruleset_matrix(
            rule_values=rule_values,
            mask=mask,
            include_symbols=rule_include_symbols,
            rule_symbols=rule_symbols,
            rule_activity=gate,
        )
        return user_ids.astype(np.int64, copy=False), item_ids.astype(np.int64, copy=False), mat

    rule_embs = np.asarray(data["rule_embeddings"])
    rule_logits = np.asarray(data["rule_logits"]) if "rule_logits" in data.files else None
    if rule_embs.ndim == 4 and rule_embs.shape[1] == 1:
        rule_embs = rule_embs.squeeze(1)
    if rule_embs.ndim not in (2, 3):
        raise ValueError(f"Unsupported rule_embeddings shape: {rule_embs.shape}")
    if rule_embs.ndim == 2:
        mat = rule_embs.astype(np.float32, copy=False)
    elif rule_embs.shape[1] == 1:
        mat = rule_embs[:, 0, :].astype(np.float32, copy=False)
    elif agg == "top1":
        mat = rule_embs[:, 0, :].astype(np.float32, copy=False)
    elif agg == "mean":
        mat = rule_embs.mean(axis=1).astype(np.float32, copy=False)
    elif agg == "flatten":
        mat = rule_embs.reshape(rule_embs.shape[0], -1).astype(np.float32, copy=False)
    elif agg == "logit-weighted":
        if rule_logits is None:
            raise KeyError("rule_logits is required for --rule-embed-agg=logit-weighted")
        logits = np.asarray(rule_logits)
        if logits.ndim == 3 and logits.shape[1] == 1:
            logits = logits.squeeze(1)
        if logits.ndim != 2 or logits.shape[0] != rule_embs.shape[0] or logits.shape[1] != rule_embs.shape[1]:
            raise ValueError("rule_logits size mismatch vs rule_embeddings")
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        weights = weights / np.clip(weights.sum(axis=1, keepdims=True), 1e-8, None)
        mat = (weights[:, :, None] * rule_embs).sum(axis=1).astype(np.float32, copy=False)
    else:
        raise ValueError(f"Unknown rule embedding aggregation '{agg}'")

    return user_ids.astype(np.int64, copy=False), item_ids.astype(np.int64, copy=False), mat

def _load_rule_metadata_for_csv(path: Path) -> np.lib.npyio.NpzFile:
    metadata_path = path.with_name(f"{path.stem}_metadata.npz")
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Rule metadata file not found at '{metadata_path}'. "
            "ruleset-* aggregations for CSV exports require the scorer metadata sidecar."
        )
    metadata = np.load(metadata_path, allow_pickle=True)
    if "rule_feature_mask" not in metadata.files:
        raise KeyError(f"Rule metadata file is missing required array: rule_feature_mask")
    return metadata

def load_rule_embedding_lookup(
    path: Optional[Path],
    agg: str,
    rule_topn: int = 0,
    rule_include_symbols: bool = False,
    sep: str = '\t',
) -> Tuple[Optional[RuleEmbeddingLookup], List[str]]:
    if path is None:
        return None, []
    if not path.exists():
        raise FileNotFoundError(f"Rule output file not found at '{path}'.")
    if path.suffix.lower() == ".npz":
        user_ids, item_ids, mat = _load_rule_embeddings_npz(
            path,
            agg,
            rule_topn=rule_topn,
            rule_include_symbols=rule_include_symbols,
        )
        keys_df = pd.DataFrame({"user_id": user_ids, "item_id": item_ids})
        dup_mask = keys_df.duplicated(keep="first")
        if dup_mask.any():
            keys_df = keys_df.loc[~dup_mask].reset_index(drop=True)
            mat = mat[~dup_mask.to_numpy()]
        index = pd.MultiIndex.from_frame(keys_df, names=["user_id", "item_id"])
        col_names = [f"rule_emb_{i}" for i in range(mat.shape[1])]
        return RuleEmbeddingLookup(index=index, embeddings=mat), col_names
    df, cols = load_rule_embeddings(
        path,
        agg,
        sep,
        rule_topn=rule_topn,
        rule_include_symbols=rule_include_symbols,
    )
    if df is None:
        return None, []
    key_df = df[["user_id", "item_id"]]
    dup_mask = key_df.duplicated(keep="first")
    if dup_mask.any():
        df = df.loc[~dup_mask].reset_index(drop=True)
        key_df = df[["user_id", "item_id"]]
    index = pd.MultiIndex.from_frame(key_df, names=["user_id", "item_id"])
    mat = df[cols].to_numpy(dtype=np.float32)
    return RuleEmbeddingLookup(index=index, embeddings=mat), cols

def load_rule_embeddings(
    path: Optional[Path],
    agg: str,
    sep: str = '\t',
    rule_topn: int = 0,
    rule_include_symbols: bool = False,
) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """Load rule output CSV and return expanded per-interaction rule embedding columns."""
    if path is None:
        return None, []
    if not path.exists():
        raise FileNotFoundError(f"Rule output file not found at '{path}'.")
    if path.suffix.lower() == ".npz":
        user_ids, item_ids, mat = _load_rule_embeddings_npz(
            path,
            agg,
            rule_topn=rule_topn,
            rule_include_symbols=rule_include_symbols,
        )
        dim = mat.shape[1]
        col_names = [f"rule_emb_{i}" for i in range(dim)]
        rule_df = pd.DataFrame(mat, columns=col_names)
        rule_df.insert(0, "item_id", item_ids)
        rule_df.insert(0, "user_id", user_ids)
        return rule_df, col_names

    df = pd.read_csv(path, sep=sep)
    required = {"user_id", "item_id"}
    if agg not in {"rule-score", "rule-weight", "ruleset-mask", "ruleset-weighted", "ruleset-scored"}:
        required.add("rule_emb_json")
    if not required.issubset(df.columns):
        missing = required - set(df.columns)
        raise KeyError(f"Rule output file is missing required columns: {missing}")
    if agg == "logit-weighted" and "rule_logits_json" not in df.columns:
        raise KeyError("rule_logits_json is required for --rule-embed-agg=logit-weighted")

    vectors: List[Optional[np.ndarray]] = []
    dim = None
    if agg == "rule-score":
        if "rule_scores_json" not in df.columns:
            raise KeyError("rule_scores_json is required for --rule-embed-agg=rule-score")
        mat = np.asarray([json.loads(value) for value in df["rule_scores_json"]], dtype=np.float32)
        if mat.ndim != 2:
            raise ValueError(f"Unsupported rule_scores_json shape: {mat.shape}")
        if int(rule_topn) > 0:
            mat = mat * _compute_rule_topn_gate(mat, rule_topn)
        dim = mat.shape[1] if mat.size else 0
        col_names = [f"rule_emb_{i}" for i in range(dim)]
        rule_df = pd.concat([df[["user_id", "item_id"]].reset_index(drop=True), pd.DataFrame(mat, columns=col_names)], axis=1)
        return rule_df, col_names
    if agg == "rule-weight":
        if "rule_weights_json" not in df.columns:
            raise KeyError("rule_weights_json is required for --rule-embed-agg=rule-weight")
        mat = np.asarray([json.loads(value) for value in df["rule_weights_json"]], dtype=np.float32)
        if mat.ndim != 2:
            raise ValueError(f"Unsupported rule_weights_json shape: {mat.shape}")
        if int(rule_topn) > 0:
            if "rule_scores_json" not in df.columns:
                raise KeyError("rule_scores_json is required for --rule-topn with --rule-embed-agg=rule-weight")
            score_mat = np.asarray([json.loads(value) for value in df["rule_scores_json"]], dtype=np.float32)
            if score_mat.ndim != 2 or score_mat.shape != mat.shape:
                raise ValueError("rule_scores_json size mismatch vs rule_weights_json for --rule-topn")
            mat = mat * _compute_rule_topn_gate(score_mat, rule_topn)
        dim = mat.shape[1] if mat.size else 0
        col_names = [f"rule_emb_{i}" for i in range(dim)]
        rule_df = pd.concat([df[["user_id", "item_id"]].reset_index(drop=True), pd.DataFrame(mat, columns=col_names)], axis=1)
        return rule_df, col_names
    if agg in {"ruleset-mask", "ruleset-weighted", "ruleset-scored"}:
        metadata = _load_rule_metadata_for_csv(path)
        mask = np.asarray(metadata["rule_feature_mask"], dtype=np.float32)
        rule_symbols = np.asarray(metadata["rule_symbols"], dtype=object) if "rule_symbols" in metadata.files else None
        if mask.ndim != 2:
            raise ValueError(f"Unsupported rule_feature_mask shape: {mask.shape}")
        gate = None
        if int(rule_topn) > 0:
            if "rule_scores_json" not in df.columns:
                raise KeyError(f"rule_scores_json is required for --rule-topn with --rule-embed-agg={agg}")
            score_mat = np.asarray([json.loads(value) for value in df["rule_scores_json"]], dtype=np.float32)
            if score_mat.ndim != 2 or score_mat.shape[0] != len(df) or score_mat.shape[1] != mask.shape[0]:
                raise ValueError("rule_scores_json size mismatch vs rule_feature_mask for --rule-topn")
            gate = _compute_rule_topn_gate(score_mat, rule_topn)
        if agg == "ruleset-mask":
            if gate is None:
                rule_values = np.ones((len(df), mask.shape[0]), dtype=np.float32)
            else:
                rule_values = gate.astype(np.float32, copy=False)
        else:
            key = "rule_weights_json" if agg == "ruleset-weighted" else "rule_scores_json"
            if key not in df.columns:
                raise KeyError(f"{key} is required for --rule-embed-agg={agg}")
            rule_values = np.asarray([json.loads(value) for value in df[key]], dtype=np.float32)
            if rule_values.ndim != 2 or rule_values.shape[1] != mask.shape[0]:
                raise ValueError(f"{key} size mismatch vs rule_feature_mask")
            if gate is not None:
                rule_values = rule_values * gate
        mat = _build_ruleset_matrix(
            rule_values=rule_values,
            mask=mask,
            include_symbols=rule_include_symbols,
            rule_symbols=rule_symbols,
            rule_activity=gate,
        )
        col_names = [f"rule_emb_{i}" for i in range(mat.shape[1])]
        rule_df = pd.concat([df[["user_id", "item_id"]].reset_index(drop=True), pd.DataFrame(mat, columns=col_names)], axis=1)
        return rule_df, col_names

    logits_series = df["rule_logits_json"] if "rule_logits_json" in df.columns else [None] * len(df)

    for emb_json, logit_json in zip(df["rule_emb_json"], logits_series):
        if pd.isna(emb_json):
            vectors.append(None)
            continue
        emb = np.array(json.loads(emb_json), dtype=np.float32)
        if emb.ndim == 1:
            vec = emb
        elif emb.ndim == 2:
            if agg == "mean":
                vec = emb.mean(axis=0)
            elif agg == "flatten":
                vec = emb.reshape(-1)
            elif agg == "logit-weighted":
                logits = np.array(json.loads(logit_json), dtype=np.float32)
                if logits.ndim != 1 or logits.shape[0] != emb.shape[0]:
                    raise ValueError("rule_logits_json size mismatch vs rule_emb_json")
                weights = np.exp(logits - logits.max())
                weights = weights / weights.sum() if weights.sum() else np.full_like(weights, 1.0 / len(weights))
                vec = (weights[:, None] * emb).sum(axis=0)
            else:
                raise ValueError(f"Unknown rule embedding aggregation '{agg}'")
        else:
            raise ValueError(f"Unsupported rule_emb_json shape: {emb.shape}")

        if dim is None:
            dim = vec.shape[0]
        elif vec.shape[0] != dim:
            raise ValueError("Inconsistent rule embedding sizes; check export_rule_topk or data")

        vectors.append(vec)

    if dim is None:
        raise RuntimeError("No rule embeddings found in rule output file.")

    col_names = [f"rule_emb_{i}" for i in range(dim)]
    mat = np.zeros((len(df), dim), dtype=np.float32)
    for i, vec in enumerate(vectors):
        if vec is not None:
            mat[i] = vec

    rule_df = pd.DataFrame(mat, columns=col_names)
    rule_df.insert(0, "item_id", df["item_id"].to_numpy(dtype=np.int64))
    rule_df.insert(0, "user_id", df["user_id"].to_numpy(dtype=np.int64))
    return rule_df, col_names

def aggregate_rule_features_for_items(
    rule_df: Optional[pd.DataFrame],
    rule_cols: Sequence[str],
    item_ids: np.ndarray,
    reducers: Sequence[str],
) -> Tuple[np.ndarray, List[str]]:
    """Aggregate per-interaction rule vectors into dense item-level stacking features."""
    item_ids = np.asarray(item_ids, dtype=np.int64)
    rule_cols = list(rule_cols)
    if not rule_cols:
        return np.zeros((item_ids.shape[0], 0), dtype=np.float32), []

    out_parts: List[np.ndarray] = []
    out_cols: List[str] = []
    if rule_df is None or rule_df.empty:
        for reducer in reducers:
            out_parts.append(np.zeros((item_ids.shape[0], len(rule_cols)), dtype=np.float32))
            out_cols.extend([f"rule_{reducer}_{idx}" for idx in range(len(rule_cols))])
        return np.concatenate(out_parts, axis=1), out_cols

    grouped = rule_df.groupby("item_id", sort=False)[rule_cols]
    item_index = pd.Index(item_ids, name="item_id")
    for reducer in reducers:
        if reducer == "mean":
            agg_df = grouped.mean()
        elif reducer == "max":
            agg_df = grouped.max()
        elif reducer == "std":
            agg_df = grouped.std(ddof=0)
        else:
            raise ValueError(f"Unsupported stacking rule reducer '{reducer}'")
        aligned = agg_df.reindex(item_index).fillna(0.0)
        out_parts.append(aligned.to_numpy(dtype=np.float32))
        out_cols.extend([f"rule_{reducer}_{idx}" for idx in range(len(rule_cols))])

    return np.concatenate(out_parts, axis=1), out_cols


def _ruleset_logic_slots_enabled(args: argparse.Namespace) -> bool:
    """Whether per-rule logical slots are appended to ruleset vectors."""
    uses_ruleset = args.rule_embed_agg in {"ruleset-mask", "ruleset-weighted", "ruleset-scored"}
    return bool(uses_ruleset and bool(getattr(args, "rule_include_symbols", False)))

# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def log_loader_coverage(
    name: str,
    interactions_df: pd.DataFrame,
    dataset: Optional[Dataset],
) -> None:
    """Log how many unique users and items feed into a particular dataloader."""
    user_count = int(interactions_df["user_id"].nunique()) if not interactions_df.empty else 0
    item_count = len(dataset) if dataset is not None else 0
    log(f"{name} dataloader -> users: {user_count:,}, items: {item_count:,}")

# ---------------------------------------------------------------------------
# MLP Models
# ---------------------------------------------------------------------------

class AggregationMLP(nn.Module):
    """
    Pool user-item interactions by averaging embeddings produced from the raw
    score (and optional user features), then predict an item-level label.
    """

    def __init__(
        self,
        user_field_dims: Dict[str, int],
        embed_dims: Dict[str, int],
        hidden_dim: int = 64,
        score_embed_dim: int = 8,
        item_feat_dim: int = 0,
        item_feature_columns: Optional[Sequence[str]] = None,
        item_feature_dims: Optional[Dict[str, int]] = None,
        item_embed_dim: int = 16,
        num_classes: int = 10,
        use_attention: bool = False,
        chunk_size: Optional[int] = None,
        size_field: Optional[str] = None,
        use_size_attention: bool = False,
        use_size_scaling: bool = False,
        size_transform: str = "log1p",
        size_attention_weight: float = 1.0,
        size_scaling_weight: float = 1.0,
        rule_input_dim: int = 0,
    ) -> None:
        """Define the user-interaction encoder and item-level prediction heads."""
        super().__init__()

        # Embedding layers for optional user categorical features
        self.user_embeddings = nn.ModuleDict({
            field: nn.Embedding(num_embeddings=n_cat, embedding_dim=embed_dims[field])
            for field, n_cat in user_field_dims.items()
        })
        if score_embed_dim and score_embed_dim > 0:
            self.score_embed_dim = int(score_embed_dim)
            self.score_projector = nn.Sequential(
                nn.Linear(1, self.score_embed_dim),
                nn.ReLU(),
                nn.Linear(self.score_embed_dim, self.score_embed_dim),
            )
        else:
            self.score_embed_dim = 0
            self.score_projector = None

        #total_emb_dim = self.score_embed_dim + sum(embed_dims.values())

        # Rule Set Embedding
        self.rule_input_dim = max(0, int(rule_input_dim))
        total_emb_dim = self.score_embed_dim + sum(embed_dims.values()) + self.rule_input_dim


        # Per-interaction MLP (same structure as before)
        self.mlp_user = nn.Sequential(
            nn.Linear(total_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        if use_attention:
            self.attention_layer = nn.Linear(hidden_dim, 1)
        else:
            self.attention_layer = None

        # Item-level prediction head (same structure as before)
        self.item_feature_columns = list(item_feature_columns) if item_feature_columns is not None else []
        self.item_embeddings = None
        if item_feature_dims:
            self.item_embeddings = nn.ModuleDict({
                name: nn.Embedding(num_embeddings=item_feature_dims[name], embedding_dim=item_embed_dim)
                for name in self.item_feature_columns if name in item_feature_dims
            })
            raw_item_dim = item_embed_dim * len(self.item_embeddings)
            if raw_item_dim > 0:
                self.item_feature_encoder = nn.Sequential(
                    nn.Linear(raw_item_dim, max(32, raw_item_dim)),
                    nn.ReLU(),
                )
                effective_item_dim = max(32, raw_item_dim)
            else:
                self.item_feature_encoder = None
                effective_item_dim = 0
        elif item_feat_dim > 0:
            self.item_feature_encoder = nn.Sequential(
                nn.Linear(item_feat_dim, max(32, item_feat_dim)),
                nn.ReLU(),
            )
            effective_item_dim = max(32, item_feat_dim)
        else:
            self.item_feature_encoder = None
            effective_item_dim = 0

        self.mlp_item = nn.Sequential(
            nn.Linear(hidden_dim + effective_item_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

        

        self.hidden_dim = hidden_dim
        self.item_feat_dim = item_feat_dim
        self.num_classes = num_classes

        # Compatibility attributes (attention disabled, chunking still supported)
        self.use_attention = bool(use_attention)
        self.chunk_size = int(chunk_size) if chunk_size else 0
        self.size_field = size_field
        self.size_transform = size_transform
        self.use_size_attention = bool(size_field and use_size_attention)
        self.use_size_scaling = bool(size_field and use_size_scaling)
        self.size_attention_weight = float(size_attention_weight)
        self.size_scaling_weight = float(size_scaling_weight)



    def _prepare_pair_input(
        self,
        scores: torch.Tensor,
        user_feats: Optional[Dict[str, torch.Tensor]],
        rule_embs: Optional[torch.Tensor] = None,
        score_weights: Optional[torch.Tensor] = None,
        user_fi: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Concatenate raw scores with user embeddings when those features exist."""
        user_emb_parts: List[torch.Tensor] = []
        score_emb = None
        if self.score_projector is not None:
            score_emb = self.score_projector(scores)
            if score_weights is not None:
                # Gate projected score embedding with per-interaction FI scalar.
                score_emb = score_emb * score_weights
        if user_feats:
            for field, layer in self.user_embeddings.items():
                if field in user_feats:
                    emb = layer(user_feats[field])
                    if user_fi is not None and field in user_fi:
                        # Gate user embeddings with per-feature FI weights.
                        weight = user_fi[field].to(emb.dtype).unsqueeze(-1)
                        emb = emb * weight
                    user_emb_parts.append(emb)

        # if user_emb_parts:
        #     user_emb = torch.cat(user_emb_parts, dim=-1)
        #     return torch.cat([score_emb, user_emb], dim=-1)
        
        # return score_emb

        pair_parts: List[torch.Tensor] = []
        if score_emb is not None:
            pair_parts.append(score_emb)
        if rule_embs is not None and rule_embs.numel() > 0:
            pair_parts.append(rule_embs)
        if user_emb_parts:
            user_emb = torch.cat(user_emb_parts, dim=-1)
            pair_parts.append(user_emb)
        if not pair_parts:
            raise RuntimeError("No interaction features provided (scores, rules, or user features).")
        return torch.cat(pair_parts, dim=-1) if len(pair_parts) > 1 else pair_parts[0]


        

    def _extract_size_tensor(
        self,
        user_feats: Optional[Dict[str, torch.Tensor]],
        mask: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if not self.size_field or not user_feats or self.size_field not in user_feats:
            return None
        values = user_feats[self.size_field].to(dtype=torch.float32)
        if values.dim() > 2:
            values = values.squeeze(-1)
        values = values * mask.to(values.dtype)
        if self.size_transform == "log1p":
            values = torch.log1p(values.clamp_min(0))
        elif self.size_transform == "none":
            pass
        else:
            raise ValueError(f"Unsupported size_transform '{self.size_transform}'")
        return values

    def forward(
        self,
        scores: torch.Tensor,
        user_feats: Optional[Dict[str, torch.Tensor]],
        item_feats: torch.Tensor,
        mask: torch.Tensor,
        score_weights: Optional[torch.Tensor] = None,
        user_fi: Optional[Dict[str, torch.Tensor]] = None,
        item_feat_weights: Optional[torch.Tensor] = None,
        rule_embs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode per-interaction signals, pool across users, and emit logits."""
        if self.item_embeddings is not None and item_feats.numel() > 0:
            item_emb_parts: List[torch.Tensor] = []
            for idx, name in enumerate(self.item_feature_columns):
                if name not in self.item_embeddings:
                    continue
                emb = self.item_embeddings[name](item_feats[:, idx])
                if item_feat_weights is not None:
                    weight = item_feat_weights[:, idx].to(emb.dtype).unsqueeze(-1)
                    emb = emb * weight
                item_emb_parts.append(emb)
            item_feats_encoded = torch.cat(item_emb_parts, dim=-1) if item_emb_parts else item_feats
        else:
            if item_feat_weights is not None and item_feats.numel() > 0:
                # Gate item features with per-item FI weights.
                item_feats = item_feats * item_feat_weights
            item_feats_encoded = item_feats

        #pair_input = self._prepare_pair_input(scores, user_feats, score_weights, user_fi)

        pair_input = self._prepare_pair_input(scores, user_feats, rule_embs, score_weights, user_fi)


        interaction_embeddings = self.mlp_user(pair_input)

        mask_bool = mask.to(dtype=torch.bool)
        size_tensor = self._extract_size_tensor(user_feats, mask_bool)

        if self.use_attention:
            attn_logits = self.attention_layer(interaction_embeddings).squeeze(-1)

            if self.use_size_attention and size_tensor is not None:
                attn_logits = attn_logits + self.size_attention_weight * size_tensor
            attn_logits = attn_logits.masked_fill(~mask_bool, -1e9)
            attn_weights = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
            if self.use_size_scaling and size_tensor is not None:
                scale = torch.exp(self.size_scaling_weight * size_tensor).unsqueeze(-1)
                weighted_embeddings = interaction_embeddings * scale
            else:
                weighted_embeddings = interaction_embeddings
            pooled = (weighted_embeddings * attn_weights).sum(dim=1) # or MEAN
        else:
            mask_float = mask_bool.to(interaction_embeddings.dtype).unsqueeze(-1)
            if self.use_size_scaling and size_tensor is not None:
                scale = torch.exp(self.size_scaling_weight * size_tensor).unsqueeze(-1)
                interaction_embeddings = interaction_embeddings * scale
            summed = (interaction_embeddings * mask_float).sum(dim=1)
            counts = mask_float.sum(dim=1).clamp_min(1.0)
            pooled = summed / counts

        if self.item_feature_encoder is not None:
            encoded_feats = self.item_feature_encoder(item_feats_encoded)
            item_input = torch.cat([pooled, encoded_feats], dim=-1)
        else:
            item_input = pooled
        return self.mlp_item(item_input)


class BaseScoreMLP(nn.Module):
    """Base MLP used by both ensemble and stacked-generalization strategies."""

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], num_classes: int, dropout: float) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        prev_dim = input_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class MLPStacking(nn.Module):
    """Meta-MLP that consumes base-model class probabilities for true stacking."""

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], num_classes: int, dropout: float) -> None:
        super().__init__()
        self.meta_network = BaseScoreMLP(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            num_classes=num_classes,
            dropout=dropout,
        )
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.meta_network(x)


class DenseFeatureSubsetSelector:
    """Sklearn-compatible transformer that selects a fixed subset of dense columns."""

    def __init__(self, feature_subset: Sequence[int]) -> None:
        # Keep constructor parameters unmodified so sklearn.clone can recreate this estimator.
        self.feature_subset = feature_subset

    def fit(self, x: np.ndarray, y: Optional[np.ndarray] = None) -> "DenseFeatureSubsetSelector":
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        features = np.asarray(x, dtype=np.float32)
        if features.ndim != 2:
            raise ValueError("DenseFeatureSubsetSelector expects a 2D feature matrix.")
        subset = np.asarray(self.feature_subset, dtype=np.int64)
        return np.asarray(features[:, subset], dtype=np.float32)

    def get_params(self, deep: bool = True) -> Dict[str, Tuple[int, ...]]:
        return {"feature_subset": self.feature_subset}

    def set_params(self, **params: Sequence[int]) -> "DenseFeatureSubsetSelector":
        if "feature_subset" in params:
            self.feature_subset = params["feature_subset"]
        return self


class ItemInteractionDataset(Dataset):
    """Dataset that groups every item's interactions for batching."""
    def __init__(self, samples: List[Dict], user_fields: Sequence[str], item_feature_dim: int):
        """Store interaction tensors plus metadata for later collation."""
        self.samples = samples
        self.user_fields = list(user_fields)
        self.item_feature_dim = item_feature_dim
        self.label_ids = torch.tensor([sample["label_id"] for sample in samples], dtype=torch.long)

    def __len__(self) -> int:
        """Return number of items stored in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        """Return the raw sample dict for a single item."""
        return self.samples[idx]

    def collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Pad variable-length interaction lists inside a batch to dense tensors."""
        batch_size = len(batch)
        max_len = max(sample["scores"].size(0) for sample in batch)
        score_dim = batch[0]["scores"].size(1)
        scores = torch.zeros(batch_size, max_len, score_dim, dtype=torch.float32)

        # Feature Importance
        score_weights = None
        if batch[0].get("score_weights") is not None:
            # Allocate per-interaction FI score weights (same shape as scores).
            score_weights = torch.ones(batch_size, max_len, score_dim, dtype=torch.float32)
        
        # Rule Set Embeddings
        rule_embs = None
        if batch[0].get("rule_embs") is not None:
            rule_dim = batch[0]["rule_embs"].size(1)
            rule_embs = torch.zeros(batch_size, max_len, rule_dim, dtype=torch.float32)


        mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
        if self.user_fields:
            user_feats = {
                field: torch.zeros(batch_size, max_len, dtype=torch.long)
                for field in self.user_fields
            }
            user_fi = {
                # Default FI weights are 1.0 until populated per interaction.
                field: torch.ones(batch_size, max_len, dtype=torch.float32)
                for field in self.user_fields
            }
        else:
            user_feats = None
            user_fi = None

        for i, sample in enumerate(batch):
            length = sample["scores"].size(0)
            scores[i, :length] = sample["scores"]
            mask[i, :length] = True
            if score_weights is not None and sample.get("score_weights") is not None:
                # Copy per-interaction FI score weights into padded tensor.
                score_weights[i, :length] = sample["score_weights"]
            # User Features
            if user_feats is not None and sample["user_features"] is not None:
                for field in self.user_fields:
                    user_feats[field][i, :length] = sample["user_features"][field]
                    if user_fi is not None and sample.get("user_fi") is not None:
                        # Copy per-feature FI weights per interaction.
                        user_fi[field][i, :length] = sample["user_fi"][field]
            # Rule Set Embeddings
            if rule_embs is not None and sample.get("rule_embs") is not None:
                rule_embs[i, :length] = sample["rule_embs"]

            
        if self.item_feature_dim > 0:
            item_feats = torch.stack([sample["item_feats"] for sample in batch], dim=0)
            if batch[0].get("item_feat_weights") is not None:
                # Per-item FI weights for item features.
                item_feat_weights = torch.stack([sample["item_feat_weights"] for sample in batch], dim=0)
            else:
                item_feat_weights = None
        else:
            item_feats = torch.zeros(batch_size, 0, dtype=torch.float32)
            item_feat_weights = None

        labels = torch.tensor([sample["label_id"] for sample in batch], dtype=torch.long)
        coarse = torch.tensor([sample["coarse_label"] for sample in batch], dtype=torch.long)
        fine = torch.tensor([sample["ad_fine_label"] for sample in batch], dtype=torch.long)
        item_ids = torch.tensor([sample["item_id"] for sample in batch], dtype=torch.long)
        #import pdb; pdb.set_trace()
        return {
            "scores": scores,
            "user_feats": user_feats,
            "user_fi": user_fi,
            "score_weights": score_weights,
            "item_feats": item_feats,
            "item_feat_weights": item_feat_weights,
            "mask": mask,
            "labels": labels,
            "coarse_label": coarse,
            "ad_fine_label": fine,
            "item_id": item_ids,
            "rule_embs": rule_embs,
        }


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device, move_labels: bool = True) -> Dict[str, torch.Tensor]:
    """Transfer every tensor in a dataloader batch to the desired device."""
    scores = batch["scores"].to(device)
    mask = batch["mask"].to(device)
    user_feats = None
    if batch["user_feats"] is not None:
        user_feats = {field: tensor.to(device) for field, tensor in batch["user_feats"].items()}
    user_fi = None
    if batch.get("user_fi") is not None:
        user_fi = {field: tensor.to(device) for field, tensor in batch["user_fi"].items()}
    score_weights = batch.get("score_weights")
    if score_weights is not None:
        score_weights = score_weights.to(device)
    item_feats = batch["item_feats"].to(device) if batch["item_feats"].numel() else batch["item_feats"].to(device)
    item_feat_weights = batch.get("item_feat_weights")
    if item_feat_weights is not None:
        item_feat_weights = item_feat_weights.to(device)
    
    rule_embs = batch.get("rule_embs")
    if rule_embs is not None:
        rule_embs = rule_embs.to(device)

    labels = batch["labels"].to(device) if move_labels else None
    return {
        "scores": scores,
        "user_feats": user_feats,
        "user_fi": user_fi,
        "score_weights": score_weights,
        "item_feats": item_feats,
        "item_feat_weights": item_feat_weights,
        "mask": mask,
        "labels": labels,
        "rule_embs": rule_embs,

    }


def build_item_interaction_dataset(
    interactions_df: pd.DataFrame,
    label_table: pd.DataFrame,
    user_fields: Sequence[str],
    item_feature_dim: int,
    item_feature_lookup: Optional[pd.DataFrame] = None,
    item_feature_columns: Optional[Sequence[str]] = None,
    score_weight_col: Optional[str] = None,
    user_fi_cols: Optional[Dict[str, str]] = None,
    item_feat_weight_lookup: Optional[pd.DataFrame] = None,
    item_feat_weight_columns: Optional[Sequence[str]] = None,
    item_feat_is_categorical: bool = False,
    rule_embedding_cols: Optional[Sequence[str]] = None,
    rule_embedding_lookup: Optional[RuleEmbeddingLookup] = None,
) -> Optional[ItemInteractionDataset]:
    """Convert raw interaction tables into ItemInteractionDataset instances."""
    label_lookup = label_table.set_index("item_id")
    if item_feature_lookup is not None:
        feature_df = item_feature_lookup.set_index("item_id")
        feature_cols = list(item_feature_columns) if item_feature_columns is not None else [
            col for col in feature_df.columns if col != "item_id"
        ]
    else:
        feature_df = None
        feature_cols = []
    if item_feat_weight_lookup is not None:
        weight_df = item_feat_weight_lookup.set_index("item_id")
        weight_cols = list(item_feat_weight_columns) if item_feat_weight_columns is not None else [
            col for col in weight_df.columns if col != "item_id"
        ]
    else:
        weight_df = None
        weight_cols = []
    samples: List[Dict] = []
    grouped = interactions_df.groupby("item_id", sort=True)
    total_groups = getattr(grouped, "ngroups", None)
    if rule_embedding_lookup is not None:
        if total_groups is not None:
            log(f"[attention][rules] Resolving rule embeddings for {total_groups} items")
        else:
            log("[attention][rules] Resolving rule embeddings")
    for idx_group, (item_id, group) in enumerate(grouped, start=1):
        if item_id not in label_lookup.index:
            continue
        row = label_lookup.loc[item_id]
        scores = torch.tensor(group["score"].to_numpy(dtype=np.float32)).unsqueeze(-1)
        if scores.size(0) == 0:
            continue
        if score_weight_col is not None and score_weight_col in group.columns:
            # Per-interaction FI scalar used to gate scores.
            score_weights = torch.tensor(group[score_weight_col].to_numpy(dtype=np.float32)).unsqueeze(-1)
        else:
            score_weights = None
        if user_fields:
            user_feats = {
                field: torch.tensor(group[field].to_numpy(dtype=np.int64))
                for field in user_fields
            }
            if user_fi_cols:
                user_fi = {}
                for field in user_fields:
                    fi_col = user_fi_cols.get(field)
                    if fi_col and fi_col in group.columns:
                        # Per-feature FI used to gate user embeddings.
                        user_fi[field] = torch.tensor(group[fi_col].to_numpy(dtype=np.float32))
                    else:
                        # Default neutral weight when FI is missing.
                        user_fi[field] = torch.ones(len(group), dtype=torch.float32)
            else:
                user_fi = None
        else:
            user_feats = None
            user_fi = None
        if feature_df is not None and item_id in feature_df.index:
            dtype = np.int64 if item_feat_is_categorical else np.float32
            feature_values = feature_df.loc[item_id, feature_cols].to_numpy(dtype=dtype)
            item_feats = torch.from_numpy(np.asarray(feature_values, dtype=dtype))
        elif item_feature_dim > 0:
            item_feats = torch.zeros(item_feature_dim, dtype=torch.long if item_feat_is_categorical else torch.float32)
        else:
            item_feats = torch.zeros(0, dtype=torch.float32)
        if weight_df is not None and item_id in weight_df.index:
            # Per-item FI weights aligned to item feature columns.
            weight_values = weight_df.loc[item_id, weight_cols].to_numpy(dtype=np.float32)
            item_feat_weights = torch.from_numpy(np.asarray(weight_values, dtype=np.float32))
        elif weight_cols:
            # Neutral weights when expected FI is missing.
            item_feat_weights = torch.ones(len(weight_cols), dtype=torch.float32)
        else:
            item_feat_weights = None

        rule_embs = None
        if rule_embedding_lookup is not None:
            keys = pd.MultiIndex.from_frame(group[["user_id", "item_id"]])
            idx = rule_embedding_lookup.index.get_indexer(keys)
            emb_dim = rule_embedding_lookup.embeddings.shape[1]
            rule_values = np.zeros((len(idx), emb_dim), dtype=np.float32)
            valid = idx >= 0
            if valid.any():
                rule_values[valid] = rule_embedding_lookup.embeddings[idx[valid]]
            rule_embs = torch.from_numpy(rule_values)
            if idx_group % 5000 == 0:
                msg_total = f"/{total_groups}" if total_groups is not None else ""
                log(f"[attention][rules] Resolved {idx_group}{msg_total} items")
        elif rule_embedding_cols:
            rule_values = group[list(rule_embedding_cols)].to_numpy(dtype=np.float32)
            rule_embs = torch.from_numpy(rule_values)

        samples.append({
            "item_id": int(item_id),
            "label_id": int(row["label_id"]),
            "coarse_label": int(row["coarse_label"]),
            "ad_fine_label": int(row["ad_fine_label"]),
            "scores": scores,
            "score_weights": score_weights,
            "user_features": user_feats,
            "user_fi": user_fi,
            "item_feats": item_feats,
            "item_feat_weights": item_feat_weights,
            "rule_embs": rule_embs,

        })
    if not samples:
        return None
    return ItemInteractionDataset(samples, user_fields=user_fields, item_feature_dim=item_feature_dim)


def collect_user_ids(*frames: Optional[pd.DataFrame]) -> List[int]:
    """Return a sorted list of distinct user ids observed across provided frames."""
    users: set[int] = set()
    for frame in frames:
        if frame is not None and not frame.empty:
            users.update(int(uid) for uid in frame["user_id"].unique())
    if not users:
        raise RuntimeError("No users found in provided score tables.")
    return sorted(users)

def build_score_vectors(
    interactions_df: pd.DataFrame,
    label_table: pd.DataFrame,
    user_ids: Sequence[int],
    min_users: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pivot user scores into a dense per-item vector aligned to a fixed user ordering."""
    if not user_ids:
        raise RuntimeError("User id list is empty; cannot build stacking features.")
    label_lookup = label_table.set_index("item_id")
    user_index = {uid: idx for idx, uid in enumerate(user_ids)}

    features: List[np.ndarray] = []
    labels: List[int] = []
    coarse_labels: List[int] = []
    fine_labels: List[int] = []
    item_ids: List[int] = []

    for item_id, group in interactions_df.groupby("item_id", sort=True):
        if item_id not in label_lookup.index:
            continue
        user_scores = group.groupby("user_id")["score"].mean()
        if user_scores.index.size < min_users:
            continue
        vec = np.zeros(len(user_ids), dtype=np.float32)
        for uid, val in user_scores.items():
            idx = user_index.get(int(uid))
            if idx is not None:
                vec[idx] = float(val)
        lbl_row = label_lookup.loc[item_id]
        features.append(vec)
        labels.append(int(lbl_row["label_id"]))
        coarse_labels.append(int(lbl_row["coarse_label"]))
        fine_labels.append(int(lbl_row["ad_fine_label"]))
        item_ids.append(int(item_id))

    if not features:
        return (
            np.empty((0, len(user_ids)), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )

    return (
        np.stack(features, axis=0),
        np.asarray(labels, dtype=np.int64),
        np.asarray(coarse_labels, dtype=np.int64),
        np.asarray(fine_labels, dtype=np.int64),
        np.asarray(item_ids, dtype=np.int64),
    )


def build_dataloader(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
) -> DataLoader:
    """Wrap numpy feature/label arrays into a shuffled torch DataLoader."""
    dataset = TensorDataset(
        torch.from_numpy(features.astype(np.float32)),
        torch.from_numpy(labels.astype(np.int64)),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)


def evaluate_split(
    model: nn.Module,
    criterion: nn.Module,
    features: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Run inference on a numpy split and compute metrics/confusion/probabilities."""
    if features.size == 0:
        empty_metrics = {"accuracy": 0.0, "macro_f1": 0.0}
        empty_confusion = np.zeros((model.num_classes, model.num_classes), dtype=np.int64)
        return empty_metrics, empty_confusion, np.empty((0, model.num_classes), dtype=np.float32)

    model.eval()
    with torch.no_grad():
        inputs = torch.from_numpy(features.astype(np.float32)).to(device)
        targets = torch.from_numpy(labels.astype(np.int64)).to(device)
        logits = model(inputs)
        _ = criterion(logits, targets)  # keep for consistency
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        regression_predictions = expected_labels_from_probs(probs)
        classification_predictions = probs.argmax(axis=1).astype(np.int64) + 1
    #import pdb; pdb.set_trace()
    metrics, confusion = evaluate_predictions(
        labels + 1,
        regression_predictions,
        y_pred_prob_auc=probs,
        num_class=model.num_classes,
        y_pred_classification=classification_predictions,
    )
    return metrics, confusion, probs

def predict_dense_probabilities(
    model: nn.Module,
    features: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Run batched dense inference and return class probabilities."""
    if features.size == 0:
        return np.empty((0, model.num_classes), dtype=np.float32)

    model.eval()
    all_probs: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            end = min(start + batch_size, features.shape[0])
            batch = torch.from_numpy(features[start:end].astype(np.float32)).to(device)
            logits = model(batch)
            all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(all_probs, axis=0)

def evaluate_probability_matrix(
    labels: np.ndarray,
    probs: np.ndarray,
    num_classes: int,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Compute metrics from a precomputed probability matrix in the native class space."""
    if probs.size == 0:
        empty_metrics = {"accuracy": 0.0, "macro_f1": 0.0}
        empty_confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
        return empty_metrics, empty_confusion

    regression_predictions = expected_labels_from_probs(probs)
    classification_predictions = probs.argmax(axis=1).astype(np.int64) + 1
    metrics, confusion = evaluate_predictions(
        labels + 1,
        regression_predictions,
        y_pred_prob_auc=probs,
        num_class=num_classes,
        y_pred_classification=classification_predictions,
    )
    return metrics, confusion


def expected_labels_from_probs(probs: np.ndarray) -> np.ndarray:
    """Convert class probabilities to one-based expected label values."""
    probs_arr = np.asarray(probs, dtype=np.float32)
    if probs_arr.size == 0:
        return np.empty((0,), dtype=np.float32)
    class_values = np.arange(1, probs_arr.shape[1] + 1, dtype=np.float32)
    return probs_arr @ class_values


def compute_soft_ordinal_mse_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Differentiable ordinal MSE between expected one-based labels and targets."""
    probs = torch.softmax(logits, dim=-1)
    class_values = torch.arange(
        1,
        num_classes + 1,
        device=logits.device,
        dtype=probs.dtype,
    )
    expected_labels = (probs * class_values).sum(dim=-1)
    target_labels = labels.to(dtype=probs.dtype) + 1.0
    return nn.functional.mse_loss(expected_labels, target_labels)


def map_labels_10_to_4(labels: np.ndarray) -> np.ndarray:
    """Vectorized 10->4 mapping for one-based labels using _remap_fine_label."""
    labels_arr = np.asarray(labels, dtype=np.int64)
    if labels_arr.size == 0:
        return np.empty((0,), dtype=np.int64)
    if np.any((labels_arr < 1) | (labels_arr > 10)):
        bad = labels_arr[(labels_arr < 1) | (labels_arr > 10)][0]
        raise ValueError(f"Fine labels must lie in [1, 10]; found {int(bad)}.")

    # Keep one scalar source of truth for 10->4 remapping.
    mapped = [
        _remap_fine_label(int(lbl))
        for lbl in labels_arr.tolist()
    ]
    if any(val is None for val in mapped):
        raise ValueError("Encountered labels that could not be remapped from 10-class to 4-class.")
    return np.asarray(mapped, dtype=np.int64)


def map_probs_10_to_4(probs: np.ndarray) -> np.ndarray:
    """Aggregate 10-class probabilities into 4 coarse bins for mapped evaluation."""
    probs_arr = np.asarray(probs, dtype=np.float32)
    if probs_arr.size == 0:
        return np.empty((0, 4), dtype=np.float32)
    if probs_arr.ndim != 2 or probs_arr.shape[1] != 10:
        raise ValueError(
            "Mapped 4-class evaluation expects probability matrices with shape (N, 10)."
        )

    coarse_probs = np.zeros((probs_arr.shape[0], 4), dtype=np.float32)
    coarse_probs[:, 0] = probs_arr[:, 0:3].sum(axis=1)   # 1,2,3 -> coarse class 1
    coarse_probs[:, 1] = probs_arr[:, 3:5].sum(axis=1)   # 4,5   -> coarse class 2
    coarse_probs[:, 2] = probs_arr[:, 5:7].sum(axis=1)   # 6,7   -> coarse class 3
    coarse_probs[:, 3] = probs_arr[:, 7:10].sum(axis=1)  # 8,9,10-> coarse class 4
    return coarse_probs


def evaluate_dual_view_from_probs(
    labels_zero_based: np.ndarray,
    probs: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray, Dict[str, float], np.ndarray]:
    """Evaluate native 10-class metrics and mapped 4-class metrics from one model output.

    The model is trained in 10 classes. The 4-class view is computed only for
    evaluation/debugging by mapping ground truth and aggregating fine-class
    probabilities before choosing a mapped prediction.
    """
    metrics_10, confusion_10 = evaluate_probability_matrix(labels_zero_based, probs, num_classes=10)

    if probs.size == 0:
        empty_metrics = {"accuracy": 0.0, "macro_f1": 0.0}
        empty_confusion = np.zeros((4, 4), dtype=np.int64)
        return metrics_10, confusion_10, empty_metrics, empty_confusion

    labels_10 = np.asarray(labels_zero_based, dtype=np.int64) + 1
    labels_4 = map_labels_10_to_4(labels_10)
    probs_4 = map_probs_10_to_4(probs)
    regression_preds_4 = expected_labels_from_probs(probs_4)
    classification_preds_4 = probs_4.argmax(axis=1).astype(np.int64) + 1
    metrics_4, confusion_4 = evaluate_predictions(
        labels_4,
        regression_preds_4,
        y_pred_prob_auc=probs_4,
        num_class=4,
        y_pred_classification=classification_preds_4,
    )
    return metrics_10, confusion_10, metrics_4, confusion_4


def compute_cross_entropy_from_probs(labels: np.ndarray, probs: np.ndarray) -> float:
    """Compute mean cross-entropy from probabilities and zero-indexed labels."""
    if probs.size == 0 or labels.size == 0:
        return float("nan")
    indices = np.arange(labels.shape[0], dtype=np.int64)
    clipped = np.clip(probs[indices, labels], 1e-12, 1.0)
    return float((-np.log(clipped)).mean())


def select_monitor_value(
    args: argparse.Namespace,
    val_metrics_primary: Dict[str, float],
    val_ce_primary: float,
    val_metrics_mapped4: Optional[Dict[str, float]] = None,
    val_ce_mapped4: Optional[float] = None,
) -> Tuple[float, str]:
    """Select early-stopping monitor from primary or mapped-4 validation view."""
    monitor_view = getattr(args, "fine_monitor_view", "primary")
    use_mapped = bool(
        getattr(args, "use_fine_labels", False)
        and monitor_view == "mapped4"
        and val_metrics_mapped4 is not None
    )

    metric_source = val_metrics_mapped4 if use_mapped else val_metrics_primary
    ce_source = val_ce_mapped4 if use_mapped else val_ce_primary

    metric_name = args.monitor_metric
    if metric_name in ["MSE", "MAE"]:
        monitor = -metric_source.get(metric_name, 0.0)
    elif metric_name == "log_loss":
        monitor = -ce_source if ce_source is not None else -val_ce_primary
    elif metric_name == "F1score_minus_MSE":
        alpha = float(getattr(args, "combined_monitor_alpha", 0.1))
        monitor = metric_source.get("F1score", 0.0) - alpha * metric_source.get("MSE", 0.0)
    else:
        monitor = metric_source.get(metric_name, 0.0)

    source_name = "mapped4" if use_mapped else "primary"
    return float(monitor), source_name


def compute_dense_class_weights(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Build inverse-frequency class weights with safe handling for empty classes."""
    class_counts = np.bincount(labels, minlength=num_classes)
    class_weights = np.ones(num_classes, dtype=np.float32)
    positive_mask = class_counts > 0
    class_weights[positive_mask] = class_counts[positive_mask].sum() / (
        len(class_counts[positive_mask]) * class_counts[positive_mask]
    )
    return class_weights


def select_feature_subset(input_dim: int, subset_ratio: float, rng: np.random.Generator) -> np.ndarray:
    """Sample a deterministic subset of dense user-feature columns for one base model."""
    subset_size = max(1, min(input_dim, int(round(input_dim * subset_ratio))))
    if subset_size >= input_dim:
        return np.arange(input_dim, dtype=np.int64)
    return np.sort(rng.choice(input_dim, size=subset_size, replace=False)).astype(np.int64)


def build_feature_subsets(
    input_dim: int,
    num_base_models: int,
    subset_ratio: float,
    seed: int,
) -> List[np.ndarray]:
    """Create one feature subset per base model, preferring diversity when possible."""
    rng = np.random.default_rng(seed)
    subsets: List[np.ndarray] = []
    seen: set[Tuple[int, ...]] = set()
    for _ in range(num_base_models):
        subset = select_feature_subset(input_dim, subset_ratio, rng)
        signature = tuple(int(idx) for idx in subset.tolist())
        attempts = 0
        while signature in seen and subset.size < input_dim and attempts < 8:
            subset = select_feature_subset(input_dim, subset_ratio, rng)
            signature = tuple(int(idx) for idx in subset.tolist())
            attempts += 1
        seen.add(signature)
        subsets.append(subset)
    return subsets


def slice_dense_features(features: np.ndarray, feature_subset: np.ndarray) -> np.ndarray:
    """Select one base model's feature subspace from the full dense matrix."""
    if features.size == 0:
        return np.empty((features.shape[0], len(feature_subset)), dtype=np.float32)
    return np.asarray(features[:, feature_subset], dtype=np.float32)


def build_stacking_folds(labels: np.ndarray, n_splits: int, seed: int) -> List[np.ndarray]:
    """Create item-level stratified folds for out-of-fold meta-feature generation."""
    if n_splits < 2:
        raise ValueError("stacked_oof requires at least 2 folds.")
    if labels.size < n_splits:
        raise ValueError("stacked_oof fold count cannot exceed the number of training items.")

    rng = np.random.default_rng(seed)
    folds: List[List[int]] = [[] for _ in range(n_splits)]
    for label_id in np.unique(labels):
        label_indices = np.flatnonzero(labels == label_id)
        rng.shuffle(label_indices)
        for offset, idx in enumerate(label_indices.tolist()):
            folds[offset % n_splits].append(int(idx))
    return [np.asarray(sorted(fold), dtype=np.int64) for fold in folds]


def build_meta_features(prob_blocks: Sequence[np.ndarray]) -> np.ndarray:
    """Concatenate per-base probability blocks into one meta-feature matrix."""
    if not prob_blocks:
        raise RuntimeError("No base-model probability blocks were produced.")
    return np.concatenate(prob_blocks, axis=1).astype(np.float32, copy=False)


def align_probability_columns(
    probs: np.ndarray,
    classes: Sequence[int],
    num_classes: int,
) -> np.ndarray:
    """Expand sklearn probability outputs to the full zero-indexed class space."""
    probabilities = np.asarray(probs, dtype=np.float32)
    class_ids = np.asarray(classes, dtype=np.int64)
    if probabilities.ndim != 2:
        raise ValueError("Probability matrix must be 2D.")
    if probabilities.shape[1] != class_ids.size:
        raise ValueError("Probability columns do not match reported class ids.")

    aligned = np.zeros((probabilities.shape[0], num_classes), dtype=np.float32)
    for col_idx, class_id in enumerate(class_ids.tolist()):
        if class_id < 0 or class_id >= num_classes:
            raise ValueError(f"Encountered out-of-range class id {class_id} for {num_classes} classes.")
        aligned[:, class_id] = probabilities[:, col_idx]
    return aligned


def require_mlxtend_stacking_dependencies() -> Tuple[object, object, object, object]:
    """Import mlxtend/sklearn stacking dependencies lazily so PyTorch paths stay unaffected."""
    try:
        from mlxtend.classifier import StackingCVClassifier
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise ImportError(
            "The 'mlxtend_stacked_oof' strategy requires 'mlxtend' and 'scikit-learn'. "
            "Install them in the active environment before using this path."
        ) from exc
    return StackingCVClassifier, MLPClassifier, Pipeline, StandardScaler


def require_tabm_stacking_dependencies() -> Tuple[object, object]:
    """Import TabM and numerical embedding deps lazily for the TabM strategy."""
    try:
        from tabm import TabM
        import rtdl_num_embeddings
    except ImportError as exc:
        raise ImportError(
            "The 'tabm' stacking strategy requires the 'tabm' and 'rtdl_num_embeddings' packages. "
            "Install it in the active environment before using this path."
        ) from exc
    return TabM, rtdl_num_embeddings


def build_prediction_table(
    item_ids: np.ndarray,
    coarse_labels: np.ndarray,
    fine_labels: np.ndarray,
    probs: np.ndarray,
    use_fine_labels: bool,
) -> pd.DataFrame:
    """Build item-level predictions for coarse mode or fine mode (+mapped coarse view)."""
    pred_df = pd.DataFrame({
        "item_id": item_ids,
        "true_label_fine": np.asarray(fine_labels, dtype=np.int64),
        "true_label_coarse": np.asarray(coarse_labels, dtype=np.int64),
        "pred_confidence": probs.max(axis=1),
    })

    if use_fine_labels:
        pred_labels_10 = probs.argmax(axis=1) + 1
        true_labels_10 = np.asarray(fine_labels, dtype=np.int64)
        true_labels_4 = map_labels_10_to_4(true_labels_10)
        pred_labels_4 = map_labels_10_to_4(pred_labels_10)
        coarse_probs = map_probs_10_to_4(probs)
        pred_df["true_label_10"] = true_labels_10
        pred_df["pred_label_10"] = pred_labels_10
        pred_df["true_label_4_mapped"] = true_labels_4
        pred_df["pred_label_4_mapped"] = pred_labels_4
        pred_df["true_label"] = true_labels_10
        pred_df["pred_label"] = pred_labels_10
        for cls in range(probs.shape[1]):
            pred_df[f"prob_class_{cls + 1}"] = probs[:, cls]
        for cls in range(coarse_probs.shape[1]):
            pred_df[f"prob_class4_{cls + 1}"] = coarse_probs[:, cls]
    else:
        pred_labels_4 = probs.argmax(axis=1) + 1
        # Coarse mode should use direct coarse labels for all datasets.
        true_labels_4 = np.asarray(coarse_labels, dtype=np.int64)
        pred_df["true_label_4"] = true_labels_4
        pred_df["pred_label_4"] = pred_labels_4
        pred_df["true_label"] = true_labels_4
        pred_df["pred_label"] = pred_labels_4
        for cls in range(probs.shape[1]):
            pred_df[f"prob_class_{cls + 1}"] = probs[:, cls]

    return pred_df


def format_label_distribution(labels: np.ndarray, num_classes: int) -> str:
    """Format one split's ground-truth label counts with one-based class ids."""
    counts = np.bincount(labels, minlength=num_classes)
    return ", ".join(f"class {idx + 1}: {cnt}" for idx, cnt in enumerate(counts.tolist()))


def print_split_evaluation_summary(
    title: str,
    split_name: str,
    primary_label_name: str,
    metrics_primary: Dict[str, float],
    confusion_primary: np.ndarray,
    label_distribution: Optional[str] = None,
    metrics_4: Optional[Dict[str, float]] = None,
    confusion_4: Optional[np.ndarray] = None,
) -> None:
    """Print final evaluation for one split using the existing test-style metrics."""
    split_display = split_name.capitalize()
    log(f"=== {title}: {split_display} split ===")
    log(f"[{primary_label_name} evaluation]")
    log(f"{split_display} MSE: {metrics_primary.get('MSE', float('nan')):.4f}")
    log(f"{split_display} MAE: {metrics_primary.get('MAE', float('nan')):.4f}")
    log(f"{split_display} macro-F1: {metrics_primary.get('F1score', float('nan')):.4f}")
    log(f"{split_display} accuracy: {metrics_primary.get('ACC', float('nan')):.4f}")
    log(f"{split_display} recall: {metrics_primary.get('Recall', float('nan')):.4f}")
    log(f"{split_display} precision: {metrics_primary.get('Precision', float('nan')):.4f}")
    log(f"{split_display} macro-AUC: {metrics_primary.get('AUCmacro', float('nan')):.4f}")
    if label_distribution is not None:
        log(f"{split_display} label distribution (ground truth): {label_distribution}")
    total = confusion_primary.sum()
    overall_acc = np.trace(confusion_primary) / total if total else float("nan")
    log(f"Overall {split_name} accuracy (from confusion): {overall_acc:.4f}")
    log(f"Confusion matrix ({primary_label_name}, {split_name} split):")
    log(str(confusion_primary))

    if metrics_4 is not None and confusion_4 is not None:
        log("[4-class mapped evaluation]")
        log(f"{split_display} MSE (mapped): {metrics_4.get('MSE', float('nan')):.4f}")
        log(f"{split_display} MAE (mapped): {metrics_4.get('MAE', float('nan')):.4f}")
        log(f"{split_display} macro-F1 (mapped): {metrics_4.get('F1score', float('nan')):.4f}")
        log(f"{split_display} accuracy (mapped): {metrics_4.get('ACC', float('nan')):.4f}")
        log(f"{split_display} recall (mapped): {metrics_4.get('Recall', float('nan')):.4f}")
        log(f"{split_display} precision (mapped): {metrics_4.get('Precision', float('nan')):.4f}")
        log(f"{split_display} macro-AUC (mapped): {metrics_4.get('AUCmacro', float('nan')):.4f}")
        total_4 = confusion_4.sum()
        overall_acc_4 = np.trace(confusion_4) / total_4 if total_4 else float("nan")
        log(f"Overall {split_name} accuracy (mapped confusion): {overall_acc_4:.4f}")
        log(f"Confusion matrix (4-class mapped, {split_name} split):")
        log(str(confusion_4))


def _json_safe_metric_value(value: Any) -> Optional[float]:
    """Convert numeric metric values to finite floats suitable for JSON."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric) or math.isinf(numeric):
        return None
    return numeric


def _json_safe_metrics(metrics: Optional[Dict[str, Any]]) -> Optional[Dict[str, Optional[float]]]:
    """Convert metrics dict to JSON-safe finite numbers."""
    if metrics is None:
        return None
    return {str(key): _json_safe_metric_value(value) for key, value in metrics.items()}


def build_split_metrics_record(
    split_name: str,
    primary_label_name: str,
    label_distribution: str,
    metrics_primary: Dict[str, Any],
    confusion_primary: np.ndarray,
    metrics_4: Optional[Dict[str, Any]] = None,
    confusion_4: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Build one split-level metrics artifact record."""
    primary_total = float(confusion_primary.sum())
    primary_overall_acc = (
        float(np.trace(confusion_primary) / primary_total) if primary_total > 0 else None
    )
    record: Dict[str, Any] = {
        "split": split_name,
        "status": "ok",
        "primary_label_name": primary_label_name,
        "label_distribution": label_distribution,
        "metrics_primary": _json_safe_metrics(metrics_primary),
        "confusion_primary": confusion_primary.tolist(),
        "overall_accuracy_primary": primary_overall_acc,
    }
    if metrics_4 is not None and confusion_4 is not None:
        mapped_total = float(confusion_4.sum())
        mapped_overall_acc = float(np.trace(confusion_4) / mapped_total) if mapped_total > 0 else None
        record["metrics_mapped4"] = _json_safe_metrics(metrics_4)
        record["confusion_mapped4"] = confusion_4.tolist()
        record["overall_accuracy_mapped4"] = mapped_overall_acc
    return record


def resolve_metrics_output_path(args: argparse.Namespace) -> Path:
    """Resolve the metrics artifact path; defaults to sibling of --log-file."""
    metrics_path = getattr(args, "metrics_file", None)
    if metrics_path is not None:
        return Path(metrics_path)

    log_path = getattr(args, "log_file", None)
    if log_path is None:
        return Path("logs/item_voting_mlp_metrics.json")

    log_path = Path(log_path)
    if log_path.suffix:
        return log_path.with_name(f"{log_path.stem}_metrics.json")
    return log_path.parent / f"{log_path.name}_metrics.json"


def save_metrics_artifact(args: argparse.Namespace, payload: Dict[str, Any]) -> None:
    """Persist structured evaluation results to a dedicated JSON artifact."""
    metrics_path = resolve_metrics_output_path(args)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    log(f"Saved evaluation metrics artifact to {metrics_path}")


# ---------------------------------------------------------------------------
# Stacking model training (dense user-score vectors)
# ---------------------------------------------------------------------------

def train_dense_classifier(
    args: argparse.Namespace,
    model: nn.Module,
    device: torch.device,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    stage_name: str,
) -> Dict[str, float]:
    """Fit any dense classifier used in the stacking pipeline."""
    class_weights = compute_dense_class_weights(train_labels, model.num_classes)
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_loader = build_dataloader(train_features, train_labels, args.batch_size)

    best_state = copy.deepcopy(model.state_dict())
    best_metric = -float("inf")
    best_epoch = -1
    patience_left = args.early_stop
    last_val_metrics: Dict[str, float] = {"F1score": float("nan"), "ACC": float("nan")}

    epoch_bar = tqdm(range(1, args.epochs + 1), desc=f"[{stage_name}] epochs", leave=False, dynamic_ncols=True)
    for epoch in epoch_bar:
        model.train()
        epoch_loss = 0.0
        epoch_ce_loss = 0.0
        epoch_ord_mse_loss = 0.0
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()
            logits = model(batch_features)
            ce_loss = criterion(logits, batch_labels)
            if args.mse_loss_weight > 0.0:
                ord_mse_loss = compute_soft_ordinal_mse_loss(logits, batch_labels, model.num_classes)
                loss = ce_loss + args.mse_loss_weight * ord_mse_loss
                ord_mse_loss_value = float(ord_mse_loss.detach().cpu().item())
            else:
                loss = ce_loss
                ord_mse_loss_value = 0.0
            ce_loss_value = float(ce_loss.detach().cpu().item())
            loss_value = float(loss.detach().cpu().item())

            loss.backward()
            optimizer.step()

            epoch_loss += loss_value * batch_labels.size(0)
            epoch_ce_loss += ce_loss_value * batch_labels.size(0)
            epoch_ord_mse_loss += ord_mse_loss_value * batch_labels.size(0)

        epoch_loss /= len(train_loader.dataset)
        epoch_ce_loss /= len(train_loader.dataset)
        epoch_ord_mse_loss /= len(train_loader.dataset)
        val_ce = float("nan")
        if val_features.size:
            val_metrics, _, val_probs = evaluate_split(model, criterion, val_features, val_labels, device)
            val_ce = compute_cross_entropy_from_probs(val_labels, val_probs)
            val_metrics_4 = None
            val_ce_4 = None
            if args.use_fine_labels:
                _, _, val_metrics_4, _ = evaluate_dual_view_from_probs(val_labels, val_probs)
                val_labels_4 = map_labels_10_to_4(val_labels + 1) - 1
                val_probs_4 = map_probs_10_to_4(val_probs)
                val_ce_4 = compute_cross_entropy_from_probs(val_labels_4, val_probs_4)

            last_val_metrics = val_metrics
            monitor, monitor_source = select_monitor_value(
                args=args,
                val_metrics_primary=val_metrics,
                val_ce_primary=val_ce,
                val_metrics_mapped4=val_metrics_4,
                val_ce_mapped4=val_ce_4,
            )
        else:
            val_metrics = {"F1score": float("nan"), "ACC": float("nan")}
            monitor_source = "train"
            monitor = -epoch_loss

        if val_features.size:
            loss_parts = f"train_ce={epoch_ce_loss:.4f}"
            if args.mse_loss_weight > 0.0:
                loss_parts += f", train_ord_mse={epoch_ord_mse_loss:.4f}, train_loss={epoch_loss:.4f}"
            epoch_bar.set_postfix(
                train_ce=f"{epoch_ce_loss:.4f}",
                train_ord_mse=f"{epoch_ord_mse_loss:.4f}" if args.mse_loss_weight > 0.0 else "0.0000",
                train_loss=f"{epoch_loss:.4f}",
                val_ce=f"{val_ce:.4f}",
                val_f1=f"{val_metrics.get('F1score', float('nan')):.4f}",
                val_mse=f"{val_metrics.get('MSE', float('nan')):.4f}",
                val_acc=f"{val_metrics.get('ACC', float('nan')):.4f}",
                monitor=f"{monitor:.4f}",
            )
            _log_file_only(
                f"[{stage_name}] epoch {epoch}: {loss_parts}, "
                f"val_ce={val_ce:.4f}, val_f1={val_metrics.get('F1score', float('nan')):.4f}, "
                f"val_mse={val_metrics.get('MSE', float('nan')):.4f}, "
                f"val_acc={val_metrics.get('ACC', float('nan')):.4f}, "
                f"monitor={args.monitor_metric}({monitor_source})={monitor:.4f}"
            )
        else:
            loss_parts = f"train_ce={epoch_ce_loss:.4f}"
            if args.mse_loss_weight > 0.0:
                loss_parts += f", train_ord_mse={epoch_ord_mse_loss:.4f}, train_loss={epoch_loss:.4f}"
            epoch_bar.set_postfix(
                train_ce=f"{epoch_ce_loss:.4f}",
                train_ord_mse=f"{epoch_ord_mse_loss:.4f}" if args.mse_loss_weight > 0.0 else "0.0000",
                train_loss=f"{epoch_loss:.4f}",
                monitor=f"{monitor:.4f}",
            )
            _log_file_only(f"[{stage_name}] epoch {epoch}: {loss_parts}, monitor={monitor:.4f}")

        if monitor > best_metric:
            best_state = copy.deepcopy(model.state_dict())
            best_metric = monitor
            best_epoch = epoch
            patience_left = args.early_stop
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    epoch_bar.close()

    log(f"[{stage_name}] Best epoch: {best_epoch}")
    model.load_state_dict(best_state)
    return last_val_metrics


def fit_base_models(
    args: argparse.Namespace,
    device: torch.device,
    feature_subsets: Sequence[np.ndarray],
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    test_features: np.ndarray,
    hidden_dims: Sequence[int],
    num_classes: int,
    stage_prefix: str,
) -> Tuple[List[Dict[str, torch.Tensor]], List[np.ndarray], List[np.ndarray]]:
    """Train one base MLP per feature subset and collect validation/test probabilities."""
    base_states: List[Dict[str, torch.Tensor]] = []
    val_prob_blocks: List[np.ndarray] = []
    test_prob_blocks: List[np.ndarray] = []

    for model_idx, feature_subset in enumerate(feature_subsets, start=1):
        log(
            f"[{stage_prefix}] Base model {model_idx}/{len(feature_subsets)} uses "
            f"{len(feature_subset)} of {train_features.shape[1]} dense user features"
        )
        base_model = BaseScoreMLP(
            input_dim=len(feature_subset),
            hidden_dims=hidden_dims,
            num_classes=num_classes,
            dropout=args.dropout,
        ).to(device)
        train_dense_classifier(
            args=args,
            model=base_model,
            device=device,
            train_features=slice_dense_features(train_features, feature_subset),
            train_labels=train_labels,
            val_features=slice_dense_features(val_features, feature_subset),
            val_labels=val_labels,
            stage_name=f"{stage_prefix}-base{model_idx}",
        )
        base_states.append(copy.deepcopy(base_model.state_dict()))
        if val_features.size:
            val_prob_blocks.append(
                predict_dense_probabilities(
                    base_model,
                    slice_dense_features(val_features, feature_subset),
                    device,
                    args.batch_size,
                )
            )
        test_prob_blocks.append(
            predict_dense_probabilities(
                base_model,
                slice_dense_features(test_features, feature_subset),
                device,
                args.batch_size,
            )
        )

    return base_states, val_prob_blocks, test_prob_blocks


def run_ensemble_strategy(
    args: argparse.Namespace,
    device: torch.device,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    num_classes: int,
    hidden_dims: Sequence[int],
    feature_subsets: Sequence[np.ndarray],
) -> Tuple[Dict[str, float], Dict[str, float], np.ndarray, np.ndarray, Dict[str, object]]:
    """Train multiple base MLPs and combine their probabilities directly."""
    if args.stacking_ensemble_combine != "mean":
        raise NotImplementedError("Only mean probability pooling is implemented for ensemble stacking.")

    base_states, val_prob_blocks, test_prob_blocks = fit_base_models(
        args=args,
        device=device,
        feature_subsets=feature_subsets,
        train_features=train_features,
        train_labels=train_labels,
        val_features=val_features,
        val_labels=val_labels,
        test_features=test_features,
        hidden_dims=hidden_dims,
        num_classes=num_classes,
        stage_prefix="ensemble",
    )

    test_probs = np.mean(np.stack(test_prob_blocks, axis=0), axis=0)
    test_metrics, confusion = evaluate_probability_matrix(test_labels, test_probs, num_classes)
    if val_prob_blocks:
        val_probs = np.mean(np.stack(val_prob_blocks, axis=0), axis=0)
        val_metrics, _ = evaluate_probability_matrix(val_labels, val_probs, num_classes)
    else:
        val_metrics = {"macro_f1": float("nan"), "accuracy": float("nan")}

    checkpoint_payload: Dict[str, object] = {
        "strategy": "ensemble",
        "checkpoint_version": 2,
        "num_classes": num_classes,
        "base_hidden_dims": tuple(hidden_dims),
        "num_base_models": len(feature_subsets),
        "feature_subsample_ratio": args.stacking_feature_subsample_ratio,
        "ensemble_combine": args.stacking_ensemble_combine,
        "feature_subsets": [subset.tolist() for subset in feature_subsets],
        "base_state_dicts": base_states,
    }
    return val_metrics, test_metrics, confusion, test_probs, checkpoint_payload


def run_stacked_oof_strategy(
    args: argparse.Namespace,
    device: torch.device,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    num_classes: int,
    base_hidden_dims: Sequence[int],
    meta_hidden_dims: Sequence[int],
    feature_subsets: Sequence[np.ndarray],
) -> Tuple[Dict[str, float], Dict[str, float], np.ndarray, np.ndarray, Dict[str, object]]:
    """Train true stacked generalization using out-of-fold base-model probabilities."""
    # TRAINING (phase 1): build out-of-fold (OOF) predictions for each base model
    # on the training split. These become meta-learner training features.
    fold_indices = build_stacking_folds(train_labels, args.stacking_oof_folds, args.seed)
    oof_prob_blocks = [
        np.zeros((train_features.shape[0], num_classes), dtype=np.float32)
        for _ in feature_subsets
    ]

    for fold_idx, fold_val_idx in enumerate(fold_indices, start=1):
        fold_train_mask = np.ones(train_features.shape[0], dtype=bool)
        fold_train_mask[fold_val_idx] = False
        fold_train_idx = np.flatnonzero(fold_train_mask)
        if fold_train_idx.size == 0:
            raise RuntimeError("A stacked_oof fold ended up with no training items.")

        fold_train_labels = train_labels[fold_train_idx]
        for model_idx, feature_subset in enumerate(feature_subsets, start=1):
            log(f"[stacked_oof] Fold {fold_idx}/{len(fold_indices)}, base model {model_idx}/{len(feature_subsets)}")
            base_model = BaseScoreMLP(
                input_dim=len(feature_subset),
                hidden_dims=base_hidden_dims,
                num_classes=num_classes,
                dropout=args.dropout,
            ).to(device) # 
            train_dense_classifier(
                args=args,
                model=base_model,
                device=device,
                train_features=slice_dense_features(train_features[fold_train_idx], feature_subset),
                train_labels=fold_train_labels,
                val_features=np.empty((0, len(feature_subset)), dtype=np.float32),
                val_labels=np.empty((0,), dtype=np.int64),
                stage_name=f"stacked-oof-fold{fold_idx}-base{model_idx}",
            )
            fold_probs = predict_dense_probabilities(
                base_model,
                slice_dense_features(train_features[fold_val_idx], feature_subset),
                device,
                args.batch_size,
            )
            oof_prob_blocks[model_idx - 1][fold_val_idx] = fold_probs

    for block_idx, block in enumerate(oof_prob_blocks, start=1):
        missing_rows = np.where(np.isclose(block.sum(axis=1), 0.0))[0]
        if missing_rows.size:
            raise RuntimeError(
                f"OOF probability block {block_idx} left {missing_rows.size} training items uncovered."
            )

    # TRAINING (phase 2): train the meta learner on concatenated OOF base probabilities.
    meta_train_features = build_meta_features(oof_prob_blocks)

    # TRAINING (phase 3): refit base models on the full training split so we can
    # generate base probabilities for validation/test at inference time.
    full_base_states, val_prob_blocks, test_prob_blocks = fit_base_models(
        args=args,
        device=device,
        feature_subsets=feature_subsets,
        train_features=train_features,
        train_labels=train_labels,
        val_features=val_features,
        val_labels=val_labels,
        test_features=test_features,
        hidden_dims=base_hidden_dims,
        num_classes=num_classes,
        stage_prefix="stacked-refit",
    )

    if val_prob_blocks:
        val_meta_features = build_meta_features(val_prob_blocks)
    else:
        val_meta_features = np.empty((0, len(feature_subsets) * num_classes), dtype=np.float32)
    test_meta_features = build_meta_features(test_prob_blocks)

    # TRAINING (phase 4): fit meta model using OOF-derived train features.
    meta_model = MLPStacking(
        input_dim=meta_train_features.shape[1],
        hidden_dims=meta_hidden_dims,
        num_classes=num_classes,
        dropout=args.dropout,
    ).to(device)
    train_dense_classifier(
        args=args,
        model=meta_model,
        device=device,
        train_features=meta_train_features,
        train_labels=train_labels,
        val_features=val_meta_features,
        val_labels=val_labels,
        stage_name="stacked-meta",
    )

    # TESTING / INFERENCE: run the trained meta model on meta-features built from
    # refit base-model predictions over test items, then compute test metrics.
    test_probs = predict_dense_probabilities(meta_model, test_meta_features, device, args.batch_size)
    test_metrics, confusion = evaluate_probability_matrix(test_labels, test_probs, num_classes)

    # VALIDATION EVALUATION (optional): evaluate on validation split if present.
    if val_meta_features.size:
        val_probs = predict_dense_probabilities(meta_model, val_meta_features, device, args.batch_size)
        val_metrics, _ = evaluate_probability_matrix(val_labels, val_probs, num_classes)
    else:
        val_metrics = {"macro_f1": float("nan"), "accuracy": float("nan")}

    checkpoint_payload = {
        "strategy": "stacked_oof",
        "checkpoint_version": 2,
        "num_classes": num_classes,
        "base_hidden_dims": tuple(base_hidden_dims),
        "meta_hidden_dims": tuple(meta_hidden_dims),
        "num_base_models": len(feature_subsets),
        "num_oof_folds": args.stacking_oof_folds,
        "feature_subsample_ratio": args.stacking_feature_subsample_ratio,
        "feature_subsets": [subset.tolist() for subset in feature_subsets],
        "base_state_dicts": full_base_states,
        "meta_state_dict": copy.deepcopy(meta_model.state_dict()),
    }
    return val_metrics, test_metrics, confusion, test_probs, checkpoint_payload


def run_mlxtend_stacked_oof_strategy(
    args: argparse.Namespace,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    num_classes: int,
    base_hidden_dims: Sequence[int],
    meta_hidden_dims: Sequence[int],
    feature_subsets: Sequence[np.ndarray],
) -> Tuple[Dict[str, float], Dict[str, float], np.ndarray, np.ndarray, Dict[str, object]]:
    """Train an mlxtend stacking classifier over the same dense item-by-user feature matrix."""
    StackingCVClassifier, MLPClassifier, Pipeline, StandardScaler = require_mlxtend_stacking_dependencies()

    class_counts = np.bincount(train_labels, minlength=num_classes)
    insufficient = [
        class_id + 1 for class_id, count in enumerate(class_counts.tolist())
        if count < args.stacking_oof_folds
    ]
    if insufficient:
        raise ValueError(
            "mlxtend_stacked_oof requires each training class to have at least "
            f"--stacking-oof-folds examples. Insufficient classes: {insufficient}"
        )

    if args.dropout > 0:
        log("[mlxtend_stacked_oof] sklearn MLPClassifier does not support dropout; ignoring --dropout.")
    if args.device != "cpu":
        log("[mlxtend_stacked_oof] sklearn/mlxtend uses CPU estimators; --device is ignored for this strategy.")

    def build_mlp(hidden_dims: Sequence[int], seed: int) -> object:
        return MLPClassifier(
            hidden_layer_sizes=tuple(hidden_dims),
            activation="relu",
            solver="adam",
            alpha=float(args.weight_decay),
            batch_size=int(args.batch_size),
            learning_rate_init=float(args.lr),
            max_iter=int(args.epochs),
            shuffle=True,
            random_state=seed,
            early_stopping=False,
            n_iter_no_change=max(1, int(args.early_stop)),
        )

    base_classifiers: List[object] = []
    for model_idx, feature_subset in enumerate(feature_subsets, start=1):
        log(
            f"[mlxtend_stacked_oof] Base model {model_idx}/{len(feature_subsets)} uses "
            f"{len(feature_subset)} of {train_features.shape[1]} dense user features"
        )
        base_classifiers.append(
            Pipeline(
                steps=[
                    ("select", DenseFeatureSubsetSelector(feature_subset)),
                    ("scale", StandardScaler()),
                    ("mlp", build_mlp(base_hidden_dims, args.seed + model_idx)),
                ]
            )
        )

    meta_classifier = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            ("mlp", build_mlp(meta_hidden_dims, args.seed + len(feature_subsets) + 1)),
        ]
    )
    stack_model = StackingCVClassifier(
        classifiers=base_classifiers,
        meta_classifier=meta_classifier,
        use_probas=True,
        use_features_in_secondary=False,
        drop_proba_col=None,
        cv=args.stacking_oof_folds,
        shuffle=True,
        stratify=True,
        random_state=args.seed,
    )

    log(
        f"[mlxtend_stacked_oof] Fitting StackingCVClassifier with {len(feature_subsets)} base MLPs "
        f"and {args.stacking_oof_folds} OOF folds"
    )
    stack_model.fit(train_features, train_labels)

    test_probs = align_probability_columns(
        stack_model.predict_proba(test_features),
        stack_model.classes_,
        num_classes,
    )
    test_metrics, confusion = evaluate_probability_matrix(test_labels, test_probs, num_classes)
    if val_features.size:
        val_probs = align_probability_columns(
            stack_model.predict_proba(val_features),
            stack_model.classes_,
            num_classes,
        )
        val_metrics, _ = evaluate_probability_matrix(val_labels, val_probs, num_classes)
    else:
        val_metrics = {"macro_f1": float("nan"), "accuracy": float("nan")}

    checkpoint_payload = {
        "strategy": "mlxtend_stacked_oof",
        "checkpoint_version": 3,
        "backend": "mlxtend",
        "num_classes": num_classes,
        "base_hidden_dims": tuple(base_hidden_dims),
        "meta_hidden_dims": tuple(meta_hidden_dims),
        "num_base_models": len(feature_subsets),
        "num_oof_folds": args.stacking_oof_folds,
        "feature_subsample_ratio": args.stacking_feature_subsample_ratio,
        "feature_subsets": [subset.tolist() for subset in feature_subsets],
        "stack_model": stack_model,
    }
    return val_metrics, test_metrics, confusion, test_probs, checkpoint_payload


def predict_ensemble_split(
    args: argparse.Namespace,
    device: torch.device,
    features: np.ndarray,
    checkpoint_payload: Dict[str, object],
) -> np.ndarray:
    """Generate probabilities for one split using trained ensemble base models."""
    num_classes = int(checkpoint_payload["num_classes"])
    hidden_dims = tuple(checkpoint_payload["base_hidden_dims"])
    feature_subsets = [np.asarray(subset, dtype=np.int64) for subset in checkpoint_payload["feature_subsets"]]
    prob_blocks: List[np.ndarray] = []
    for feature_subset, state_dict in zip(feature_subsets, checkpoint_payload["base_state_dicts"]):
        base_model = BaseScoreMLP(
            input_dim=len(feature_subset),
            hidden_dims=hidden_dims,
            num_classes=num_classes,
            dropout=args.dropout,
        ).to(device)
        base_model.load_state_dict(state_dict)
        prob_blocks.append(
            predict_dense_probabilities(
                base_model,
                slice_dense_features(features, feature_subset),
                device,
                args.batch_size,
            )
        )
    return np.mean(np.stack(prob_blocks, axis=0), axis=0)


def predict_stacked_oof_split(
    args: argparse.Namespace,
    device: torch.device,
    features: np.ndarray,
    checkpoint_payload: Dict[str, object],
) -> np.ndarray:
    """Generate probabilities for one split using trained stacked OOF models."""
    num_classes = int(checkpoint_payload["num_classes"])
    base_hidden_dims = tuple(checkpoint_payload["base_hidden_dims"])
    meta_hidden_dims = tuple(checkpoint_payload["meta_hidden_dims"])
    feature_subsets = [np.asarray(subset, dtype=np.int64) for subset in checkpoint_payload["feature_subsets"]]
    prob_blocks: List[np.ndarray] = []
    for feature_subset, state_dict in zip(feature_subsets, checkpoint_payload["base_state_dicts"]):
        base_model = BaseScoreMLP(
            input_dim=len(feature_subset),
            hidden_dims=base_hidden_dims,
            num_classes=num_classes,
            dropout=args.dropout,
        ).to(device)
        base_model.load_state_dict(state_dict)
        prob_blocks.append(
            predict_dense_probabilities(
                base_model,
                slice_dense_features(features, feature_subset),
                device,
                args.batch_size,
            )
        )
    meta_features = build_meta_features(prob_blocks)
    meta_model = MLPStacking(
        input_dim=meta_features.shape[1],
        hidden_dims=meta_hidden_dims,
        num_classes=num_classes,
        dropout=args.dropout,
    ).to(device)
    meta_model.load_state_dict(checkpoint_payload["meta_state_dict"])
    return predict_dense_probabilities(meta_model, meta_features, device, args.batch_size)


def predict_mlxtend_stacked_oof_split(
    features: np.ndarray,
    checkpoint_payload: Dict[str, object],
) -> np.ndarray:
    """Generate probabilities for one split using the trained mlxtend stacker."""
    stack_model = checkpoint_payload["stack_model"]
    return align_probability_columns(
        stack_model.predict_proba(features),
        stack_model.classes_,
        int(checkpoint_payload["num_classes"]),
    )


def predict_tabm_split(
    args: argparse.Namespace,
    device: torch.device,
    features: np.ndarray,
    checkpoint_payload: Dict[str, object],
) -> np.ndarray:
    """Generate probabilities for one split using the trained TabM model."""
    model = build_tabm_model(
        args,
        input_dim=features.shape[1],
        num_classes=int(checkpoint_payload["num_classes"]),
    ).to(device)
    model.load_state_dict(checkpoint_payload["state_dict"])
    return predict_tabm_probabilities(model, features, device, args.batch_size)


def predict_stacking_split(
    args: argparse.Namespace,
    device: torch.device,
    features: np.ndarray,
    checkpoint_payload: Dict[str, object],
) -> np.ndarray:
    """Generate probabilities for one split for any supported stacking strategy."""
    strategy = str(checkpoint_payload["strategy"])
    if strategy == "ensemble":
        return predict_ensemble_split(args, device, features, checkpoint_payload)
    if strategy == "stacked_oof":
        return predict_stacked_oof_split(args, device, features, checkpoint_payload)
    if strategy == "mlxtend_stacked_oof":
        return predict_mlxtend_stacked_oof_split(features, checkpoint_payload)
    if strategy == "tabm":
        return predict_tabm_split(args, device, features, checkpoint_payload)
    raise ValueError(f"Unsupported stacking strategy '{strategy}'")


def build_tabm_model(
    args: argparse.Namespace,
    input_dim: int,
    num_classes: int,
) -> nn.Module:
    """Construct a dense TabM classifier for the stacking pathway."""
    TabM, rtdl_num_embeddings = require_tabm_stacking_dependencies()
    # Use numerical feature embeddings by default for TabM.
    num_embeddings = rtdl_num_embeddings.LinearReLUEmbeddings(
        n_features=input_dim,
        d_embedding=32,
    )
    model = TabM.make(
        n_num_features=input_dim,
        d_out=num_classes,
        num_embeddings=num_embeddings,
        arch_type=args.stacking_tabm_arch_type,
        n_blocks=args.stacking_tabm_n_blocks,
        d_block=args.stacking_tabm_d_block,
        dropout=args.stacking_tabm_dropout,
        k=args.stacking_tabm_k,
    )
    return model


def predict_tabm_probabilities(
    model: nn.Module,
    features: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Run batched TabM inference and average ensemble-member probabilities."""
    if features.size == 0:
        return np.empty((0, model.output.out_features), dtype=np.float32)

    model.eval()
    all_probs: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            end = min(start + batch_size, features.shape[0])
            batch = torch.from_numpy(features[start:end].astype(np.float32)).to(device)
            logits = model(x_num=batch)
            probs = torch.softmax(logits, dim=-1).mean(dim=1)
            all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_probs, axis=0)


def train_tabm_classifier(
    args: argparse.Namespace,
    model: nn.Module,
    device: torch.device,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    num_classes: int,
    stage_name: str,
) -> Dict[str, float]:
    """Fit a TabM model using independent member losses and averaged-probability eval."""
    class_weights = compute_dense_class_weights(train_labels, num_classes)
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_loader = build_dataloader(train_features, train_labels, args.batch_size)

    best_state = copy.deepcopy(model.state_dict())
    best_metric = -float("inf")
    best_epoch = -1
    patience_left = args.early_stop
    last_val_metrics: Dict[str, float] = {"F1score": float("nan"), "ACC": float("nan")}

    epoch_bar = tqdm(range(1, args.epochs + 1), desc=f"[{stage_name}] epochs", leave=False, dynamic_ncols=True)
    for epoch in epoch_bar:
        model.train()
        epoch_loss = 0.0
        epoch_ce_loss = 0.0
        epoch_ord_mse_loss = 0.0
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()
            logits = model(x_num=batch_features)
            if logits.ndim != 3:
                raise RuntimeError(f"Expected TabM logits with shape (B, k, C), received {tuple(logits.shape)}")
            batch_size, k_members, _ = logits.shape
            repeated_labels = batch_labels.unsqueeze(1).expand(batch_size, k_members).reshape(-1)
            flat_logits = logits.reshape(-1, num_classes)
            ce_loss = criterion(flat_logits, repeated_labels)
            if args.mse_loss_weight > 0.0:
                ord_mse_loss = compute_soft_ordinal_mse_loss(flat_logits, repeated_labels, num_classes)
                loss = ce_loss + args.mse_loss_weight * ord_mse_loss
                ord_mse_loss_value = float(ord_mse_loss.detach().cpu().item())
            else:
                loss = ce_loss
                ord_mse_loss_value = 0.0
            ce_loss_value = float(ce_loss.detach().cpu().item())
            loss_value = float(loss.detach().cpu().item())
            loss.backward()
            optimizer.step()

            epoch_loss += loss_value * batch_labels.size(0)
            epoch_ce_loss += ce_loss_value * batch_labels.size(0)
            epoch_ord_mse_loss += ord_mse_loss_value * batch_labels.size(0)

        epoch_loss /= len(train_loader.dataset)
        epoch_ce_loss /= len(train_loader.dataset)
        epoch_ord_mse_loss /= len(train_loader.dataset)
        val_ce = float("nan")
        if val_features.size:
            val_probs = predict_tabm_probabilities(model, val_features, device, args.batch_size)
            val_metrics, _ = evaluate_probability_matrix(val_labels, val_probs, num_classes)
            val_ce = compute_cross_entropy_from_probs(val_labels, val_probs)
            val_metrics_4 = None
            val_ce_4 = None
            if args.use_fine_labels:
                _, _, val_metrics_4, _ = evaluate_dual_view_from_probs(val_labels, val_probs)
                val_labels_4 = map_labels_10_to_4(val_labels + 1) - 1
                val_probs_4 = map_probs_10_to_4(val_probs)
                val_ce_4 = compute_cross_entropy_from_probs(val_labels_4, val_probs_4)

            last_val_metrics = val_metrics
            monitor, monitor_source = select_monitor_value(
                args=args,
                val_metrics_primary=val_metrics,
                val_ce_primary=val_ce,
                val_metrics_mapped4=val_metrics_4,
                val_ce_mapped4=val_ce_4,
            )
        else:
            monitor_source = "train"
            monitor = -epoch_loss

        if val_features.size:
            loss_parts = f"train_ce={epoch_ce_loss:.4f}"
            if args.mse_loss_weight > 0.0:
                loss_parts += f", train_ord_mse={epoch_ord_mse_loss:.4f}, train_loss={epoch_loss:.4f}"
            epoch_bar.set_postfix(
                train_ce=f"{epoch_ce_loss:.4f}",
                train_ord_mse=f"{epoch_ord_mse_loss:.4f}" if args.mse_loss_weight > 0.0 else "0.0000",
                train_loss=f"{epoch_loss:.4f}",
                val_ce=f"{val_ce:.4f}",
                val_f1=f"{val_metrics.get('F1score', float('nan')):.4f}",
                val_mse=f"{val_metrics.get('MSE', float('nan')):.4f}",
                val_acc=f"{val_metrics.get('ACC', float('nan')):.4f}",
                monitor=f"{monitor:.4f}",
            )
            _log_file_only(
                f"[{stage_name}] epoch {epoch}: {loss_parts}, "
                f"val_ce={val_ce:.4f}, val_f1={val_metrics.get('F1score', float('nan')):.4f}, "
                f"val_mse={val_metrics.get('MSE', float('nan')):.4f}, "
                f"val_acc={val_metrics.get('ACC', float('nan')):.4f}, "
                f"monitor={args.monitor_metric}({monitor_source})={monitor:.4f}"
            )
        else:
            loss_parts = f"train_ce={epoch_ce_loss:.4f}"
            if args.mse_loss_weight > 0.0:
                loss_parts += f", train_ord_mse={epoch_ord_mse_loss:.4f}, train_loss={epoch_loss:.4f}"
            epoch_bar.set_postfix(
                train_ce=f"{epoch_ce_loss:.4f}",
                train_ord_mse=f"{epoch_ord_mse_loss:.4f}" if args.mse_loss_weight > 0.0 else "0.0000",
                train_loss=f"{epoch_loss:.4f}",
                monitor=f"{monitor:.4f}",
            )
            _log_file_only(f"[{stage_name}] epoch {epoch}: {loss_parts}, monitor={monitor:.4f}")

        if monitor > best_metric:
            best_state = copy.deepcopy(model.state_dict())
            best_metric = monitor
            best_epoch = epoch
            patience_left = args.early_stop
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    epoch_bar.close()

    log(f"[{stage_name}] Best epoch: {best_epoch}")
    model.load_state_dict(best_state)
    return last_val_metrics


def run_tabm_strategy(
    args: argparse.Namespace,
    device: torch.device,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    num_classes: int,
) -> Tuple[Dict[str, float], Dict[str, float], np.ndarray, np.ndarray, Dict[str, object]]:
    """Train a standalone TabM classifier on the dense item-by-user matrix."""
    log("[tabm] Numerical embeddings enabled by default (LinearReLUEmbeddings, d_embedding=32).")
    model = build_tabm_model(args, input_dim=train_features.shape[1], num_classes=num_classes).to(device)
    train_tabm_classifier(
        args=args,
        model=model,
        device=device,
        train_features=train_features,
        train_labels=train_labels,
        val_features=val_features,
        val_labels=val_labels,
        num_classes=num_classes,
        stage_name="tabm",
    )

    test_probs = predict_tabm_probabilities(model, test_features, device, args.batch_size)
    test_metrics, confusion = evaluate_probability_matrix(test_labels, test_probs, num_classes)
    if val_features.size:
        val_probs = predict_tabm_probabilities(model, val_features, device, args.batch_size)
        val_metrics, _ = evaluate_probability_matrix(val_labels, val_probs, num_classes)
    else:
        val_metrics = {"macro_f1": float("nan"), "accuracy": float("nan")}

    checkpoint_payload: Dict[str, object] = {
        "strategy": "tabm",
        "checkpoint_version": 1,
        "num_classes": num_classes,
        "tabm_arch_type": args.stacking_tabm_arch_type,
        "tabm_n_blocks": args.stacking_tabm_n_blocks,
        "tabm_d_block": args.stacking_tabm_d_block,
        "tabm_dropout": args.stacking_tabm_dropout,
        "tabm_k": args.stacking_tabm_k,
        "tabm_num_embeddings": "LinearReLUEmbeddings",
        "tabm_num_embedding_dim": 32,
        "state_dict": copy.deepcopy(model.state_dict()),
    }
    return val_metrics, test_metrics, confusion, test_probs, checkpoint_payload



# ---------------------------------------------------------------------------
# Stacking pipeline
# ---------------------------------------------------------------------------


def run_stacking_model(args: argparse.Namespace) -> None:
    """Full pipeline for stacking per-user scores into a dense MLP classifier."""
    # Initialize reproducibility, device placement, and optional clipping config.
    set_seed(args.seed)
    device = select_device(args.device)
    clip_range = parse_clip_range(args.clip_minmax_range)

    # Load train/test (and optional val) interaction score tables.
    train_scores, test_scores, val_scores = load_score_splits(
        train_path=args.train_scores,
        test_path=args.test_scores,
        val_path=args.val_scores,
        sep=args.sep,
        skip_scores=args.skip_scores,
        score_column=args.score_column,
        split_kind="scores",
    )
    explicit_val_scores = val_scores is not None and not val_scores.empty

    # Optionally merge feature-importance tables and gate raw interaction scores.
    fi_cols: List[str] = []
    score_weight_col = None
    train_scores, test_scores, val_scores, fi_cols, score_weight_col = apply_feature_importance_to_splits(
        train_scores=train_scores,
        test_scores=test_scores,
        val_scores=val_scores,
        fi_train_path=args.fi_train,
        fi_test_path=args.fi_test,
        fi_val_path=args.fi_val,
        sep=args.sep,
        log_prefix="[stacking][fi]",
        gate_scores=True,
        log_stats=False,
    )

    # Load labels and keep only interactions whose items have valid labels.
    log(f"Loading labels from {args.label_file}")
    labels_df = pd.read_csv(args.label_file, sep=args.sep)
    label_table = prepare_label_table(labels_df, use_fine_labels=args.use_fine_labels)
    num_classes = 10 if args.use_fine_labels else 4
    log(f"Labels available for {len(label_table):,} items; num_classes={num_classes}")

    train_scores = train_scores.loc[train_scores["item_id"].isin(label_table["item_id"])].reset_index(drop=True)
    test_scores = test_scores.loc[test_scores["item_id"].isin(label_table["item_id"])].reset_index(drop=True)
    if val_scores is not None:
        val_scores = val_scores.loc[val_scores["item_id"].isin(label_table["item_id"])].reset_index(drop=True)

    # Build validation split: prefer explicit val file; otherwise sample train items.
    val_split_scores: Optional[pd.DataFrame] = None
    val_label_table: Optional[pd.DataFrame] = None
    if val_scores is not None and not val_scores.empty:
        val_items = sorted(val_scores["item_id"].unique())
        val_label_table = label_table.loc[label_table["item_id"].isin(val_items)].copy()
        if val_label_table.empty:
            log("[stacking] Warning: validation scores provided but no labels matched; ignoring validation file.")
            val_split_scores = None
            val_label_table = None
        else:
            val_split_scores = val_scores
            log(f"Validation split (file): {len(val_items)} items, {len(val_split_scores)} interactions")
    else:
        val_item_ids = sample_validation_item_ids(train_scores, args.val_ratio, args.seed)

        if val_item_ids:
            val_split_scores = train_scores.loc[train_scores["item_id"].isin(val_item_ids)].reset_index(drop=True)
            train_scores = train_scores.loc[~train_scores["item_id"].isin(val_item_ids)].reset_index(drop=True)
            val_label_table = label_table.loc[label_table["item_id"].isin(val_item_ids)].copy()
            log(f"Validation split: {len(val_item_ids)} items, {len(val_split_scores)} interactions")
        else:
            val_split_scores = None
            val_label_table = None
            log("[stacking] No validation split created.")
            
    # Ignore, this is just a corner case if validation build ended up with no items after filtering by labels. The rest of the pipeline can still run without a validation split.
    if train_scores.empty:
        raise RuntimeError("No training interactions remain after filtering and splitting.")
    if test_scores.empty:
        raise RuntimeError("No test interactions remain after filtering.")

    # Apply per-user score normalization independently per split.
    train_scores = normalize_score_split(train_scores, args.normalize, clip_range, "train", "[stacking]")
    test_scores = normalize_score_split(test_scores, args.normalize, clip_range, "test", "[stacking]")
    if val_split_scores is not None:
        val_split_scores = normalize_score_split(val_split_scores, args.normalize, clip_range, "val", "[stacking]")

    # Build a global user vocabulary used as dense feature dimensions.
    user_ids = collect_user_ids(train_scores, test_scores, val_split_scores)
    log(f"[stacking] Using {len(user_ids)} distinct users as feature dimensions.")

    # Construct label tables and dense item-by-user score matrices.
    train_label_table = label_table.loc[label_table["item_id"].isin(train_scores["item_id"].unique())].copy()
    test_label_table = label_table.loc[label_table["item_id"].isin(test_scores["item_id"].unique())].copy()
    val_label_table = (
        val_label_table.loc[val_label_table["item_id"].isin(val_split_scores["item_id"].unique())].copy()
        if val_label_table is not None and val_split_scores is not None
        else None
    )

    train_features, train_labels, train_coarse, train_fine, train_item_ids = build_score_vectors(
        train_scores, train_label_table, user_ids, args.min_users
    )
    if val_split_scores is not None and val_label_table is not None:
        val_features, val_labels, val_coarse, val_fine, val_item_ids = build_score_vectors(
            val_split_scores, val_label_table, user_ids, args.min_users
        )
    else:
        val_features = np.empty((0, len(user_ids)), dtype=np.float32)
        val_labels = np.empty((0,), dtype=np.int64)
        val_coarse = np.empty((0,), dtype=np.int64)
        val_fine = np.empty((0,), dtype=np.int64)
        val_item_ids = np.empty((0,), dtype=np.int64)
    test_features, test_labels, test_coarse, test_fine, test_item_ids = build_score_vectors(
        test_scores, test_label_table, user_ids, args.min_users
    )

    if train_features.size == 0:
        raise RuntimeError("Training features are empty after pivoting user scores.")
    if test_features.size == 0:
        raise RuntimeError("Test features are empty after pivoting user scores.")

    stacking_rule_feature_cols: List[str] = []
    if args.rule_train or args.rule_test or args.rule_val:
        if args.rule_train is None or args.rule_test is None:
            raise ValueError("Stacking with rule features requires both --rule-train and --rule-test.")
        rule_reducers = tuple(dict.fromkeys(args.stacking_rule_item_aggs))
        log(
            f"[stacking][rules] Loading rule outputs with per-interaction agg={args.rule_embed_agg} "
            f"and item reducers={list(rule_reducers)}"
        )
        train_rule_df, rule_cols = load_rule_embeddings(
            args.rule_train,
            args.rule_embed_agg,
            args.sep,
            rule_topn=args.rule_topn,
            rule_include_symbols=args.rule_include_symbols,
        )
        test_rule_df, test_rule_cols = load_rule_embeddings(
            args.rule_test,
            args.rule_embed_agg,
            args.sep,
            rule_topn=args.rule_topn,
            rule_include_symbols=args.rule_include_symbols,
        )
        has_logic_slots = _ruleset_logic_slots_enabled(args)
        log(
            f"[stacking][rules] interaction_rule_dim={len(rule_cols)}, "
            f"logical_slots={'on' if has_logic_slots else 'off'}, topn={args.rule_topn}"
        )
        if rule_cols != test_rule_cols:
            raise ValueError("Rule embedding dimensions differ between train/test rule outputs.")

        val_rule_df = None
        if val_item_ids.size:
            if args.rule_val is not None:
                val_rule_df, val_rule_cols = load_rule_embeddings(
                    args.rule_val,
                    args.rule_embed_agg,
                    args.sep,
                    rule_topn=args.rule_topn,
                    rule_include_symbols=args.rule_include_symbols,
                )
                if rule_cols != val_rule_cols:
                    raise ValueError("Rule embedding dimensions differ between val and train rule outputs.")
            elif explicit_val_scores:
                log("[stacking][rules] No --rule-val provided; validation rule features set to zeros.")
            else:
                val_rule_df = train_rule_df

        train_rule_features, stacking_rule_feature_cols = aggregate_rule_features_for_items(
            train_rule_df,
            rule_cols,
            train_item_ids,
            rule_reducers,
        )
        val_rule_features, val_rule_feature_cols = aggregate_rule_features_for_items(
            val_rule_df,
            rule_cols,
            val_item_ids,
            rule_reducers,
        )
        test_rule_features, test_rule_feature_cols = aggregate_rule_features_for_items(
            test_rule_df,
            rule_cols,
            test_item_ids,
            rule_reducers,
        )
        if stacking_rule_feature_cols != val_rule_feature_cols or stacking_rule_feature_cols != test_rule_feature_cols:
            raise ValueError("Stacking rule feature columns differ across splits.")

        train_features = np.concatenate([train_features, train_rule_features], axis=1)
        val_features = np.concatenate([val_features, val_rule_features], axis=1) if val_features.size else val_rule_features
        test_features = np.concatenate([test_features, test_rule_features], axis=1)
        log(
            f"[stacking][rules] Appended {len(stacking_rule_feature_cols)} item-level rule features; "
            f"input_dim={train_features.shape[1]}"
        )

    # Resolve hidden-layer specs and validate stacking-related hyperparameters.
    base_hidden_dims = args.stacking_hidden_dims
    if isinstance(base_hidden_dims, str):
        base_hidden_dims = parse_hidden_dims(base_hidden_dims)
    meta_hidden_dims = args.stacking_meta_hidden_dims
    if isinstance(meta_hidden_dims, str):
        meta_hidden_dims = parse_hidden_dims(meta_hidden_dims)

    if args.stacking_strategy != "tabm" and args.stacking_num_base_models < 2:
        raise ValueError("stacking requires at least two base MLPs.")
    if not (0.0 < args.stacking_feature_subsample_ratio <= 1.0):
        raise ValueError("--stacking-feature-subsample-ratio must lie in (0, 1].")
    if args.stacking_strategy in {"stacked_oof", "mlxtend_stacked_oof"} and args.stacking_oof_folds < 2:
        raise ValueError("stacked_oof requires --stacking-oof-folds >= 2.")

    # Sample one dense feature subset per base model for multi-MLP strategies.
    feature_subsets: List[np.ndarray] = []
    if args.stacking_strategy != "tabm":
        feature_subsets = build_feature_subsets(
            input_dim=train_features.shape[1],
            num_base_models=args.stacking_num_base_models,
            subset_ratio=args.stacking_feature_subsample_ratio,
            seed=args.seed,
        )
        subset_sizes = [len(subset) for subset in feature_subsets]
        log(
            f"[stacking] Strategy={args.stacking_strategy}, base_models={args.stacking_num_base_models}, "
            f"feature_subset_sizes={subset_sizes}"
        )
    else:
        log(
            f"[stacking] Strategy=tabm, input_dim={train_features.shape[1]}, "
            f"k={args.stacking_tabm_k}, arch_type={args.stacking_tabm_arch_type}"
        )

    # Train/evaluate the selected stacking backend.
    if args.stacking_strategy == "ensemble":
        val_metrics, test_metrics, confusion, test_probs, checkpoint_payload = run_ensemble_strategy(
            args=args,
            device=device,
            train_features=train_features,
            train_labels=train_labels,
            val_features=val_features,
            val_labels=val_labels,
            test_features=test_features,
            test_labels=test_labels,
            num_classes=num_classes,
            hidden_dims=base_hidden_dims,
            feature_subsets=feature_subsets,
        )
    elif args.stacking_strategy == "stacked_oof":
        val_metrics, test_metrics, confusion, test_probs, checkpoint_payload = run_stacked_oof_strategy(
            args=args,
            device=device,
            train_features=train_features,
            train_labels=train_labels,
            val_features=val_features,
            val_labels=val_labels,
            test_features=test_features,
            test_labels=test_labels,
            num_classes=num_classes,
            base_hidden_dims=base_hidden_dims,
            meta_hidden_dims=meta_hidden_dims,
            feature_subsets=feature_subsets,
        )
    elif args.stacking_strategy == "mlxtend_stacked_oof":
        val_metrics, test_metrics, confusion, test_probs, checkpoint_payload = run_mlxtend_stacked_oof_strategy(
            args=args,
            train_features=train_features,
            train_labels=train_labels,
            val_features=val_features,
            val_labels=val_labels,
            test_features=test_features,
            test_labels=test_labels,
            num_classes=num_classes,
            base_hidden_dims=base_hidden_dims,
            meta_hidden_dims=meta_hidden_dims,
            feature_subsets=feature_subsets,
        )
    elif args.stacking_strategy == "tabm":
        val_metrics, test_metrics, confusion, test_probs, checkpoint_payload = run_tabm_strategy(
            args=args,
            device=device,
            train_features=train_features,
            train_labels=train_labels,
            val_features=val_features,
            val_labels=val_labels,
            test_features=test_features,
            test_labels=test_labels,
            num_classes=num_classes,
        )
    else:
        raise ValueError(f"Unsupported stacking strategy '{args.stacking_strategy}'")

    # Persist stack metadata for reproducibility and optional checkpointing.
    checkpoint_payload["user_ids"] = user_ids
    checkpoint_payload["label_mode"] = "fine" if args.use_fine_labels else "coarse"
    checkpoint_payload["rule_feature_columns"] = stacking_rule_feature_cols

    ckpt_path = getattr(args, "checkpoint_path", None)
    if ckpt_path:
        ckpt_file = Path(ckpt_path)
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint_payload, ckpt_file)
        log(f"Saved {args.stacking_strategy} checkpoint to {ckpt_file}")

    pred_df = build_prediction_table(
        test_item_ids,
        test_coarse,
        test_fine,
        test_probs,
        use_fine_labels=args.use_fine_labels,
    )
    if args.output:
        log(f"Saving prediction table to {args.output}")
        save_dataframe(pred_df, args.output)

    split_data = {
        "train": (train_features, train_labels, train_coarse, train_fine, train_item_ids),
        "val": (val_features, val_labels, val_coarse, val_fine, val_item_ids),
        "test": (test_features, test_labels, test_coarse, test_fine, test_item_ids),
    }
    metrics_artifact: Dict[str, Any] = {
        "aggregation_model": "stacking",
        "stacking_strategy": args.stacking_strategy,
        "use_fine_labels": bool(args.use_fine_labels),
        "eval_splits_requested": list(args.eval_splits),
        "results": [],
    }
    for split_name in args.eval_splits:
        features, labels, _, _, _ = split_data[split_name]
        if labels.size == 0:
            log(f"[stacking] Skipping {split_name} evaluation because the split is empty.")
            metrics_artifact["results"].append({"split": split_name, "status": "empty"})
            continue
        probs = test_probs if split_name == "test" else predict_stacking_split(args, device, features, checkpoint_payload)
        if args.use_fine_labels:
            metrics_primary, confusion_primary, metrics_4, confusion_4 = evaluate_dual_view_from_probs(labels, probs)
        else:
            metrics_primary, confusion_primary = evaluate_probability_matrix(labels, probs, num_classes)
            metrics_4 = None
            confusion_4 = None
        print_split_evaluation_summary(
            title=f"Stacking model summary ({args.stacking_strategy})",
            split_name=split_name,
            primary_label_name="10-class" if args.use_fine_labels else "4-class",
            metrics_primary=metrics_primary,
            confusion_primary=confusion_primary,
            label_distribution=format_label_distribution(labels, num_classes),
            metrics_4=metrics_4,
            confusion_4=confusion_4,
        )
        metrics_artifact["results"].append(
            build_split_metrics_record(
                split_name=split_name,
                primary_label_name="10-class" if args.use_fine_labels else "4-class",
                label_distribution=format_label_distribution(labels, num_classes),
                metrics_primary=metrics_primary,
                confusion_primary=confusion_primary,
                metrics_4=metrics_4,
                confusion_4=confusion_4,
            )
        )

    save_metrics_artifact(args, metrics_artifact)


# ---------------------------------------------------------------------------
# Attention aggregation helpers
# ---------------------------------------------------------------------------

def _remap_fine_label(value: float) -> Optional[int]:
    """Collapse one fine label (1..10) into one coarse label (1..4)."""
    if pd.isna(value):
        return None
    lbl = int(round(value))
    if lbl in {1, 2, 3}:
        return 1
    if lbl in {4, 5}:
        return 2
    if lbl in {6, 7}:
        return 3
    if lbl in {8, 9, 10}:
        return 4
    return None


def _coarse_to_proxy_fine_label(coarse: int) -> int:
    """Map coarse labels to representative fine labels that remap back identically."""
    mapping = {1: 2, 2: 4, 3: 6, 4: 9}
    if coarse not in mapping:
        raise ValueError(f"Invalid coarse label {coarse}; expected 1..4.")
    return mapping[coarse]


# Keep the original fine/coarse training switch; fine mode can still report mapped 4-class metrics.
def prepare_label_table(labels_df: pd.DataFrame, use_fine_labels: bool) -> pd.DataFrame:
    """Clean labels and create zero-indexed targets for fine (10) or coarse (4) training."""
    if "item_id" not in labels_df.columns:
        raise KeyError("Label table must contain 'item_id'.")

    if "ad_fine_label" in labels_df.columns:
        prepared = labels_df.dropna(subset=["item_id", "ad_fine_label"]).copy()
        fine = prepared["ad_fine_label"].round().astype(int)
        prepared["ad_fine_label"] = fine
        if ((fine < 1) | (fine > 10)).any():
            raise ValueError("ad_fine_label must be in [1, 10].")

        if not use_fine_labels and fine.max() <= 4:
            prepared["coarse_label"] = fine
        else:
            prepared["coarse_label"] = prepared["ad_fine_label"].apply(_remap_fine_label)
            prepared = prepared.dropna(subset=["coarse_label"]).copy()
            if prepared.empty:
                raise RuntimeError("No labels remain after remapping fine labels into coarse classes.")
            prepared["coarse_label"] = prepared["coarse_label"].astype(int)
    else:
        coarse_col = None
        for candidate in ("popularity_label_4", "coarse_label"):
            if candidate in labels_df.columns:
                coarse_col = candidate
                break
        if coarse_col is None:
            raise KeyError(
                "Label table must contain either 'ad_fine_label' or 'popularity_label_4'/'coarse_label'."
            )
        if use_fine_labels:
            raise ValueError(
                "Fine-label training requires ad_fine_label in [1, 10]; public coarse labels only support 4-class mode."
            )
        prepared = labels_df.dropna(subset=["item_id", coarse_col]).copy()
        prepared["coarse_label"] = prepared[coarse_col].round().astype(int)
        if ((prepared["coarse_label"] < 1) | (prepared["coarse_label"] > 4)).any():
            raise ValueError("coarse labels must be in [1, 4].")
        prepared["ad_fine_label"] = prepared["coarse_label"].apply(_coarse_to_proxy_fine_label)

    if use_fine_labels:
        prepared["label_id"] = prepared["ad_fine_label"] - 1  # 1-10 -> 0-9
    else:
        prepared["label_id"] = prepared["coarse_label"] - 1  # 1-4 -> 0-3
    
    if (prepared["label_id"] < 0).any():
        raise ValueError("Labels contain invalid values resulting in negative indices.")
    prepared = prepared.drop_duplicates(subset=["item_id"], keep="first")
    return prepared[["item_id", "ad_fine_label", "coarse_label", "label_id"]]


def parse_user_field_list(spec: Optional[str]) -> List[str]:
    """Turn a comma-separated field list into an ordered list or return [].
    
    Special case: if spec == \"all\" (case-insensitive), return [\"__ALL__\"] as a
    sentinel so caller can expand to all available fields.
    """
    if spec is None:
        return []
    if spec.strip().lower() == "all":
        return ["__ALL__"]
    fields = [token.strip() for token in spec.split(",") if token.strip()]
    return fields


def evaluate_attention_model(
    model: AggregationMLP,
    loader: DataLoader,
    device: torch.device,
    use_fine_labels: bool,
) -> Tuple[Dict[str, float], np.ndarray, Optional[Dict[str, float]], Optional[np.ndarray], Dict[str, np.ndarray]]:
    """Run attention inference and compute primary metrics (+optional mapped view)."""
    model.eval()
    all_labels: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    all_items: List[np.ndarray] = []
    all_coarse: List[np.ndarray] = []
    all_fine: List[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            labels_cpu = batch["labels"].numpy()
            batch_for_model = move_batch_to_device(batch, device, move_labels=False)
            logits = model(
                batch_for_model["scores"],
                batch_for_model["user_feats"],
                batch_for_model["item_feats"],
                batch_for_model["mask"],
                batch_for_model["score_weights"],
                batch_for_model["user_fi"],
                batch_for_model["item_feat_weights"],
                batch_for_model["rule_embs"],
            )
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_labels.append(labels_cpu)
            all_probs.append(probs)
            all_items.append(batch["item_id"].numpy())
            all_coarse.append(batch["coarse_label"].numpy())
            all_fine.append(batch["ad_fine_label"].numpy())

    labels_arr = np.concatenate(all_labels) if all_labels else np.empty((0,), dtype=np.int64)
    probs_arr = np.concatenate(all_probs, axis=0) if all_probs else np.empty((0, model.num_classes))
    if use_fine_labels:
        metrics_primary, confusion_primary, metrics_4, confusion_4 = evaluate_dual_view_from_probs(labels_arr, probs_arr)
    else:
        metrics_primary, confusion_primary = evaluate_probability_matrix(labels_arr, probs_arr, num_classes=4)
        metrics_4 = None
        confusion_4 = None
    extras = {
        "item_ids": np.concatenate(all_items) if all_items else np.empty((0,), dtype=np.int64),
        "coarse": np.concatenate(all_coarse) if all_coarse else np.empty((0,), dtype=np.int64),
        "fine": np.concatenate(all_fine) if all_fine else np.empty((0,), dtype=np.int64),
        "probs": probs_arr,
    }
    return metrics_primary, confusion_primary, metrics_4, confusion_4, extras


def train_attention_fold(
    args: argparse.Namespace,
    model: AggregationMLP,
    device: torch.device,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
) -> None:
    """Train the attention-based aggregation model with optional validation early-stop."""
    class_counts = torch.bincount(
        train_loader.dataset.label_ids, minlength=model.num_classes
    ).cpu().numpy()
    class_weights = np.ones(model.num_classes, dtype=np.float32)
    positive_mask = class_counts > 0
    class_weights[positive_mask] = class_counts[positive_mask].sum() / (
        len(class_counts[positive_mask]) * class_counts[positive_mask]
    )
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    log(f"[attention] class counts (train): {class_counts.tolist()}")
    best_state = copy.deepcopy(model.state_dict())
    best_metric = -float("inf")
    best_epoch = -1
    patience_left = args.early_stop

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_ce_loss = 0.0
        epoch_ord_mse_loss = 0.0
        train_iter = tqdm(train_loader, desc=f"[attention] epoch {epoch}/{args.epochs}", leave=False)
        #import pdb; pdb.set_trace()
        for batch in train_iter:
            labels_cpu = batch["labels"].cpu().numpy()
            batch_for_model = move_batch_to_device(batch, device)
            #import pdb; pdb.set_trace()
            logits = model(
                batch_for_model["scores"],
                batch_for_model["user_feats"],
                batch_for_model["item_feats"],
                batch_for_model["mask"],
                batch_for_model["score_weights"],
                batch_for_model["user_fi"],
                batch_for_model["item_feat_weights"],
                batch_for_model["rule_embs"],
            )
            #import pdb; pdb.set_trace()
            ce_loss = criterion(logits, batch_for_model["labels"])
            if args.mse_loss_weight > 0.0:
                ord_mse_loss = compute_soft_ordinal_mse_loss(logits, batch_for_model["labels"], model.num_classes)
                loss = ce_loss + args.mse_loss_weight * ord_mse_loss
                ord_mse_loss_value = float(ord_mse_loss.detach().cpu().item())
            else:
                loss = ce_loss
                ord_mse_loss_value = 0.0
            ce_loss_value = float(ce_loss.detach().cpu().item())
            loss_value = float(loss.detach().cpu().item())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss_value * labels_cpu.size
            epoch_ce_loss += ce_loss_value * labels_cpu.size
            epoch_ord_mse_loss += ord_mse_loss_value * labels_cpu.size
            train_iter.set_postfix(loss=f"{loss_value:.4f}")

        epoch_loss /= len(train_loader.dataset)
        epoch_ce_loss /= len(train_loader.dataset)
        epoch_ord_mse_loss /= len(train_loader.dataset)
        # Debug: inspect average class probabilities on a small training subset
        # with torch.no_grad():
        #     sample_probs = []
        #     for batch in list(train_loader)[:3]:
        #         batch_for_model = move_batch_to_device(batch, device, move_labels=False)
        #         logits = model(
        #             batch_for_model["scores"],
        #             batch_for_model["user_feats"],
        #             batch_for_model["item_feats"],
        #             batch_for_model["mask"],
        #             batch_for_model["score_weights"],
        #             batch_for_model["user_fi"],
        #             batch_for_model["item_feat_weights"],
        #             batch_for_model["rule_embs"],
        #         )
        #         probs = torch.softmax(logits, dim=1)
        #         sample_probs.append(probs.mean(dim=0).cpu())
        #     if sample_probs:
        #         avg_probs = torch.stack(sample_probs, dim=0).mean(dim=0)
        #         prob_str = ", ".join(f"{p:.3f}" for p in avg_probs.tolist())
        #         log(f"[attention] epoch {epoch} avg class probs (train subset): [{prob_str}]")
        if val_loader is not None and len(val_loader.dataset) > 0:
            val_metrics, _, _, _, _ = evaluate_attention_model(
                model,
                val_loader,
                device,
                use_fine_labels=args.use_fine_labels,
            )
            subset = ["MSE", "MAE", "F1score", "ACC", "AUCmacro", "AUC_gt3"]
            if args.mse_loss_weight > 0.0:
                log(
                    f"Epoch {epoch}: { {k: val_metrics[k] for k in subset} } "
                    f"train_ce: {epoch_ce_loss} train_ord_mse: {epoch_ord_mse_loss} "
                    f"train_loss: {epoch_loss}",
                    inline=True,
                )
            else:
                log(f"Epoch {epoch}: { {k: val_metrics[k] for k in subset} } log_loss: {epoch_loss}", inline=True)
            if args.monitor_metric in ["MSE", "MAE"]:
                monitor = -val_metrics.get(args.monitor_metric, 0.0)
            elif args.monitor_metric == "log_loss":
                monitor = -epoch_loss
            elif args.monitor_metric == "F1score_minus_MSE":
                alpha = float(getattr(args, "combined_monitor_alpha", 0.1))
                monitor = val_metrics.get("F1score", 0.0) - alpha * val_metrics.get("MSE", 0.0)
            else:
                monitor = val_metrics.get(args.monitor_metric, 0.0)
        else:
            val_metrics = {"F1score": float("nan"), "accuracy": float("nan")}
            if args.mse_loss_weight > 0.0:
                log(
                    f"Epoch {epoch} training loss: {epoch_loss:.4f} "
                    f"(ce={epoch_ce_loss:.4f}, ord_mse={epoch_ord_mse_loss:.4f})",
                    inline=True,
                )
            else:
                log(f"Epoch {epoch} training loss: {epoch_loss:.4f}", inline=True)
            monitor = -epoch_loss

        if monitor > best_metric:
            best_epoch = epoch
            best_metric = monitor
            best_state = copy.deepcopy(model.state_dict())
            patience_left = args.early_stop
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    log(f"Best state is Epoch {best_epoch}")
    model.load_state_dict(best_state)
    ckpt_path = getattr(args, "checkpoint_path", None)
    if ckpt_path:
        ckpt_file = Path(ckpt_path)
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": best_state,
                "hidden_dim": model.hidden_dim,
                "item_feat_dim": model.item_feat_dim,
                "num_classes": model.num_classes,
            },
            ckpt_file,
        )
        log(f"Saved best attention-model checkpoint to {ckpt_file}")





def run_attention_model(args: argparse.Namespace) -> None:
    """Full pipeline for the interaction-level (attention) variant."""
    set_seed(args.seed)
    device = select_device(args.device)
    clip_range = parse_clip_range(args.clip_minmax_range)

    train_scores, test_scores, val_scores = load_score_splits(
        train_path=args.train_scores,
        test_path=args.test_scores,
        val_path=args.val_scores,
        sep=args.sep,
        skip_scores=args.skip_scores,
        score_column=args.score_column,
        split_kind="interactions",
        skip_scores_log_msg="[attention] skip-scores enabled: using zeros for score values",
    )

    log(f"Loading labels from {args.label_file}")
    labels_df = pd.read_csv(args.label_file, sep=args.sep)
    label_table = prepare_label_table(labels_df, use_fine_labels=args.use_fine_labels)
    if args.use_fine_labels:
        log("Training/prediction label space: 10 classes; evaluation reports 10-class and mapped 4-class views")
    else:
        log("Training/prediction label space: 4 classes (coarse labels)")
    
    log(f"Labels available for {len(label_table):,} items")

    user_fields = parse_user_field_list(args.user_fields)
    size_field = args.size_field
    if args.user_meta is None:
        if user_fields or size_field:
            raise ValueError("User feature columns were specified but no --user-meta file was provided.")
        user_meta = None
        user_fields = []
    else:
        try:
            user_meta = pd.read_csv(args.user_meta, sep=args.sep)
        except pd.errors.ParserError:
            user_meta = pd.read_csv(args.user_meta, sep=args.sep, on_bad_lines="warn")
        if "user_id" not in user_meta.columns:
            raise KeyError("User meta file must include a 'user_id' column.")
        drop_cols = [col for col in BYTEDANCE_TO_DROP if col in user_meta.columns]
        if drop_cols:
            user_meta = user_meta.drop(columns=drop_cols)
        # Determine which user columns to keep. If 'all', take everything except user_id/size.
        if user_fields == ["__ALL__"]:
            selected_fields = [col for col in user_meta.columns if col not in ("user_id", size_field)]
        else:
            selected_fields = list(user_fields)
        # Always include size_field when provided so size-attention can work even without other user fields.
        if size_field:
            if size_field not in user_meta.columns:
                raise KeyError(f"Requested size_field '{size_field}' missing from user meta.")
            if size_field not in selected_fields:
                selected_fields.append(size_field)
        missing_fields = set(selected_fields) - set(user_meta.columns)
        if missing_fields:
            raise KeyError(f"User meta file missing required columns: {missing_fields}")
        user_fields = [col for col in selected_fields if col != "user_id"]
        keep_cols = ["user_id"] + user_fields
        user_meta = user_meta[keep_cols].drop_duplicates(subset="user_id")

    rule_cols: List[str] = []
    rule_train_lookup = rule_val_lookup = rule_test_lookup = None
    rule_train = getattr(args, "rule_train", None)
    rule_test = getattr(args, "rule_test", None)
    rule_val = getattr(args, "rule_val", None)
    rule_embed_agg = getattr(args, "rule_embed_agg", "mean")
    if rule_train or rule_test or rule_val:
        log("[item_voting_mlp] Loading Ruleset Embeddings...")
        rule_train_lookup, rule_cols = load_rule_embedding_lookup(
            rule_train,
            rule_embed_agg,
            rule_topn=args.rule_topn,
            rule_include_symbols=args.rule_include_symbols,
            sep=args.sep,
        )
        log("[item_voting_mlp] Finish Train Ruleset Embeddings")
        rule_test_lookup, rule_test_cols = load_rule_embedding_lookup(
            rule_test,
            rule_embed_agg,
            rule_topn=args.rule_topn,
            rule_include_symbols=args.rule_include_symbols,
            sep=args.sep,
        )
        has_logic_slots = _ruleset_logic_slots_enabled(args)
        log(
            f"[attention][rules] interaction_rule_dim={len(rule_cols)}, "
            f"logical_slots={'on' if has_logic_slots else 'off'}, topn={args.rule_topn}"
        )
        log("[item_voting_mlp] Finish Test Ruleset Embeddings")
        if rule_cols != rule_test_cols:
            raise ValueError("Rule embedding dimensions differ between train/test rule outputs.")
        if val_scores is not None:
            if rule_val is not None:
                rule_val_lookup, rule_val_cols = load_rule_embedding_lookup(
                    rule_val,
                    rule_embed_agg,
                    rule_topn=args.rule_topn,
                    rule_include_symbols=args.rule_include_symbols,
                    sep=args.sep,
                )
                log("[item_voting_mlp] Finish Val Ruleset Embeddings")
                if rule_cols != rule_val_cols:
                    raise ValueError("Rule embedding dimensions differ between val and train rule outputs.")
            else:
                log("[attention][rules] No --rule-val provided; validation rule embeddings set to zeros.")
    else:
        log("[attention][rules] No rule outputs provided; using score-only interaction inputs.")


    # user_fields are for embeddings; size_field is handled separately for attention/scaling
    dataset_user_fields = list(user_fields)
    if size_field and size_field not in dataset_user_fields:
        dataset_user_fields.append(size_field)

    if args.skip_scores and not dataset_user_fields and not rule_cols:
        raise ValueError(
            "--skip-scores removed the only per-interaction signal. "
            "Attention aggregation still requires at least one of: score values, "
            "user-meta features, or rule embeddings. Item-only features "
            "(--item-meta/--item-insights/--item-packing) are not sufficient by themselves."
        )

    if dataset_user_fields:
        def _merge_meta(df: pd.DataFrame) -> pd.DataFrame:
            merged = df.merge(user_meta, on="user_id", how="inner")
            if merged.empty:
                return merged
            for field in dataset_user_fields:
                if field == size_field:
                    merged[field] = merged[field].astype(float, copy=False)
                else:
                    merged[field] = merged[field].astype(int, copy=False)
            return merged

        train_scores = _merge_meta(train_scores)
        test_scores = _merge_meta(test_scores)
        if val_scores is not None:
            val_scores = _merge_meta(val_scores)
        if train_scores.empty:
            raise RuntimeError("No training interactions remain after merging user metadata.")
        if test_scores.empty:
            raise RuntimeError("No test interactions remain after merging user metadata.")
        if val_scores is not None and val_scores.empty:
            log("[attention] Warning: validation interactions empty after merging user metadata.")

    fi_cols: List[str] = []
    score_weight_col = None
    train_scores, test_scores, val_scores, fi_cols, score_weight_col = apply_feature_importance_to_splits(
        train_scores=train_scores,
        test_scores=test_scores,
        val_scores=val_scores,
        fi_train_path=args.fi_train,
        fi_test_path=args.fi_test,
        fi_val_path=args.fi_val,
        sep=args.sep,
        log_prefix="[fi]",
        gate_scores=False,
        log_stats=True,
    )
    train_scores = train_scores.loc[train_scores["item_id"].isin(label_table["item_id"])].reset_index(drop=True)
    test_scores = test_scores.loc[test_scores["item_id"].isin(label_table["item_id"])].reset_index(drop=True)
    if val_scores is not None:
        val_scores = val_scores.loc[val_scores["item_id"].isin(label_table["item_id"])].reset_index(drop=True)
    log_values = [f"train: {len(train_scores):,}", f"test: {len(test_scores):,}"]
    if val_scores is not None:
        log_values.append(f"val: {len(val_scores):,}")
    log("Filtered interactions -> " + ", ".join(log_values))
    if train_scores.empty:
        raise RuntimeError("Training scores contain no items with labels.")
    if test_scores.empty:
        raise RuntimeError("Test scores contain no items with labels.")
    if val_scores is not None and val_scores.empty:
        log("[attention] Warning: validation scores contain no labeled items; proceeding without validation.")
        val_scores = None

    train_items = sorted(train_scores["item_id"].unique())
    test_items = sorted(test_scores["item_id"].unique())

    if not train_items:
        raise RuntimeError("Training scores contain no labeled items.")
    if not test_items:
        raise RuntimeError("Test scores contain no labeled items.")

    train_label_table = label_table.loc[label_table["item_id"].isin(train_items)].copy()
    test_label_table = label_table.loc[label_table["item_id"].isin(test_items)].copy()
    if train_label_table.empty:
        raise RuntimeError("Label file provides no entries for training items.")
    if test_label_table.empty:
        raise RuntimeError("Label file provides no entries for test items.")

    val_label_table: Optional[pd.DataFrame] = None
    val_split_scores: Optional[pd.DataFrame] = None
    if val_scores is not None:
        val_items = sorted(val_scores["item_id"].unique())
        if val_items:
            val_label_table = label_table.loc[label_table["item_id"].isin(val_items)].copy()
            if val_label_table.empty:
                log("[attention] Warning: validation scores items missing from label table; ignoring validation file.")
                val_label_table = None
                val_split_scores = None
            else:
                val_split_scores = val_scores.reset_index(drop=True)
                if args.val_ratio > 0:
                    log("Validation scores provided; overriding --val-ratio split.")
                log(f"Validation split (file): {len(val_items)} items, {len(val_split_scores)} interactions")
        else:
            log("[attention] Validation scores provided but contain no distinct items; ignoring file.")
    if val_split_scores is None:
        val_item_ids = sample_validation_item_ids(train_scores, args.val_ratio, args.seed)

        if val_item_ids:
            val_label_table = train_label_table.loc[train_label_table["item_id"].isin(val_item_ids)].copy()
            train_label_table = train_label_table.loc[~train_label_table["item_id"].isin(val_item_ids)].copy()
            val_split_scores = train_scores.loc[train_scores["item_id"].isin(val_item_ids)].reset_index(drop=True)
            train_scores = train_scores.loc[~train_scores["item_id"].isin(val_item_ids)].reset_index(drop=True)
            log(f"Validation split: {len(val_item_ids)} items, {len(val_split_scores)} interactions")
        else:
            val_label_table = None
            val_split_scores = pd.DataFrame(columns=train_scores.columns)
            log("No validation split created (val_ratio <= 0 or insufficient items)")

    if train_scores.empty:
        raise RuntimeError("No training interactions remain after creating the validation split.")

    # Apply per-user score normalization for attention pipeline
    if not args.skip_scores:
        train_scores = normalize_score_split(train_scores, args.normalize, clip_range, "train", "[attention]")
        test_scores = normalize_score_split(test_scores, args.normalize, clip_range, "test", "[attention]")
        if val_split_scores is not None:
            val_split_scores = normalize_score_split(val_split_scores, args.normalize, clip_range, "val", "[attention]")

    embedding_fields = [field for field in user_fields if field != size_field]
    user_field_dims = {
        field: max(
            int(df[field].max()) if not df.empty else 0
            for df in (train_scores, test_scores, val_split_scores)
        ) + 1
        for field in embedding_fields
    }
    if args.user_embed_dim > 0:
        embed_dims = {field: max(1, args.user_embed_dim) for field in embedding_fields}
    else:
        embed_dims = {
            field: max(4, min(32, user_field_dims[field] // 2 + 1))
            for field in embedding_fields
        }

    num_classes = 10 if args.use_fine_labels else 4

    base_item_features, _ = load_item_feature_table(
        args.item_meta,
        args.item_insights,
        args.item_packing,
        args.sep,
        use_id_features=args.use_id_item_features,
    )

    item_feature_columns: Optional[List[str]] = None
    train_item_features = val_item_features = test_item_features = None
    effective_item_feat_dim = args.item_feature_dim
    item_feature_dims: Optional[Dict[str, int]] = None
    item_feat_is_categorical = False
    if base_item_features is not None:
        train_item_features = base_item_features.loc[base_item_features["item_id"].isin(train_items)].copy()
        test_item_features = base_item_features.loc[base_item_features["item_id"].isin(test_items)].copy()
        if val_scores is not None:
            val_item_features = base_item_features.loc[base_item_features["item_id"].isin(val_scores["item_id"])].copy()
        feature_cols = [col for col in train_item_features.columns if col != "item_id"]
        item_feature_columns = feature_cols
        effective_item_feat_dim = len(feature_cols)
        item_feat_is_categorical = True
        item_feature_dims = {}
        for col in feature_cols:
            col_max = int(base_item_features[col].fillna(0).max()) if not base_item_features.empty else 0
            item_feature_dims[col] = max(1, col_max + 1)

    train_item_weights = test_item_weights = val_item_weights = None
    train_weight_cols = test_weight_cols = val_weight_cols = []
    if fi_cols:
        # Compute per-item FI weights for item feature gating.
        train_item_weights, train_weight_cols = build_item_feature_weights(train_scores, item_feature_columns or [])
        test_item_weights, test_weight_cols = build_item_feature_weights(test_scores, item_feature_columns or [])
        if val_split_scores is not None and not val_split_scores.empty:
            val_item_weights, val_weight_cols = build_item_feature_weights(val_split_scores, item_feature_columns or [])

    user_fi_cols = None
    if fi_cols and dataset_user_fields:
        # Map user fields to their corresponding FI columns.
        user_fi_cols = {field: f"fi_{field}" for field in dataset_user_fields if f"fi_{field}" in train_scores.columns}

    train_dataset = build_item_interaction_dataset(
        train_scores,
        train_label_table,
        dataset_user_fields,
        effective_item_feat_dim,
        item_feature_lookup=train_item_features,
        item_feature_columns=item_feature_columns,
        score_weight_col=score_weight_col,
        user_fi_cols=user_fi_cols,
        item_feat_weight_lookup=train_item_weights,
        item_feat_weight_columns=train_weight_cols,
        item_feat_is_categorical=item_feat_is_categorical,
        rule_embedding_cols=rule_cols if rule_train_lookup is None else None,
        rule_embedding_lookup=rule_train_lookup,
    )
    if train_dataset is None:
        raise RuntimeError("Training interactions are empty after filtering.")
    if val_label_table is not None and not val_split_scores.empty:
        val_dataset = build_item_interaction_dataset(
            val_split_scores,
            val_label_table,
            dataset_user_fields,
            effective_item_feat_dim,
            item_feature_lookup=val_item_features,
            item_feature_columns=item_feature_columns,
            score_weight_col=score_weight_col,
            user_fi_cols=user_fi_cols,
            item_feat_weight_lookup=val_item_weights,
            item_feat_weight_columns=val_weight_cols,
            item_feat_is_categorical=item_feat_is_categorical,
            rule_embedding_cols=rule_cols if rule_val_lookup is None else None,
            rule_embedding_lookup=rule_val_lookup,
        )
        if val_dataset is None:
            log("[attention] Warning: validation split is empty after filtering; proceeding without validation.")
    else:
        val_dataset = None
    test_dataset = build_item_interaction_dataset(
        test_scores,
        test_label_table,
        dataset_user_fields,
        effective_item_feat_dim,
        item_feature_lookup=test_item_features,
        item_feature_columns=item_feature_columns,
        score_weight_col=score_weight_col,
        user_fi_cols=user_fi_cols,
        item_feat_weight_lookup=test_item_weights,
        item_feat_weight_columns=test_weight_cols,
        item_feat_is_categorical=item_feat_is_categorical,
        rule_embedding_cols=rule_cols if rule_test_lookup is None else None,
        rule_embedding_lookup=rule_test_lookup,
    )
    if test_dataset is None:
        raise RuntimeError("Test interactions are empty after filtering.")

    log(
        f"Dataset item sizes -> train: {len(train_dataset)}, "
        f"val: {len(val_dataset) if val_dataset else 0}, "
        f"test: {len(test_dataset)}"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=train_dataset.collate_fn,
    )
    val_loader = None
    if val_dataset is not None and len(val_dataset) > 0:
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=val_dataset.collate_fn,
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=test_dataset.collate_fn,
    )

    log_loader_coverage("train", train_scores, train_dataset)
    if val_dataset is not None:
        log_loader_coverage("val", val_split_scores, val_dataset)
    log_loader_coverage("test", test_scores, test_dataset)

    item_embed_dim = args.item_embed_dim if args.item_embed_dim > 0 else max(1, args.user_embed_dim)
    model = AggregationMLP(
        user_field_dims=user_field_dims,
        embed_dims=embed_dims,
        hidden_dim=args.attention_hidden_dim,
        score_embed_dim=0 if args.skip_scores else args.score_embed_dim,
        item_feat_dim=effective_item_feat_dim,
        item_feature_columns=item_feature_columns,
        item_feature_dims=item_feature_dims,
        item_embed_dim=item_embed_dim,
        num_classes=num_classes,
        use_attention=args.use_attention,
        chunk_size=max(0, args.interaction_chunk_size),
        size_field=args.size_field,
        use_size_attention=args.use_size_attention,
        use_size_scaling=args.use_size_scaling,
        size_transform=args.size_transform,
        size_attention_weight=args.size_attention_weight,
        size_scaling_weight=args.size_scaling_weight,
        rule_input_dim=len(rule_cols),
    ).to(device)
    log("Attention aggregation model architecture:\n" + str(model))

    log("[attention] Training aggregation MLP")
    train_attention_fold(args, model, device, train_loader, val_loader)
    loaders_by_split = {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }
    splits_to_run = list(args.eval_splits)
    if args.output and "test" not in splits_to_run:
        splits_to_run.append("test")

    attention_results: Dict[str, Tuple[Dict[str, float], np.ndarray, Optional[Dict[str, float]], Optional[np.ndarray], Dict[str, np.ndarray]]] = {}
    for split_name in splits_to_run:
        loader = loaders_by_split[split_name]
        if loader is None or len(loader.dataset) == 0:
            log(f"[attention] Skipping {split_name} evaluation because the split is empty.")
            continue
        attention_results[split_name] = evaluate_attention_model(
            model,
            loader,
            device,
            use_fine_labels=args.use_fine_labels,
        )

    if args.output:
        if "test" not in attention_results:
            raise RuntimeError("Test evaluation was not produced; cannot write the test prediction table.")
        _, _, _, _, extras = attention_results["test"]
        pred_df = build_prediction_table(
            item_ids=extras["item_ids"],
            coarse_labels=extras["coarse"],
            fine_labels=extras["fine"],
            probs=extras["probs"],
            use_fine_labels=args.use_fine_labels,
        )
        log(f"Saving prediction table to {args.output}")
        save_dataframe(pred_df, args.output)

    metrics_artifact: Dict[str, Any] = {
        "aggregation_model": "attention",
        "use_fine_labels": bool(args.use_fine_labels),
        "eval_splits_requested": list(args.eval_splits),
        "results": [],
    }
    for split_name in args.eval_splits:
        if split_name not in attention_results:
            metrics_artifact["results"].append({"split": split_name, "status": "empty"})
            continue
        metrics_primary, confusion_primary, metrics_4, confusion_4, extras = attention_results[split_name]
        labels = np.asarray(extras["fine" if args.use_fine_labels else "coarse"], dtype=np.int64) - 1
        label_distribution = format_label_distribution(labels, num_classes)
        print_split_evaluation_summary(
            title="Attention model summary",
            split_name=split_name,
            primary_label_name="10-class" if args.use_fine_labels else "4-class",
            metrics_primary=metrics_primary,
            confusion_primary=confusion_primary,
            label_distribution=label_distribution,
            metrics_4=metrics_4,
            confusion_4=confusion_4,
        )
        metrics_artifact["results"].append(
            build_split_metrics_record(
                split_name=split_name,
                primary_label_name="10-class" if args.use_fine_labels else "4-class",
                label_distribution=label_distribution,
                metrics_primary=metrics_primary,
                confusion_primary=confusion_primary,
                metrics_4=metrics_4,
                confusion_4=confusion_4,
            )
        )

    save_metrics_artifact(args, metrics_artifact)


# ---------------------------------------------------------------------------
# CLI driver
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser controlling data paths, model type, and hyperparameters."""
    parser = argparse.ArgumentParser(
        description="Train in coarse (4) or fine (10) label mode; fine mode can also report mapped 4-class evaluation.",
    )

    parser.add_argument("--config", type=Path, default=None, help="Optional JSON/YAML config file. CLI flags override config values.")
    parser.add_argument("--resolved-config-output", type=Path, default=None, help="Optional path to write the fully resolved run config as JSON.")
    parser.add_argument("--train-scores", type=Path, default=None, help="Path to training score CSV (user_id, item_id, score).")
    parser.add_argument("--test-scores", type=Path, default=None, help="Path to test score CSV (user_id, item_id, score).")
    parser.add_argument("--val-scores", type=Path, default=None, help="Optional path to validation score CSV (user_id, item_id, score). When provided, overrides --val-ratio splitting.")
    parser.add_argument(
        "--score-column",
        type=str,
        default="raw_score",
        help="Column to use as the interaction score input (e.g., score, raw_score, rank, rank_pct).",
    )
    parser.add_argument(
        "--label-file",
        type=Path,
        default=None,
        help=(
            "Path to item label CSV. Supported schemas: "
            "(item_id, ad_fine_label) for legacy fine labels, or "
            "(item_id, popularity_label_4/coarse_label) for public 4-class labels."
        ),
    )
    parser.add_argument("--sep", type=str, default="\t", help="Field separator for input CSV files.")
    parser.add_argument("--normalize", type=str, default="zscore", choices=["zscore", "minmax", "robust", "none"], help="Per-user score normalization before feature extraction.")
    parser.add_argument("--skip-scores", action="store_true", help="Ignore score values and use zeros instead (requires other features/rules).")
    parser.add_argument("--clip-minmax-range", type=str, default=None, help="Optional range (lo,hi) to scale min-max normalized scores, e.g., '0,1'.")
    parser.add_argument("--min-users", type=int, default=1, help="Minimum number of distinct users per item to keep.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout probability applied after each hidden layer.")
    parser.add_argument("--stacking-hidden-dims", type=str, default="256,128", help="Comma-separated hidden layer sizes for stacking MLP.")
    parser.add_argument(
        "--stacking-meta-hidden-dims",
        type=str,
        default="128,64",
        help="Comma-separated hidden layer sizes for the meta-MLP used by stacked_oof.",
    )
    parser.add_argument(
        "--stacking-strategy",
        type=str,
        default="stacked_oof",
        choices=["ensemble", "stacked_oof", "mlxtend_stacked_oof", "tabm"],
        help="Dense stacking variant: direct multi-MLP ensemble, PyTorch stacked_oof, mlxtend/sklearn stacked OOF, or standalone TabM.",
    )
    parser.add_argument(
        "--stacking-num-base-models",
        type=int,
        default=4,
        help="Number of base MLPs to train inside the stacking branch.",
    )
    parser.add_argument(
        "--stacking-feature-subsample-ratio",
        type=float,
        default=0.7, # originally 0.7
        help="Fraction of dense user-score dimensions sampled for each base MLP.",
    )
    parser.add_argument(
        "--stacking-oof-folds",
        type=int,
        default=5,
        help="Number of item-level folds used to generate out-of-fold meta-features for stacked_oof.",
    )
    parser.add_argument(
        "--stacking-ensemble-combine",
        type=str,
        default="mean",
        choices=["mean"],
        help="How to combine base-model probabilities in ensemble mode.",
    )
    parser.add_argument(
        "--stacking-tabm-arch-type",
        type=str,
        default="tabm",
        choices=["tabm", "tabm-mini", "tabm-packed"],
        help="TabM architecture type used when --stacking-strategy=tabm.",
    )
    parser.add_argument(
        "--stacking-tabm-k",
        type=int,
        default=32,
        help="Number of TabM ensemble members when --stacking-strategy=tabm.",
    )
    parser.add_argument(
        "--stacking-tabm-n-blocks",
        type=int,
        default=3,
        help="Number of TabM backbone blocks when --stacking-strategy=tabm.",
    )
    parser.add_argument(
        "--stacking-tabm-d-block",
        type=int,
        default=512,
        help="TabM hidden block width when --stacking-strategy=tabm.",
    )
    parser.add_argument(
        "--stacking-tabm-dropout",
        type=float,
        default=0.1,
        help="TabM dropout rate when --stacking-strategy=tabm.",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Maximum training epochs.")
    parser.add_argument("--early-stop", type=int, default=8, help="Early stopping patience measured in epochs without improvement.")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for Adam optimizer.")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="L2 regularization strength.")
    parser.add_argument(
        "--mse-loss-weight",
        type=float,
        default=0.0,
        help="Optional soft ordinal MSE auxiliary loss weight. 0.0 keeps the original CE-only training path.",
    )
    parser.add_argument("--val-ratio", type=float, default=0, help="Fraction of training items reserved for validation (set to 0 to disable).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Computation device.")
    parser.add_argument(
        "--eval-splits",
        type=str,
        nargs="+",
        default=["test"],
        choices=["train", "val", "test"],
        help="Final evaluation splits to report. Defaults to test only.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional path to write prediction table (CSV/TSV detected by suffix).")
    parser.add_argument("--save-train-features", type=Path, default=None, help="Optional path to export engineered training features.")
    parser.add_argument("--save-test-features", type=Path, default=None, help="Optional path to export engineered test features.")
    parser.add_argument("--aggregation-model", type=str, default="attention", choices=["attention", "stacking"], help="Aggregation strategy: attention-based pooling, or stacking dense user-score vectors.")
    parser.add_argument("--user-meta", type=Path, default=None, help="User feature CSV for attention-based model.")
    parser.add_argument("--user-fields", type=str, default=None, help="Comma-separated list of user feature columns to embed (attention model).")
    parser.add_argument("--fi-train", type=Path, default=None, help="Optional per-interaction feature-importance table for training (parquet or CSV).")
    parser.add_argument("--fi-test", type=Path, default=None, help="Optional per-interaction feature-importance table for testing (parquet or CSV).")
    parser.add_argument("--fi-val", type=Path, default=None, help="Optional per-interaction feature-importance table for validation (parquet or CSV).")
    parser.add_argument("--item-meta", type=Path, default=None, help="Optional item meta feature CSV (item_id + feature columns).")
    parser.add_argument("--item-insights", type=Path, default=None, help="Optional item insights feature CSV (item_id + feature columns).")
    parser.add_argument("--item-packing", type=Path, default=None, help="Optional item packing feature CSV (item_id + feature columns).")
    parser.add_argument("--use-id-item-features", action="store_true", help="Keep ID-like item feature columns such as *_id_*, cid, and gid in attention item embeddings.")
    parser.add_argument("--user-embed-dim", type=int, default=16, help="Embedding dimension for user categorical features (set <=0 for heuristic sizing).")
    parser.add_argument("--item-embed-dim", type=int, default=0, help="Embedding dimension for item categorical features (<=0 uses user-embed-dim).")
    parser.add_argument("--attention-hidden-dim", type=int, default=64, help="Hidden size inside the attention-based user encoder.")
    parser.add_argument("--score-embed-dim", type=int, default=8, help="Embedding dimension used to project scalar scores before concatenation.")
    parser.add_argument("--item-feature-dim", type=int, default=0, help="Dimensionality of optional per-item feature vectors (defaults to 0).")
    parser.add_argument("--checkpoint-path", type=Path, default=None, help="Optional path to save the best model checkpoint.")
    parser.add_argument("--size-field", type=str, default=None, help="User metadata column that stores interaction size/power.")
    parser.add_argument("--use-attention", action="store_true", help="Enable attention-based pooling over user interactions (default: mean pooling).")
    parser.add_argument("--use-size-attention", action="store_true", help="Bias attention logits with the size feature.")
    parser.add_argument("--use-size-scaling", action="store_true", help="Scale interaction embeddings using the size feature.")
    parser.add_argument("--size-transform", type=str, default="log1p", choices=["log1p", "none"], help="Transform applied to size before gating.")
    parser.add_argument("--size-attention-weight", type=float, default=1.0, help="Scaling factor when adding size to attention logits.")
    parser.add_argument("--size-scaling-weight", type=float, default=1.0, help="Scaling factor when amplifying embeddings based on size.")
    parser.add_argument("--interaction-chunk-size", type=int, default=200000, help="Number of interactions processed per chunk when aggregating (mean pooling only). Use 0 to disable chunking.")
    parser.add_argument(
        "--use-fine-labels",
        action="store_true",
        default=False,
        help="Train/predict in 10 fine classes instead of 4 coarse classes. In fine mode, evaluation reports both 10-class and mapped 4-class views."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (used by grid search)"
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Experiment name (used by grid search)"
    )
    parser.add_argument(
        "--monitor-metric",
        type=str,
        default="MSE",
        choices=["MSE", "MAE", "F1score", "Recall", "Precision", "ACC", "log_loss", "F1score_minus_MSE"],
        help="Metric to monitor for early stopping and checkpoint saving"
    )
    parser.add_argument(
        "--combined-monitor-alpha",
        type=float,
        default=0.1,
        help="Alpha for F1score_minus_MSE monitor: F1score - alpha * MSE.",
    )
    parser.add_argument(
        "--fine-monitor-view",
        type=str,
        default="primary",
        choices=["primary", "mapped4"],
        help="When --use-fine-labels is set, choose whether early stopping monitors 10-class (primary) or mapped 4-class validation metrics.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path("logs/item_voting_mlp.log"),
        help="Path to write logs."
    )
    parser.add_argument(
        "--metrics-file",
        type=Path,
        default=None,
        help="Optional path to write structured evaluation metrics JSON. Defaults to a sibling of --log-file.",
    )

    parser.add_argument("--rule-train", type=Path, default=None, help="Rule output CSV for training split (user_id, item_id, rule_emb_json).")
    parser.add_argument("--rule-test", type=Path, default=None, help="Rule output CSV for test split.")
    parser.add_argument("--rule-val", type=Path, default=None, help="Rule output CSV for validation split.")
    parser.add_argument("--rule-embed-agg", type=str, default="mean", choices=["mean", "flatten", "logit-weighted", "top1", "rule-score", "rule-weight", "ruleset-mask", "ruleset-weighted", "ruleset-scored"],
                        help="How to reduce rule embeddings into a fixed vector per interaction.")
    parser.add_argument(
        "--rule-topn",
        type=int,
        default=0,
        help="Keep only top-N rules per (user,item), ranked by rule_scores. 0 keeps all rules.",
    )
    parser.add_argument(
        "--rule-include-symbols",
        action="store_true",
        help="Append one neural-logical type slot per rule (AND=1, OR=0) to ruleset-* interaction vectors.",
    )
    parser.add_argument(
        "--stacking-rule-item-aggs",
        type=str,
        nargs="+",
        default=["mean"],
        choices=["mean", "max", "std"],
        help="Item-level reducers used to append rule features in --aggregation-model=stacking.",
    )

    
    return parser

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI/config arguments with precedence: defaults < config < CLI."""
    argv = list(sys.argv[1:] if argv is None else argv)
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, default=None)
    config_args, _ = config_parser.parse_known_args(argv)

    parser = build_arg_parser()
    apply_config_defaults(parser, load_run_config(config_args.config))
    args = parser.parse_args(argv)
    if args.mse_loss_weight < 0.0:
        raise ValueError("--mse-loss-weight must be non-negative.")
    if args.rule_topn < 0:
        raise ValueError("--rule-topn must be non-negative.")
    return args


def select_device(choice: str) -> torch.device:
    """Resolve the torch device to use, respecting user preference and availability."""
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA selected but no GPU is available.")
        return torch.device("cuda")
    # auto
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    """Persist a dataframe to CSV/TSV, creating parent directories if necessary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".tsv", ".txt"}:
        df.to_csv(path, sep="\t", index=False)
    else:
        df.to_csv(path, index=False)


def main() -> None:
    """Entry point that validates inputs then dispatches to the chosen pipeline."""
    args = parse_args()
    init_logging(args.log_file)
    try:
        save_resolved_config(args)
        required_paths = [
            ("train-scores", args.train_scores),
            ("test-scores", args.test_scores),
            ("label-file", args.label_file),
        ]
        for name, path in required_paths:
            if path is None:
                raise ValueError(f"{name} must be provided by CLI or --config.")
            if not path.exists():
                raise FileNotFoundError(f"{name} file not found at '{path}'.")
        if args.user_meta is not None and not args.user_meta.exists():
            raise FileNotFoundError(f"User meta file not found at '{args.user_meta}'.")
        for name, path in (("fi-train", args.fi_train), ("fi-test", args.fi_test), ("fi-val", args.fi_val)):
            if path is not None and not path.exists():
                raise FileNotFoundError(f"{name} file not found at '{path}'.")
        for name, path in (("item-meta", args.item_meta), ("item-insights", args.item_insights), ("item-packing", args.item_packing)):
            if path is not None and not path.exists():
                raise FileNotFoundError(f"{name} file not found at '{path}'.")

        if args.aggregation_model == "attention":
            run_attention_model(args)
        elif args.aggregation_model == "stacking":
            run_stacking_model(args)
        else:
            raise NotImplementedError("Summary aggregation pipeline is not implemented in this version.")
    finally:
        close_logging()


if __name__ == "__main__":
    main()


