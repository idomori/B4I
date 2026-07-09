#!/usr/bin/env python3
"""
Run simple baselines (Logistic Regression, Decision Tree, Random Forest)
on item-level categorical features built from item_meta, item_insights,
and item_packing. ID columns are dropped, rare categories are capped,
and everything is one-hot encoded. Evaluation mirrors item_voting_mlp:
coarse 4-class labels derived from ad_fine_label and metrics via metrics.evaluate_predictions.
"""


from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "configs"))


import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from tqdm.auto import tqdm

from data_utils import BYTEDANCE_TO_DROP
from metrics import evaluate_predictions


# ---------------------------------------------------------------------------
# Label prep (mirrors item_voting_mlp._remap_fine_label)
# ---------------------------------------------------------------------------

def _remap_fine_label(value: float) -> int | None:
    """Collapse fine (1-10) to coarse (1-4)."""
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
    """Map coarse 1-4 labels to representative fine labels that remap back identically."""
    mapping = {1: 2, 2: 4, 3: 6, 4: 9}
    if coarse not in mapping:
        raise ValueError(f"Invalid coarse label {coarse}; expected 1..4.")
    return mapping[coarse]


def load_labels(path: Path) -> pd.DataFrame:
    labels = pd.read_csv(path, sep="\t")
    if "item_id" not in labels.columns:
        raise KeyError("Label file must contain item_id.")

    if "ad_fine_label" in labels.columns:
        labels = labels.dropna(subset=["item_id", "ad_fine_label"]).copy()
        labels["ad_fine_label"] = labels["ad_fine_label"].round().astype(int)
        if labels["ad_fine_label"].max() <= 4:
            labels["coarse_label"] = labels["ad_fine_label"]
        else:
            labels["coarse_label"] = labels["ad_fine_label"].apply(_remap_fine_label)
            labels = labels.dropna(subset=["coarse_label"]).copy()
            labels["coarse_label"] = labels["coarse_label"].astype(int)
    else:
        coarse_col = None
        for candidate in ("popularity_label_4", "coarse_label"):
            if candidate in labels.columns:
                coarse_col = candidate
                break
        if coarse_col is None:
            raise KeyError(
                "Label file must contain either ad_fine_label or popularity_label_4/coarse_label."
            )
        labels = labels.dropna(subset=["item_id", coarse_col]).copy()
        labels["coarse_label"] = labels[coarse_col].round().astype(int)
        if ((labels["coarse_label"] < 1) | (labels["coarse_label"] > 4)).any():
            raise ValueError("coarse label values must be in [1, 4].")
        labels["ad_fine_label"] = labels["coarse_label"].apply(_coarse_to_proxy_fine_label)

    labels["label_id"] = labels["coarse_label"] - 1  # 1-4 -> 0-3
    labels = labels.drop_duplicates(subset=["item_id"], keep="first")
    return labels[["item_id", "label_id", "coarse_label", "ad_fine_label"]]


# ---------------------------------------------------------------------------
# Feature prep
# ---------------------------------------------------------------------------

def drop_id_and_constants(df: pd.DataFrame) -> pd.DataFrame:
    """Remove configured leakage/ID columns and constant columns."""
    drop_cols = [c for c in BYTEDANCE_TO_DROP if c in df.columns]
    df = df.drop(columns=drop_cols, errors="ignore")
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    return df.drop(columns=constant_cols, errors="ignore")


def cap_rare_categories(df: pd.DataFrame, min_freq: int) -> pd.DataFrame:
    """Replace infrequent categories with '__OTHER__'."""
    capped = {}
    for col in df.columns:
        series = df[col].fillna("__MISSING__").astype(str)
        vc = series.value_counts(dropna=False)
        rare_vals = set(vc[vc < min_freq].index)
        if rare_vals:
            series = series.where(~series.isin(rare_vals), "__OTHER__")
        capped[col] = series
    return pd.DataFrame(capped)


def load_feature_table(path: Path, min_freq: int) -> pd.DataFrame:
    """Load TSV, drop IDs/constants, cap rare cats, keep item_id for merging."""
    df = pd.read_csv(path, sep="\t")
    if "item_id" not in df.columns:
        raise KeyError(f"{path} must contain item_id.")
    item_ids = df["item_id"]
    df = df.drop(columns=["item_id"])
    df = drop_id_and_constants(df)
    df = cap_rare_categories(df, min_freq=min_freq)
    df.insert(0, "item_id", item_ids)
    return df


def build_merged_features(meta_path: Path, insights_path: Path, packing_path: Path, min_freq: int) -> pd.DataFrame:
    """Build item features; insights/packing side tables are optional."""
    meta = load_feature_table(meta_path, min_freq)

    merged = meta.copy()
    optional_tables: List[tuple[str, Path]] = [
        ("insights", insights_path),
        ("packing", packing_path),
    ]
    for table_name, table_path in optional_tables:
        if not table_path.exists():
            print(f"[baseline] Optional feature table missing, skipping {table_name}: {table_path}")
            continue
        table_df = load_feature_table(table_path, min_freq)
        merged = merged.merge(table_df, on="item_id", how="left")

    merged = merged.drop_duplicates(subset=["item_id"], keep="first")
    return merged


def load_item_ids(path: Path) -> List[int]:
    """Load unique item_ids from a TSV split file."""
    df = pd.read_csv(path, sep="\t", usecols=["item_id"])
    return df["item_id"].unique().tolist()


# ---------------------------------------------------------------------------
# Modeling
# ---------------------------------------------------------------------------

def build_models(random_state: int) -> Dict[str, Pipeline]:
    """Construct model pipelines with one-hot encoders."""

    def make_encoder() -> ColumnTransformer:
        return ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), slice(0, None))],
            remainder="drop",
            sparse_threshold=0.3,
        )

    models: Dict[str, Pipeline] = {}
    models["logreg"] = Pipeline(
        steps=[
            ("prep", make_encoder()),
            ("clf", LogisticRegression(max_iter=500, n_jobs=-1, multi_class="multinomial", solver="saga", random_state=random_state)),
        ]
    )
    models["decision_tree"] = Pipeline(
        steps=[
            ("prep", make_encoder()),
            ("clf", DecisionTreeClassifier(max_depth=20, min_samples_leaf=5, random_state=random_state)),
        ]
    )
    models["random_forest"] = Pipeline(
        steps=[
            ("prep", make_encoder()),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                max_features="sqrt",
                n_jobs=-1,
                random_state=random_state,
            )),
        ]
    )
    return models


def make_dense_one_hot_encoder() -> OneHotEncoder:
    """Create a dense one-hot encoder compatible across sklearn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False, dtype=np.float32)


def expected_labels_from_probs(probs: np.ndarray) -> np.ndarray:
    """Convert class probabilities to one-based expected label values."""
    probs_arr = np.asarray(probs, dtype=np.float32)
    if probs_arr.size == 0:
        return np.empty((0,), dtype=np.float32)
    class_values = np.arange(1, probs_arr.shape[1] + 1, dtype=np.float32)
    return probs_arr @ class_values


def align_probability_columns(
    probs: np.ndarray,
    classes: Iterable[int],
    num_classes: int,
) -> np.ndarray:
    """Expand classifier probability columns to the full one-based class space."""
    probabilities = np.asarray(probs, dtype=np.float32)
    class_ids = np.asarray(list(classes), dtype=np.int64)
    if probabilities.ndim != 2:
        raise ValueError("Probability matrix must be 2D.")
    if probabilities.shape[1] != class_ids.size:
        raise ValueError("Probability columns do not match reported class ids.")

    aligned = np.zeros((probabilities.shape[0], num_classes), dtype=np.float32)
    for col_idx, class_id in enumerate(class_ids.tolist()):
        if class_id < 1 or class_id > num_classes:
            raise ValueError(f"Encountered out-of-range class id {class_id} for {num_classes} classes.")
        aligned[:, class_id - 1] = probabilities[:, col_idx]
    return aligned


def evaluate_probability_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    num_class: int = 4,
):
    """Evaluate probabilities using expected labels for regression and argmax for classification."""
    regression_predictions = expected_labels_from_probs(probs)
    classification_predictions = probs.argmax(axis=1).astype(np.int64) + 1
    return evaluate_predictions(
        y_true,
        regression_predictions,
        y_pred_prob_auc=probs,
        num_class=num_class,
        y_pred_classification=classification_predictions,
    )


def compute_soft_ordinal_mse_loss(logits, labels, num_classes: int, torch_module, nn_module):
    """Differentiable ordinal MSE between expected one-based labels and targets."""
    probs = torch_module.softmax(logits, dim=-1)
    class_values = torch_module.arange(
        1,
        num_classes + 1,
        device=logits.device,
        dtype=probs.dtype,
    )
    expected_labels = (probs * class_values).sum(dim=-1)
    target_labels = labels.to(dtype=probs.dtype) + 1.0
    return nn_module.functional.mse_loss(expected_labels, target_labels)


def compute_dense_class_weights(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Build inverse-frequency class weights with safe handling for empty classes."""
    class_counts = np.bincount(labels, minlength=num_classes)
    class_weights = np.ones(num_classes, dtype=np.float32)
    positive_mask = class_counts > 0
    class_weights[positive_mask] = class_counts[positive_mask].sum() / (
        len(class_counts[positive_mask]) * class_counts[positive_mask]
    )
    return class_weights


def require_tabm_baseline_dependencies() -> Tuple[object, object, object, object, object, object]:
    """Load TabM + torch dependencies lazily so non-TabM baselines remain unaffected."""
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
        from tabm import TabM
        import rtdl_num_embeddings
    except ImportError as exc:
        raise ImportError(
            "TabM baseline requires 'torch', 'tabm', and 'rtdl_num_embeddings'. "
            "Install these packages to enable the tabm baseline."
        ) from exc
    return torch, nn, DataLoader, TensorDataset, TabM, rtdl_num_embeddings


def require_fm_baseline_dependencies() -> Tuple[object, object, object, object]:
    """Load torch dependencies lazily so non-FM baselines remain unaffected."""
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise ImportError(
            "FM baseline requires 'torch'. Install torch to enable the fm baseline."
        ) from exc
    return torch, nn, DataLoader, TensorDataset


def train_and_eval_mlp_baseline(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    random_state: int,
) -> Dict[str, Dict[str, float]]:
    """Train a simple dense MLP baseline on one-hot features with MSE-based model selection."""
    torch, nn, DataLoader, TensorDataset = require_fm_baseline_dependencies()

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    feature_cols = [c for c in train_df.columns if c not in {"item_id", "label_id", "coarse_label", "ad_fine_label"}]
    encoder = make_dense_one_hot_encoder()

    x_train = encoder.fit_transform(train_df[feature_cols].astype(str))
    x_dev = encoder.transform(dev_df[feature_cols].astype(str))
    x_test = encoder.transform(test_df[feature_cols].astype(str))

    x_train = np.asarray(x_train, dtype=np.float32)
    x_dev = np.asarray(x_dev, dtype=np.float32)
    x_test = np.asarray(x_test, dtype=np.float32)

    y_train = train_df["label_id"].to_numpy(dtype=np.int64)
    y_dev = dev_df["coarse_label"].to_numpy(dtype=np.int64)
    y_test = test_df["coarse_label"].to_numpy(dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 4
    input_dim = x_train.shape[1]

    class DenseMLP(nn.Module):
        def __init__(self, n_features: int, n_classes: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_features, 256),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, n_classes),
            )

        def forward(self, x):
            return self.net(x)

    model = DenseMLP(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=1024,
        shuffle=True,
        drop_last=False,
    )

    def predict_probs(x: np.ndarray) -> np.ndarray:
        model.eval()
        probs_all: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, x.shape[0], 2048):
                end = min(start + 2048, x.shape[0])
                batch = torch.from_numpy(x[start:end]).to(device)
                logits = model(batch)
                probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(probs_all, axis=0)

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_metric = -float("inf")
    patience = 5
    patience_left = patience

    epoch_bar = tqdm(range(1, 51), desc="mlp epochs", leave=False, dynamic_ncols=True)
    for epoch in epoch_bar:
        model.train()
        epoch_loss = 0.0
        seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            batch_size = yb.size(0)
            epoch_loss += float(loss.detach().cpu().item()) * batch_size
            seen += batch_size

        dev_probs = predict_probs(x_dev)
        dev_metrics, _ = evaluate_probability_predictions(y_dev, dev_probs, num_class=4)
        dev_mse = dev_metrics.get("MSE", float("inf"))
        monitor = -dev_mse
        train_loss = epoch_loss / max(seen, 1)
        epoch_bar.set_postfix(
            train_loss=f"{train_loss:.4f}",
            val_mse=f"{dev_mse:.4f}",
            val_f1=f"{dev_metrics.get('F1score', float('nan')):.4f}",
            val_acc=f"{dev_metrics.get('ACC', float('nan')):.4f}",
            monitor=f"{monitor:.4f}",
        )
        if monitor > best_metric:
            best_metric = monitor
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    epoch_bar.close()

    model.load_state_dict(best_state)

    results: Dict[str, Dict[str, float]] = {}
    for split_name, df_split, y_true, x_split in (
        ("dev", dev_df, y_dev, x_dev),
        ("test", test_df, y_test, x_test),
    ):
        probs = predict_probs(x_split)
        preds = probs.argmax(axis=1) + 1
        metrics, cm = evaluate_probability_predictions(y_true, probs, num_class=4)
        results[split_name] = metrics

        pred_path = output_dir / f"mlp_{split_name}_predictions.csv"
        pd.DataFrame({
            "item_id": df_split["item_id"],
            "true_label": y_true,
            "pred_label": preds,
        }).to_csv(pred_path, index=False)

        metrics_path = output_dir / f"mlp_{split_name}_metrics.json"
        with metrics_path.open("w") as f:
            json.dump(metrics, f, indent=2)

        print(f"Metrics for mlp on {split_name}: {json.dumps(metrics, indent=2)}")
        print(f"Confusion matrix for mlp on {split_name}:\n{cm}")

    return results


def train_and_eval_fm_baseline(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    random_state: int,
) -> Dict[str, Dict[str, float]]:
    """Train a multiclass Factorization Machine baseline on dense one-hot features."""
    torch, nn, DataLoader, TensorDataset = require_fm_baseline_dependencies()

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    feature_cols = [c for c in train_df.columns if c not in {"item_id", "label_id", "coarse_label", "ad_fine_label"}]
    encoder = make_dense_one_hot_encoder()

    x_train = encoder.fit_transform(train_df[feature_cols].astype(str))
    x_dev = encoder.transform(dev_df[feature_cols].astype(str))
    x_test = encoder.transform(test_df[feature_cols].astype(str))

    x_train = np.asarray(x_train, dtype=np.float32)
    x_dev = np.asarray(x_dev, dtype=np.float32)
    x_test = np.asarray(x_test, dtype=np.float32)

    y_train = train_df["label_id"].to_numpy(dtype=np.int64)
    y_dev = dev_df["coarse_label"].to_numpy(dtype=np.int64)
    y_test = test_df["coarse_label"].to_numpy(dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 4
    input_dim = x_train.shape[1]
    fm_rank = 16

    class MultiClassFM(nn.Module):
        def __init__(self, n_features: int, n_classes: int, rank: int) -> None:
            super().__init__()
            self.linear = nn.Linear(n_features, n_classes)
            self.factors = nn.Parameter(torch.randn(n_classes, n_features, rank) * 0.01)

        def forward(self, x):
            linear_out = self.linear(x)
            xv = torch.einsum("bf,cfk->bck", x, self.factors)
            xv_square = xv * xv
            x_square = x * x
            v_square = self.factors * self.factors
            x2v2 = torch.einsum("bf,cfk->bck", x_square, v_square)
            interaction = 0.5 * (xv_square - x2v2).sum(dim=-1)
            return linear_out + interaction

    model = MultiClassFM(input_dim, num_classes, fm_rank).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=1024,
        shuffle=True,
        drop_last=False,
    )

    def predict_probs(x: np.ndarray) -> np.ndarray:
        model.eval()
        probs_all: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, x.shape[0], 2048):
                end = min(start + 2048, x.shape[0])
                batch = torch.from_numpy(x[start:end]).to(device)
                logits = model(batch)
                probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(probs_all, axis=0)

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_metric = -float("inf")
    patience = 5
    patience_left = patience

    epoch_bar = tqdm(range(1, 51), desc="fm epochs", leave=False, dynamic_ncols=True)
    for epoch in epoch_bar:
        model.train()
        epoch_loss = 0.0
        seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            batch_size = yb.size(0)
            epoch_loss += float(loss.detach().cpu().item()) * batch_size
            seen += batch_size

        dev_probs = predict_probs(x_dev)
        dev_metrics, _ = evaluate_probability_predictions(y_dev, dev_probs, num_class=4)
        dev_mse = dev_metrics.get("MSE", float("inf"))
        monitor = -dev_mse
        train_loss = epoch_loss / max(seen, 1)
        epoch_bar.set_postfix(
            train_loss=f"{train_loss:.4f}",
            val_mse=f"{dev_mse:.4f}",
            val_f1=f"{dev_metrics.get('F1score', float('nan')):.4f}",
            val_acc=f"{dev_metrics.get('ACC', float('nan')):.4f}",
            monitor=f"{monitor:.4f}",
        )
        if monitor > best_metric:
            best_metric = monitor
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    epoch_bar.close()

    model.load_state_dict(best_state)

    results: Dict[str, Dict[str, float]] = {}
    for split_name, df_split, y_true, x_split in (
        ("dev", dev_df, y_dev, x_dev),
        ("test", test_df, y_test, x_test),
    ):
        probs = predict_probs(x_split)
        preds = probs.argmax(axis=1) + 1
        metrics, cm = evaluate_probability_predictions(y_true, probs, num_class=4)
        results[split_name] = metrics

        pred_path = output_dir / f"fm_{split_name}_predictions.csv"
        pd.DataFrame({
            "item_id": df_split["item_id"],
            "true_label": y_true,
            "pred_label": preds,
        }).to_csv(pred_path, index=False)

        metrics_path = output_dir / f"fm_{split_name}_metrics.json"
        with metrics_path.open("w") as f:
            json.dump(metrics, f, indent=2)

        print(f"Metrics for fm on {split_name}: {json.dumps(metrics, indent=2)}")
        print(f"Confusion matrix for fm on {split_name}:\n{cm}")

    return results


def train_and_eval_wide_deep_baseline(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    random_state: int,
) -> Dict[str, Dict[str, float]]:
    """Train a Wide & Deep baseline on dense one-hot features."""
    torch, nn, DataLoader, TensorDataset = require_fm_baseline_dependencies()

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    feature_cols = [c for c in train_df.columns if c not in {"item_id", "label_id", "coarse_label", "ad_fine_label"}]
    encoder = make_dense_one_hot_encoder()

    x_train = encoder.fit_transform(train_df[feature_cols].astype(str))
    x_dev = encoder.transform(dev_df[feature_cols].astype(str))
    x_test = encoder.transform(test_df[feature_cols].astype(str))

    x_train = np.asarray(x_train, dtype=np.float32)
    x_dev = np.asarray(x_dev, dtype=np.float32)
    x_test = np.asarray(x_test, dtype=np.float32)

    y_train = train_df["label_id"].to_numpy(dtype=np.int64)
    y_dev = dev_df["coarse_label"].to_numpy(dtype=np.int64)
    y_test = test_df["coarse_label"].to_numpy(dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 4
    input_dim = x_train.shape[1]

    class WideAndDeep(nn.Module):
        def __init__(self, n_features: int, n_classes: int) -> None:
            super().__init__()
            self.wide = nn.Linear(n_features, n_classes)
            self.deep = nn.Sequential(
                nn.Linear(n_features, 256),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, n_classes),
            )

        def forward(self, x):
            return self.wide(x) + self.deep(x)

    model = WideAndDeep(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=1024,
        shuffle=True,
        drop_last=False,
    )

    def predict_probs(x: np.ndarray) -> np.ndarray:
        model.eval()
        probs_all: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, x.shape[0], 2048):
                end = min(start + 2048, x.shape[0])
                batch = torch.from_numpy(x[start:end]).to(device)
                logits = model(batch)
                probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(probs_all, axis=0)

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_metric = -float("inf")
    patience = 5
    patience_left = patience

    epoch_bar = tqdm(range(1, 51), desc="wide_deep epochs", leave=False, dynamic_ncols=True)
    for epoch in epoch_bar:
        model.train()
        epoch_loss = 0.0
        seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            batch_size = yb.size(0)
            epoch_loss += float(loss.detach().cpu().item()) * batch_size
            seen += batch_size

        dev_probs = predict_probs(x_dev)
        dev_metrics, _ = evaluate_probability_predictions(y_dev, dev_probs, num_class=4)
        dev_mse = dev_metrics.get("MSE", float("inf"))
        monitor = -dev_mse
        train_loss = epoch_loss / max(seen, 1)
        epoch_bar.set_postfix(
            train_loss=f"{train_loss:.4f}",
            val_mse=f"{dev_mse:.4f}",
            val_f1=f"{dev_metrics.get('F1score', float('nan')):.4f}",
            val_acc=f"{dev_metrics.get('ACC', float('nan')):.4f}",
            monitor=f"{monitor:.4f}",
        )
        if monitor > best_metric:
            best_metric = monitor
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    epoch_bar.close()

    model.load_state_dict(best_state)

    results: Dict[str, Dict[str, float]] = {}
    for split_name, df_split, y_true, x_split in (
        ("dev", dev_df, y_dev, x_dev),
        ("test", test_df, y_test, x_test),
    ):
        probs = predict_probs(x_split)
        preds = probs.argmax(axis=1) + 1
        metrics, cm = evaluate_probability_predictions(y_true, probs, num_class=4)
        results[split_name] = metrics

        pred_path = output_dir / f"wide_deep_{split_name}_predictions.csv"
        pd.DataFrame({
            "item_id": df_split["item_id"],
            "true_label": y_true,
            "pred_label": preds,
        }).to_csv(pred_path, index=False)

        metrics_path = output_dir / f"wide_deep_{split_name}_metrics.json"
        with metrics_path.open("w") as f:
            json.dump(metrics, f, indent=2)

        print(f"Metrics for wide_deep on {split_name}: {json.dumps(metrics, indent=2)}")
        print(f"Confusion matrix for wide_deep on {split_name}:\n{cm}")

    return results


def train_and_eval_deepfm_baseline(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    random_state: int,
) -> Dict[str, Dict[str, float]]:
    """Train a multiclass DeepFM baseline on dense one-hot features."""
    torch, nn, DataLoader, TensorDataset = require_fm_baseline_dependencies()

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    feature_cols = [c for c in train_df.columns if c not in {"item_id", "label_id", "coarse_label", "ad_fine_label"}]
    encoder = make_dense_one_hot_encoder()

    x_train = encoder.fit_transform(train_df[feature_cols].astype(str))
    x_dev = encoder.transform(dev_df[feature_cols].astype(str))
    x_test = encoder.transform(test_df[feature_cols].astype(str))

    x_train = np.asarray(x_train, dtype=np.float32)
    x_dev = np.asarray(x_dev, dtype=np.float32)
    x_test = np.asarray(x_test, dtype=np.float32)

    y_train = train_df["label_id"].to_numpy(dtype=np.int64)
    y_dev = dev_df["coarse_label"].to_numpy(dtype=np.int64)
    y_test = test_df["coarse_label"].to_numpy(dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 4
    input_dim = x_train.shape[1]
    fm_rank = 16

    class MultiClassDeepFM(nn.Module):
        def __init__(self, n_features: int, n_classes: int, rank: int) -> None:
            super().__init__()
            # DeepFM = linear + FM + deep branch.
            self.linear = nn.Linear(n_features, n_classes)
            self.factors = nn.Parameter(torch.randn(n_classes, n_features, rank) * 0.01)
            self.deep = nn.Sequential(
                nn.Linear(n_features, 256),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, n_classes),
            )

        def forward(self, x):
            linear_out = self.linear(x)
            xv = torch.einsum("bf,cfk->bck", x, self.factors)
            xv_square = xv * xv
            x_square = x * x
            v_square = self.factors * self.factors
            x2v2 = torch.einsum("bf,cfk->bck", x_square, v_square)
            fm_out = 0.5 * (xv_square - x2v2).sum(dim=-1)
            deep_out = self.deep(x)
            return linear_out + fm_out + deep_out

    model = MultiClassDeepFM(input_dim, num_classes, fm_rank).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=1024,
        shuffle=True,
        drop_last=False,
    )

    def predict_probs(x: np.ndarray) -> np.ndarray:
        model.eval()
        probs_all: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, x.shape[0], 2048):
                end = min(start + 2048, x.shape[0])
                batch = torch.from_numpy(x[start:end]).to(device)
                logits = model(batch)
                probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(probs_all, axis=0)

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_metric = -float("inf")
    patience = 5
    patience_left = patience

    epoch_bar = tqdm(range(1, 51), desc="deepfm epochs", leave=False, dynamic_ncols=True)
    for epoch in epoch_bar:
        model.train()
        epoch_loss = 0.0
        seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            batch_size = yb.size(0)
            epoch_loss += float(loss.detach().cpu().item()) * batch_size
            seen += batch_size

        dev_probs = predict_probs(x_dev)
        dev_metrics, _ = evaluate_probability_predictions(y_dev, dev_probs, num_class=4)
        dev_mse = dev_metrics.get("MSE", float("inf"))
        monitor = -dev_mse
        train_loss = epoch_loss / max(seen, 1)
        epoch_bar.set_postfix(
            train_loss=f"{train_loss:.4f}",
            val_mse=f"{dev_mse:.4f}",
            val_f1=f"{dev_metrics.get('F1score', float('nan')):.4f}",
            val_acc=f"{dev_metrics.get('ACC', float('nan')):.4f}",
            monitor=f"{monitor:.4f}",
        )
        if monitor > best_metric:
            best_metric = monitor
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    epoch_bar.close()

    model.load_state_dict(best_state)

    results: Dict[str, Dict[str, float]] = {}
    for split_name, df_split, y_true, x_split in (
        ("dev", dev_df, y_dev, x_dev),
        ("test", test_df, y_test, x_test),
    ):
        probs = predict_probs(x_split)
        preds = probs.argmax(axis=1) + 1
        metrics, cm = evaluate_probability_predictions(y_true, probs, num_class=4)
        results[split_name] = metrics

        pred_path = output_dir / f"deepfm_{split_name}_predictions.csv"
        pd.DataFrame({
            "item_id": df_split["item_id"],
            "true_label": y_true,
            "pred_label": preds,
        }).to_csv(pred_path, index=False)

        metrics_path = output_dir / f"deepfm_{split_name}_metrics.json"
        with metrics_path.open("w") as f:
            json.dump(metrics, f, indent=2)

        print(f"Metrics for deepfm on {split_name}: {json.dumps(metrics, indent=2)}")
        print(f"Confusion matrix for deepfm on {split_name}:\n{cm}")

    return results


def train_and_eval_tabm_baseline(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    random_state: int,
    args: argparse.Namespace,
    mse_loss_weight: float,
) -> Dict[str, Dict[str, float]]:
    """Train TabM on dense one-hot features and evaluate on dev/test like other baselines."""
    torch, nn, DataLoader, TensorDataset, TabM, rtdl_num_embeddings = require_tabm_baseline_dependencies()
    print(f"TabM loss: CE + {mse_loss_weight:g} * soft ordinal MSE" if mse_loss_weight > 0.0 else "TabM loss: CE only")

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    feature_cols = [c for c in train_df.columns if c not in {"item_id", "label_id", "coarse_label", "ad_fine_label"}]
    encoder = make_dense_one_hot_encoder()

    x_train = encoder.fit_transform(train_df[feature_cols].astype(str))
    x_dev = encoder.transform(dev_df[feature_cols].astype(str))
    x_test = encoder.transform(test_df[feature_cols].astype(str))

    x_train = np.asarray(x_train, dtype=np.float32)
    x_dev = np.asarray(x_dev, dtype=np.float32)
    x_test = np.asarray(x_test, dtype=np.float32)

    y_train = train_df["label_id"].to_numpy(dtype=np.int64)
    y_dev = dev_df["coarse_label"].to_numpy(dtype=np.int64)
    y_test = test_df["coarse_label"].to_numpy(dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 4

    class_weights = compute_dense_class_weights(y_train, num_classes)
    num_embeddings = rtdl_num_embeddings.LinearReLUEmbeddings(
        n_features=x_train.shape[1],
        d_embedding=32,
    )
    model = TabM.make(
        n_num_features=x_train.shape[1],
        d_out=num_classes,
        num_embeddings=num_embeddings,
        arch_type=args.tabm_arch_type,
        n_blocks=args.tabm_n_blocks,
        d_block=args.tabm_d_block,
        dropout=args.tabm_dropout,
        k=args.tabm_k,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.tabm_lr, weight_decay=args.tabm_weight_decay)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=args.tabm_batch_size,
        shuffle=True,
        drop_last=False,
    )

    def predict_probs(x: np.ndarray) -> np.ndarray:
        model.eval()
        probs_all: List[np.ndarray] = []
        with torch.no_grad():
            infer_batch_size = max(args.tabm_batch_size, 256)
            for start in range(0, x.shape[0], infer_batch_size):
                end = min(start + infer_batch_size, x.shape[0])
                batch = torch.from_numpy(x[start:end]).to(device)
                logits = model(x_num=batch)
                probs = torch.softmax(logits, dim=-1).mean(dim=1)
                probs_all.append(probs.cpu().numpy())
        return np.concatenate(probs_all, axis=0)

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_metric = -float("inf")
    patience = args.tabm_early_stop
    patience_left = patience

    epoch_bar = tqdm(range(1, args.tabm_epochs + 1), desc="tabm epochs", leave=False, dynamic_ncols=True)
    for epoch in epoch_bar:
        model.train()
        epoch_loss = 0.0
        epoch_ce_loss = 0.0
        epoch_ord_mse_loss = 0.0
        seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(x_num=xb)
            if logits.ndim != 3:
                raise RuntimeError(f"Expected TabM logits (B, k, C), got {tuple(logits.shape)}")
            bsz, k_members, _ = logits.shape
            y_rep = yb.unsqueeze(1).expand(bsz, k_members).reshape(-1)
            flat_logits = logits.reshape(-1, num_classes)
            ce_loss = criterion(flat_logits, y_rep)
            if mse_loss_weight > 0.0:
                ord_mse_loss = compute_soft_ordinal_mse_loss(flat_logits, y_rep, num_classes, torch, nn)
                loss = ce_loss + mse_loss_weight * ord_mse_loss
            else:
                loss = ce_loss
            loss.backward()
            optimizer.step()
            batch_size = yb.size(0)
            epoch_loss += float(loss.detach().cpu().item()) * batch_size
            epoch_ce_loss += float(ce_loss.detach().cpu().item()) * batch_size
            if mse_loss_weight > 0.0:
                epoch_ord_mse_loss += float(ord_mse_loss.detach().cpu().item()) * batch_size
            seen += batch_size

        dev_probs = predict_probs(x_dev)
        dev_metrics, _ = evaluate_probability_predictions(y_dev, dev_probs, num_class=4)
        dev_mse = dev_metrics.get("MSE", float("inf"))
        monitor = -dev_mse
        train_ce = epoch_ce_loss / max(seen, 1)
        train_loss = epoch_loss / max(seen, 1)
        if mse_loss_weight > 0.0:
            train_ord_mse = epoch_ord_mse_loss / max(seen, 1)
            epoch_bar.set_postfix(
                train_ce=f"{train_ce:.4f}",
                train_ord_mse=f"{train_ord_mse:.4f}",
                train_loss=f"{train_loss:.4f}",
                val_mse=f"{dev_mse:.4f}",
                val_f1=f"{dev_metrics.get('F1score', float('nan')):.4f}",
                val_acc=f"{dev_metrics.get('ACC', float('nan')):.4f}",
                monitor=f"{monitor:.4f}",
            )
        else:
            epoch_bar.set_postfix(
                train_ce=f"{train_ce:.4f}",
                train_loss=f"{train_loss:.4f}",
                val_mse=f"{dev_mse:.4f}",
                val_f1=f"{dev_metrics.get('F1score', float('nan')):.4f}",
                val_acc=f"{dev_metrics.get('ACC', float('nan')):.4f}",
                monitor=f"{monitor:.4f}",
            )
        if monitor > best_metric:
            best_metric = monitor
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    epoch_bar.close()

    model.load_state_dict(best_state)

    results: Dict[str, Dict[str, float]] = {}
    for split_name, df_split, y_true, x_split in (
        ("dev", dev_df, y_dev, x_dev),
        ("test", test_df, y_test, x_test),
    ):
        probs = predict_probs(x_split)
        preds = probs.argmax(axis=1) + 1
        metrics, cm = evaluate_probability_predictions(y_true, probs, num_class=4)
        results[split_name] = metrics

        pred_path = output_dir / f"tabm_{split_name}_predictions.csv"
        pd.DataFrame({
            "item_id": df_split["item_id"],
            "true_label": y_true,
            "pred_label": preds,
        }).to_csv(pred_path, index=False)

        metrics_path = output_dir / f"tabm_{split_name}_metrics.json"
        with metrics_path.open("w") as f:
            json.dump(metrics, f, indent=2)

        print(f"Metrics for tabm on {split_name}: {json.dumps(metrics, indent=2)}")
        print(f"Confusion matrix for tabm on {split_name}:\n{cm}")

    return results


def filter_split(data: pd.DataFrame, item_ids: Iterable[int]) -> pd.DataFrame:
    """Subselect rows for the given item_ids."""
    subset = data[data["item_id"].isin(item_ids)].copy()
    if subset.empty:
        raise RuntimeError("Split has zero rows after filtering by item_ids.")
    return subset


def run_experiments(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    train_ids: List[int],
    dev_ids: List[int],
    test_ids: List[int],
    random_state: int,
    output_dir: Path,
    args: argparse.Namespace,
    tabm_mse_loss_weight: float,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Train/eval baseline models and persist predictions/metrics per split."""
    data = features.merge(labels, on="item_id", how="inner")
    data = data.dropna(subset=["label_id"])
    if data.empty:
        raise RuntimeError("No rows after merging features with labels.")

    train_df = filter_split(data, train_ids)
    dev_df = filter_split(data, dev_ids)
    test_df = filter_split(data, test_ids)

    X_train = train_df.drop(columns=["item_id", "label_id", "coarse_label", "ad_fine_label"])
    y_train = train_df["coarse_label"].astype(int)

    splits = {
        "dev": (dev_df, dev_df["coarse_label"].astype(int)),
        "test": (test_df, test_df["coarse_label"].astype(int)),
    }

    models = build_models(random_state=random_state)
    metrics_by_model: Dict[str, Dict[str, Dict[str, float]]] = {}

    output_dir.mkdir(parents=True, exist_ok=True)

    for name, pipeline in models.items():
        print(f"\n=== Training {name} ===")
        pipeline.fit(X_train, y_train)
        metrics_by_model[name] = {}

        for split_name, (df_split, y_true) in splits.items():
            X_split = df_split.drop(columns=["item_id", "label_id", "coarse_label", "ad_fine_label"])
            preds = pipeline.predict(X_split)
            probs = align_probability_columns(pipeline.predict_proba(X_split), pipeline.classes_, num_classes=4)
            metrics, cm = evaluate_probability_predictions(y_true.to_numpy(), probs, num_class=4)
            metrics_by_model[name][split_name] = metrics

            pred_path = output_dir / f"{name}_{split_name}_predictions.csv"
            pd.DataFrame(
                {"item_id": df_split["item_id"], "true_label": y_true, "pred_label": preds}
            ).to_csv(pred_path, index=False)

            metrics_path = output_dir / f"{name}_{split_name}_metrics.json"
            with metrics_path.open("w") as f:
                json.dump(metrics, f, indent=2)

            print(f"Metrics for {name} on {split_name}: {json.dumps(metrics, indent=2)}")
            print(f"Confusion matrix for {name} on {split_name}:\n{cm}")

    # Optional torch MLP baseline with MSE-monitored checkpoint selection.
    try:
        print("\n=== Training mlp ===")
        metrics_by_model["mlp"] = train_and_eval_mlp_baseline(
            train_df=train_df,
            dev_df=dev_df,
            test_df=test_df,
            output_dir=output_dir,
            random_state=random_state,
        )
    except ImportError as exc:
        print(f"Skipping mlp baseline: {exc}")

    # Optional TabM baseline with the same split-level outputs/metrics files.
    try:
        print("\n=== Training tabm ===")
        metrics_by_model["tabm"] = train_and_eval_tabm_baseline(
            train_df=train_df,
            dev_df=dev_df,
            test_df=test_df,
            output_dir=output_dir,
            random_state=random_state,
            args=args,
            mse_loss_weight=tabm_mse_loss_weight,
        )
    except ImportError as exc:
        print(f"Skipping tabm baseline: {exc}")

    # Optional FM baseline with the same split-level outputs/metrics files.
    try:
        print("\n=== Training fm ===")
        metrics_by_model["fm"] = train_and_eval_fm_baseline(
            train_df=train_df,
            dev_df=dev_df,
            test_df=test_df,
            output_dir=output_dir,
            random_state=random_state,
        )
    except ImportError as exc:
        print(f"Skipping fm baseline: {exc}")

    # Optional Wide & Deep baseline with the same split-level outputs/metrics files.
    try:
        print("\n=== Training wide_deep ===")
        metrics_by_model["wide_deep"] = train_and_eval_wide_deep_baseline(
            train_df=train_df,
            dev_df=dev_df,
            test_df=test_df,
            output_dir=output_dir,
            random_state=random_state,
        )
    except ImportError as exc:
        print(f"Skipping wide_deep baseline: {exc}")

    # Optional DeepFM baseline with the same split-level outputs/metrics files.
    try:
        print("\n=== Training deepfm ===")
        metrics_by_model["deepfm"] = train_and_eval_deepfm_baseline(
            train_df=train_df,
            dev_df=dev_df,
            test_df=test_df,
            output_dir=output_dir,
            random_state=random_state,
        )
    except ImportError as exc:
        print(f"Skipping deepfm baseline: {exc}")

    summary_path = output_dir / "summary_metrics.json"
    with summary_path.open("w") as f:
        json.dump(metrics_by_model, f, indent=2)

    return metrics_by_model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline models on merged item features.")
    parser.add_argument("--data-dir", type=Path, default=WORKSPACE_ROOT / "data" / "bytedance_1_month", help="Base data directory")
    parser.add_argument("--train-file", type=Path, default=None, help="Train split file (TSV with item_id)")
    parser.add_argument("--dev-file", type=Path, default=None, help="Dev split file (TSV with item_id)")
    parser.add_argument("--test-file", type=Path, default=None, help="Test split file (TSV with item_id)")
    parser.add_argument("--min-freq", type=int, default=20, help="Min frequency for category to avoid __OTHER__ mapping")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "baseline_results", help="Where to write outputs")
    parser.add_argument(
        "--tabm-mse-loss-weight",
        "--dl-mse-loss-weight",
        dest="tabm_mse_loss_weight",
        type=float,
        default=0.0,
        help="Optional weight for TabM soft ordinal MSE auxiliary loss; 0.0 keeps CE-only training. --dl-mse-loss-weight is an alias.",
    )
    parser.add_argument(
        "--tabm-arch-type",
        type=str,
        default="tabm",
        choices=["tabm", "tabm-mini", "tabm-packed"],
        help="TabM architecture type.",
    )
    parser.add_argument("--tabm-k", type=int, default=32, help="Number of TabM ensemble members.")
    parser.add_argument("--tabm-n-blocks", type=int, default=3, help="Number of TabM backbone blocks.")
    parser.add_argument("--tabm-d-block", type=int, default=512, help="TabM hidden block width.")
    parser.add_argument("--tabm-dropout", type=float, default=0.1, help="TabM dropout rate.")
    parser.add_argument("--tabm-epochs", type=int, default=50, help="Maximum TabM training epochs.")
    parser.add_argument("--tabm-early-stop", type=int, default=8, help="TabM early-stopping patience.")
    parser.add_argument("--tabm-batch-size", type=int, default=128, help="TabM batch size.")
    parser.add_argument("--tabm-lr", type=float, default=1e-3, help="TabM learning rate.")
    parser.add_argument("--tabm-weight-decay", type=float, default=1e-5, help="TabM optimizer weight decay.")
    args = parser.parse_args()
    if args.tabm_mse_loss_weight < 0.0:
        parser.error("--tabm-mse-loss-weight must be non-negative.")
    if args.tabm_k <= 0:
        parser.error("--tabm-k must be positive.")
    if args.tabm_n_blocks <= 0:
        parser.error("--tabm-n-blocks must be positive.")
    if args.tabm_d_block <= 0:
        parser.error("--tabm-d-block must be positive.")
    if args.tabm_epochs <= 0:
        parser.error("--tabm-epochs must be positive.")
    if args.tabm_early_stop <= 0:
        parser.error("--tabm-early-stop must be positive.")
    if args.tabm_batch_size <= 0:
        parser.error("--tabm-batch-size must be positive.")
    if args.tabm_lr <= 0.0:
        parser.error("--tabm-lr must be positive.")
    if args.tabm_weight_decay < 0.0:
        parser.error("--tabm-weight-decay must be non-negative.")

    return args


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser()
    if not data_dir.is_absolute():
        data_dir = WORKSPACE_ROOT / data_dir
    output_root = args.output_dir.expanduser()
    if not output_root.is_absolute():
        output_root = ROOT / output_root

    meta_path = data_dir / "item_meta.csv"
    insights_path = data_dir / "item_insights.csv"
    packing_path = data_dir / "item_packing.csv"
    labels_path = data_dir / "item_label.csv"
    train_path = args.train_file or (data_dir / "train.csv")
    dev_path = args.dev_file or (data_dir / "dev.csv")
    test_path = args.test_file or (data_dir / "test.csv")

    if train_path is not None:
        train_path = train_path if train_path.is_absolute() else (data_dir / train_path)
    if dev_path is not None:
        dev_path = dev_path if dev_path.is_absolute() else (data_dir / dev_path)
    if test_path is not None:
        test_path = test_path if test_path.is_absolute() else (data_dir / test_path)

    merged = build_merged_features(meta_path, insights_path, packing_path, min_freq=args.min_freq)

    labels = load_labels(labels_path)
    train_ids = load_item_ids(train_path)
    dev_ids = load_item_ids(dev_path)
    test_ids = load_item_ids(test_path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = output_root / f"baseline_{timestamp}"

    run_experiments(
        features=merged,
        labels=labels,
        train_ids=train_ids,
        dev_ids=dev_ids,
        test_ids=test_ids,
        random_state=args.seed,
        output_dir=out_dir,
        args=args,
        tabm_mse_loss_weight=args.tabm_mse_loss_weight,
    )
    print(f"\nDone. Results saved to {out_dir}")


if __name__ == "__main__":
    main()
