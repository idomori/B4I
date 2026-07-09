import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import TrainingConfig
from data_utils import (
    BYTEDANCE_TO_DROP,
    filter_candidate_sets,
    parse_neg_items,
    prepare_data,
    resolve_dataset_dir,
    unroll_negatives,
    _resolve_region_identifier,
)
from models import (
    FENCRComplete,
    FENCRStandalone,
    FM,
    MLPrechorus,
    MLPWithFeatureEmbeddings,
)


@dataclass
class CandidateFeatureSpec:
    features: List[str]
    base_cols: List[str]
    context_cols: List[str]
    context_feature_idx: np.ndarray
    item_meta_cols: List[str]
    item_meta_feature_idx: np.ndarray
    user_meta_cols: List[str]
    user_meta_feature_idx: np.ndarray
    insight_cols: List[str]
    insight_feature_idx: np.ndarray
    packing_cols: List[str]
    packing_feature_idx: np.ndarray
    user_id_idx: Optional[int]
    item_id_idx: Optional[int]
    item_meta_matrix: Optional[np.ndarray]
    user_meta_matrix: Optional[np.ndarray]
    insight_matrix: Optional[np.ndarray]
    packing_matrix: Optional[np.ndarray]
    feature_max: Dict[str, int]


class CandidateSetDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, base_cols: List[str]) -> None:
        """Initialize the instance."""
        self._df = df.reset_index(drop=True).copy()
        self._base_cols = list(base_cols)
        for col in self._base_cols:
            if col not in self._df.columns:
                self._df[col] = 0
        if "user_id" not in self._df.columns or "item_id" not in self._df.columns:
            raise ValueError("CandidateSetDataset requires 'user_id' and 'item_id' columns.")
        self.user_ids = self._df["user_id"].astype(int).to_numpy()
        self.pos_item_ids = self._df["item_id"].astype(int).to_numpy()
        self.labels = self._df["label"].to_numpy() if "label" in self._df.columns else None
        self.has_neg_items = "neg_items" in self._df.columns
        if self.has_neg_items:
            raw_negs = self._df["neg_items"].tolist()
            self.neg_items = [parse_neg_items(x) for x in raw_negs]
        else:
            self.neg_items = None

        context_cols = [c for c in self._base_cols if c not in ("user_id", "item_id")]
        self.context_cols = context_cols
        self.context_values = (
            self._df[context_cols].to_numpy(dtype=np.float32) if context_cols else None
        )

    def __len__(self) -> int:
        """Return the number of items."""
        return len(self._df)

    def __getitem__(self, idx: int) -> int:
        """Return one item by index."""
        return idx


@dataclass
class TrainingState:
    config: TrainingConfig
    model: nn.Module
    optimizer: torch.optim.Optimizer
    criterion: nn.Module
    train_loader: DataLoader
    train_eval_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    device: torch.device
    features: List[str]
    feature_names: List[str]
    cat_dims: List[int]
    iid2clip: Optional[Dict] = None
    train_df: Optional[pd.DataFrame] = None
    dev_df: Optional[pd.DataFrame] = None
    test_df: Optional[pd.DataFrame] = None


class BPRLoss(nn.Module):
    def __init__(self, reg_lambda=0.01):
        """Initialize the instance."""
        super().__init__()
        self.reg_lambda = reg_lambda

    def forward(self, predictions, model=None):
        """Forward."""
        pos_pred = predictions[:, 0]
        neg_pred = predictions[:, 1:]
        neg_softmax = (neg_pred - neg_pred.max(dim=1, keepdim=True)[0]).softmax(dim=1)
        loss = -(((pos_pred[:, None] - neg_pred).sigmoid() * neg_softmax).sum(dim=1)).clamp(min=1e-8, max=1-1e-8).log().mean()
        reg_loss = 0
        if model is not None and self.reg_lambda > 0:
            for param in model.parameters():
                reg_loss += torch.norm(param)
        return loss + self.reg_lambda * reg_loss


def _collect_features(
    base_df: pd.DataFrame,
    item_meta: Optional[pd.DataFrame],
    user_meta: Optional[pd.DataFrame],
    insight_df: Optional[pd.DataFrame],
    packing_df: Optional[pd.DataFrame],
    drop_cols: Sequence[str],
    ensure_item_id: bool = False,
) -> List[str]:
    """Collect feature column names from base and metadata frames."""
    base_cols = [c for c in base_df.columns if c not in ("label", "neg_items")]
    features = list(base_cols)
    if item_meta is not None:
        features += [c for c in item_meta.columns if c != "item_id"]
    if user_meta is not None:
        features += [c for c in user_meta.columns if c != "user_id"]
    if insight_df is not None:
        features += [c for c in insight_df.columns if c != "item_id"]
    if packing_df is not None:
        features += [c for c in packing_df.columns if c != "item_id"]
    features = [f for f in features if f not in drop_cols]
    seen = set()
    features = [f for f in features if not (f in seen or seen.add(f))]
    if ensure_item_id and "item_id" not in features:
        features = ["item_id"] + features
    return features


def _collect_inference_features(
    users: pd.DataFrame,
    items: pd.DataFrame,
    drop_cols: Sequence[str],
    ensure_item_id: bool = False,
) -> List[str]:
    """Collect feature names from inference user/item tables."""
    user_cols = [c for c in users.columns if c != "label"]
    item_cols = [c for c in items.columns if c != "label"]
    features = user_cols + [c for c in item_cols if c not in user_cols]
    features = [f for f in features if f not in drop_cols]
    seen = set()
    features = [f for f in features if not (f in seen or seen.add(f))]
    if ensure_item_id and "item_id" not in features:
        features = ["item_id"] + features
    return features


def _filter_id_features(features: List[str], config: TrainingConfig) -> List[str]:
    """Filter ID features based on config.use_id and model type."""
    if config.use_id:
        return features
    if config.model_type.lower() in ["fencr", "fencr_c", "fm", "mlprechorus", "widedeep"]:
        filtered = [f for f in features if not f.endswith("_id") or f == "item_id"]
        print(f"use_id=False ({config.model_type.upper()}): Filtered out ID features except item_id. Remaining features: {len(filtered)}")
        return filtered
    filtered = [f for f in features if not f.endswith("_id")]
    print(f"use_id=False: Filtered out all ID features. Remaining features: {len(filtered)}")
    return filtered


def _build_candidate_loaders(
    train: pd.DataFrame,
    dev: pd.DataFrame,
    test: Optional[pd.DataFrame],
    spec: CandidateFeatureSpec,
    config: TrainingConfig,
) -> Tuple[DataLoader, DataLoader, DataLoader, Optional[DataLoader]]:
    """Build candidate-set data loaders for train/val/test."""
    train_ds = CandidateSetDataset(train, spec.base_cols)
    val_ds = CandidateSetDataset(dev, spec.base_cols)
    test_ds = CandidateSetDataset(test, spec.base_cols) if test is not None else None
    return_grouped = config.loss_type.lower() == "bpr"
    train_collate = _build_candidate_collate(spec, train_ds, return_grouped=return_grouped)
    val_collate = _build_candidate_collate(spec, val_ds, return_grouped=return_grouped)
    test_collate = _build_candidate_collate(spec, test_ds, return_grouped=return_grouped) if test_ds is not None else None
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0, collate_fn=train_collate)
    train_eval_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=False, num_workers=0, collate_fn=train_collate)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=0, collate_fn=val_collate)
    test_loader = None
    if test_ds is not None:
        test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False, num_workers=0, collate_fn=test_collate)
    return train_loader, train_eval_loader, val_loader, test_loader


def _build_model(
    config: TrainingConfig,
    features: List[str],
    feature_max: Dict[str, int],
    clip_emb_tensor: Optional[torch.Tensor],
) -> nn.Module:
    """Instantiate the requested model with configured features."""
    if config.model_type.lower() == "mlp":
        cat_dims = [feature_max[f] for f in features]
        print(f"MLP model: Using {len(cat_dims)} categorical features with dimensions: {cat_dims}")
        return MLPWithFeatureEmbeddings(
            cat_dims=cat_dims,
            emb_dims=config.emb_size,
            num_dense=0,
            layers=config.layers,
            out_dim=1,
            dropout_p=config.dropout,
            clip_emb=clip_emb_tensor if config.use_clip else None,
            use_id=config.use_id,
        )
    if config.model_type.lower() == "fm":
        return FM(
            context_features=features,
            feature_max=feature_max,
            emb_size=config.emb_size,
            use_id=config.use_id,
        )
    if config.model_type.lower() == "mlprechorus":
        return MLPrechorus(
            context_features=features,
            feature_max=feature_max,
            emb_size=config.emb_size,
            layers=config.layers,
            use_id=config.use_id,
            dropout=config.dropout,
        )
    fencr_output_strategy = "adaptive_sigmoid_ui" if config.use_user_features else "adaptive_sigmoid"

    if config.model_type.lower() == "fencr":
        return FENCRStandalone(
            context_features=features,
            feature_max=feature_max,
            emb_size=config.emb_size,
            layers=config.layers,
            output_strategy=fencr_output_strategy,
            select=True,
            use_id=config.use_id,
            use_clip=config.use_clip,
            clip_emb=clip_emb_tensor if config.use_clip else None,
            clip_pre_select=config.clip_pre_select,
            dropout=config.dropout,
        )
    if config.model_type.lower() == "fencr_c":
        return FENCRComplete(
            context_features=features,
            feature_max=feature_max,
            emb_size=config.emb_size,
            layers=config.layers,
            output_strategy=fencr_output_strategy,
            select=True,
            use_id=config.use_id,
            use_clip=config.use_clip,
            clip_emb=clip_emb_tensor if config.use_clip else None,
            clip_pre_select=config.clip_pre_select,
            dropout=config.dropout,
            r_logic=getattr(config, "r_logic", 0.0),
            return_rule_outputs=getattr(config, "export_rule_outputs", False),
        )
    if config.model_type.lower() == "widedeep":
        from models import WideDeep
        return WideDeep(
            feature_max=feature_max,
            emb_size=config.emb_size,
            layers=config.layers,
            dropout=config.dropout,
            use_id=config.use_id,
        )
    raise ValueError(
        f"Unsupported model_type: {config.model_type}. Use 'mlp', 'fm', 'mlprechorus', "
        "'widedeep', 'fencr', or 'fencr_c'."
    )


def _build_inference_model(
    config: TrainingConfig,
    features: List[str],
    feature_max: Dict[str, int],
) -> nn.Module:
    """Instantiate a model for inference without CLIP embeddings."""
    if config.model_type.lower() == "mlp":
        cat_dims = [feature_max[f] for f in features]
        return MLPWithFeatureEmbeddings(
            cat_dims=cat_dims,
            emb_dims=config.emb_size,
            num_dense=0,
            layers=config.layers,
            out_dim=1,
            dropout_p=config.dropout,
            clip_emb=None,
            use_id=config.use_id,
        )
    if config.model_type.lower() == "fm":
        return FM(
            context_features=features,
            feature_max=feature_max,
            emb_size=config.emb_size,
            use_id=config.use_id,
        )
    if config.model_type.lower() == "mlprechorus":
        return MLPrechorus(
            context_features=features,
            feature_max=feature_max,
            emb_size=config.emb_size,
            layers=config.layers,
            use_id=config.use_id,
            dropout=config.dropout,
        )
    fencr_output_strategy = "adaptive_sigmoid_ui" if config.use_user_features else "adaptive_sigmoid"

    if config.model_type.lower() == "fencr":
        return FENCRStandalone(
            context_features=features,
            feature_max=feature_max,
            emb_size=config.emb_size,
            layers=config.layers,
            output_strategy=fencr_output_strategy,
            select=True,
            use_id=config.use_id,
            use_clip=False,
            clip_emb=None,
            clip_pre_select=config.clip_pre_select,
            dropout=config.dropout,
        )
    if config.model_type.lower() == "fencr_c":
        return FENCRComplete(
            context_features=features,
            feature_max=feature_max,
            emb_size=config.emb_size,
            layers=config.layers,
            output_strategy=fencr_output_strategy,
            select=True,
            use_id=config.use_id,
            use_clip=False,
            clip_emb=None,
            clip_pre_select=config.clip_pre_select,
            dropout=config.dropout,
            r_logic=getattr(config, "r_logic", 0.0),
            return_rule_outputs=getattr(config, "export_rule_outputs", False),
        )
    if config.model_type.lower() == "widedeep":
        from models import WideDeep
        return WideDeep(
            feature_max=feature_max,
            emb_size=config.emb_size,
            layers=config.layers,
            dropout=config.dropout,
            use_id=config.use_id,
        )
    raise ValueError(
        f"Unsupported model_type: {config.model_type}. Use 'mlp', 'fm', 'mlprechorus', "
        "'widedeep', 'fencr', or 'fencr_c'."
    )


def _resolve_model_feature_names(
    model: nn.Module,
    features: List[str],
    config: TrainingConfig,
) -> List[str]:
    """Determine the feature-name list for reporting."""
    if isinstance(model, (FENCRComplete, FENCRStandalone)):
        model_feature_names = list(model.context_embedding.keys())
        if config.use_clip and config.clip_pre_select:
            model_feature_names += ["clip_emb"]
        return model_feature_names
    return list(features)


def _safe_id_matrix(df: Optional[pd.DataFrame], id_col: str, cols: List[str]) -> Optional[np.ndarray]:
    """Safe id matrix."""
    if df is None or not cols:
        return None
    work = df[[id_col] + cols].drop_duplicates(subset=[id_col], keep="first").copy()
    work = work.fillna(0)
    max_id = int(work[id_col].max()) if not work.empty else 0
    matrix = np.zeros((max_id + 1, len(cols)), dtype=np.float32)
    ids = work[id_col].astype(int).to_numpy()
    vals = work[cols].to_numpy(dtype=np.float32)
    matrix[ids] = vals
    return matrix


def _max_neg_item_id(df: Optional[pd.DataFrame]) -> int:
    """Max neg item id."""
    if df is None or "neg_items" not in df.columns:
        return -1
    max_val = -1
    for raw in df["neg_items"].tolist():
        for iid in parse_neg_items(raw):
            if iid > max_val:
                max_val = iid
    return max_val


def _build_candidate_feature_spec(
    features: List[str],
    base_df: pd.DataFrame,
    item_meta: Optional[pd.DataFrame],
    user_meta: Optional[pd.DataFrame],
    insight_df: Optional[pd.DataFrame],
    packing_df: Optional[pd.DataFrame],
    item_max_from_negs: int = -1,
) -> CandidateFeatureSpec:
    """Assemble feature indexes and metadata matrices for candidate-set batches."""
    base_cols = [c for c in base_df.columns if c not in ("label", "neg_items")]
    base_cols = [c for c in base_cols if c not in BYTEDANCE_TO_DROP]
    base_cols = [c for c in base_cols if c in features or c in ("user_id", "item_id")]

    context_cols = [c for c in base_cols if c not in ("user_id", "item_id") and c in features]
    item_meta_cols = [c for c in (item_meta.columns if item_meta is not None else []) if c != "item_id" and c in features]
    user_meta_cols = [c for c in (user_meta.columns if user_meta is not None else []) if c != "user_id" and c in features]
    insight_cols = [c for c in (insight_df.columns if insight_df is not None else []) if c != "item_id" and c in features]
    packing_cols = [c for c in (packing_df.columns if packing_df is not None else []) if c != "item_id" and c in features]

    feature_idx = {name: idx for idx, name in enumerate(features)}
    context_feature_idx = np.array([feature_idx[c] for c in context_cols if c in feature_idx], dtype=np.int64)
    item_meta_feature_idx = np.array([feature_idx[c] for c in item_meta_cols if c in feature_idx], dtype=np.int64)
    user_meta_feature_idx = np.array([feature_idx[c] for c in user_meta_cols if c in feature_idx], dtype=np.int64)
    insight_feature_idx = np.array([feature_idx[c] for c in insight_cols if c in feature_idx], dtype=np.int64)
    packing_feature_idx = np.array([feature_idx[c] for c in packing_cols if c in feature_idx], dtype=np.int64)

    item_meta_matrix = _safe_id_matrix(item_meta, "item_id", item_meta_cols)
    user_meta_matrix = _safe_id_matrix(user_meta, "user_id", user_meta_cols)
    insight_matrix = _safe_id_matrix(insight_df, "item_id", insight_cols)
    packing_matrix = _safe_id_matrix(packing_df, "item_id", packing_cols)

    def _pad_item_matrix(matrix: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Pad item matrix."""
        if matrix is None:
            return None
        if item_max_from_negs >= matrix.shape[0]:
            pad_rows = item_max_from_negs + 1 - matrix.shape[0]
            return np.pad(matrix, ((0, pad_rows), (0, 0)), mode="constant")
        return matrix

    # Extend item-based matrices if neg items exceed meta max id.
    item_meta_matrix = _pad_item_matrix(item_meta_matrix)
    insight_matrix = _pad_item_matrix(insight_matrix)
    packing_matrix = _pad_item_matrix(packing_matrix)

    user_id_idx = feature_idx.get("user_id")
    item_id_idx = feature_idx.get("item_id")

    # Feature max values from available sources.
    feature_max: Dict[str, int] = {}
    for feat in features:
        source_val = None
        if feat in base_df.columns:
            col = base_df[feat]
            if col.dtype.kind in ("i", "u"):
                source_val = col.max()
            elif col.dtype.kind == "f":
                source_val = int(col.max())
        if source_val is None:
            for df in (item_meta, user_meta, insight_df, packing_df):
                if df is not None and feat in df.columns:
                    source_val = int(df[feat].max())
                    break
        if source_val is None:
            feature_max[feat] = 1
        else:
            feature_max[feat] = int(source_val) + 1

    if "item_id" in feature_max and item_max_from_negs >= 0:
        feature_max["item_id"] = max(feature_max["item_id"], item_max_from_negs + 1)

    return CandidateFeatureSpec(
        features=features,
        base_cols=base_cols,
        context_cols=context_cols,
        context_feature_idx=context_feature_idx,
        item_meta_cols=item_meta_cols,
        item_meta_feature_idx=item_meta_feature_idx,
        user_meta_cols=user_meta_cols,
        user_meta_feature_idx=user_meta_feature_idx,
        insight_cols=insight_cols,
        insight_feature_idx=insight_feature_idx,
        packing_cols=packing_cols,
        packing_feature_idx=packing_feature_idx,
        user_id_idx=user_id_idx,
        item_id_idx=item_id_idx,
        item_meta_matrix=item_meta_matrix,
        user_meta_matrix=user_meta_matrix,
        insight_matrix=insight_matrix,
        packing_matrix=packing_matrix,
        feature_max=feature_max,
    )


def _build_candidate_collate(
    spec: CandidateFeatureSpec,
    dataset: CandidateSetDataset,
    return_grouped: bool = False,
):
    """Build a collate function to materialize candidate-set batches."""
    def _build_feature_row(user_id: int, cand_item: int, context_row: Optional[np.ndarray]) -> np.ndarray:
        """Build feature row."""
        feat_row = np.zeros(len(spec.features), dtype=np.float32)
        if spec.user_id_idx is not None:
            feat_row[spec.user_id_idx] = user_id
        if spec.item_id_idx is not None:
            feat_row[spec.item_id_idx] = cand_item
        if spec.context_feature_idx.size and context_row is not None:
            feat_row[spec.context_feature_idx] = context_row
        if spec.user_meta_matrix is not None and spec.user_meta_feature_idx.size:
            if user_id < spec.user_meta_matrix.shape[0]:
                feat_row[spec.user_meta_feature_idx] = spec.user_meta_matrix[user_id]
        if spec.item_meta_matrix is not None and spec.item_meta_feature_idx.size:
            if cand_item < spec.item_meta_matrix.shape[0]:
                feat_row[spec.item_meta_feature_idx] = spec.item_meta_matrix[cand_item]
        if spec.insight_matrix is not None and spec.insight_feature_idx.size:
            if cand_item < spec.insight_matrix.shape[0]:
                feat_row[spec.insight_feature_idx] = spec.insight_matrix[cand_item]
        if spec.packing_matrix is not None and spec.packing_feature_idx.size:
            if cand_item < spec.packing_matrix.shape[0]:
                feat_row[spec.packing_feature_idx] = spec.packing_matrix[cand_item]
        return feat_row

    def collate(batch_indices: List[int]):
        """Collate."""
        if not return_grouped:
            rows = []
            labels = []
            for idx in batch_indices:
                user_id = int(dataset.user_ids[idx])
                pos_item_id = int(dataset.pos_item_ids[idx])
                negs = dataset.neg_items[idx] if dataset.neg_items is not None else []
                if dataset.has_neg_items:
                    cand_items = [pos_item_id] + list(negs)
                    cand_labels = [1] + [0] * len(negs)
                else:
                    cand_items = [pos_item_id]
                    if dataset.labels is not None:
                        cand_labels = [float(dataset.labels[idx])]
                    else:
                        cand_labels = [0.0]

                context_row = dataset.context_values[idx] if dataset.context_values is not None else None
                for cand_item, cand_label in zip(cand_items, cand_labels):
                    rows.append(_build_feature_row(user_id, cand_item, context_row))
                    labels.append(cand_label)

            xb = torch.tensor(np.asarray(rows, dtype=np.float32))
            yb = torch.tensor(np.asarray(labels, dtype=np.float32))
            return xb, yb

        # Grouped: [B, S, F] with padding for variable negatives.
        batch_rows = []
        batch_labels = []
        max_len = 1
        for idx in batch_indices:
            negs = dataset.neg_items[idx] if dataset.neg_items is not None else []
            max_len = max(max_len, 1 + len(negs))

        for idx in batch_indices:
            user_id = int(dataset.user_ids[idx])
            pos_item_id = int(dataset.pos_item_ids[idx])
            negs = dataset.neg_items[idx] if dataset.neg_items is not None else []
            cand_items = [pos_item_id] + list(negs)
            cand_labels = [1] + [0] * len(negs)
            context_row = dataset.context_values[idx] if dataset.context_values is not None else None

            row_feats = []
            row_labels = []
            for cand_item, cand_label in zip(cand_items, cand_labels):
                row_feats.append(_build_feature_row(user_id, cand_item, context_row))
                row_labels.append(float(cand_label))

            pad_needed = max_len - len(row_feats)
            if pad_needed > 0:
                row_feats.extend([np.zeros(len(spec.features), dtype=np.float32)] * pad_needed)
                row_labels.extend([0.0] * pad_needed)

            batch_rows.append(row_feats)
            batch_labels.append(row_labels)

        xb = torch.tensor(np.asarray(batch_rows, dtype=np.float32))
        yb = torch.tensor(np.asarray(batch_labels, dtype=np.float32))
        return xb, yb

    return collate


def _read_table_auto(path: Path) -> pd.DataFrame:
    """Read a table trying tab first, then comma if required columns are missing."""
    df = pd.read_csv(path, sep="\t")
    if df.shape[1] == 1:
        try:
            df = pd.read_csv(path, sep=",")
        except Exception:
            pass
    df.columns = [c.strip() for c in df.columns]
    return df


def _feature_max_from_fencr_ckpt(ckpt_path: str) -> Dict[str, int]:
    """Derive feature cardinalities from a FENCR checkpoint's embedding tables."""
    sd = torch.load(ckpt_path, map_location="cpu")
    feature_max: Dict[str, int] = {}
    for key, tensor in sd.items():
        if key.startswith("context_embedding.") and key.endswith(".weight") and tensor.dim() == 2:
            parts = key.split(".")
            if len(parts) >= 3:
                feat = parts[1]
                feature_max[feat] = int(tensor.size(0))
    return feature_max


def _resolve_inference_path(path: str, dataset: str) -> Path:
    """Resolve inference file path, allowing dataset-relative shortcuts."""
    candidate = Path(path)
    if candidate.exists():
        return candidate
    dataset_path = Path("..") / "data" / dataset / path
    if dataset_path.exists():
        return dataset_path
    cwd_path = Path("data") / dataset / path
    if cwd_path.exists():
        return cwd_path
    raise FileNotFoundError(
        f"Inference file not found at '{path}', '{dataset_path}', or '{cwd_path}'. "
        "Provide a correct relative/absolute path."
    )


def _load_inference_users(config: TrainingConfig) -> Tuple[pd.DataFrame, bool, Path]:
    """Load inference users either from an explicit file or directly from dataset user_meta."""
    dataset_dir = resolve_dataset_dir(config.dataset)
    from_user_meta = bool(getattr(config, "inference_all_users_from_meta", False))
    if from_user_meta:
        user_path = dataset_dir / "user_meta.csv"
        if not user_path.exists():
            raise FileNotFoundError(f"user_meta.csv not found for inference-all-users mode: {user_path}")
    else:
        if not config.inference_user_file:
            raise ValueError("inference_user_file must be provided unless inference_all_users_from_meta is enabled.")
        user_path = _resolve_inference_path(config.inference_user_file, config.dataset)

    users = _read_table_auto(user_path)
    if "user_id" not in users.columns:
        source_name = "user_meta.csv" if from_user_meta else "inference_user_file"
        raise KeyError(f"{source_name} must include 'user_id'.")
    drop_cols = [c for c in BYTEDANCE_TO_DROP if c in users.columns]
    if drop_cols:
        users = users.drop(columns=drop_cols)
    users = users.drop_duplicates(subset=["user_id"], keep="first").reset_index(drop=True)
    return users, from_user_meta, dataset_dir


def create_training_state(config: TrainingConfig) -> TrainingState:
    """Create training state."""
    use_chunked_test = bool(getattr(config, "test_only_run", False) and getattr(config, "test_chunk_size", None))
    train, dev, test, iid2clip = prepare_data(config, load_test=True)
    #import pdb; pdb.set_trace()
    if config.loss_type.lower() == "bpr" and not getattr(config, "test_only_run", False):
        if "neg_items" in train.columns:
            neg_counts = train["neg_items"].apply(lambda x: len(parse_neg_items(x)))
            missing_neg = train.loc[neg_counts == 0, "user_id"].nunique()
            if missing_neg:
                print(f"Warning: {missing_neg} users have empty neg_items for BPR candidate-set training")
        else:
            print("Warning: BPR candidate-set training expects neg_items column in train data")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_df = train if not train.empty else (dev if not dev.empty else test)
    if base_df is None or base_df.empty:
        raise ValueError("Candidate-set loader requires non-empty train/dev/test data.")
    item_meta = getattr(config, "_item_meta_df", None) if config.use_item_features else None
    user_meta = getattr(config, "_user_meta_df", None) if config.use_user_features else None
    insight_df = getattr(config, "_insight_df", None) if config.use_insights else None
    packing_df = getattr(config, "_packing_df", None) if config.use_packing else None

    features = _collect_features(base_df, item_meta, user_meta, insight_df, packing_df, BYTEDANCE_TO_DROP)
    features = _filter_id_features(features, config)

    if use_chunked_test:
        raise ValueError("Chunked test-only evaluation is not supported with candidate sets.")
    item_max_from_negs = max(
        _max_neg_item_id(train),
        _max_neg_item_id(dev),
        _max_neg_item_id(test) if test is not None else -1,
    )
    spec = _build_candidate_feature_spec(
        features=features,
        base_df=base_df,
        item_meta=getattr(config, "_item_meta_df", None) if config.use_item_features else None,
        user_meta=getattr(config, "_user_meta_df", None) if config.use_user_features else None,
        insight_df=getattr(config, "_insight_df", None) if config.use_insights else None,
        packing_df=getattr(config, "_packing_df", None) if config.use_packing else None,
        item_max_from_negs=item_max_from_negs,
    )
    train_loader, train_eval_loader, val_loader, test_loader = _build_candidate_loaders(
        train, dev, test, spec, config
    )

    feature_max = spec.feature_max

    # Mitigate ID OOD between train and train_agg by expanding ID vocab sizes
    # with max IDs observed in train_agg when that split is available.
    train_agg_path = resolve_dataset_dir(config.dataset) / "train_agg.csv"
    if train_agg_path.exists():
        try:
            train_agg = _read_table_auto(train_agg_path)
            if "user_id" in feature_max and "user_id" in train_agg.columns and not train_agg.empty:
                feature_max["user_id"] = max(feature_max["user_id"], int(train_agg["user_id"].max()) + 1)
            if "item_id" in feature_max and "item_id" in train_agg.columns and not train_agg.empty:
                feature_max["item_id"] = max(feature_max["item_id"], int(train_agg["item_id"].max()) + 1)
        except Exception as exc:
            print(f"[create_training_state] Warning: failed to read train_agg IDs from '{train_agg_path}': {exc}")

    clip_emb_tensor = None
    if config.use_clip and iid2clip is not None:
        max_item_id = max(iid2clip.keys())
        if "item_id" in feature_max:
            max_item_id = max(max_item_id, int(feature_max["item_id"]) - 1)
        clip_dim = len(next(iter(iid2clip.values())))
        clip_emb_tensor = torch.zeros(max_item_id + 1, clip_dim, dtype=torch.float32)
        for iid, clip_vec in iid2clip.items():
            clip_emb_tensor[iid] = torch.tensor(clip_vec, dtype=torch.float32)

    model = _build_model(config, features, feature_max, clip_emb_tensor).to(device)
    model_feature_names = _resolve_model_feature_names(model, features, config)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    criterion = BPRLoss() if config.loss_type.lower() == "bpr" else nn.BCEWithLogitsLoss()

    return TrainingState(
        config=config,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        train_eval_loader=train_eval_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        features=features,
        feature_names=model_feature_names,
        cat_dims=list(feature_max.values()),
        iid2clip=iid2clip,
        train_df=train,
        dev_df=dev,
        test_df=None if use_chunked_test else test,
    )


def create_test_state(config: TrainingConfig, ckpt_path: Optional[str] = None) -> TrainingState:
    """Build a lightweight state for test-only evaluation (no train/dev loading)."""
    config.test_only_run = True
    dataset_dir = resolve_dataset_dir(config.dataset)
    test_path = dataset_dir / config.test_file
    if not test_path.exists():
        raise FileNotFoundError(f"Test split not found at {test_path}")

    # Load optional meta
    item_meta = user_meta = insight_df = packing_df = None
    if config.use_item_features:
        meta_path = dataset_dir / "item_meta.csv"
        if meta_path.exists():
            item_meta = pd.read_csv(meta_path, sep="\t")
            if "item_id" in item_meta.columns:
                item_meta = item_meta.drop_duplicates(subset=["item_id"], keep="first")
                drop_cols = [c for c in BYTEDANCE_TO_DROP if c in item_meta.columns]
                if drop_cols:
                    item_meta = item_meta.drop(columns=drop_cols)
    if config.use_user_features:
        user_path = dataset_dir / "user_meta.csv"
        if user_path.exists():
            user_meta = pd.read_csv(user_path, sep="\t")
            drop_cols = [c for c in BYTEDANCE_TO_DROP if c in user_meta.columns]
            if drop_cols:
                user_meta = user_meta.drop(columns=drop_cols)
    if config.use_insights:
        insight_path = dataset_dir / "item_insights.csv"
        if insight_path.exists():
            insight_df = pd.read_csv(insight_path, sep="\t")
            if "item_id" in insight_df.columns:
                feat_cols = [c for c in insight_df.columns if c != "item_id"]
                if config.insight_feature_limit is not None and config.insight_feature_limit > 0:
                    feat_cols = feat_cols[: config.insight_feature_limit]
                insight_df = insight_df[["item_id"] + feat_cols]
    if config.use_packing:
        packing_path = dataset_dir / "item_packing.csv"
        if packing_path.exists():
            packing_df = pd.read_csv(packing_path, sep="\t")
            if "item_id" in packing_df.columns:
                feat_cols = [c for c in packing_df.columns if c != "item_id"]
                if config.packing_feature_limit is not None and config.packing_feature_limit > 0:
                    feat_cols = feat_cols[: config.packing_feature_limit]
                packing_df = packing_df[["item_id"] + feat_cols]

    test = pd.read_csv(test_path, sep="\t")
    iid2clip = None

    if "neg_items" not in test.columns:
        raise ValueError(
            "[prepare_data] Test split missing 'neg_items'. Dev/test must include sampled negatives."
        )
    test = filter_candidate_sets(
        test,
        expected_negatives=None if config.allow_variable_negatives else config.test_neg,
        split_name="test",
        allow_variable_negatives=config.allow_variable_negatives,
        max_negatives=config.eval_max_neg,
    )

    if getattr(config, "test_region", "all") and str(config.test_region).lower() != "all":
        region_col = "i_region_c"
        if region_col not in test.columns:
            if item_meta is None or region_col not in item_meta.columns:
                raise ValueError(
                    f"[prepare_data] Cannot filter by region: column '{region_col}' not available in test data or item_meta."
                )
            region_lookup = item_meta[["item_id", region_col]].drop_duplicates(subset=["item_id"])
            test = test.merge(region_lookup, on="item_id", how="left")
        region_code, region_name = _resolve_region_identifier(config.test_region)
        before = len(test)
        test = test[test[region_col] == region_code].copy()
        if test.empty:
            raise ValueError(
                f"[prepare_data] No test samples found for region '{region_name}' (code={region_code})."
            )
        config.test_region = region_name
        config.test_region_code = region_code
        print(f"[prepare_data] Filtered test split by campaign region '{region_name}' (code={region_code}): "
              f"{before} -> {len(test)} rows.")

    drop_cols = [col for col in BYTEDANCE_TO_DROP if col in test.columns]
    if drop_cols:
        test = test.drop(columns=drop_cols)
    elif "time" in test.columns:
        test = test.drop(columns=["time"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Features: prefer checkpoint-defined order for FENCR
    if ckpt_path and config.model_type.lower() in ["fencr", "fencr_c"]:
        ckpt_feature_max = _feature_max_from_fencr_ckpt(ckpt_path)
        features = list(ckpt_feature_max.keys())
    else:
        features = _collect_features(
            test,
            item_meta,
            user_meta,
            insight_df,
            packing_df,
            BYTEDANCE_TO_DROP,
            ensure_item_id=True,
        )
    if "item_id" not in features:
        features = ["item_id"] + features
    if "item_id" not in test.columns:
        test["item_id"] = 0

    item_max_from_negs = _max_neg_item_id(test)
    spec = _build_candidate_feature_spec(
        features=features,
        base_df=test,
        item_meta=item_meta if config.use_item_features else None,
        user_meta=user_meta if config.use_user_features else None,
        insight_df=insight_df if config.use_insights else None,
        packing_df=packing_df if config.use_packing else None,
        item_max_from_negs=item_max_from_negs,
    )
    feature_max = spec.feature_max
    if ckpt_path and config.model_type.lower() in ["fencr", "fencr_c"]:
        feature_max.update(_feature_max_from_fencr_ckpt(ckpt_path))

    model = _build_model(config, features, feature_max, iid2clip).to(device)
    model_feature_names = _resolve_model_feature_names(model, features, config)

    criterion = BPRLoss() if config.loss_type.lower() == "bpr" else nn.BCEWithLogitsLoss()
    test_ds = CandidateSetDataset(test, spec.base_cols)
    collate_fn = _build_candidate_collate(
        spec,
        test_ds,
        return_grouped=config.loss_type.lower() == "bpr",
    )
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    return TrainingState(
        config=config,
        model=model,
        optimizer=None,
        criterion=criterion,
        train_loader=None,
        train_eval_loader=None,
        val_loader=None,
        test_loader=test_loader,
        device=device,
        features=features,
        feature_names=model_feature_names,
        cat_dims=list(feature_max.values()),
        iid2clip=iid2clip,
        train_df=None,
        dev_df=None,
        test_df=test,
    )


def create_inference_state(config: TrainingConfig, ckpt_path: Optional[str] = None) -> TrainingState:
    """Create a lightweight state for inference-only (interaction or cartesian) scoring."""
    if config.inference_interaction_file:
        interaction_path = _resolve_inference_path(config.inference_interaction_file, config.dataset)
        df = _read_table_auto(interaction_path)
        if "user_id" not in df.columns:
            raise KeyError("inference_interaction_file must include 'user_id'.")
        if "item_id" not in df.columns:
            raise KeyError("inference_interaction_file must include 'item_id'.")
        if "neg_items" in df.columns:
            df = df.drop(columns=["neg_items"])
        if "label" not in df.columns:
            df["label"] = 0.0

        dataset_dir = resolve_dataset_dir(config.dataset)
        item_meta = user_meta = insight_df = packing_df = None
        if config.use_item_features:
            meta_path = dataset_dir / "item_meta.csv"
            if meta_path.exists():
                item_meta = _read_table_auto(meta_path)
                if "item_id" in item_meta.columns:
                    item_meta = item_meta.drop_duplicates(subset=["item_id"], keep="first")
                    drop_cols = [c for c in BYTEDANCE_TO_DROP if c in item_meta.columns]
                    if drop_cols:
                        item_meta = item_meta.drop(columns=drop_cols)
        if config.use_user_features:
            user_path = dataset_dir / "user_meta.csv"
            if user_path.exists():
                user_meta = _read_table_auto(user_path)
                drop_cols = [c for c in BYTEDANCE_TO_DROP if c in user_meta.columns]
                if drop_cols:
                    user_meta = user_meta.drop(columns=drop_cols)
        if config.use_insights:
            insight_path = dataset_dir / "item_insights.csv"
            if insight_path.exists():
                insight_df = _read_table_auto(insight_path)
                if "item_id" in insight_df.columns:
                    feature_cols = [c for c in insight_df.columns if c != "item_id"]
                    if config.insight_feature_limit is not None and config.insight_feature_limit > 0:
                        feature_cols = feature_cols[: config.insight_feature_limit]
                    insight_df = insight_df[["item_id"] + feature_cols]
        if config.use_packing:
            packing_path = dataset_dir / "item_packing.csv"
            if packing_path.exists():
                packing_df = _read_table_auto(packing_path)
                if "item_id" in packing_df.columns:
                    feature_cols = [c for c in packing_df.columns if c != "item_id"]
                    if config.packing_feature_limit is not None and config.packing_feature_limit > 0:
                        feature_cols = feature_cols[: config.packing_feature_limit]
                    packing_df = packing_df[["item_id"] + feature_cols]

        drop_cols = [c for c in BYTEDANCE_TO_DROP if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)

        features = _collect_features(
            df,
            item_meta,
            user_meta,
            insight_df,
            packing_df,
            BYTEDANCE_TO_DROP,
            ensure_item_id=True,
        )

        ckpt_feature_max: Dict[str, int] = {}
        if ckpt_path and config.model_type.lower() in ["fencr", "fencr_c"]:
            ckpt_feature_max = _feature_max_from_fencr_ckpt(ckpt_path)
            features = list(ckpt_feature_max.keys())

        if not config.use_id and not ckpt_feature_max:
            features = _filter_id_features(features, config)

        if "item_id" not in features:
            features = ["item_id"] + features
        if "item_id" not in df.columns:
            df["item_id"] = 0
        if "user_id" not in df.columns:
            df["user_id"] = 0

        item_max_from_negs = _max_neg_item_id(df)
        spec = _build_candidate_feature_spec(
            features=features,
            base_df=df,
            item_meta=item_meta,
            user_meta=user_meta,
            insight_df=insight_df,
            packing_df=packing_df,
            item_max_from_negs=item_max_from_negs,
        )
        feature_max = spec.feature_max
        if ckpt_feature_max:
            feature_max.update(ckpt_feature_max)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = _build_inference_model(config, features, feature_max).to(device)
        model_feature_names = _resolve_model_feature_names(model, features, config)

        test_ds = CandidateSetDataset(df, spec.base_cols)
        collate_fn = _build_candidate_collate(
            spec,
            test_ds,
            return_grouped=config.loss_type.lower() == "bpr",
        )
        test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

        criterion = BPRLoss() if config.loss_type.lower() == "bpr" else nn.BCEWithLogitsLoss()
        return TrainingState(
            config=config,
            model=model,
            optimizer=None,
            criterion=criterion,
            train_loader=None,
            train_eval_loader=None,
            val_loader=None,
            test_loader=test_loader,
            device=device,
            features=features,
            feature_names=model_feature_names,
            cat_dims=list(feature_max.values()),
            iid2clip=None,
            train_df=None,
            dev_df=None,
            test_df=df,
        )

    if not config.inference_item_file:
        raise ValueError("inference_item_file must be provided for inference_only.")

    users, users_from_meta, dataset_dir = _load_inference_users(config)
    item_path = _resolve_inference_path(config.inference_item_file, config.dataset)
    items = _read_table_auto(item_path)
    if "item_id" not in items.columns:
        raise KeyError("inference_item_file must include 'item_id'.")

    # Optional meta merges
    if config.use_user_features and not users_from_meta:
        user_meta_path = dataset_dir / "user_meta.csv"
        if user_meta_path.exists():
            user_meta_df = _read_table_auto(user_meta_path)
            drop_cols = [c for c in BYTEDANCE_TO_DROP if c in user_meta_df.columns]
            if drop_cols:
                user_meta_df = user_meta_df.drop(columns=drop_cols)
            if "user_id" in user_meta_df.columns:
                users = users.merge(user_meta_df.drop_duplicates(subset=["user_id"]), on="user_id", how="left")
    if config.use_item_features:
        meta_path = dataset_dir / "item_meta.csv"
        if meta_path.exists():
            meta_df = _read_table_auto(meta_path)
            if "item_id" in meta_df.columns:
                meta_df = meta_df.drop_duplicates(subset=["item_id"], keep="first")
                drop_cols = [c for c in BYTEDANCE_TO_DROP if c in meta_df.columns]
                if drop_cols:
                    meta_df = meta_df.drop(columns=drop_cols)
                items = items.merge(meta_df, on="item_id", how="left")
    if config.use_insights:
        insight_path = dataset_dir / "item_insights.csv"
        if insight_path.exists():
            insight_df = _read_table_auto(insight_path)
            if "item_id" in insight_df.columns:
                feature_cols = [c for c in insight_df.columns if c != "item_id"]
                if config.insight_feature_limit is not None and config.insight_feature_limit > 0:
                    feature_cols = feature_cols[: config.insight_feature_limit]
                insight_df = insight_df[["item_id"] + feature_cols]
                items = items.merge(insight_df, on="item_id", how="left")
    if config.use_packing:
        packing_path = dataset_dir / "item_packing.csv"
        if packing_path.exists():
            packing_df = _read_table_auto(packing_path)
            if "item_id" in packing_df.columns:
                feature_cols = [c for c in packing_df.columns if c != "item_id"]
                if config.packing_feature_limit is not None and config.packing_feature_limit > 0:
                    feature_cols = feature_cols[: config.packing_feature_limit]
                packing_df = packing_df[["item_id"] + feature_cols]
                items = items.merge(packing_df, on="item_id", how="left")

    # Build feature list: prefer checkpoint-defined features for FENCR to match embeddings.
    features = _collect_inference_features(users, items, BYTEDANCE_TO_DROP, ensure_item_id=True)

    ckpt_feature_max: Dict[str, int] = {}
    if ckpt_path and config.model_type.lower() in ["fencr", "fencr_c"]:
        ckpt_feature_max = _feature_max_from_fencr_ckpt(ckpt_path)
        features = list(ckpt_feature_max.keys())

    if not config.use_id and not ckpt_feature_max:
        features = _filter_id_features(features, config)

    if "item_id" not in features:
        features = ["item_id"] + features
    if "item_id" not in items.columns:
        items["item_id"] = 0

    # Ensure all checkpoint features exist in data
    for feat in features:
        if feat not in users.columns and feat not in items.columns:
            if feat.startswith("u_") or feat == "user_id":
                users[feat] = 0
            else:
                items[feat] = 0

    # Prefer feature cardinalities derived from checkpoint for FENCR to match embeddings.
    feature_max: Dict[str, int] = {}
    for col in features:
        if col in ckpt_feature_max:
            feature_max[col] = ckpt_feature_max[col]
            continue
        if col in users.columns:
            feature_max[col] = int(users[col].max()) + 1 if not users.empty else 1
        elif col in items.columns:
            feature_max[col] = int(items[col].max()) + 1 if not items.empty else 1
        else:
            feature_max[col] = 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_inference_model(config, features, feature_max).to(device)
    model_feature_names = _resolve_model_feature_names(model, features, config)

    dummy_loader = None
    return TrainingState(
        config=config,
        model=model,
        optimizer=None,
        criterion=None,
        train_loader=dummy_loader,
        train_eval_loader=dummy_loader,
        val_loader=dummy_loader,
        test_loader=dummy_loader,
        device=device,
        features=features,
        feature_names=model_feature_names,
        cat_dims=list(feature_max.values()),
        iid2clip=None,
        train_df=None,
        dev_df=None,
        test_df=None,
    )


__all__ = [
    "CandidateFeatureSpec",
    "CandidateSetDataset",
    "TrainingState",
    "BPRLoss",
    "_build_candidate_collate",
    "_build_candidate_feature_spec",
    "_collect_features",
    "_collect_inference_features",
    "_filter_id_features",
    "_load_inference_users",
    "_read_table_auto",
    "_resolve_inference_path",
    "_feature_max_from_fencr_ckpt",
    "create_inference_state",
    "create_test_state",
    "create_training_state",
]
