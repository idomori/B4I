import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from sklearn.metrics import roc_auc_score as _sk_roc_auc_score
except ImportError:
    _sk_roc_auc_score = None

from config import TrainingConfig, build_checkpoint_path, build_legacy_checkpoint_path
from data_utils import BYTEDANCE_TO_DROP, _load_campaign_region_mapping, unroll_negatives
from models import (
    FENCRComplete,
    FENCRStandalone,
    FM,
    MLPrechorus,
    MLPWithFeatureEmbeddings,
    WideDeep,
)
from io_utils import (
    apply_pointwise_rank_output,
    _group_boundaries_from_labels,
    _prepare_output_path,
    save_feature_importance_json,
    save_feature_importance_records,
    save_pointwise_predictions,
    save_rec_results_like_rechorus,
)
from state import TrainingState, BPRLoss, _load_inference_users, _read_table_auto, _resolve_inference_path


def tensor_to_feed_dict(xb, features):
    """Tensor to feed dict."""
    feed_dict = {}
    for i, feature in enumerate(features):
        feature_tensor = xb[:, i]
        if feature.endswith("_id") or feature.endswith("_c"):
            feature_tensor = feature_tensor.long()
        else:
            feature_tensor = feature_tensor.float()
        if feature_tensor.dim() == 1:
            feature_tensor = feature_tensor.unsqueeze(1)
        feed_dict[feature] = feature_tensor
    return feed_dict


def _save_checkpoint_pair(model: nn.Module, primary_path: str, compatibility_path: Optional[str] = None) -> None:
    state_dict = model.state_dict()
    torch.save(state_dict, primary_path)
    if compatibility_path and compatibility_path != primary_path:
        torch.save(state_dict, compatibility_path)


class FeatureImportanceCollector:
    """Accumulates per-sample feature importance vectors plus optional metadata."""
    def __init__(self) -> None:
        """Initialize the instance."""
        self._sum: Optional[torch.Tensor] = None
        self._count: int = 0
        self._values: List[np.ndarray] = []
        self._user_ids: List[np.ndarray] = []
        self._item_ids: List[np.ndarray] = []

    def add(
        self,
        fi_batch: torch.Tensor,
        user_ids: Optional[torch.Tensor] = None,
        item_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """Accumulate feature-importance rows and optional user/item ids."""
        if fi_batch is None or fi_batch.numel() == 0:
            return
        fi_cpu = fi_batch.detach().to("cpu", torch.float32)
        if self._sum is None:
            self._sum = torch.zeros(fi_cpu.size(1), dtype=torch.float64)
        self._sum += fi_cpu.to(torch.float64).sum(dim=0)
        self._count += fi_cpu.size(0)
        self._values.append(fi_cpu.numpy())
        if user_ids is not None:
            user_arr = user_ids.detach().to("cpu").view(-1).numpy()
            self._user_ids.append(user_arr)
        if item_ids is not None:
            item_arr = item_ids.detach().to("cpu").view(-1).numpy()
            self._item_ids.append(item_arr)

    def finalize(self) -> Tuple[Optional[np.ndarray], Optional[Dict[str, np.ndarray]]]:
        """Finalize."""
        if self._count == 0 or self._sum is None:
            return None, None
        mean = (self._sum / self._count).to(torch.float32).numpy()
        values = np.concatenate(self._values, axis=0) if self._values else None
        detail: Optional[Dict[str, np.ndarray]] = None
        if values is not None and values.size > 0:
            detail = {"values": values}
            if self._user_ids:
                detail["user_id"] = np.concatenate(self._user_ids, axis=0)
            if self._item_ids:
                detail["item_id"] = np.concatenate(self._item_ids, axis=0)
        return mean, detail


def _extract_batch_metadata(
    xb: torch.Tensor,
    user_idx: Optional[int],
    item_idx: Optional[int],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Extract user/item id metadata for feature-importance logging."""
    if xb is None or xb.numel() == 0:
        return None, None
    dims = xb.dim()
    user_vals = None
    item_vals = None
    if user_idx is not None:
        if dims == 2:
            user_vals = xb[:, user_idx]
        elif dims == 3:
            user_vals = xb[:, 0, user_idx]
    if item_idx is not None:
        if dims == 2:
            item_vals = xb[:, item_idx]
        else:
            # Multiple candidate items live inside BPR groups; skip to avoid
            # mismatching feature-importance rows with item ids.
            item_vals = None
    if user_vals is not None:
        user_vals = user_vals.to(torch.int64)
    if item_vals is not None:
        item_vals = item_vals.to(torch.int64)
    return user_vals, item_vals


def _find_feature_index(features: Sequence[str], name: str) -> Optional[int]:
    """Find feature index."""
    try:
        return features.index(name)
    except ValueError:
        return None


def _select_loader(state: "TrainingState", train: bool, eval_split: str) -> DataLoader:
    """Select loader."""
    if train:
        return state.train_loader
    if eval_split == "val":
        return state.val_loader
    if eval_split == "train":
        return state.train_eval_loader
    return state.test_loader


def _invoke_model_with_dict(model: nn.Module, feed_dict: Dict[str, torch.Tensor]):
    """Invoke model with dict."""
    if hasattr(model, "forward_with_dict"):
        return model.forward_with_dict(feed_dict)
    return model(feed_dict)


def _apply_rule_topk(
    rule_emb: torch.Tensor,
    rule_logits: torch.Tensor,
    topk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Filter rule embeddings/logits to the top-k per sample."""
    if topk is None or int(topk) <= 0:
        return rule_emb, rule_logits
    k = min(int(topk), rule_logits.size(-1))
    if k <= 0:
        return rule_emb, rule_logits
    vals, idx = torch.topk(rule_logits, k, dim=-1)
    if rule_emb.dim() == 4:
        idx_exp = idx.unsqueeze(-1).expand(-1, -1, -1, rule_emb.size(-1))
        emb = torch.gather(rule_emb, dim=2, index=idx_exp)
    elif rule_emb.dim() == 3:
        idx_exp = idx.unsqueeze(-1).expand(-1, -1, rule_emb.size(-1))
        emb = torch.gather(rule_emb, dim=1, index=idx_exp)
    else:
        return rule_emb, rule_logits
    return emb, vals


def _apply_rule_topk_with_aligned(
    rule_emb: torch.Tensor,
    rule_logits: torch.Tensor,
    topk: int,
    *aligned_tensors: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, List[Optional[torch.Tensor]]]:
    """Filter rule embeddings/logits and aligned per-rule tensors to the same top-k."""
    if topk is None or int(topk) <= 0:
        return rule_emb, rule_logits, list(aligned_tensors)
    k = min(int(topk), rule_logits.size(-1))
    if k <= 0:
        return rule_emb, rule_logits, list(aligned_tensors)
    vals, idx = torch.topk(rule_logits, k, dim=-1)
    if rule_emb.dim() == 4:
        idx_exp = idx.unsqueeze(-1).expand(-1, -1, -1, rule_emb.size(-1))
        emb = torch.gather(rule_emb, dim=2, index=idx_exp)
    elif rule_emb.dim() == 3:
        idx_exp = idx.unsqueeze(-1).expand(-1, -1, rule_emb.size(-1))
        emb = torch.gather(rule_emb, dim=1, index=idx_exp)
    else:
        emb = rule_emb
    aligned = [torch.gather(tensor, dim=-1, index=idx) if tensor is not None else None for tensor in aligned_tensors]
    return emb, vals, aligned


def _extract_prediction(output):
    """Extract prediction."""
    if isinstance(output, dict):
        for key in ("prediction", "logits"):
            if key in output:
                return output[key]
        for val in output.values():
            if torch.is_tensor(val):
                return val
        raise ValueError("Model output dict is missing 'prediction' or tensor values.")
    return output


def _reduce_bpr_feature_importance(
    fi: torch.Tensor, batch_size: int, group_size: int
) -> Optional[torch.Tensor]:
    """Reduce per-candidate feature importances into per-row values."""
    if fi.dim() == 3 and fi.size(0) == batch_size and fi.size(1) == group_size:
        return fi.mean(dim=1)
    if fi.dim() == 2:
        if fi.size(0) == batch_size:
            return fi
        if fi.size(0) == batch_size * group_size:
            return fi.view(batch_size, group_size, -1).mean(dim=1)
    return None


def _reduce_pointwise_feature_importance(fi: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Reduce pointwise feature importance."""
    if fi is None:
        return None
    # Pair-wise contract: per-sample feature importances must be [B, F].
    if fi.dim() == 2:
        return fi
    raise ValueError(
        f"Pointwise feature_importance must have shape [B, F]; received dim={fi.dim()} "
        f"with shape {tuple(fi.shape)}."
    )


def _collect_feature_importance(
    collector: Optional[FeatureImportanceCollector],
    fi: Optional[torch.Tensor],
    xb: torch.Tensor,
    user_idx: Optional[int],
    item_idx: Optional[int],
) -> None:
    """Store feature-importance batches with optional user/item ids."""
    if collector is None or fi is None:
        return
    user_ids, item_ids = _extract_batch_metadata(xb, user_idx, item_idx)
    collector.add(fi.detach(), user_ids=user_ids, item_ids=item_ids)


def is_rechorus_model(model):
    """Is rechorus model."""
    return isinstance(model, (FENCRComplete, FENCRStandalone, FM, MLPrechorus, WideDeep)) or hasattr(model, "context_features")


def rechorus_auc(y_true, y_pred, group_size: Optional[int] = 11) -> float:
    """Compute ReChorus AUC over candidate groups."""
    if y_true.size == 0:
        return float("nan")
    try:
        y_true = y_true.reshape(-1)
        y_pred = y_pred.reshape(-1)
        assert y_true.shape == y_pred.shape
    except Exception:
        return float("nan")

    boundaries = _group_boundaries_from_labels(y_true, group_size)
    if not boundaries:
        return float("nan")

    aucs = []
    for start, end in boundaries:
        group_true = y_true[start:end]
        group_pred = y_pred[start:end]
        if group_true.size == 0:
            continue
        pos_mask = group_true == 1
        if pos_mask.sum() == 0:
            continue
        try:
            auc = (group_pred[pos_mask].reshape(-1, 1) > group_pred[~pos_mask].reshape(1, -1)).mean()
            aucs.append(auc)
        except Exception:
            continue
    if not aucs:
        return float("nan")
    #import pdb; pdb.set_trace()
    return float(np.mean(aucs))


def sklearn_auc(y_true, y_pred) -> float:
    """Compute sklearn roc_auc if available."""
    if _sk_roc_auc_score is None:
        raise ImportError("sklearn.metrics.roc_auc_score is not available")
    return _sk_roc_auc_score(y_true, y_pred)


def rechorus_metric(y_true, y_pred, group_size: Optional[int] = 11, topk=[1, 3, 5]):
    """Compute HR/NDCG for candidate groups."""
    if y_true.size == 0:
        return {}, {}
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    assert y_true.shape == y_pred.shape

    boundaries = _group_boundaries_from_labels(y_true, group_size)
    if not boundaries:
        return {}, {}

    hr = {k: 0 for k in topk}
    ndcg = {k: 0 for k in topk}
    for start, end in boundaries:
        group_true = y_true[start:end]
        group_pred = y_pred[start:end]
        if group_true.size == 0:
            continue
        pos_indices = np.flatnonzero(group_true == 1)
        if pos_indices.size == 0:
            continue
        pos_idx = int(pos_indices[0])
        rank = int(np.argsort(-group_pred).tolist().index(pos_idx))
        for k in topk:
            if rank < k:
                hr[k] += 1
                ndcg[k] += 1 / np.log2(rank + 2)
    num_groups = len(boundaries)
    hr = {k: v / num_groups for k, v in hr.items()}
    ndcg = {k: v / num_groups for k, v in ndcg.items()}
    # import pdb; pdb.set_trace()
    return hr, ndcg


def print_split_metrics(split_name: str, auc, hr, ndcg, extras: Optional[Dict[str, Any]] = None):
    """Print metrics for a split."""
    if extras is None:
        extras = {}
    parts = []
    if auc is None:
        parts.append("auc None")
    else:
        parts.append(f"auc {auc}")
    if "rechorus_auc" in extras:
        state_val = extras["rechorus_auc"]
        if state_val is not None and not (isinstance(state_val, float) and np.isnan(state_val)):
            parts.append(f"rechorus_auc {state_val}")
    if "sklearn_auc" in extras:
        state_val = extras["sklearn_auc"]
        if state_val is not None and not (isinstance(state_val, float) and np.isnan(state_val)):
            parts.append(f"sklearn_auc {state_val}")
    parts.append(f"hr: {hr}")
    parts.append(f"ndcg: {ndcg}")
    print(f"{split_name.capitalize()}: " + ", ".join(parts))


def _init_best_metric(pre_eval: Dict[str, Any], config: TrainingConfig) -> Tuple[float, Optional[int], str]:
    """Init best metric."""
    if config.select_best_by_auc:
        try:
            best_val = float(pre_eval["val"]["auc"])
        except Exception:
            best_val = 0.0
        return best_val, None, "auc"

    monitor_k = 1
    try:
        available_ks = list(pre_eval["val"]["ndcg"].keys())
        if monitor_k not in available_ks and available_ks:
            monitor_k = int(sorted(available_ks)[0])
            print(f"Warning: val_topk does not include 1; selecting best epoch by ndcg@{monitor_k} instead.")
    except Exception:
        pass

    try:
        best_val = float(pre_eval["val"]["ndcg"][monitor_k])
    except Exception:
        best_val = 0.0
    return best_val, monitor_k, f"ndcg@{monitor_k}"


def run_epoch(state: TrainingState, topk=None, train=False, eval_split="val",
              show_progress=False, desc=None, collect_importance: bool = False,
              compute_metrics: bool = True):
    """Run one train/eval epoch and return losses, metrics, and predictions."""
    state.model.train() if train else state.model.eval()
    tot_loss = 0.0
    tot_y, tot_p = ([] if compute_metrics else None), ([] if compute_metrics else None)
    tot_logits = []

    is_bpr = isinstance(state.criterion, BPRLoss)
    use_fencr = is_rechorus_model(state.model)

    loader = _select_loader(state, train=train, eval_split=eval_split)
    #import pdb; pdb.set_trace()
    try:
        loader_len = len(loader)
    except Exception:
        loader_len = None

    fi_collector = FeatureImportanceCollector() if collect_importance else None
    user_idx = _find_feature_index(state.features, "user_id")
    item_idx = _find_feature_index(state.features, "item_id")
    export_rules = (
        (not train)
        and getattr(state.config, "export_rule_outputs", False)
        and eval_split == "test"
        and not compute_metrics
    )
    rule_outputs = None
    if export_rules:
        core_rule_count = int(getattr(state.model, "core_factor_count", 0) or 0)
        total_rule_count = int(getattr(state.model, "total_factor_count", core_rule_count) or core_rule_count)
        half_rule_count = core_rule_count // 2
        rule_symbols = ["AND"] * half_rule_count + ["OR"] * (core_rule_count - half_rule_count)
        if total_rule_count > core_rule_count:
            rule_symbols.extend(["EXTRA"] * (total_rule_count - core_rule_count))
        rule_outputs = {
            "user_id": [],
            "item_id": [],
            "rule_embeddings": [],
            "rule_logits": [],
            "rule_weights": [],
            "rule_scores": [],
            "rule_feature_mask": None,
            "rule_feature_names": np.asarray(list(getattr(state, "feature_names", [])), dtype=object),
            "rule_symbols": np.asarray(rule_symbols, dtype=object),
        }

    sample_count = 0

    def _apply_logic_regularizer(base_loss: torch.Tensor, output: Optional[dict]) -> torch.Tensor:
        """Apply logic regularizer."""
        if use_fencr and isinstance(output, dict) and "logic_regularizer" in output:
            r_logic = float(getattr(state.model, "r_logic", 0.0))
            if r_logic > 0:
                return base_loss + (r_logic * output["logic_regularizer"])
        return base_loss

    def _forward_bpr(xb: torch.Tensor, yb: torch.Tensor, compute_loss: bool):
        """Forward bpr."""
        fi_batch: Optional[torch.Tensor] = None
        if xb.dim() != 3:
            print("Warning: Expected 3D input for BPR, got 2D. Falling back to BCE.")
            feed_dict = tensor_to_feed_dict(xb, state.features)
            logits = _extract_prediction(_invoke_model_with_dict(state.model, feed_dict))
            if logits.dim() > 1:
                logits = logits.squeeze(-1)
            if compute_loss:
                loss = nn.BCEWithLogitsLoss()(logits, yb)
            else:
                loss = torch.zeros((), device=logits.device)
            return loss, yb, logits, fi_batch

        batch_size, group_size, feature_dim = xb.shape
        xb_flat = xb.view(-1, feature_dim)
        output = None
        if use_fencr:
            feed_dict = tensor_to_feed_dict(xb_flat, state.features)
            output = _invoke_model_with_dict(state.model, feed_dict)
            logits_flat = _extract_prediction(output)
            if collect_importance and isinstance(output, dict) and ("feature_importance" in output):
                fi_batch = _reduce_bpr_feature_importance(
                    output["feature_importance"],
                    batch_size,
                    group_size,
                )
        else:
            if isinstance(state.model, MLPWithFeatureEmbeddings):
                xb_flat = xb_flat.long()
            logits_flat = state.model(xb_flat)
        if logits_flat.dim() > 1:
            logits_flat = logits_flat.squeeze(-1)
        logits = logits_flat.view(batch_size, group_size)
        #import pdb; pdb.set_trace()
        if compute_loss:
            loss = _apply_logic_regularizer(state.criterion(logits), output)
        else:
            loss = torch.zeros((), device=logits.device)
        return loss, yb.view(-1), logits.view(-1), fi_batch

    def _forward_bce(xb: torch.Tensor, yb: torch.Tensor, compute_loss: bool):
        """Forward bce."""
        fi_batch: Optional[torch.Tensor] = None
        output = None
        if use_fencr:
            feed_dict = tensor_to_feed_dict(xb, state.features)
            output = state.model(feed_dict)
            #import pdb; pdb.set_trace
            logits = _extract_prediction(output)
            # Importance extraction
            if collect_importance and isinstance(output, dict):
                fi_batch = _reduce_pointwise_feature_importance(output.get("feature_importance"))
            # Rule output extraction
            if rule_outputs is not None and isinstance(output, dict):
                rule_emb = output.get("rule_embeddings")
                rule_logits = output.get("rule_logits")
                rule_weights = output.get("rule_weights")
                rule_scores = output.get("rule_scores")
                rule_feature_mask = output.get("rule_feature_mask")
                if rule_emb is not None and rule_logits is not None:
                    rule_emb, rule_logits, aligned_rule_values = _apply_rule_topk_with_aligned(
                        rule_emb,
                        rule_logits,
                        getattr(state.config, "export_rule_topk", 0),
                        rule_weights,
                        rule_scores,
                    )
                    rule_weights, rule_scores = aligned_rule_values
                    if xb.dim() == 3:
                        user_vals = xb[:, :, user_idx] if user_idx is not None else None
                        item_vals = xb[:, :, item_idx] if item_idx is not None else None
                        emb_flat = rule_emb.reshape(-1, rule_emb.size(-2), rule_emb.size(-1))
                        logits_flat = rule_logits.reshape(-1, rule_logits.size(-1))
                        weights_flat = rule_weights.reshape(-1, rule_weights.size(-1)) if rule_weights is not None else None
                        scores_flat = rule_scores.reshape(-1, rule_scores.size(-1)) if rule_scores is not None else None
                        if user_vals is not None:
                            rule_outputs["user_id"].append(user_vals.reshape(-1).detach().cpu().numpy())
                        if item_vals is not None:
                            rule_outputs["item_id"].append(item_vals.reshape(-1).detach().cpu().numpy())
                    else:
                        user_vals = xb[:, user_idx] if user_idx is not None else None
                        item_vals = xb[:, item_idx] if item_idx is not None else None
                        emb_flat = rule_emb
                        logits_flat = rule_logits
                        weights_flat = rule_weights if rule_weights is not None else None
                        scores_flat = rule_scores if rule_scores is not None else None
                        if user_vals is not None:
                            rule_outputs["user_id"].append(user_vals.detach().cpu().numpy())
                        if item_vals is not None:
                            rule_outputs["item_id"].append(item_vals.detach().cpu().numpy())
                    rule_outputs["rule_embeddings"].append(emb_flat.detach().cpu().numpy())
                    rule_outputs["rule_logits"].append(logits_flat.detach().cpu().numpy())
                    if weights_flat is not None:
                        rule_outputs["rule_weights"].append(weights_flat.detach().cpu().numpy())
                    if scores_flat is not None:
                        rule_outputs["rule_scores"].append(scores_flat.detach().cpu().numpy())
                    if rule_feature_mask is not None and rule_outputs.get("rule_feature_mask") is None:
                        rule_outputs["rule_feature_mask"] = rule_feature_mask.detach().cpu().numpy()
            # Logit extraction
            if logits.dim() > 1:
                logits = logits.squeeze(-1)
        else:
            if isinstance(state.model, MLPWithFeatureEmbeddings):
                xb = xb.long()
            logits = state.model(xb).squeeze(-1)
        #import pdb; pdb.set_trace()
        if compute_loss:
            loss = _apply_logic_regularizer(state.criterion(logits, yb), output)
        else:
            loss = torch.zeros((), device=logits.device)
        return loss, yb, logits, fi_batch

    with torch.set_grad_enabled(train):
        batch_iter = tqdm(loader, total=loader_len, desc=desc) if show_progress else loader
        for xb, yb in batch_iter:
            xb, yb = xb.to(state.device), yb.to(state.device).float()
            current_batch = xb.size(0)
            sample_count += int(current_batch)
            compute_loss = train or compute_metrics

            if is_bpr:
                loss, y_true_batch, y_pred_batch, fi_batch = _forward_bpr(xb, yb, compute_loss)
            else:
                loss, y_true_batch, y_pred_batch, fi_batch = _forward_bce(xb, yb, compute_loss)

            if train:
                state.optimizer.zero_grad()
                loss.backward()
                state.optimizer.step()

            if compute_metrics:
                tot_loss += loss.item() * current_batch
                tot_y.append(y_true_batch.cpu().numpy())
            else:
                tot_loss += loss.item() * current_batch

            scores = torch.sigmoid(y_pred_batch)
            tot_logits.append(y_pred_batch.detach().cpu().numpy())
            if compute_metrics:
                tot_p.append(scores.detach().cpu().numpy())
            if fi_batch is not None:
                _collect_feature_importance(fi_collector, fi_batch, xb, user_idx, item_idx)

    y_true = np.concatenate(tot_y) if (compute_metrics and tot_y) else np.array([])
    y_pred = np.concatenate(tot_p) if (compute_metrics and tot_p) else np.array([])
    raw_logits = np.concatenate(tot_logits) if tot_logits else np.array([])

    fi_mean: Optional[np.ndarray] = None
    fi_detail: Optional[Dict[str, np.ndarray]] = None
    if fi_collector is not None:
        fi_mean, fi_detail = fi_collector.finalize()

    if train:
        denom = sample_count if sample_count > 0 else 1
        avg_loss = tot_loss / denom
        if fi_mean is not None:
            return avg_loss, fi_mean, fi_detail
        return avg_loss

    use_raw_scores = (
        getattr(state.config, "test_only_run", False)
        and eval_split == "test"
        and getattr(state.config, "test_output", "sigmoid") == "logit"
    )

    if not compute_metrics:
        pred_output = raw_logits
    else:
        pred_output = raw_logits if use_raw_scores else y_pred

    if compute_metrics:
        if state.config.allow_variable_negatives:
            group_size = None
        elif eval_split == "test":
            group_size = 1 + state.config.test_neg
        else:
            group_size = 1 + state.config.dev_neg

    extras: Dict[str, Any] = {}
    if compute_metrics and y_true.size > 0 and y_pred.size > 0:
        rechorus_value = rechorus_auc(y_true, y_pred, group_size=group_size)
        auc_primary = rechorus_value
        extras["rechorus_auc"] = rechorus_value
        want_sklearn = state.config.use_sklearn_auc or state.config.report_both_auc
        if want_sklearn:
            try:
                sklearn_value = sklearn_auc(y_true, y_pred)
            except ImportError:
                if state.config.use_sklearn_auc:
                    raise
                sklearn_value = float("nan")
            extras["sklearn_auc"] = sklearn_value
            if state.config.use_sklearn_auc and not np.isnan(sklearn_value):
                auc_primary = sklearn_value
        denom = sample_count if sample_count > 0 else 1
        result = (
            tot_loss / denom,
            auc_primary,
            rechorus_metric(y_true, y_pred, group_size=group_size, topk=topk),
            y_pred,
            extras,
        )
    else:
        denom = sample_count if sample_count > 0 else 1
        result = (
            tot_loss / denom,
            None,
            ({}, {}),
            pred_output,
            extras,
        )

    if fi_mean is not None:
        extras["feature_importance"] = fi_mean
        if fi_detail is not None:
            extras["feature_importance_detail"] = fi_detail
    if rule_outputs is not None and rule_outputs["rule_embeddings"]:
        combined = {}
        for key, parts in rule_outputs.items():
            if parts is None:
                continue
            if isinstance(parts, np.ndarray):
                combined[key] = parts
                continue
            if not parts:
                continue
            combined[key] = np.concatenate(parts, axis=0)
        extras["rule_outputs"] = combined
    return result


def evaluate(state: TrainingState, ckpt=None, collect_importance: bool = False,
             splits=("val", "test"), print_metrics: bool = True):
    """Evaluate the model on one or more splits and return metrics."""
    if isinstance(splits, str):
        splits = (splits,)
    seen = set()
    ordered_splits = []
    for split in splits:
        if split not in seen:
            ordered_splits.append(split)
            seen.add(split)

    if ckpt is not None:
        try:
            state.model.load_state_dict(torch.load(ckpt, map_location=state.device))
        except Exception as exc:
            print(f"Wrong / Missing checkpoint or model mismatch: {exc}")
            return {}

    evaluation: Dict[str, Dict[str, Any]] = {}

    for split in ordered_splits:
        if split not in ("val", "test", "train"):
            print(f"Warning: unsupported eval split '{split}', skipping.")
            continue
        if split == "test":
            topk = state.config.test_topk
        else:
            topk = state.config.val_topk
        show_progress = bool(getattr(state.config, "test_only_run", False) and split == "test")
        ret = run_epoch(
            state,
            topk=topk,
            train=False,
            eval_split=split,
            collect_importance=collect_importance,
            compute_metrics=(split != "train"),
            show_progress=show_progress,
            desc=f"[eval:{split}]",
        )
        _, auc, (hr, ndcg), pred, extras = ret
        extras = extras or {}
        feature_importance = extras.pop("feature_importance", None)
        feature_importance_detail = extras.pop("feature_importance_detail", None)

        evaluation[split] = {
            "auc": auc,
            "hr": hr,
            "ndcg": ndcg,
            "pred": pred,
        }
        if "rechorus_auc" in extras:
            evaluation[split]["rechorus_auc"] = extras["rechorus_auc"]
        if "sklearn_auc" in extras:
            evaluation[split]["sklearn_auc"] = extras["sklearn_auc"]
        if feature_importance is not None:
            evaluation[split]["feature_importance"] = feature_importance
        if feature_importance_detail is not None:
            evaluation[split]["feature_importance_detail"] = feature_importance_detail

        if print_metrics:
            print_split_metrics(split, auc, hr, ndcg, extras)

    return evaluation


def run_inference_only(state: TrainingState, ckpt: str) -> np.ndarray:
    """Load a checkpoint and run a forward pass on the test split without metrics.

        Supports multiple modes:
        - Interaction file: score a provided user-item table via the test loader.
        - Default: consume the existing test loader/dataframe (pointwise) and save scores.
        - Cartesian: when inference_item_file is provided together with either
            inference_user_file or inference_all_users_from_meta, generate user-item
            pairs on the fly in item chunks to bound memory.
    """
    # In inference-only, we may skip full state creation; ensure model is on device.
    if ckpt:
        state.model.load_state_dict(torch.load(ckpt, map_location=state.device))

    if state.config.inference_interaction_file:
        pass
    elif state.config.inference_item_file and (
        state.config.inference_user_file or getattr(state.config, "inference_all_users_from_meta", False)
    ):
        return _run_cartesian_inference(state)

    _, _, _, pred, extras = run_epoch(
        state,
        train=False,
        eval_split="test",
        compute_metrics=False,
        show_progress=True,
    )
    pred = np.asarray(pred, dtype=np.float32)
    if getattr(state.config, "test_output", "sigmoid") == "sigmoid":
        pred = 1.0 / (1.0 + np.exp(-pred))
    if getattr(state.config, "export_rule_outputs", False):
        rule_outputs = extras.get("rule_outputs") if extras else None
        if rule_outputs:
            if state.test_df is not None:
                if "user_id" not in rule_outputs or len(rule_outputs.get("user_id", [])) == 0:
                    rule_outputs["user_id"] = state.test_df["user_id"].to_numpy(dtype=np.int64)
                if "item_id" not in rule_outputs or len(rule_outputs.get("item_id", [])) == 0:
                    rule_outputs["item_id"] = state.test_df["item_id"].to_numpy(dtype=np.int64)
            out_dir = Path("rule_outputs")
            out_dir.mkdir(parents=True, exist_ok=True)
            safe_dataset = str(state.config.dataset).replace("/", "_").replace("\\", "_").replace(" ", "_")
            stem_hint = None
            if getattr(state.config, "inference_interaction_file", None):
                stem_hint = Path(state.config.inference_interaction_file).stem
            elif getattr(state.config, "inference_item_file", None):
                stem_hint = Path(state.config.inference_item_file).stem
            elif getattr(state.config, "test_file", None):
                stem_hint = Path(state.config.test_file).stem
            suffix = f"_{stem_hint}" if stem_hint else ""
            out_path = out_dir / f"{state.config.model_type}_{safe_dataset}_rule_outputs{suffix}.npz"
            np.savez(out_path, **rule_outputs)
            print(f"[rule_outputs] Saved rule embeddings/logits to {out_path}")
        else:
            print("[rule_outputs] Warning: no rule outputs were collected.")
    if state.test_df is not None:
        save_df = state.test_df
        if len(save_df) != len(pred) and "neg_items" in save_df.columns:
            expanded = unroll_negatives(
                save_df,
                expected_negatives=None,
                split_name="inference",
                allow_variable_negatives=True,
            )
            if len(expanded) == len(pred):
                save_df = expanded
            else:
                raise ValueError(
                    f"Length mismatch after unrolling neg_items: df={len(save_df)} "
                    f"expanded={len(expanded)} vs preds={len(pred)}"
                )
        save_pointwise_predictions(state.config, save_df, pred, split="test")
    else:
        print("Inference completed (chunked test mode); test_df not loaded so predictions were not written.")
    return pred


def _forward_no_metrics(state: TrainingState, xb: torch.Tensor, feature_list: Optional[List[str]] = None) -> torch.Tensor:
    """Forward no metrics."""
    use_fencr = is_rechorus_model(state.model)
    feat_list = feature_list if feature_list is not None else state.features
    if use_fencr:
        feed_dict = tensor_to_feed_dict(xb, feat_list)
        output = state.model(feed_dict)
        logits = _extract_prediction(output)
        if logits.dim() > 1:
            logits = logits.squeeze(-1)
        return logits
    x_in = xb
    if isinstance(state.model, MLPWithFeatureEmbeddings):
        x_in = xb.long()
    logits = state.model(x_in)
    if logits.dim() > 1:
        logits = logits.squeeze(-1)
    return logits


def _run_cartesian_inference(state: TrainingState) -> np.ndarray:
    """Generate user-item cartesian in chunks and stream scores to disk."""
    state.model.eval()
    users, users_from_meta, dataset_dir = _load_inference_users(state.config)
    item_path = _resolve_inference_path(state.config.inference_item_file, state.config.dataset)
    items = pd.read_csv(item_path, sep="\t")

    # Resolve feature tables relative to the inference item file to avoid cwd-dependent paths.
    dataset_dir = item_path.parent if item_path.parent.exists() else dataset_dir
    if state.config.use_user_features and not users_from_meta:
        user_meta_path = dataset_dir / "user_meta.csv"
        if user_meta_path.exists():
            user_meta_df = _read_table_auto(user_meta_path)
            drop_cols = [c for c in BYTEDANCE_TO_DROP if c in user_meta_df.columns]
            if drop_cols:
                user_meta_df = user_meta_df.drop(columns=drop_cols)
            if "user_id" in user_meta_df.columns:
                users = users.merge(user_meta_df.drop_duplicates(subset=["user_id"]), on="user_id", how="left")

    if state.config.use_item_features:
        meta_path = dataset_dir / "item_meta.csv"
        if meta_path.exists():
            meta_df = pd.read_csv(meta_path, sep="\t")
            if "item_id" in meta_df.columns:
                meta_df = meta_df.drop_duplicates(subset=["item_id"], keep="first")
                drop_cols = [c for c in BYTEDANCE_TO_DROP if c in meta_df.columns]
                if drop_cols:
                    meta_df = meta_df.drop(columns=drop_cols)
                items = items.merge(meta_df, on="item_id", how="left")
    if state.config.use_insights:
        insight_path = dataset_dir / "item_insights.csv"
        if insight_path.exists():
            insight_df = pd.read_csv(insight_path, sep="\t")
            if "item_id" in insight_df.columns:
                feat_cols = [c for c in insight_df.columns if c != "item_id"]
                if state.config.insight_feature_limit is not None and state.config.insight_feature_limit > 0:
                    feat_cols = feat_cols[: state.config.insight_feature_limit]
                insight_df = insight_df[["item_id"] + feat_cols]
                items = items.merge(insight_df, on="item_id", how="left")
    if state.config.use_packing:
        packing_path = dataset_dir / "item_packing.csv"
        if packing_path.exists():
            packing_df = pd.read_csv(packing_path, sep="\t")
            if "item_id" in packing_df.columns:
                feat_cols = [c for c in packing_df.columns if c != "item_id"]
                if state.config.packing_feature_limit is not None and state.config.packing_feature_limit > 0:
                    feat_cols = feat_cols[: state.config.packing_feature_limit]
                packing_df = packing_df[["item_id"] + feat_cols]
                items = items.merge(packing_df, on="item_id", how="left")

    drop_cols = [c for c in BYTEDANCE_TO_DROP if c in users.columns]
    if drop_cols:
        users = users.drop(columns=drop_cols)
    drop_cols = [c for c in BYTEDANCE_TO_DROP if c in items.columns]
    if drop_cols:
        items = items.drop(columns=drop_cols)

    user_cols = [c for c in state.features if c in users.columns]
    item_cols = [c for c in state.features if c in items.columns]
    missing = [c for c in state.features if c not in user_cols and c not in item_cols]
    if missing:
        print(f"[inference] Warning: missing feature columns; filling with zeros: {missing}")
    has_user_id = "user_id" in users.columns
    has_item_id = "item_id" in items.columns
    if not has_user_id or not has_item_id:
        raise ValueError("inference_user_file must include 'user_id' and inference_item_file must include 'item_id'.")

    # Build train-pair exclusion map so cartesian inference can skip train-seen (user_id, item_id).
    train_pairs_by_item: Dict[int, set] = {}
    if bool(getattr(state.config, "inference_exclude_train_pairs", True)):
        train_pairs_path = dataset_dir / "train.csv"
        if train_pairs_path.exists():
            train_pairs_df = _read_table_auto(train_pairs_path)
            if "user_id" in train_pairs_df.columns and "item_id" in train_pairs_df.columns:
                train_pairs_df = train_pairs_df[["user_id", "item_id"]].drop_duplicates()
                for item_id, grp in train_pairs_df.groupby("item_id"):
                    train_pairs_by_item[int(item_id)] = set(int(x) for x in grp["user_id"].tolist())
                print(
                    f"[inference] Loaded {len(train_pairs_df):,} unique train pairs "
                    f"from {train_pairs_path} for exclusion filtering."
                )
            else:
                print(f"[inference] Warning: {train_pairs_path} missing user_id/item_id; skipping train-pair exclusion.")
        else:
            print(f"[inference] Warning: {train_pairs_path} not found; skipping train-pair exclusion.")
    else:
        print("[inference] Train-pair exclusion disabled; scoring all user-item pairs.")

    # Use full feature list (including ids) to satisfy models that expect item_id/user_id.
    model_features = list(state.features)
    out_path = _prepare_output_path(state.config)
    header_written = False
    item_chunk_size = max(1, int(getattr(state.config, "inference_item_chunk_size", 1) or 1))
    user_chunk_size = getattr(state.config, "inference_user_chunk_size", None)
    num_users = len(users)
    if user_chunk_size is None:
        if getattr(state.config, "rank_output", "none") == "user_item_rank":
            user_chunk_size = min(num_users, 1024) if num_users > 0 else 1
        else:
            user_chunk_size = num_users if num_users > 0 else 1
    else:
        user_chunk_size = max(1, min(int(user_chunk_size), num_users if num_users > 0 else 1))
    user_id_arr = users["user_id"].to_numpy(dtype=np.int64)
    user_feat_arrays = {col: users[col].to_numpy(dtype=np.float32) for col in user_cols}
    collect_importance = bool(getattr(state.config, "collect_inference_importance", False))
    export_rules = bool(getattr(state.config, "export_rule_outputs", False))
    use_fencr = is_rechorus_model(state.model)
    fi_collector = FeatureImportanceCollector() if (collect_importance and use_fencr) else None
    user_idx = _find_feature_index(state.features, "user_id")
    item_idx = _find_feature_index(state.features, "item_id")
    rule_outputs = {
        "user_id": [],
        "item_id": [],
        "rule_embeddings": [],
        "rule_logits": [],
    } if export_rules else None

    item_starts = list(range(0, len(items), item_chunk_size))
    total_item_chunks = len(item_starts)
    rule_out_path = None
    rule_metadata_path = None
    rule_header_written = False
    rule_metadata_written = False
    rule_metadata_topk_warned = False
    if export_rules:
        item_stem = Path(state.config.inference_item_file or "inference").stem
        rule_dir = Path("rule_outputs") / item_stem
        rule_dir.mkdir(parents=True, exist_ok=True)
        safe_dataset = str(state.config.dataset).replace("/", "_").replace("\\", "_").replace(" ", "_")
        rule_out_path = rule_dir / f"{state.config.model_type}_{safe_dataset}_rule_outputs.csv"
        rule_metadata_path = rule_dir / f"{state.config.model_type}_{safe_dataset}_rule_outputs_metadata.npz"
    print(
        f"[inference] cartesian chunking -> items per chunk: {item_chunk_size}, users per subchunk: {user_chunk_size}"
    )
    total_emitted_pairs = 0
    total_filtered_pairs = 0
    user_iter = tqdm(range(0, num_users, user_chunk_size), desc="[inference] users", unit="user_chunk")
    for user_start in user_iter:
        user_end = min(user_start + user_chunk_size, num_users)
        user_len = user_end - user_start
        user_id_chunk = user_id_arr[user_start:user_end]
        user_feat_chunk = {col: user_feat_arrays[col][user_start:user_end] for col in user_cols}
        score_frames: List[pd.DataFrame] = []

        for item_chunk_idx, start in enumerate(item_starts, start=1):
            if total_item_chunks > 1 and (item_chunk_idx == 1 or item_chunk_idx % 25 == 0 or item_chunk_idx == total_item_chunks):
                user_iter.set_postfix_str(
                    f"item_chunks={item_chunk_idx}/{total_item_chunks}, emitted_pairs={total_emitted_pairs:,}"
                )
            items_chunk = items.iloc[start:start + item_chunk_size].reset_index(drop=True)
            chunk_size = len(items_chunk)
            if chunk_size == 0:
                continue
            item_id_chunk = items_chunk["item_id"].to_numpy(dtype=np.int64)
            xb_parts: List[np.ndarray] = []
            pair_user_parts: List[np.ndarray] = []
            pair_item_parts: List[np.ndarray] = []

            for item_pos, item_id in enumerate(item_id_chunk):
                blocked_users = train_pairs_by_item.get(int(item_id), set())
                if blocked_users:
                    allowed_mask = np.array([uid not in blocked_users for uid in user_id_chunk], dtype=bool)
                else:
                    allowed_mask = np.ones(user_len, dtype=bool)

                allowed_count = int(allowed_mask.sum())
                filtered_count = int(user_len - allowed_count)
                total_filtered_pairs += filtered_count
                if allowed_count == 0:
                    continue

                row_block = np.zeros((allowed_count, len(model_features)), dtype=np.float32)
                for idx, col in enumerate(model_features):
                    if col in user_cols:
                        row_block[:, idx] = user_feat_chunk[col][allowed_mask]
                    else:
                        if col in items_chunk.columns:
                            item_val = float(items_chunk.iloc[item_pos][col])
                            row_block[:, idx] = item_val
                        else:
                            row_block[:, idx] = 0.0

                allowed_users = user_id_chunk[allowed_mask]
                xb_parts.append(row_block)
                pair_user_parts.append(allowed_users.astype(np.int64, copy=False))
                pair_item_parts.append(np.full(allowed_count, int(item_id), dtype=np.int64))

            if not xb_parts:
                continue

            xb_np = np.concatenate(xb_parts, axis=0)
            flat_user_ids = np.concatenate(pair_user_parts, axis=0)
            flat_item_ids = np.concatenate(pair_item_parts, axis=0)
            total_emitted_pairs += int(len(flat_user_ids))

            xb = torch.tensor(xb_np, device=state.device)
            fi_user_ids = torch.from_numpy(flat_user_ids)
            fi_item_ids = torch.from_numpy(flat_item_ids)
            with torch.no_grad():
                output = None
                if fi_collector is not None or export_rules:
                    feed_dict = tensor_to_feed_dict(xb, model_features)
                    output = state.model(feed_dict)
                    logits = _extract_prediction(output)
                    if logits.dim() > 1:
                        logits = logits.squeeze(-1)
                    if fi_collector is not None:
                        fi_batch = _reduce_pointwise_feature_importance(output.get("feature_importance"))
                        if fi_batch is not None:
                            fi_collector.add(fi_batch.detach(), user_ids=fi_user_ids, item_ids=fi_item_ids)
                else:
                    logits = _forward_no_metrics(state, xb, feature_list=model_features)
                scores = logits if state.config.test_output == "logit" else torch.sigmoid(logits)
            scores_np = scores.detach().cpu().numpy().astype(np.float32).reshape(-1)

            score_frames.append(pd.DataFrame({
                "user_id": flat_user_ids,
                "item_id": flat_item_ids,
                "score": scores_np,
            }))

            if export_rules and output is not None:
                rule_emb = output.get("rule_embeddings") if isinstance(output, dict) else None
                rule_logits = output.get("rule_logits") if isinstance(output, dict) else None
                rule_weights = output.get("rule_weights") if isinstance(output, dict) else None
                rule_scores = output.get("rule_scores") if isinstance(output, dict) else None
                rule_feature_mask = output.get("rule_feature_mask") if isinstance(output, dict) else None
                if (
                    rule_metadata_path is not None
                    and not rule_metadata_written
                    and rule_feature_mask is not None
                ):
                    if int(getattr(state.config, "export_rule_topk", 0) or 0) > 0:
                        if not rule_metadata_topk_warned:
                            print("[rule_outputs] Warning: ruleset metadata is not exported with --export_rule_topk because top-k rules can vary by row.")
                            rule_metadata_topk_warned = True
                    else:
                        core_rule_count = int(getattr(state.model, "core_factor_count", 0) or 0)
                        total_rule_count = int(getattr(state.model, "total_factor_count", core_rule_count) or core_rule_count)
                        half_rule_count = core_rule_count // 2
                        rule_symbols = ["AND"] * half_rule_count + ["OR"] * (core_rule_count - half_rule_count)
                        if total_rule_count > core_rule_count:
                            rule_symbols.extend(["EXTRA"] * (total_rule_count - core_rule_count))
                        np.savez(
                            rule_metadata_path,
                            rule_feature_mask=rule_feature_mask.detach().cpu().numpy(),
                            rule_feature_names=np.asarray(list(getattr(state, "feature_names", [])), dtype=object),
                            rule_symbols=np.asarray(rule_symbols, dtype=object),
                        )
                        print(f"[rule_outputs] Saved rule metadata to {rule_metadata_path}")
                        rule_metadata_written = True
                if rule_emb is not None and rule_logits is not None:
                    rule_emb = rule_emb.squeeze(1)
                    rule_logits = rule_logits.squeeze(1)
                    if rule_weights is not None:
                        rule_weights = rule_weights.squeeze(1)
                    if rule_scores is not None:
                        rule_scores = rule_scores.squeeze(1)
                    rule_emb, rule_logits, aligned_rule_values = _apply_rule_topk_with_aligned(
                        rule_emb,
                        rule_logits,
                        getattr(state.config, "export_rule_topk", 0),
                        rule_weights,
                        rule_scores,
                    )
                    rule_weights, rule_scores = aligned_rule_values
                    rule_emb = rule_emb.detach().cpu().numpy()
                    rule_logits = rule_logits.detach().cpu().numpy()
                    rule_weights_np = rule_weights.detach().cpu().numpy() if rule_weights is not None else None
                    rule_scores_np = rule_scores.detach().cpu().numpy() if rule_scores is not None else None
                    try:
                        emb_json = [json.dumps(x.tolist()) for x in rule_emb]
                        logit_json = [json.dumps(x.tolist()) for x in rule_logits]
                        out_data = {
                            "user_id": fi_user_ids.detach().cpu().numpy(),
                            "item_id": fi_item_ids.detach().cpu().numpy(),
                            "rule_emb_json": emb_json,
                            "rule_logits_json": logit_json,
                        }
                        if rule_weights_np is not None:
                            out_data["rule_weights_json"] = [json.dumps(x.tolist()) for x in rule_weights_np]
                        if rule_scores_np is not None:
                            out_data["rule_scores_json"] = [json.dumps(x.tolist()) for x in rule_scores_np]
                        out_df = pd.DataFrame(out_data)
                        out_df.to_csv(
                            rule_out_path,
                            sep="\t",
                            index=False,
                            header=not rule_header_written,
                            mode="a" if rule_header_written else "w",
                        )
                        rule_header_written = True
                    except Exception as exc:
                        print(f"[rule_outputs] Failed to write csv: {exc}")
                else:
                    print("[rule_outputs] Warning: model did not return rule outputs for this chunk.")

        if score_frames:
            out_df = pd.concat(score_frames, ignore_index=True)
            out_df = apply_pointwise_rank_output(state.config, out_df)
            out_df.to_csv(
                out_path,
                sep="\t",
                index=False,
                header=not header_written,
                mode="a" if header_written else "w",
            )
            header_written = True

    print(f"Inference scores written to: {out_path}")
    print(
        f"[inference] Pair exclusion summary: emitted={total_emitted_pairs:,}, "
        f"filtered_train_pairs={total_filtered_pairs:,}"
    )
    if fi_collector is not None:
        _, fi_detail = fi_collector.finalize()
        if fi_detail is not None:
            item_stem = Path(state.config.inference_item_file or "inference").stem
            split_name = f"inference_{item_stem}"
            saved = save_feature_importance_records(
                state.config,
                split_name,
                state.feature_names,
                fi_detail,
            )
            if saved:
                print(f"[feature_importance] Saved per-interaction records to {saved}")
    # Return empty to keep interface consistent
    return np.empty((0,), dtype=np.float32)


def train_model(state: TrainingState):
    """Full training loop: pre-eval, epoch training with optional FI logging, best-ckpt selection, post-eval."""
    def show_feature_importance(split_name: str, fi_values) -> None:
        """Pretty-print FI vector and persist ranking for the given split."""
        fi = np.array(fi_values, dtype=np.float32)
        feat_names = list(state.feature_names)
        if len(fi) != len(feat_names):
            return
        total = float(fi.sum())
        # if total >  0:
        #     fi = fi / total
        top = sorted(zip(feat_names, fi.tolist()), key=lambda x: -x[1])
        print(f"Top feature importances ({split_name}):")
        for name, score in top:
            print(f"  {name}: {score:.4f}")
        region_name = getattr(state.config, "test_region", "all")
        region_code = getattr(state.config, "test_region_code", None)
        if split_name == "test":
            if region_name and region_code is not None:
                try:
                    mapping = _load_campaign_region_mapping()
                    for name, code in mapping.items():
                        if code == region_code:
                            region_name = name
                            break
                except Exception:
                    pass
            split_key = region_name if region_name else "all"
        else:
            split_key = split_name
        json_path = save_feature_importance_json(state.config.dataset, state.config.model_type, split_key, top)
        print(f"  -> Saved ranking JSON to {json_path}")

    def _unpack_train_result(result):
        """Unpack train result."""
        train_fi_detail = None
        if isinstance(result, tuple):
            if len(result) == 3:
                loss, train_fi, train_fi_detail = result
            else:
                loss, train_fi = result
        else:
            loss, train_fi = result, None
        return loss, train_fi, train_fi_detail

    pre_eval = None
    if not getattr(state.config, "skip_pre_eval", False):
        print("==== Pre-training Evaluation ====")
        pre_eval = evaluate(state, collect_importance=False)
    else:
        print("==== Pre-training Evaluation (skipped) ====")

    if not getattr(state.config, "checkpoint_timestamp", None):
        state.config.checkpoint_timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    best_ckpt_path = build_checkpoint_path(state.config)
    compatibility_ckpt_path = build_legacy_checkpoint_path(state.config)
    checkpoint_dir = os.path.dirname(best_ckpt_path)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
    compatibility_dir = os.path.dirname(compatibility_ckpt_path)
    if compatibility_dir:
        os.makedirs(compatibility_dir, exist_ok=True)

    if pre_eval is None:
        best_val_metric, monitor_k, monitor_desc = 0.0, None, "ndcg@1"
    else:
        best_val_metric, monitor_k, monitor_desc = _init_best_metric(pre_eval, state.config)
    patience_left = state.config.patience
    try:
        _save_checkpoint_pair(state.model, best_ckpt_path, compatibility_ckpt_path)
    except Exception:
        pass
    best_epoch = 0
    last_epoch = 0
    losses = []

    print("==== Training ====")
    train_importances: List[Optional[np.ndarray]] = []  # keep epoch-wise FI to report latest later

    for epoch in range(state.config.epoch):
        last_epoch = epoch + 1
        train_result = run_epoch(
            state,
            train=True,
            show_progress=True,
            desc=f"Epoch {epoch+1}/{state.config.epoch} [train]",
            collect_importance=state.config.collect_train_importance,
        )
        loss, train_fi, train_fi_detail = _unpack_train_result(train_result)
        train_importances.append(train_fi)
        if train_fi is not None:
            show_feature_importance(f"train_epoch_{epoch+1}", train_fi)

        ret = run_epoch(state, topk=state.config.val_topk, train=False, eval_split='val')
        if len(ret) == 5:
            _, val_auc, (val_hr, val_ndcg), _, _ = ret
        else:
            _, val_auc, (val_hr, val_ndcg), _ = ret
        print(f"Epoch {epoch+1}/{state.config.epoch} - loss: {loss:.4f}")
        print_split_metrics('val', val_auc, val_hr, val_ndcg)
        losses.append(loss)

        if state.config.select_best_by_auc:
            current_metric = float(val_auc)
        else:
            current_metric = float(val_ndcg.get(monitor_k, 0.0))
        if current_metric > best_val_metric + 1e-4:
            best_val_metric, patience_left = current_metric, state.config.patience
            best_epoch = epoch + 1
            _save_checkpoint_pair(state.model, best_ckpt_path, compatibility_ckpt_path)
        else:
            patience_left -= 1
        if patience_left == 0:
            print("NO PATIENCE")
            break

    if getattr(state.config, "use_last_epoch_checkpoint", False):
        _save_checkpoint_pair(state.model, best_ckpt_path, compatibility_ckpt_path)
        best_epoch = last_epoch
        print(f"Using last-epoch checkpoint at epoch {last_epoch} (best-metric selection disabled).")

    if getattr(state.config, "use_last_epoch_checkpoint", False):
        print(f"Last trained epoch: {best_epoch}. Evaluating last-epoch checkpoint...")
    else:
        print(f"Best epoch: {best_epoch} with val_{monitor_desc}={best_val_metric:.6f}. Evaluating best checkpoint...")

    print("==== Post-training Evaluation ====")
    importance_split = state.config.importance_split
    post_eval = evaluate(
        state,
        ckpt=best_ckpt_path,
        collect_importance=False,
        splits=("test"),
    )
    if importance_split is not None:
        imp_eval = evaluate(
            state,
            ckpt=best_ckpt_path,
            collect_importance=True,
            splits=(importance_split,),
            print_metrics=False,
        )
        if importance_split in imp_eval and "feature_importance" in imp_eval[importance_split]:
            post_eval.setdefault(importance_split, {}).update(
                {"feature_importance": imp_eval[importance_split]["feature_importance"]}
            )
        if importance_split in imp_eval and "feature_importance_detail" in imp_eval[importance_split]:
            detail = imp_eval[importance_split]["feature_importance_detail"]
            post_eval.setdefault(importance_split, {}).update({"feature_importance_detail": detail})
            try:
                saved_path = save_feature_importance_records(
                    state.config,
                    importance_split,
                    state.feature_names,
                    detail,
                )
                if saved_path:
                    print(f"[feature_importance] Saved per-interaction records to {saved_path}")
            except Exception as exc:
                print(f"[feature_importance] Warning: failed to save detailed importances: {exc}")
    print(f"Best checkpoint stored at: {best_ckpt_path}")
    if compatibility_ckpt_path != best_ckpt_path:
        print(f"Compatibility checkpoint stored at: {compatibility_ckpt_path}")

    if not state.config.skip_output_saving:
        try:
            if 'pred' in post_eval.get('test', {}):
                preds = np.array(post_eval['test']['pred'])
                save_rec_results_like_rechorus(state.config, 'test', preds)
            if 'pred' in post_eval.get('val', {}):
                save_rec_results_like_rechorus(state.config, 'val', np.array(post_eval['val']['pred']))
        except Exception as e:
            print(f"Warning: failed to save recommendation files: {e}")

    if state.config.collect_train_importance:
        last_train_fi = next((fi for fi in reversed(train_importances) if fi is not None), None)
        if last_train_fi is not None:
            show_feature_importance('train (latest epoch)', last_train_fi)

    if 'feature_importance' in post_eval.get('test', {}):
        fi = post_eval['test']['feature_importance']
        show_feature_importance('test', fi)

    if 'feature_importance' in post_eval.get('val', {}):
        fi = post_eval['val']['feature_importance']
        show_feature_importance('val', fi)

    if losses and not state.config.skip_output_saving:
        fig = plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(losses) + 1), losses, 'b-', linewidth=2)
        plt.title('Training Loss Curve')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('training_loss_curve.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        print("Training loss curve saved as 'training_loss_curve.png'")

    return pre_eval, post_eval


__all__ = [
    "tensor_to_feed_dict",
    "FeatureImportanceCollector",
    "is_rechorus_model",
    "rechorus_auc",
    "sklearn_auc",
    "rechorus_metric",
    "print_split_metrics",
    "run_epoch",
    "evaluate",
    "run_inference_only",
    "train_model",
]
