import os
from dataclasses import dataclass
from typing import Optional


def build_log_path(config, base_dir: str = "logs") -> str:
    model = str(getattr(config, "model_type", "model"))
    dataset = str(getattr(config, "dataset", "dataset"))
    safe_dataset = dataset.replace('/', '_').replace('\\', '_').replace(' ', '_')
    filename = f"{model}_{safe_dataset}.log"
    return os.path.join(base_dir, filename)


def _safe_dataset_slug(dataset: str) -> str:
    normalized = str(dataset).rstrip('/\\')
    base_name = os.path.basename(normalized) or normalized
    return base_name.replace('/', '_').replace('\\', '_').replace(' ', '_')


def _legacy_dataset_slug(dataset: str) -> str:
    return str(dataset).replace('/', '_').replace('\\', '_').replace(' ', '_')


def _checkpoint_feature_tokens(config) -> list[str]:
    tokens = []
    if getattr(config, "use_clip", False):
        tokens.append("clip")
    if getattr(config, "use_insights", False):
        insight_token = "insights"
        limit = getattr(config, "insight_feature_limit", None)
        if limit is not None:
            insight_token += f"-limit{int(limit)}"
        tokens.append(insight_token)
    if getattr(config, "use_packing", False):
        packing_token = "packing"
        packing_limit = getattr(config, "packing_feature_limit", None)
        if packing_limit is not None:
            packing_token += f"-limit{int(packing_limit)}"
        tokens.append(packing_token)
    return tokens


def _checkpoint_negative_token(config) -> str:
    if getattr(config, "force_simple_negatives", False):
        return "neg-simple"
    neg_scope = str(getattr(config, "neg_scope", "default")).strip() or "default"
    return f"neg-cond-{neg_scope}"


def build_legacy_checkpoint_path(config, base_dir: str = "checkpoints") -> str:
    model = str(getattr(config, "model_type", "model"))
    dataset = str(getattr(config, "dataset", "dataset"))
    safe_dataset = _legacy_dataset_slug(dataset)
    suffix = ""
    if getattr(config, "use_clip", False):
        suffix += "_clip"
    if getattr(config, "use_insights", False):
        suffix += "_insights"
        limit = getattr(config, "insight_feature_limit", None)
        if limit is not None:
            suffix += f"_limit{int(limit)}"
    if getattr(config, "use_packing", False):
        suffix += "_packing"
        packing_limit = getattr(config, "packing_feature_limit", None)
        if packing_limit is not None:
            suffix += f"_limit{int(packing_limit)}"
    filename = f"{model}_{safe_dataset}{suffix}_best.pt"
    return os.path.join(base_dir, filename)


def build_checkpoint_path(config, base_dir: str = "checkpoints") -> str:
    timestamp = getattr(config, "checkpoint_timestamp", None)
    if not timestamp:
        return build_legacy_checkpoint_path(config, base_dir=base_dir)

    model = str(getattr(config, "model_type", "model"))
    dataset_slug = _safe_dataset_slug(getattr(config, "dataset", "dataset"))
    loss_type = str(getattr(config, "loss_type", "loss"))
    parts = [timestamp, model, dataset_slug]

    feature_tokens = _checkpoint_feature_tokens(config)
    if feature_tokens:
        parts.append("feat-" + "-".join(feature_tokens))

    parts.append(_checkpoint_negative_token(config))
    parts.append(f"loss-{loss_type}")
    filename = "__".join(parts) + "__best.pt"
    return os.path.join(base_dir, filename)


@dataclass
class TrainingConfig:
    dataset: str = "bytedance_1_month"
    model_type: str = "fencr"
    use_clip: bool = False
    clip_pre_select: bool = False
    insight_feature_limit: Optional[int] = None
    packing_feature_limit: Optional[int] = None
    skip_output_saving: bool = False
    use_sklearn_auc: bool = False
    report_both_auc: bool = False
    use_item_features: bool = True
    use_user_features: bool = True
    use_id: bool = False
    importance_split: Optional[str] = None
    collect_train_importance: bool = False
    use_insights: bool = False
    use_packing: bool = False
    select_best_by_auc: bool = False
    use_last_epoch_checkpoint: bool = False
    eval_max_neg: Optional[int] = None
    use_candidate_sets: bool = True
    r_logic: float = 0.0
    skip_pre_eval: bool = False
    export_rule_outputs: bool = False
    export_rule_topk: int = 0
    force_simple_negatives: bool = False

    batch_size: int = 64
    emb_size: int = 64
    epoch: int = 50
    lr: float = 1e-3
    dropout: float = 0.1
    layers: tuple = (64, 64)
    patience: int = 10

    dev_neg: int = 10
    test_neg: int = 10
    val_topk: list = None
    test_topk: list = None

    train_negatives_from_train_only: bool = False
    loss_type: str = "bce"
    neg_scope: str = "campaign"
    allow_variable_negatives: bool = False
    test_file: str = "test.csv"
    test_only_run: bool = False
    test_region: str = "all"
    test_region_code: Optional[int] = None
    test_output: str = "sigmoid"
    rank_output: str = "none"
    rank_encoding: str = "percentile"
    preserve_raw_score: bool = True
    test_chunk_size: Optional[int] = None
    inference_only: bool = False
    inference_user_file: Optional[str] = None
    inference_item_file: Optional[str] = None
    inference_interaction_file: Optional[str] = None
    inference_all_users_from_meta: bool = False
    inference_item_chunk_size: int = 1
    inference_user_chunk_size: Optional[int] = None
    inference_exclude_train_pairs: bool = True
    collect_inference_importance: bool = False

    def __post_init__(self):
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.emb_size <= 0:
            raise ValueError("emb_size must be positive")
        if self.lr <= 0:
            raise ValueError("learning rate must be positive")
        if self.loss_type.lower() not in ["bce", "bpr"]:
            raise ValueError("loss_type must be 'bce' or 'bpr'")
        if self.loss_type.lower() == "bpr" and self.batch_size % 2 != 0:
            print("Warning: BPR works best with even batch sizes for pos-neg pairing")
        if self.neg_scope not in ("campaign", "region"):
            raise ValueError("neg_scope must be 'campaign' or 'region'")
        if self.patience <= 0:
            raise ValueError("patience must be positive (epochs)")
        if not isinstance(self.test_file, str) or not self.test_file.strip():
            raise ValueError("test_file must be a non-empty string")
        if self.importance_split is not None and self.importance_split not in ("train", "val", "test"):
            raise ValueError("importance_split must be one of {'train', 'val', 'test'} or None")
        if self.insight_feature_limit is not None and self.insight_feature_limit < 0:
            raise ValueError("insight_feature_limit must be non-negative when provided")
        if self.packing_feature_limit is not None and self.packing_feature_limit < 0:
            raise ValueError("packing_feature_limit must be non-negative when provided")
        if self.test_output not in ("sigmoid", "logit"):
            raise ValueError("test_output must be 'sigmoid' or 'logit'")
        if self.rank_output not in ("none", "user_item_rank"):
            raise ValueError("rank_output must be 'none' or 'user_item_rank'")
        if self.rank_encoding not in ("percentile", "ordinal"):
            raise ValueError("rank_encoding must be 'percentile' or 'ordinal'")
        if self.eval_max_neg is not None and self.eval_max_neg <= 0:
            raise ValueError("eval_max_neg must be positive when provided")
        if self.test_chunk_size is not None:
            if self.test_chunk_size <= 0:
                print("Info: test_chunk_size <= 0 provided; disabling chunked test loading.")
                self.test_chunk_size = None
        if self.inference_user_chunk_size is not None and self.inference_user_chunk_size <= 0:
            print("Info: inference_user_chunk_size <= 0 provided; disabling user subchunking.")
            self.inference_user_chunk_size = None
        def _default_topk_for_dataset(ds: str):
            if "bytedance" in ds:
                if "20250407" in ds:
                    return [1, 3, 5]
                if "reduced" in ds:
                    return [1, 3]
                return [1, 3, 5]
            return [1, 5, 10, 50, 100]

        if self.val_topk is None:
            val_default = _default_topk_for_dataset(self.dataset)
            if ("bytedance" in self.dataset and
                    not ("20250407" in self.dataset or "reduced" in self.dataset or "1_month" in self.dataset)):
                self.val_topk = [1, 3]
            else:
                self.val_topk = val_default

        if self.test_topk is None:
            self.test_topk = _default_topk_for_dataset(self.dataset)

        if not self.allow_variable_negatives:
            val_group = 1 + int(self.dev_neg)
            test_group = 1 + int(self.test_neg)
            if any(k > val_group for k in self.val_topk):
                print(f"Warning: Some val_topk values exceed group size ({val_group}). Values: {self.val_topk}")
            if any(k > test_group for k in self.test_topk):
                print(f"Warning: Some test_topk values exceed group size ({test_group}). Values: {self.test_topk}")


__all__ = [
    "TrainingConfig",
    "build_log_path",
    "build_checkpoint_path",
    "build_legacy_checkpoint_path",
]
