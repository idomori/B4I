import os
from pathlib import Path
import ast
import json
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset
from tqdm import tqdm

from config import TrainingConfig


BYTEDANCE_TO_DROP = [
    "time",
    "i_cid_c",
    "i_ad_id_c",
    "i_gid_c",
    "i_adset_id_c",
    "i_new_active_adset_id_c",
    "c_adset_id_c",
    "i_ad_account_id_c",
    "u_date_c",
    "i_campaign_id_c",
    "i_new_active_campaign_id_c",
    "i_app_id_c",
    "u_new_active_site_id_c",
    "u_city_name_c",
    "i_ad_creative_id_c",
]


def _load_campaign_region_mapping() -> Dict[str, int]:
    """Load campaign region labels from disk as a name->code mapping.

    Returns an empty dict if the mapping file is missing or unreadable.
    """
    project_root = Path(__file__).resolve().parents[2]
    workspace_root = project_root.parent
    candidates = [
        workspace_root / "data" / "region_label_mapping.json",
        project_root / "data" / "region_label_mapping.json",
        Path(__file__).resolve().parents[1] / "data" / "region_label_mapping.json",
    ]
    for mapping_path in candidates:
        if not mapping_path.exists():
            continue
        try:
            with mapping_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            # ensure keys are strings for case-insensitive lookup
            return {str(k): int(v) for k, v in data.items()}
        except Exception:
            continue
    return {}


def _resolve_region_identifier(region_key: str) -> Tuple[int, str]:
    """Resolve a region key (name or code) to (code, canonical name).

    Raises when the mapping cannot be loaded or the key is not found.
    """
    mapping = _load_campaign_region_mapping()
    if not mapping:
        raise ValueError("campaign_region_mapping.json not found or empty; cannot resolve region filter.")
    candidate = str(region_key or "").strip()
    candidate = candidate.strip(",.;:\"' ")
    if not candidate:
        raise ValueError("Empty region identifier provided.")
    lower_candidate = candidate.lower()
    for name, code in mapping.items():
        if name.lower() == lower_candidate:
            return code, name
    # attempt numeric matching
    try:
        numeric = int(candidate)
    except ValueError:
        numeric = None
    if numeric is not None:
        for name, code in mapping.items():
            if code == numeric:
                return code, name
    raise ValueError(f"Unable to resolve region '{region_key}' using campaign_region_mapping.json")


def resolve_dataset_dir(dataset: str) -> Path:
    """Resolve a dataset argument to an absolute on-disk path.

    Relative names are resolved under the parent-of-project data directory.
    """
    path = Path(str(dataset)).expanduser()
    if path.is_absolute():
        return path
    project_root = Path(__file__).resolve().parents[2]
    workspace_root = project_root.parent
    preferred = workspace_root / "data" / str(dataset)
    if preferred.exists():
        return preferred
    fallback = project_root / "data" / str(dataset)
    if fallback.exists():
        return fallback
    return preferred


def parse_space_vec(txt) -> np.ndarray:
    """Parse a whitespace-separated numeric vector into a float32 array.

    Returns an empty array for missing/invalid inputs.
    """
    if txt is None:
        return np.array([], dtype=np.float32)
    if isinstance(txt, (list, tuple, np.ndarray)):
        return np.asarray(txt, dtype=np.float32)
    if isinstance(txt, float):
        if np.isnan(txt):
            return np.array([], dtype=np.float32)
        txt = f"{txt}"
    else:
        txt = str(txt)
    clean = re.sub(r'["\[\]\n]', " ", txt).strip()
    if not clean or clean.lower() == "nan":
        return np.array([], dtype=np.float32)
    return np.fromstring(clean, sep=" ", dtype=np.float32)


def parse_neg_items(val):
    """Parse a neg_items field into a list of ints.

    Accepts lists, JSON strings, literal eval strings, or raw numeric text.
    """
    if isinstance(val, (list, tuple, np.ndarray)):
        return list(map(int, list(val)))
    if not isinstance(val, str):
        return []
    s = val.strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            arr = json.loads(s)
            return list(map(int, arr))
        except Exception:
            pass
    cleaned = re.sub(r"\b[a-zA-Z_][\w\.]*\s*\(", "(", s)
    try:
        parsed = ast.literal_eval(cleaned)
        if isinstance(parsed, (list, tuple, np.ndarray)):
            return list(map(int, list(parsed)))
    except Exception:
        pass
    nums = re.findall(r"-?\d+", cleaned)
    return [int(x) for x in nums]


def _load_tabular_features(
    path: Path,
    id_col: str,
    feature_limit: Optional[int],
    feature_label: str,
) -> Optional[pd.DataFrame]:
    """Load a tabular feature file and apply optional feature limits.

    Returns a cleaned dataframe or None with warnings on failure.
    """
    if not path.exists():
        print(f"[prepare_data] Warning: {feature_label} file not found at '{path}'.")
        return None
    try:
        df = pd.read_csv(path, sep="\t")
        if id_col not in df.columns:
            print(f"[prepare_data] Warning: '{path}' missing '{id_col}' column. {feature_label} ignored.")
            return None
        feature_cols = [col for col in df.columns if col != id_col]
        if feature_limit is not None:
            limit = feature_limit
            if limit <= 0:
                print(f"[prepare_data] {feature_label}_feature_limit <= 0; disabling {feature_label} features.")
                return None
            if limit < len(feature_cols):
                trimmed_cols = feature_cols[:limit]
                dropped = len(feature_cols) - limit
                print(f"[prepare_data] Using first {limit} {feature_label} features (dropping {dropped}).")
                df = df[[id_col] + trimmed_cols]
            else:
                df = df[[id_col] + feature_cols]
        else:
            df = df[[id_col] + feature_cols]
        return df
    except Exception as exc:
        print(f"[prepare_data] Warning: failed to load {feature_label} features from '{path}': {exc}")
        return None


def _load_clip_embeddings(dataset_dir: Path) -> Optional[Dict[int, np.ndarray]]:
    """Load CLIP embeddings from item_clip.csv into an item_id->vector mapping.

    Invalid or empty vectors are dropped with warnings.
    """
    clip_path = dataset_dir / "item_clip.csv"
    if not clip_path.exists():
        print(f"[prepare_data] Warning: CLIP embedding file not found at '{clip_path}'.")
        return None
    try:
        clip_df = pd.read_csv(clip_path, sep="\t")
        if {"item_id", "clip_emb"}.issubset(clip_df.columns):
            clip_vectors = clip_df["clip_emb"].apply(parse_space_vec)
            valid_mask = clip_vectors.apply(lambda vec: isinstance(vec, np.ndarray) and vec.size > 0)
            if not valid_mask.all():
                dropped = (~valid_mask).sum()
                if dropped:
                    print(f"[prepare_data] Warning: dropped {dropped} clip embeddings with empty or invalid vectors.")
            clip_df = clip_df.loc[valid_mask]
            clip_vectors = clip_vectors.loc[valid_mask]
            if not clip_df.empty:
                return dict(zip(clip_df["item_id"], clip_vectors))
            print(f"[prepare_data] Warning: all clip embeddings invalid in '{clip_path}'.")
            return None
        print(f"[prepare_data] Warning: '{clip_path}' missing required columns {{'item_id','clip_emb'}}.")
        return None
    except Exception as exc:
        print(f"[prepare_data] Warning: failed to load clip embeddings from '{clip_path}': {exc}")
        return None


def _merge_item_meta_cols(
    df: Optional[pd.DataFrame],
    meta_df: Optional[pd.DataFrame],
    cols: List[str],
) -> Optional[pd.DataFrame]:
    """Merge missing item meta columns into a split dataframe."""
    if df is None or meta_df is None:
        return df
    missing = [c for c in cols if c not in df.columns and c in meta_df.columns]
    if not missing:
        return df
    lookup = meta_df[["item_id"] + missing].drop_duplicates(subset=["item_id"], keep="first")
    return df.merge(lookup, on="item_id", how="left")


def _load_item_meta_for_sampling(
    dataset_dir: Path,
    item_meta: Optional[pd.DataFrame],
) -> Optional[pd.DataFrame]:
    """Load item_meta for negative sampling if not already present."""
    if item_meta is not None:
        return item_meta
    meta_path = dataset_dir / "item_meta.csv"
    if not meta_path.exists():
        return None
    meta_df = pd.read_csv(meta_path, sep="\t")
    if "item_id" in meta_df.columns:
        meta_df = meta_df.drop_duplicates(subset=["item_id"], keep="first")
    return meta_df


def generate_negative_tt(data_df, all_df, all_items, clicked_item_set, neg_item_num=99):
    """Generate region+adset constrained negatives for Bytedance datasets.

    Falls back to global random sampling when constraints are missing.
    """
    # Region/adset-constrained negatives for Bytedance; groups items by region+adset buckets.
    item2region = dict(zip(all_df["item_id"], all_df["i_region_c"]))
    item2adset = dict(zip(all_df["item_id"], all_df["i_adset_id_c"]))
    region_adset_items: Dict = {}
    for row in all_df.itertuples():
        region = row.i_region_c
        adset_id = row.i_adset_id_c
        iid = row.item_id
        region_adset_items.setdefault(region, {}).setdefault(adset_id, set()).add(iid)

    neg_items = []
    for uid, iid in tqdm(zip(data_df["user_id"].values, data_df["item_id"].values)):
        region = item2region.get(iid)
        adset_id = item2adset.get(iid)
        if region is None or adset_id is None:
            neg_items.append([np.random.choice(all_items) for _ in range(neg_item_num)])
            continue
        candidate = set()
        for other_adset, items in region_adset_items[region].items():
            if other_adset != adset_id:
                candidate.update(items)
        candidate = list(candidate - clicked_item_set[uid] - {iid})
        if len(candidate) < neg_item_num:
            neg_items.append([np.random.choice(all_items) for _ in range(neg_item_num)])
        else:
            sampled = np.random.choice(candidate, neg_item_num, replace=False)
            neg_items.append(list(sampled))
    return neg_items


def generate_negative(data_df, all_items, clicked_item_set, neg_item_num=99):
    """Generate unconstrained negatives from all items.

    Excludes the user's clicked set and the positive item when possible.
    """
    # Unconstrained negatives sampled from all items excluding user history and the positive item.
    neg_items = []
    for uid, iid in tqdm(zip(data_df["user_id"].values, data_df["item_id"].values)):
        candidate = list(set(all_items) - clicked_item_set[uid] - {iid})
        if len(candidate) < neg_item_num:
            neg_items.append([np.random.choice(all_items) for _ in range(neg_item_num)])
        else:
            sampled = np.random.choice(candidate, neg_item_num, replace=False)
            neg_items.append(list(sampled))
    return neg_items


def create_samples_direct(
    data_df,
    all_df,
    all_items,
    clicked_item_set,
    neg_item_num=1,
    dataset="",
    neg_scope="region",
    force_simple: bool = False,
):
    """Generate per-row candidate negatives and attach them to the dataframe.

    Uses campaign/region buckets when available, otherwise global sampling.
    """
    # Builds per-row negatives (constrained if metadata is present), returning candidate sets per row.
    sampling_index = None

    if not force_simple:
        sampling_cols = ["c_adset_id_c", "i_adset_id_c", "i_region_c", "c_new_active_campaign_id_c"]
        missing_cols = [col for col in sampling_cols if col not in all_df.columns]
        if missing_cols:
            dataset_dir = resolve_dataset_dir(dataset)
            meta_path = dataset_dir / "item_meta.csv"
            if meta_path.exists():
                meta_df = pd.read_csv(meta_path, sep="\t")
                if "item_id" in meta_df.columns:
                    meta_df = meta_df.drop_duplicates(subset=["item_id"], keep="first")
                available = [col for col in missing_cols if col in meta_df.columns]
                if available:
                    all_df = all_df.merge(
                        meta_df[["item_id"] + available].drop_duplicates(subset=["item_id"], keep="first"),
                        on="item_id",
                        how="left",
                    )

        adset_col = None
        for candidate in ("c_adset_id_c", "i_adset_id_c"):
            if candidate in all_df.columns:
                adset_col = candidate
                break
        bytedance_has_campaign = "c_new_active_campaign_id_c" in all_df.columns
        bytedance_has_region = "i_region_c" in all_df.columns
        # import pdb; pdb.set_trace()
        if adset_col is not None:
            item2adset = dict(zip(all_df["item_id"], all_df[adset_col]))

            if neg_scope == "campaign" and bytedance_has_campaign:
                item2campaign = dict(zip(all_df["item_id"], all_df["c_new_active_campaign_id_c"]))
                campaign_adset_items: Dict = {}
                for row in all_df.itertuples():
                    cid = getattr(row, "c_new_active_campaign_id_c")
                    aid = getattr(row, adset_col)
                    iid = row.item_id
                    campaign_adset_items.setdefault(cid, {}).setdefault(aid, set()).add(iid)
                sampling_index = {
                    "scope": "campaign",
                    "item2campaign": item2campaign,
                    "item2adset": item2adset,
                    "bucket_adset_items": campaign_adset_items,
                }
            elif neg_scope == "region" and bytedance_has_region:
                item2region = dict(zip(all_df["item_id"], all_df["i_region_c"]))
                region_adset_items: Dict = {}
                for row in all_df.itertuples():
                    rid = getattr(row, "i_region_c")
                    aid = getattr(row, adset_col)
                    iid = row.item_id
                    region_adset_items.setdefault(rid, {}).setdefault(aid, set()).add(iid)
                sampling_index = {
                    "scope": "region",
                    "item2region": item2region,
                    "item2adset": item2adset,
                    "bucket_adset_items": region_adset_items,
                }

    neg_items = []
    #import pdb; pdb.set_trace()
    for uid, pos_iid in tqdm(zip(data_df["user_id"].values, data_df["item_id"].values), total=len(data_df), desc="Creating samples"):
        if sampling_index is not None and not force_simple:
            # print("Sampling with condition globally")
            neg_items.append(
                generate_negative_items_direct_optimized(
                    uid, pos_iid, all_items, clicked_item_set, neg_item_num, sampling_index
                )
            )
        else:
            # print("Rejection sampling globally")
            neg_items.append(generate_negative_items_simple(uid, all_items, clicked_item_set, neg_item_num))

    data_df = data_df.copy()
    data_df["neg_items"] = neg_items
    if "label" not in data_df.columns:
        data_df["label"] = 1
    return data_df


def generate_negative_items_direct_optimized(uid, pos_iid, all_items, clicked_item_set, neg_item_num, sampling_index):
    """Sample negatives within a precomputed bucket index.

    Uses same bucket but different adset, with global fallback when needed.
    """
    # Sample negatives from the same region/campaign bucket but different adset; fallback to global if missing.
    scope = sampling_index.get("scope")
    item2adset = sampling_index.get("item2adset")
    adset_id = item2adset.get(pos_iid) if item2adset is not None else None

    if scope == "campaign":
        item2bucket = sampling_index.get("item2campaign")
    else:
        item2bucket = sampling_index.get("item2region")
    bucket_map = sampling_index.get("bucket_adset_items")

    bucket_id = item2bucket.get(pos_iid) if item2bucket is not None else None
    if bucket_id is None or adset_id is None or bucket_id not in bucket_map:
        return np.random.choice(all_items, neg_item_num).tolist()

    candidate = set()
    for other_adset, items in bucket_map[bucket_id].items():
        if other_adset != adset_id:
            candidate.update(items)

    candidate = list(candidate - clicked_item_set[uid] - {pos_iid})
    if len(candidate) < neg_item_num:
        return np.random.choice(all_items, neg_item_num).tolist()
    return np.random.choice(candidate, neg_item_num, replace=False).tolist()


def generate_negative_items_simple(uid, all_items, clicked_item_set, neg_item_num):
    """Rejection-sample global negatives for a user.

    Avoids the user's clicked set and duplicate negatives.
    """
    # Rejection sampling avoids rebuilding large candidate sets per row (O(N^2) total).
    # Rejection sampling avoids rebuilding large candidate sets per row (O(N^2) total).
    user_clicked = clicked_item_set.get(uid, set())
    neg_items = []
    while len(neg_items) < neg_item_num:
        candidate = np.random.choice(all_items)
        if candidate not in user_clicked and candidate not in neg_items:
            neg_items.append(candidate)
    return neg_items


def unroll_negatives(
    data,
    expected_negatives: int = None,
    split_name: str = "",
    allow_variable_negatives: bool = False,
    max_negatives: int = None,
):
    """Expand per-row neg_items into labeled positive/negative rows.

    Enforces expected counts and reports drops or truncation.
    """
    rows = []
    dropped = 0
    mismatch_hist: Dict[int, int] = {}
    truncated_hist: Dict[int, int] = {}
    for _, row in tqdm(data.iterrows(), total=len(data), desc="Unrolling negatives"):
        base_row = {key: value for key, value in row.items() if key != "neg_items"}
        negs = parse_neg_items(row["neg_items"])
        neg_count = len(negs)
        if max_negatives is not None and max_negatives > 0 and neg_count > max_negatives:
            truncated_hist[neg_count] = truncated_hist.get(neg_count, 0) + 1
            negs = negs[:max_negatives]
            neg_count = len(negs)
        original_neg_count = neg_count
        if expected_negatives is not None and neg_count != expected_negatives:
            if neg_count > expected_negatives:
                negs = negs[:expected_negatives]
                neg_count = expected_negatives
                mismatch_hist[original_neg_count] = mismatch_hist.get(original_neg_count, 0) + 1
            elif allow_variable_negatives:
                mismatch_hist[neg_count] = mismatch_hist.get(neg_count, 0) + 1
            else:
                dropped += 1
                continue

        positive_row = base_row.copy()
        positive_row["label"] = 1
        rows.append(positive_row)

        for neg_item in negs:
            negative_row = base_row.copy()
            negative_row.update({"item_id": neg_item, "label": 0})
            rows.append(negative_row)
    if dropped:
        print(f"[unroll_negatives] Dropped {dropped} rows in {split_name} due to mismatched negatives (expected={expected_negatives}).")
    if allow_variable_negatives and mismatch_hist:
        summary = ", ".join(
            f"{count_neg} negatives: {occurrences} rows" for count_neg, occurrences in sorted(mismatch_hist.items())
        )
        split_label = split_name or "dataset"
        print(f"[unroll_negatives] {split_label}: observed varying negative counts -> {summary}")
    if truncated_hist:
        summary = ", ".join(
            f"{count_neg}->{max_negatives}: {occurrences} rows" for count_neg, occurrences in sorted(truncated_hist.items())
        )
        split_label = split_name or "dataset"
        print(f"[unroll_negatives] {split_label}: truncated neg_items to max {max_negatives} for rows with counts {summary}")
    return pd.DataFrame(rows)


def filter_candidate_sets(
    data,
    expected_negatives: int = None,
    split_name: str = "",
    allow_variable_negatives: bool = False,
    max_negatives: int = None,
):
    """Validate and trim candidate-set neg_items per row.

    Returns a cleaned dataframe and reports mismatches or truncation.
    """
    # Validate/trim per-row neg_items candidate sets and report mismatches/truncation.
    rows = []
    dropped = 0
    mismatch_hist: Dict[int, int] = {}
    truncated_hist: Dict[int, int] = {}
    for _, row in tqdm(data.iterrows(), total=len(data), desc="Filtering candidate sets"):
        base_row = {key: value for key, value in row.items()}
        negs = parse_neg_items(row.get("neg_items", []))
        neg_count = len(negs)
        if max_negatives is not None and max_negatives > 0 and neg_count > max_negatives:
            truncated_hist[neg_count] = truncated_hist.get(neg_count, 0) + 1
            negs = negs[:max_negatives]
            neg_count = len(negs)
        original_neg_count = neg_count
        if expected_negatives is not None and neg_count != expected_negatives:
            if neg_count > expected_negatives:
                negs = negs[:expected_negatives]
                neg_count = expected_negatives
                mismatch_hist[original_neg_count] = mismatch_hist.get(original_neg_count, 0) + 1
            elif allow_variable_negatives:
                mismatch_hist[neg_count] = mismatch_hist.get(neg_count, 0) + 1
            else:
                dropped += 1
                continue

        base_row["neg_items"] = negs
        if "label" not in base_row:
            base_row["label"] = 1
        rows.append(base_row)

    if dropped:
        print(f"[filter_candidate_sets] Dropped {dropped} rows in {split_name} due to mismatched negatives (expected={expected_negatives}).")
    if allow_variable_negatives and mismatch_hist:
        summary = ", ".join(
            f"{count_neg} negatives: {occurrences} rows" for count_neg, occurrences in sorted(mismatch_hist.items())
        )
        split_label = split_name or "dataset"
        print(f"[filter_candidate_sets] {split_label}: observed varying negative counts -> {summary}")
    if truncated_hist:
        summary = ", ".join(
            f"{count_neg}->{max_negatives}: {occurrences} rows" for count_neg, occurrences in sorted(truncated_hist.items())
        )
        split_label = split_name or "dataset"
        print(f"[filter_candidate_sets] {split_label}: truncated neg_items to max {max_negatives} for rows with counts {summary}")

    return pd.DataFrame(rows)


def prepare_bpr_data(train_df, val_df, test_df, batch_size, features=None):
    """Convert labeled rows into grouped tensors for BPR training/evaluation.

    Returns DataLoaders with padded candidate groups.
    """
    if features is None:
        features = [col for col in train_df.columns if col != "label"]

    def _group_by_positive(df):
        """Group rows by each positive label to build BPR candidate lists."""
        feats = df[features].values
        labels = df["label"].values
        pos_idx = np.flatnonzero(labels == 1)
        if pos_idx.size == 0:
            return [], []
        ends = np.concatenate([pos_idx[1:], [len(labels)]])
        grouped_data = []
        grouped_labels = []
        for start, end in zip(pos_idx.tolist(), ends.tolist()):
            grouped_data.append(feats[start:end])
            grouped_labels.append(labels[start:end])
        return grouped_data, grouped_labels

    def _pad_groups(grouped_data, grouped_labels):
        """Pad grouped feature/label arrays to a uniform size."""
        if not grouped_data:
            return None, None
        max_group_size = max(len(group) for group in grouped_data)
        padded_data = []
        padded_labels = []
        for group_features, group_labels in zip(grouped_data, grouped_labels):
            current_size = len(group_features)
            if current_size < max_group_size:
                pad_size = max_group_size - current_size
                feature_dim = group_features.shape[1]
                padding_features = np.zeros((pad_size, feature_dim))
                padding_labels = np.zeros(pad_size)
                group_features = np.vstack([group_features, padding_features])
                group_labels = np.concatenate([group_labels, padding_labels])
            padded_data.append(group_features)
            padded_labels.append(group_labels)
        return np.array(padded_data), np.array(padded_labels)

    def create_bpr_dataset_train(df):
        """Create a TensorDataset for BPR training from labeled rows."""
        print(f"Creating BPR training dataset from labeled rows: {len(df)} total samples")
        grouped_data, grouped_labels = _group_by_positive(df)
        features_arr, labels_arr = _pad_groups(grouped_data, grouped_labels)
        if features_arr is None:
            raise ValueError("No positive labels found for BPR training dataset")
        features_tensor = torch.tensor(features_arr, dtype=torch.float32)
        labels_tensor = torch.tensor(labels_arr, dtype=torch.float32)
        return TensorDataset(features_tensor, labels_tensor)

    def create_bpr_dataset_eval(df):
        """Create a TensorDataset for BPR evaluation from labeled rows."""
        print(f"Creating BPR eval dataset: {len(df)} total samples")
        grouped_data, grouped_labels = _group_by_positive(df)
        features_arr, labels_arr = _pad_groups(grouped_data, grouped_labels)
        if features_arr is None:
            raise ValueError("No positive labels found for BPR eval dataset")
        features_tensor = torch.tensor(features_arr, dtype=torch.float32)
        labels_tensor = torch.tensor(labels_arr, dtype=torch.float32)
        return TensorDataset(features_tensor, labels_tensor)

    train_ds = create_bpr_dataset_train(train_df)
    val_ds = create_bpr_dataset_eval(val_df)
    test_ds = create_bpr_dataset_eval(test_df)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    train_eval_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader, train_eval_loader


def prepare_data(config: TrainingConfig, load_test: bool = True):
    """Load dataset splits, attach metadata, and build candidate negatives.

    Returns train/dev/test dataframes plus an optional CLIP embedding map.
    """
    dataset_dir = resolve_dataset_dir(config.dataset)

    # --- Load metadata tables ---
    item_meta = None
    need_item_meta = (
        config.use_item_features
        or (config.use_clip and "bytedance" in config.dataset)
        or config.use_insights
        or config.use_packing
        or (getattr(config, "test_region", "all") and str(config.test_region).lower() != "all")
    )
    if need_item_meta:
        item_meta = pd.read_csv(dataset_dir / "item_meta.csv", sep="\t")
        if "item_id" in item_meta.columns:
            before = len(item_meta)
            item_meta = item_meta.drop_duplicates(subset=["item_id"], keep="first")
            after = len(item_meta)
            if before != after:
                print(f"[prepare_data] Deduplicated item_meta on item_id: {before} -> {after}")

    user_meta = None
    if config.use_user_features:
        user_meta_path = dataset_dir / "user_meta.csv"
        if user_meta_path.exists():
            user_meta = pd.read_csv(user_meta_path, sep="\t")
        else:
            print(
                f"[prepare_data] Warning: use_user_features=True but user_meta.csv not found at '{user_meta_path}'. "
                "Continuing without user features."
            )
            user_meta = None

    if item_meta is not None and "Grocery_and_Gourmet_Food" in config.dataset:
        item_meta = item_meta.drop(columns=["r_complement", "r_substitute"], errors="ignore")

    iid2clip = _load_clip_embeddings(dataset_dir) if config.use_clip else None
    insight_df = (
        _load_tabular_features(
            dataset_dir / "item_insights.csv",
            id_col="item_id",
            feature_limit=config.insight_feature_limit,
            feature_label="insight",
        )
        if config.use_insights
        else None
    )
    packing_df = (
        _load_tabular_features(
            dataset_dir / "item_packing.csv",
            id_col="item_id",
            feature_limit=config.packing_feature_limit,
            feature_label="packing",
        )
        if config.use_packing
        else None
    )

    # Cache meta references on config for downstream consumers (e.g., chunked test loader).
    config._item_meta_df = item_meta
    config._user_meta_df = user_meta
    config._insight_df = insight_df
    config._packing_df = packing_df

    dev_path = dataset_dir / "dev.csv"
    train_path = dataset_dir / "train.csv"
    test_path = dataset_dir / config.test_file

    # --- Inference-only fast path ---
    if getattr(config, "inference_only", False):
        train = pd.DataFrame(columns=["user_id", "item_id", "label"])
        dev = pd.DataFrame(columns=["user_id", "item_id", "label"])
        test = None
        if load_test:
            if not test_path.exists():
                raise FileNotFoundError(f"Test split not found at {test_path}")
            test = pd.read_csv(test_path, sep="\t")
            if "label" not in test.columns:
                test["label"] = 0.0
            if "user_id" not in test.columns or "item_id" not in test.columns:
                raise KeyError("Test file must include 'user_id' and 'item_id' for inference_only.")
        return train, dev, test, iid2clip

    # --- Test-only fast path ---
    if getattr(config, "test_only_run", False):
        train = pd.DataFrame(columns=["user_id", "item_id", "label"])
        dev = pd.DataFrame(columns=["user_id", "item_id", "label"])
        test = None
        if load_test:
            if not test_path.exists():
                raise FileNotFoundError(f"Test split not found at {test_path}")
            test = pd.read_csv(test_path, sep="\t")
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
                region_col_present = region_col in test.columns
                if not region_col_present:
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
                if not region_col_present and region_col in test.columns:
                    test = test.drop(columns=[region_col])

            if "bytedance" in config.dataset:
                drop_cols = [col for col in BYTEDANCE_TO_DROP if col in test.columns]
                if drop_cols:
                    test = test.drop(columns=drop_cols)
            elif "time" in test.columns:
                test = test.drop(columns=["time"])
        return train, dev, test, iid2clip

    # --- Load full splits ---
    dev = pd.read_csv(dev_path, sep="\t")
    train = pd.read_csv(train_path, sep="\t")
    test = None
    if load_test:
        test = pd.read_csv(test_path, sep="\t")
        if config.test_file != "test.csv":
            print(f"[prepare_data] Loaded test split from '{config.test_file}'")

    # --- Optional metadata merge for Bytedance sampling ---
    if "bytedance" in config.dataset:
        sampling_cols = ["c_adset_id_c", "i_adset_id_c", "i_region_c", "c_new_active_campaign_id_c"]
        meta_for_sampling = _load_item_meta_for_sampling(dataset_dir, item_meta)
        if meta_for_sampling is not None:
            train = _merge_item_meta_cols(train, meta_for_sampling, sampling_cols)
            dev = _merge_item_meta_cols(dev, meta_for_sampling, sampling_cols)
            if test is not None:
                test = _merge_item_meta_cols(test, meta_for_sampling, sampling_cols)

    # --- Build candidate sets for training ---
    if "neg_items" not in dev.columns:
        raise ValueError(
            "[prepare_data] Dev split missing 'neg_items'. Dev/test must include sampled negatives."
        )
    frames_no_neg = [
        train,
        dev.drop(columns=["neg_items"], errors="ignore"),
    ]
    if test is not None:
        frames_no_neg.append(test.drop(columns=["neg_items"], errors="ignore"))
    all_df = pd.concat(frames_no_neg, ignore_index=True)

    if getattr(config, "train_negatives_from_train_only", False):
        neg_source_df = train
    else:
        neg_source_df = all_df

    clicked_item_set = {
        user_id: set(seq_df["item_id"].values.tolist())
        for user_id, seq_df in neg_source_df.groupby("user_id")
    }
    all_items = neg_source_df.item_id.unique()


    train = create_samples_direct(
        train,
        neg_source_df,
        all_items,
        clicked_item_set,
        neg_item_num=1,
        dataset=config.dataset,
        neg_scope=config.neg_scope,
        force_simple=getattr(config, "force_simple_negatives", False),
    )

    dev_expected = None if config.allow_variable_negatives else config.dev_neg
    test_expected = None if config.allow_variable_negatives else config.test_neg
    dev = filter_candidate_sets(
        dev,
        expected_negatives=dev_expected,
        split_name="dev",
        allow_variable_negatives=config.allow_variable_negatives,
        max_negatives=config.eval_max_neg,
    )
    if test is not None:
        test = filter_candidate_sets(
            test,
            expected_negatives=test_expected,
            split_name="test",
            allow_variable_negatives=config.allow_variable_negatives,
            max_negatives=config.eval_max_neg,
        )

    # --- Optional region filter on test ---
    if getattr(config, "test_region", "all") and str(config.test_region).lower() != "all" and test is not None:
        if getattr(config, "test_only_run", False):
            region_col = "i_region_c"
            if region_col not in test.columns:
                if item_meta is None or region_col not in item_meta.columns:
                    raise ValueError(
                        f"[prepare_data] Cannot filter by region: column '{region_col}' not available in test data or item_meta."
                    )
                region_lookup = item_meta[["item_id", region_col]].drop_duplicates(subset=["item_id"])
                test = test.merge(region_lookup, on="item_id", how="left")
            try:
                region_code, region_name = _resolve_region_identifier(config.test_region)
            except ValueError as exc:
                raise ValueError(f"[prepare_data] {exc}") from exc
            before = len(test)
            test = test[test["i_region_c"] == region_code].copy()
            if test.empty:
                raise ValueError(
                    f"[prepare_data] No test samples found for region '{region_name}' (code={region_code})."
                )
            config.test_region = region_name
            config.test_region_code = region_code
            print(f"[prepare_data] Filtered test split by campaign region '{region_name}' (code={region_code}): "
                  f"{before} -> {len(test)} rows.")
        else:
            print("[prepare_data] Warning: test_region specified but test_only mode is disabled; ignoring region filter.")

    # --- Drop unused columns ---
    if "bytedance" in config.dataset:
        train_cols_to_drop = [col for col in BYTEDANCE_TO_DROP if col in train.columns]
        dev_cols_to_drop = [col for col in BYTEDANCE_TO_DROP if col in dev.columns]
        test_cols_to_drop = [col for col in BYTEDANCE_TO_DROP if test is not None and col in test.columns]
        if train_cols_to_drop:
            train = train.drop(columns=train_cols_to_drop)
        if dev_cols_to_drop:
            dev = dev.drop(columns=dev_cols_to_drop)
        if test_cols_to_drop:
            test = test.drop(columns=test_cols_to_drop)
    else:
        for df in (train, dev, test):
            if df is not None and "time" in df.columns:
                df.drop(columns=["time"], inplace=True)

    return train, dev, test, iid2clip


class ChunkedTestLoader:
    """Stream test split from disk in chunks to reduce memory during test-only runs."""

    def __init__(
        self,
        config: TrainingConfig,
        features,
        batch_size: int,
        chunk_size: int,
        item_meta: Optional[pd.DataFrame] = None,
        user_meta: Optional[pd.DataFrame] = None,
        insight_df: Optional[pd.DataFrame] = None,
        packing_df: Optional[pd.DataFrame] = None,
    ) -> None:
        """Initialize a chunked test loader with metadata lookups."""
        self.config = config
        self.features = list(features)
        self.batch_size = int(batch_size)
        self.chunk_size = int(chunk_size)
        self.item_meta = item_meta
        self.user_meta = user_meta
        self.insight_df = insight_df
        self.packing_df = packing_df
        self.dataset = self  # provide dataset attribute for compatibility
        self._num_rows: Optional[int] = None

    def __len__(self):
        """Return the number of batches after iteration sets row count."""
        if self._num_rows is None:
            raise TypeError("Length unknown until iteration completes")
        return int(np.ceil(max(self._num_rows, 1) / self.batch_size))

    def _apply_region_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter a chunk by campaign region if configured."""
        if not (getattr(self.config, "test_region", "all") and str(self.config.test_region).lower() != "all"):
            return df
        region_col = "i_region_c"
        if region_col not in df.columns:
            if self.item_meta is None or region_col not in self.item_meta.columns:
                raise ValueError(
                    f"[ChunkedTestLoader] Cannot filter by region: column '{region_col}' not available."
                )
            region_lookup = self.item_meta[["item_id", region_col]].drop_duplicates(subset=["item_id"])
            df = df.merge(region_lookup, on="item_id", how="left")
        region_code, region_name = _resolve_region_identifier(self.config.test_region)
        before = len(df)
        df = df[df[region_col] == region_code].copy()
        if df.empty:
            raise ValueError(
                f"[ChunkedTestLoader] No test samples found for region '{region_name}' (code={region_code})."
            )
        self.config.test_region = region_name
        self.config.test_region_code = region_code
        print(f"[ChunkedTestLoader] Filtered test chunk by region '{region_name}' (code={region_code}): "
              f"{before} -> {len(df)} rows.")
        return df

    def __iter__(self):
        """Iterate test data in chunks and yield feature/label tensors."""
        self._num_rows = 0
        dataset_dir = resolve_dataset_dir(self.config.dataset)
        test_path = dataset_dir / self.config.test_file
        expected_neg = None if self.config.allow_variable_negatives else self.config.test_neg
        if not test_path.exists():
            raise FileNotFoundError(f"Test split not found at {test_path}")
        reader = pd.read_csv(test_path, sep="\t", chunksize=self.chunk_size)
        for raw_chunk in reader:
            chunk = raw_chunk
            chunk = unroll_negatives(
                chunk,
                expected_negatives=expected_neg,
                split_name="test",
                allow_variable_negatives=self.config.allow_variable_negatives,
                max_negatives=self.config.eval_max_neg,
            )

            if self.config.use_item_features and self.item_meta is not None:
                chunk = chunk.join(self.item_meta.set_index("item_id"), on="item_id")
            if self.config.use_user_features and self.user_meta is not None:
                chunk = chunk.join(self.user_meta.set_index("user_id"), on="user_id")
            if self.insight_df is not None:
                chunk = chunk.join(self.insight_df.set_index("item_id"), on="item_id")
            if self.packing_df is not None:
                chunk = chunk.join(self.packing_df.set_index("item_id"), on="item_id")

            chunk = self._apply_region_filter(chunk)

            if "bytedance" in self.config.dataset:
                drop_cols = [col for col in BYTEDANCE_TO_DROP if col in chunk.columns]
                if drop_cols:
                    chunk = chunk.drop(columns=drop_cols)
            elif "time" in chunk.columns:
                chunk = chunk.drop(columns=["time"])

            labels = chunk["label"].to_numpy(dtype=np.float32)
            feat_values = chunk[self.features].to_numpy(dtype=np.float32)
            self._num_rows += len(chunk)

            for start in range(0, len(chunk), self.batch_size):
                end = start + self.batch_size
                xb = torch.tensor(feat_values[start:end], dtype=torch.float32)
                yb = torch.tensor(labels[start:end], dtype=torch.float32)
                yield xb, yb

        if self._num_rows == 0:
            print("[ChunkedTestLoader] Warning: yielded zero rows from test split.")


__all__ = [
    "parse_space_vec",
    "parse_neg_items",
    "filter_candidate_sets",
    "resolve_dataset_dir",
    "prepare_data",
    "prepare_bpr_data",
    "create_samples_direct",
    "ChunkedTestLoader",
]
