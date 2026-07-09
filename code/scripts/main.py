
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "configs"))

import argparse
import datetime
import io
import json
import os
import torch
from dataclasses import asdict

import numpy as np
from typing import Optional

from config import TrainingConfig, build_checkpoint_path, build_log_path
from runner import (
    create_training_state,
    create_test_state,
    create_inference_state,
    evaluate,
    save_feature_importance_json,
    save_feature_importance_records,
    save_pointwise_predictions,
    save_rec_results_like_rechorus,
    train_model,
    print_split_metrics,
    _load_campaign_region_mapping,
    run_inference_only,
)
from utils import init_seed


_ORIG_STDOUT = None
_ORIG_STDERR = None
_CAPTURE_BUF = None


def _print_feature_importance(split_name: str, fi_values, feature_names, config=None):
    """Pretty-print feature importance values and optionally persist a JSON ranking."""
    try:
        import numpy as _np
        fi = _np.asarray(fi_values, dtype=_np.float32)
    except Exception:
        fi = None
    if fi is None or fi.size == 0:
        print(f"Feature importances ({split_name}): {fi_values}")
        return
    names = list(feature_names or [])
    if len(names) != fi.size:
        print(f"Feature importances ({split_name}): {fi.tolist()}")
        return
    total = float(fi.sum())
    if total > 0:
        fi = fi / total
    top = sorted(zip(names, fi.tolist()), key=lambda x: -x[1])
    print(f"Top feature importances ({split_name}):")
    for rank, (name, score) in enumerate(top, start=1):
        print(f"  {rank:2d}. {name}: {score:.4f}")
    if config is not None:
        key_name = split_name
        if split_name == "test":
            region_name = getattr(config, "test_region", "all")
            region_code = getattr(config, "test_region_code", None)
            if region_name and region_code is not None:
                try:
                    mapping = _load_campaign_region_mapping()
                    for name, code in mapping.items():
                        if code == region_code:
                            region_name = name
                            break
                except Exception:
                    pass
            key_name = region_name if region_name else "all"
        json_path = save_feature_importance_json(config.dataset, config.model_type, key_name, top)
        print(f"  -> Saved ranking JSON to {json_path}")


class _CaptureTee:
    def __init__(self, original_stream, buffer: io.StringIO):
        """Proxy stream that tees output into a StringIO buffer."""
        self._stream = original_stream
        self._buf = buffer

    def write(self, data):
        """Write to both the original stream and the capture buffer."""
        try:
            self._stream.write(data)
        except Exception:
            pass
        try:
            self._buf.write(data)
        except Exception:
            pass

    def flush(self):
        """Flush both the original stream and the capture buffer."""
        try:
            self._stream.flush()
        except Exception:
            pass
        try:
            self._buf.flush()
        except Exception:
            pass

    def isatty(self):
        """Expose isatty from the original stream when available."""
        try:
            return self._stream.isatty()
        except Exception:
            return False


def start_console_capture(also_stderr: bool = True):
    """Start capturing stdout (and optionally stderr) into a buffer."""
    global _ORIG_STDOUT, _ORIG_STDERR, _CAPTURE_BUF
    if _CAPTURE_BUF is not None:
        return
    _CAPTURE_BUF = io.StringIO()
    _ORIG_STDOUT = sys.stdout
    _ORIG_STDERR = sys.stderr
    sys.stdout = _CaptureTee(_ORIG_STDOUT, _CAPTURE_BUF)
    if also_stderr:
        sys.stderr = _CaptureTee(_ORIG_STDERR, _CAPTURE_BUF)


def end_console_capture_to_file(log_path: str, append: bool = True):
    """Stop capture and write buffered output to a log file."""
    global _ORIG_STDOUT, _ORIG_STDERR, _CAPTURE_BUF
    try:
        if _CAPTURE_BUF is None:
            return
        if _ORIG_STDOUT is not None:
            sys.stdout = _ORIG_STDOUT
        if _ORIG_STDERR is not None:
            sys.stderr = _ORIG_STDERR
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        mode = "a" if append else "w"
        raw = _CAPTURE_BUF.getvalue()
        try:
            lines = raw.split("\n")
            cleaned = "\n".join(seg.split("\r")[-1] for seg in lines)
        except Exception:
            cleaned = raw
        with open(log_path, mode, encoding="utf-8") as f:
            f.write(cleaned)
            f.flush()
    finally:
        _ORIG_STDOUT = None
        _ORIG_STDERR = None
        _CAPTURE_BUF = None


def parse_topk_arg(s):
    """Parse comma-separated top-k values into a list of ints."""
    if s is None:
        return None
    vals = [v.strip() for v in s.split(',') if v.strip()]
    try:
        return [int(v) for v in vals]
    except ValueError:
        raise ValueError(f"Invalid --*_topk value: {s}. Use comma-separated integers, e.g., '1,3,5'.")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="bytedance_br_20250401_20250407")
    parser.add_argument(
        "--model_type",
        type=str,
        default="fencr",
        choices=["fencr", "fencr_c", "mlp", "fm", "mlprechorus", "widedeep"],
        help="Model type to use",
    )
    parser.add_argument("--use_clip", action="store_true")
    parser.add_argument("--clip_pre_select", action="store_true", help="Feed CLIP features into selector stack instead of late fusion")
    parser.add_argument("--use_insights", action="store_true", help="Augment item features with insight vectors")
    parser.add_argument("--insight_limit", type=int, default=None, help="Maximum number of insight feature columns to keep (requires --use_insights).")
    parser.add_argument("--use_packing", action="store_true", help="Augment item features with packing vectors")
    parser.add_argument("--packing_limit", type=int, default=None, help="Maximum number of packing feature columns to keep (requires --use_packing).")
    parser.add_argument("--select_best_by_auc", action="store_true", help="Select best epoch based on validation AUC instead of NDCG@1.")
    parser.add_argument("--use_last_epoch_checkpoint", action="store_true", help="Use final trained epoch checkpoint instead of best-validation epoch checkpoint.")
    parser.add_argument("--skip_output_saving", action="store_true", help="Disable writing recommendation/prediction output files.")
    parser.add_argument("--dev_neg", type=int, default=10)
    parser.add_argument("--test_neg", type=int, default=10)
    parser.add_argument("--emb_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--layers", type=str, default="64,64", help="Hidden layer sizes separated by commas (e.g., '64,32')")
    parser.add_argument("--no_item_features", action="store_true", help="Disable item features")
    parser.add_argument("--no_user_features", action="store_true", help="Disable user features")
    parser.add_argument("--use_id", action="store_true")
    parser.add_argument("--loss_type", type=str, default="bce", choices=["bce", "bpr"])
    parser.add_argument("--allow_variable_negatives", action="store_true", help="Permit dev/test splits to have inconsistent negative counts without dropping rows")
    parser.add_argument("--eval_max_neg", type=int, default=None, help="Cap the number of negatives kept per dev/test row (applied before unrolling)")
    parser.add_argument("--epoch", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val_topk", type=str, default=None, help="Comma-separated Ks for validation (e.g., '1,3,5').")
    parser.add_argument("--test_topk", type=str, default=None, help="Comma-separated Ks for test (e.g., '1,3,5').")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (epochs)")
    parser.add_argument("--neg_scope", type=str, default="campaign", choices=["campaign", "region"], help="Negative sampling scope for Bytedance datasets")
    parser.add_argument("--train_negatives_from_train_only", action="store_true", help="Sample training negatives from train items only (no dev/test items).")
    parser.add_argument("--force_simple_negatives", action="store_true",
                        help="Always use global rejection sampling for training negatives.")
    parser.add_argument("--test_file", type=str, default="test.csv", help="Filename of the test split inside the dataset directory (e.g., 'test_all.csv')")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to a model checkpoint (state_dict) to load")
    parser.add_argument("--test_only", action="store_true", help="Skip training and evaluate the checkpoint on the test split only")
    parser.add_argument("--test_region", type=str, default="all",
                        help="Campaign region name or encoded id for test-only filtering (use 'all' for no filter).")
    parser.add_argument("--importance_split", type=str, default=None, choices=["train", "val", "test"], help="Dataset split used when collecting post-training feature importance")
    parser.add_argument("--collect_train_importance", action="store_true", help="Collect and report feature importance during training epochs")
    parser.add_argument("--use_sklearn_auc", action="store_true", help="Use sklearn roc_auc_score instead of group-based AUC.")
    parser.add_argument("--report_both_auc", action="store_true", help="Log both ReChorus-style AUC and sklearn ROC AUC.")
    parser.add_argument("--test_output", type=str, default="sigmoid", choices=["sigmoid", "logit"],
                        help="Format for saved test-only scores: 'sigmoid' probabilities or raw 'logit' outputs.")
    parser.add_argument("--rank_output", type=str, default="none", choices=["none", "user_item_rank"],
                        help="Optional export transform for pointwise scores. 'user_item_rank' ranks items within each user.")
    parser.add_argument("--rank_encoding", type=str, default="percentile", choices=["percentile", "ordinal"],
                        help="Encoding used when --rank_output=user_item_rank.")
    parser.add_argument("--preserve_raw_score", action=argparse.BooleanOptionalAction, default=True,
                        help="When rank output is enabled, also write the original model score as raw_score.")
    parser.add_argument("--test_chunk_size", type=int, default=None,
                        help="Optional chunk size (rows) for streaming test-only evaluation to reduce memory usage.")
    parser.add_argument("--inference_only", action="store_true", help="Pure inference: skip metrics, emit scores for test_file.")
    parser.add_argument("--inference_user_file", type=str, default=None, help="Optional user table for inference-only cartesian generation.")
    parser.add_argument("--inference_item_file", type=str, default=None, help="Optional item table for inference-only cartesian generation.")
    parser.add_argument("--inference_interaction_file", type=str, default=None, help="Optional user-item interaction table for inference-only scoring.")
    parser.add_argument("--inference_all_users_from_meta", action="store_true", help="For inference-only cartesian scoring, use all user_ids from dataset user_meta.csv instead of a generated inference_user_file.")
    parser.add_argument("--inference_item_chunk_size", type=int, default=1, help="Number of items per chunk when generating user-item cartesian in inference-only mode.")
    parser.add_argument("--inference_user_chunk_size", type=int, default=None, help="Optional number of users per subchunk when generating user-item cartesian inference blocks.")
    parser.add_argument("--inference_exclude_train_pairs", action=argparse.BooleanOptionalAction, default=True,
                        help="Exclude train-seen user-item pairs during inference-only cartesian scoring.")
    parser.add_argument("--collect_inference_importance", action="store_true", help="Collect per-interaction feature importance during inference-only runs.")
    parser.add_argument("--r_logic", type=float, default=0.0, help="Weight of logic regularizer loss (FENCRComplete).")
    parser.add_argument("--skip_pre_eval", action="store_true", help="Skip pre-training evaluation step.")
    parser.add_argument("--export_rule_outputs", action="store_true",
                        help="In inference, return rule embeddings/logits from FENCRComplete.")
    parser.add_argument("--export_rule_topk", type=int, default=0,
                        help="When exporting rule outputs, keep top-K rules by similarity (0=all).")
    return parser


def build_config(args) -> TrainingConfig:
    """Build a TrainingConfig from parsed CLI arguments."""
    layers = tuple(int(x.strip()) for x in args.layers.split(','))
    val_topk = parse_topk_arg(args.val_topk)
    test_topk = parse_topk_arg(args.test_topk)
    return TrainingConfig(
        dataset=args.dataset,
        model_type=args.model_type,
        use_clip=args.use_clip,
        clip_pre_select=args.clip_pre_select,
        insight_feature_limit=args.insight_limit,
        packing_feature_limit=args.packing_limit,
        use_item_features=not args.no_item_features,
        use_user_features=not args.no_user_features,
        use_id=args.use_id,
        use_insights=args.use_insights,
        use_packing=args.use_packing,
        select_best_by_auc=args.select_best_by_auc,
        use_last_epoch_checkpoint=args.use_last_epoch_checkpoint,
        skip_output_saving=args.skip_output_saving,
        use_sklearn_auc=args.use_sklearn_auc,
        report_both_auc=args.report_both_auc,
        dev_neg=args.dev_neg,
        test_neg=args.test_neg,
        emb_size=args.emb_size,
        batch_size=args.batch_size,
        layers=layers,
        loss_type=args.loss_type,
        epoch=args.epoch,
        lr=args.lr,
        val_topk=val_topk,
        test_topk=test_topk,
        patience=args.patience,
        neg_scope=args.neg_scope,
        train_negatives_from_train_only=args.train_negatives_from_train_only,
        force_simple_negatives=args.force_simple_negatives,
        allow_variable_negatives=args.allow_variable_negatives,
        test_file=args.test_file,
        importance_split=args.importance_split,
        collect_train_importance=args.collect_train_importance,
        test_only_run=args.test_only,
        test_region=args.test_region,
        test_output=args.test_output,
        rank_output=args.rank_output,
        rank_encoding=args.rank_encoding,
        preserve_raw_score=args.preserve_raw_score,
        eval_max_neg=args.eval_max_neg,
        test_chunk_size=args.test_chunk_size,
        inference_only=args.inference_only,
        inference_user_file=args.inference_user_file,
        inference_item_file=args.inference_item_file,
        inference_interaction_file=args.inference_interaction_file,
        inference_all_users_from_meta=args.inference_all_users_from_meta,
        inference_item_chunk_size=args.inference_item_chunk_size,
        inference_user_chunk_size=args.inference_user_chunk_size,
        inference_exclude_train_pairs=args.inference_exclude_train_pairs,
        collect_inference_importance=args.collect_inference_importance,
        use_candidate_sets=True,
        r_logic=args.r_logic,
        skip_pre_eval=args.skip_pre_eval,
        export_rule_outputs=args.export_rule_outputs,
        export_rule_topk=args.export_rule_topk,
    )


def _resolve_checkpoint_path(args, config: TrainingConfig) -> str:
    """Resolve and validate the checkpoint path for test/inference modes."""
    ckpt_path = args.checkpoint or build_checkpoint_path(config)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    return ckpt_path


def _log_experiment_start():
    """Start console capture and print a start banner."""
    try:
        start_console_capture(also_stderr=True)
    except Exception as e:
        print(f"Warning: failed to start console capture: {e}")
    try:
        start_time = datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')
        print("=" * 80)
        print(f"Experiment Start: {start_time}")
        print("=" * 80)
        sys.stdout.flush()
    except Exception:
        pass


def _log_config(config: TrainingConfig):
    """Log the resolved training config for reproducibility."""
    try:
        print("TrainingConfig:", json.dumps(asdict(config), indent=2))
    except Exception:
        print("TrainingConfig:", config)


def _create_state(args, config: TrainingConfig):
    """Create the appropriate TrainingState and optional checkpoint path."""
    if args.inference_only:
        ckpt_path = _resolve_checkpoint_path(args, config)
        if args.inference_interaction_file:
            config.test_file = os.path.basename(args.inference_interaction_file)
        elif args.inference_item_file:
            config.test_file = os.path.basename(args.inference_item_file)
        state = create_inference_state(config, ckpt_path=ckpt_path)
        return state, ckpt_path
    if args.test_only:
        ckpt_path = _resolve_checkpoint_path(args, config)
        state = create_test_state(config, ckpt_path=ckpt_path)
        return state, ckpt_path
    state = create_training_state(config)
    return state, None


def _run_inference(state, ckpt_path: str):
    """Run inference-only flow and write outputs if configured."""
    print("==== Inference-only ====")
    print(f"Loading checkpoint from: {ckpt_path}")
    state.config.test_only_run = True
    run_inference_only(state, ckpt_path)


def _run_test_only(state, ckpt_path: str):
    """Run test-only evaluation and persist metrics/importance outputs."""
    print("==== Test-only Evaluation ====")
    print(f"Loading checkpoint from: {ckpt_path}")
    collect_imp = bool(state.config.importance_split)
    post_eval = evaluate(state, ckpt=ckpt_path, collect_importance=collect_imp, splits=("test",))
    if state.config.importance_split and state.config.importance_split != "test":
        imp_eval = evaluate(
            state,
            ckpt=ckpt_path,
            collect_importance=True,
            splits=(state.config.importance_split,),
            print_metrics=False,
        )
        if state.config.importance_split in imp_eval and "feature_importance" in imp_eval[state.config.importance_split]:
            post_eval.setdefault(state.config.importance_split, {}).update(
                {"feature_importance": imp_eval[state.config.importance_split]["feature_importance"]}
            )
    try:
        if 'pred' in post_eval.get('test', {}):
            preds = np.array(post_eval['test']['pred'])
            if state.config.test_chunk_size:
                print("Skipping recommendation saving: chunked test-only mode does not hold full test dataframe.")
            else:
                save_rec_results_like_rechorus(state.config, 'test', preds)
    except Exception as e:
        print(f"Warning: failed to save test recommendations: {e}")
    for split_name, split_eval in post_eval.items():
        detail = split_eval.get("feature_importance_detail")
        if detail is None:
            continue
        save_split = split_name
        if state.config.test_only_run and split_name == "test":
            test_stem = Path(state.config.test_file).stem
            save_split = f"{split_name}_{test_stem}"
        try:
            saved_path = save_feature_importance_records(
                state.config,
                save_split,
                state.feature_names,
                detail,
            )
            if saved_path:
                print(f"[feature_importance] Saved per-interaction records to {saved_path}")
        except Exception as exc:
            print(f"[feature_importance] Warning: failed to save detailed importances for {split_name}: {exc}")
    for split_name, split_eval in post_eval.items():
        fi = split_eval.get("feature_importance")
        if fi is not None:
            _print_feature_importance(split_name, fi, state.feature_names, state.config)
    for split_name, split_results in post_eval.items():
        auc = split_results.get("auc")
        hr = split_results.get("hr", {})
        ndcg = split_results.get("ndcg", {})
        extras = {k: v for k, v in split_results.items() if k not in {'auc', 'hr', 'ndcg', 'pred', 'feature_importance'}}
        print_split_metrics(split_name, auc, hr, ndcg, extras)


def _run_training(state, checkpoint: Optional[str]):
    """Run full training, optionally initializing from a checkpoint."""
    if checkpoint:
        try:
            state.model.load_state_dict(torch.load(checkpoint, map_location=state.device))
            print(f"Loaded checkpoint from {checkpoint} before training.")
        except Exception as exc:
            print(f"Warning: failed to load checkpoint '{checkpoint}': {exc}")
    train_model(state)


def main():
    """CLI entry point for training, evaluation, or inference."""
    init_seed(42)
    parser = build_parser()
    args = parser.parse_args()
    config = build_config(args)

    _log_experiment_start()
    _log_config(config)

    state, ckpt_path = _create_state(args, config)
    print("Features:", state.features)
    print("Model:", state.model)

    if args.inference_only:
        _run_inference(state, ckpt_path)
    elif args.test_only:
        _run_test_only(state, ckpt_path)
    else:
        _run_training(state, args.checkpoint)

    try:
        log_path = build_log_path(state.config)
        end_console_capture_to_file(log_path, append=True)
        print(f"Console output saved to: {log_path}")
    except Exception as e:
        print(f"Warning: failed to save console log: {e}")


if __name__ == "__main__":
    main()
