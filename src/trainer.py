"""EpiFuse training, validation selection and frozen-threshold testing."""
import os
import gc
import csv
import json
import time
import random
import logging
import warnings
from pathlib import Path

os.environ["WANDB_SILENT"] = "true"
logging.getLogger("wandb").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import KFold, train_test_split as sk_train_test_split
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts, OneCycleLR
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PygDataLoader
from tqdm import tqdm

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Optional wandb import
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None

# Core model components
from model.loss import hierarchical_loss
from model.metric import HierarchicalMetrics
from model.callbacks import EarlyStopping, ModelCheckpoint


# Utilities
from utils import (seed_everything, get_device, load_data, initialize_wandb, train_test_split,
                  get_data_splits_by_mode, save_embedding_plots, compute_simple_debug_stats)
# TODO: Added data splitting utilities for AsEP paper compatibility
from data.data_splits import get_dataset_splits, apply_splits_to_dataset, validate_split_compatibility


from model.factory import create_model


torch.set_float32_matmul_precision("high")

SURFACE_DIAGNOSTIC_REVISION = "stable-binder-attention-v2"


import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def build_model(cfg, device):
    return create_model(cfg).to(device)


def _to_float(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    if isinstance(value, np.generic):
        return float(value)
    return float(value)


def _resolve_validation_monitor(monitor, val_loss, val_metrics, val_loss_comp):
    """Resolve a configurable validation monitor to a scalar.

    Supported names include:
    - val_loss / loss
    - any key in val_metrics, e.g. epitope_auprc, epitope_auc, edge_auprc
    - any key in val_loss_comp

    A leading "val_" prefix is optional for metric/loss-component keys, so
    val_epitope_auprc and epitope_auprc both work.
    """
    monitor_key = str(monitor)
    normalized = monitor_key.lower()
    if normalized in {"val_loss", "loss"}:
        return _to_float(val_loss)

    candidates = [monitor_key]
    if monitor_key.startswith("val_"):
        candidates.append(monitor_key[4:])
    else:
        candidates.append(f"val_{monitor_key}")

    for key in candidates:
        if key in val_metrics:
            return _to_float(val_metrics[key])
        if key in val_loss_comp:
            return _to_float(val_loss_comp[key])

    available = sorted(
        {"val_loss", *val_metrics.keys(), *val_loss_comp.keys()}
    )
    raise KeyError(
        f"Validation monitor '{monitor_key}' was not found. "
        f"Available monitors: {', '.join(available)}"
    )


def _monitor_improved(current, best, mode):
    if best is None:
        return True
    if str(mode).lower() == "min":
        return current < best
    return current > best


def _surface_finite_checks_enabled(cfg):
    if str(cfg.model.name) not in {
        "epiformer_surface",
        "epiformer_surfbind_features",
        "epifuse_refined",
        "epifuse_interface_gate",
        "epifuse_surface_context",
        "epifuse_paired_transport",
        "epifuse_paired_transport_v2",
    }:
        return False
    surface_cfg = getattr(cfg.model.epiformer, "surface_patch", None)
    return surface_cfg is None or bool(getattr(surface_cfg, "check_finite", True))


def _batch_context(batch, batch_index, epoch=None):
    identifiers = []
    for name in ("complex_code", "pdb_id", "name", "id"):
        value = getattr(batch, name, None)
        if value is not None:
            identifiers.append(f"{name}={value}")
    suffix = f", {', '.join(identifiers)}" if identifiers else ""
    epoch_prefix = f"epoch={epoch}, " if epoch is not None else ""
    return f"{epoch_prefix}batch={batch_index}{suffix}"


def _nonfinite_gradient_summary(model, limit=12):
    bad = []
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        if gradient is None:
            continue
        finite = torch.isfinite(gradient)
        if bool(finite.all()):
            continue
        bad_count = int((~finite).sum().item())
        finite_gradient = gradient[finite]
        finite_max = (
            float(finite_gradient.abs().max().item())
            if finite_gradient.numel() > 0 else float("nan")
        )
        bad.append(
            f"{name} (nonfinite={bad_count}, max_finite_abs={finite_max:.6g})"
        )
    shown = bad[:limit]
    if len(bad) > limit:
        shown.append(f"... and {len(bad) - limit} more parameters")
    return "; ".join(shown) if shown else "no individual non-finite gradient found"


# def create_dataloader(dataset, cfg, batch_size, shuffle=True):
#     """Create PyG DataLoader with proper batching"""
#     return PygDataLoader(
#         dataset,
#         batch_size=batch_size,
#         shuffle=shuffle,
#         num_workers=cfg.num_threads,
#         pin_memory=False,
#         follow_batch=['ag_res', 'ab_res']
#     )


def seed_worker(worker_id):
    import numpy as np, random, torch
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def create_dataloader(dataset, cfg, batch_size, shuffle=True):
    g = torch.Generator()
    g.manual_seed(cfg.seed)  # fixed across runs
    return PygDataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_threads,
        pin_memory=False,
        follow_batch=['ag_res', 'ab_res'],
        worker_init_fn=seed_worker,
        generator=g,
        persistent_workers=False,  # optional: disable to simplify determinism
    )



def pretrain_epoch(model, loader, optimizer, device, cfg, epoch):
    """
    pre-training loop with joint loss computation
    [Inference] Single ResMP task + joint decoder loss per batch
    """
    model.train()
    total_loss = 0
    loss_components = {}

    for batch in tqdm(loader, desc=f"Pre-training Epoch {epoch}"):
        batch = batch.to(device)
        
        # Compute joint loss: encoder_loss + decoder_loss
        batch_loss, batch_components = compute_joint_pretrain_loss(model, batch, cfg, device)
        
        # Backward pass
        optimizer.zero_grad()
        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.hparams.train.grad_clip)
        optimizer.step()
        
        total_loss += batch_loss.item()
        for k, v in batch_components.items():
            loss_components[k] = loss_components.get(k, 0) + v

    for k in loss_components:
        loss_components[k] /= len(loader)
    return total_loss / len(loader), loss_components


def train_epoch(model, loader, optimizer, device, metrics, cfg, epoch):
    """Fine-tuning epoch with optional debug monitoring"""
    model.train()
    total_loss = 0
    metrics.reset()
    loss_components = {}

    check_finite = _surface_finite_checks_enabled(cfg)
    surface_cfg = getattr(cfg.model.epiformer, "surface_patch", None)
    max_nonfinite_skips = (
        int(getattr(surface_cfg, "max_nonfinite_skips_per_epoch", 3))
        if check_finite else 0
    )
    diagnose_nonfinite = (
        bool(getattr(surface_cfg, "diagnose_nonfinite_gradients", True))
        if check_finite else False
    )
    nonfinite_skips = 0
    for batch_index, batch in enumerate(
        tqdm(loader, desc=f"Training Epoch {epoch}")
    ):
        batch = batch.to(device)
        outputs = model(batch)
        
        loss, comp = hierarchical_loss(
                outputs, 
                batch, 
                device, 
                cfg,
                model=model,
                epoch=epoch,
                return_components=True
            )
        comp.update(outputs.get("gate_statistics", {}))

        if check_finite and not bool(torch.isfinite(loss)):
            raise FloatingPointError(
                "epiformer_surface produced a non-finite training loss at "
                + _batch_context(batch, batch_index, epoch)
            )
        
        optimizer.zero_grad()
        try:
            loss.backward()
        except FloatingPointError as exc:
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(
                f"{exc} at {_batch_context(batch, batch_index, epoch)}"
            ) from exc
        try:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg.hparams.train.grad_clip,
                error_if_nonfinite=check_finite,
            )
        except RuntimeError as exc:
            if check_finite:
                nonfinite_skips += 1
                diagnostic = (
                    "epiformer_surface produced non-finite gradients at "
                    + _batch_context(batch, batch_index, epoch)
                    + ". Affected parameters: "
                    + _nonfinite_gradient_summary(model)
                )
                optimizer.zero_grad(set_to_none=True)
                if diagnose_nonfinite:
                    raise FloatingPointError(diagnostic) from exc
                if nonfinite_skips > max_nonfinite_skips:
                    raise FloatingPointError(
                        diagnostic
                        + f". Exceeded {max_nonfinite_skips} skipped batches in this epoch"
                    ) from exc
                tqdm.write(
                    "WARNING: "
                    + diagnostic
                    + f". Skipping optimizer step ({nonfinite_skips}/{max_nonfinite_skips})"
                )
                total_loss += loss.item()
                for k, v in comp.items():
                    value = v.detach() if isinstance(v, torch.Tensor) else v
                    loss_components[k] = loss_components.get(k, 0) + value
                metrics.update(outputs, batch)
                continue
            raise
        optimizer.step()

        total_loss += loss.item()
        for k, v in comp.items():
            value = v.detach() if isinstance(v, torch.Tensor) else v
            loss_components[k] = loss_components.get(k, 0) + value
        metrics.update(outputs, batch)
        

    for k in loss_components:
        loss_components[k] /= len(loader)
    return total_loss / len(loader), metrics.compute(), loss_components


def validate_epoch(model, loader, device, metrics, cfg, epoch):
    """Validation epoch with fixed thresholds"""
    model.eval()
    total_loss = 0
    metrics.reset()
    loss_components = {}
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation"):
            batch = batch.to(device)
            outputs = model(batch)

            loss, comp = hierarchical_loss(
                    outputs, 
                    batch, 
                    device, 
                    cfg,
                    model=model,
                    epoch=epoch,
                    return_components=True
                )
            comp.update(outputs.get("gate_statistics", {}))
            
            total_loss += loss.item()
            for k, v in comp.items():
                loss_components[k] = loss_components.get(k, 0) + v
            
            # Update metrics
            metrics.update(outputs, batch)
        
        # Compute metrics with fixed thresholds
        final_metrics = metrics.compute()
        
        for k in loss_components:
            loss_components[k] /= len(loader)
        
    return total_loss / len(loader), final_metrics, loss_components


def calibrate_edge_threshold(
    model,
    loader,
    device,
    metric_extractor,
    num_bins=1001,
    objective="f1",
):
    """Select an edge-probability threshold using validation data only."""
    num_bins = max(3, int(num_bins))
    if objective not in {"f1", "mcc"}:
        raise ValueError("edge threshold objective must be 'f1' or 'mcc'")

    positive_histogram = torch.zeros(num_bins, dtype=torch.long)
    negative_histogram = torch.zeros(num_bins, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Calibrating edge threshold"):
            batch = batch.to(device)
            outputs = model(batch)
            probabilities, labels = metric_extractor._extract_edge_data_from_batch(
                outputs, batch
            )
            if probabilities is None or probabilities.numel() == 0:
                continue
            probabilities = probabilities.detach().float().cpu().clamp(0.0, 1.0)
            labels = labels.detach().bool().cpu()
            bin_indices = torch.floor(
                probabilities * float(num_bins - 1)
            ).long().clamp(0, num_bins - 1)
            positive_histogram += torch.bincount(
                bin_indices[labels], minlength=num_bins
            )
            negative_histogram += torch.bincount(
                bin_indices[~labels], minlength=num_bins
            )

    total_positive = positive_histogram.sum().double()
    total_negative = negative_histogram.sum().double()
    if total_positive <= 0 or total_negative <= 0:
        raise ValueError(
            "Cannot calibrate edge threshold without both positive and negative "
            "validation edges"
        )

    true_positive = torch.flip(
        torch.cumsum(torch.flip(positive_histogram, dims=[0]), dim=0), dims=[0]
    ).double()
    false_positive = torch.flip(
        torch.cumsum(torch.flip(negative_histogram, dims=[0]), dim=0), dims=[0]
    ).double()
    false_negative = total_positive - true_positive
    true_negative = total_negative - false_positive
    eps = 1e-12
    precision = true_positive / (true_positive + false_positive + eps)
    recall = true_positive / (true_positive + false_negative + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    mcc_denominator = torch.sqrt(
        (true_positive + false_positive)
        * (true_positive + false_negative)
        * (true_negative + false_positive)
        * (true_negative + false_negative)
    )
    mcc = (
        (true_positive * true_negative - false_positive * false_negative)
        / (mcc_denominator + eps)
    )
    scores = f1 if objective == "f1" else mcc
    best_score = scores.max()
    # Prefer the highest threshold when quantized candidates tie: this reduces
    # false-positive docking constraints without reducing the selected metric.
    tied = torch.where(torch.isclose(scores, best_score, rtol=0.0, atol=1e-12))[0]
    best_index = int(tied[-1].item())
    threshold = best_index / float(num_bins - 1)
    statistics = {
        "objective": objective,
        "objective_value": float(scores[best_index]),
        "threshold": float(threshold),
        "threshold_source": "validation",
        "selection_split": "validation",
        "f1": float(f1[best_index]),
        "mcc": float(mcc[best_index]),
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "tp": int(true_positive[best_index]),
        "fp": int(false_positive[best_index]),
        "tn": int(true_negative[best_index]),
        "fn": int(false_negative[best_index]),
        "num_bins": num_bins,
    }
    return threshold, statistics


def _select_binary_threshold(
    positive_histogram,
    negative_histogram,
    num_bins,
    objective,
    target_name,
):
    """Select a threshold from validation-only probability histograms."""
    if objective not in {"f1", "mcc"}:
        raise ValueError("node threshold objective must be 'f1' or 'mcc'")

    total_positive = positive_histogram.sum().double()
    total_negative = negative_histogram.sum().double()
    if total_positive <= 0 or total_negative <= 0:
        raise ValueError(
            f"Cannot calibrate {target_name} threshold without both positive "
            "and negative validation residues"
        )

    true_positive = torch.flip(
        torch.cumsum(torch.flip(positive_histogram, dims=[0]), dim=0), dims=[0]
    ).double()
    false_positive = torch.flip(
        torch.cumsum(torch.flip(negative_histogram, dims=[0]), dim=0), dims=[0]
    ).double()
    false_negative = total_positive - true_positive
    true_negative = total_negative - false_positive
    eps = 1e-12
    precision = true_positive / (true_positive + false_positive + eps)
    recall = true_positive / (true_positive + false_negative + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    mcc_denominator = torch.sqrt(
        (true_positive + false_positive)
        * (true_positive + false_negative)
        * (true_negative + false_positive)
        * (true_negative + false_negative)
    )
    mcc = (
        (true_positive * true_negative - false_positive * false_negative)
        / (mcc_denominator + eps)
    )
    scores = f1 if objective == "f1" else mcc
    best_score = scores.max()
    # A higher threshold is the deterministic tie-breaker and is more
    # conservative for the strongly imbalanced residue labels.
    tied = torch.where(torch.isclose(scores, best_score, rtol=0.0, atol=1e-12))[0]
    best_index = int(tied[-1].item())
    threshold = best_index / float(num_bins - 1)
    return threshold, {
        "objective": objective,
        "objective_value": float(scores[best_index]),
        "threshold": float(threshold),
        "threshold_source": "validation",
        "selection_split": "validation",
        "f1": float(f1[best_index]),
        "mcc": float(mcc[best_index]),
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "tp": int(true_positive[best_index]),
        "fp": int(false_positive[best_index]),
        "tn": int(true_negative[best_index]),
        "fn": int(false_negative[best_index]),
        "num_bins": int(num_bins),
    }


def calibrate_node_thresholds(
    model,
    loader,
    device,
    configured_epi_threshold,
    configured_para_threshold,
    num_bins=1001,
    objective="mcc",
):
    """Calibrate epitope and paratope thresholds on held-out validation data."""
    num_bins = max(3, int(num_bins))
    objective = str(objective).lower()
    if objective not in {"f1", "mcc"}:
        raise ValueError("node threshold objective must be 'f1' or 'mcc'")

    histograms = {
        "epitope": {
            "positive": torch.zeros(num_bins, dtype=torch.long),
            "negative": torch.zeros(num_bins, dtype=torch.long),
        },
        "paratope": {
            "positive": torch.zeros(num_bins, dtype=torch.long),
            "negative": torch.zeros(num_bins, dtype=torch.long),
        },
    }
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Calibrating node thresholds"):
            batch = batch.to(device)
            outputs = model(batch)
            node_data = {
                "epitope": (outputs["epitope_prob"], batch["ag_res"].y),
                "paratope": (outputs["paratope_prob"], batch["ab_res"].y),
            }
            for target_name, (probabilities, labels) in node_data.items():
                probabilities = (
                    probabilities.detach().float().flatten().cpu().clamp(0.0, 1.0)
                )
                labels = labels.detach().flatten().bool().cpu()
                if probabilities.numel() != labels.numel():
                    raise ValueError(
                        f"{target_name} calibration received {probabilities.numel()} "
                        f"probabilities but {labels.numel()} labels"
                    )
                bin_indices = torch.floor(
                    probabilities * float(num_bins - 1)
                ).long().clamp(0, num_bins - 1)
                histograms[target_name]["positive"] += torch.bincount(
                    bin_indices[labels], minlength=num_bins
                )
                histograms[target_name]["negative"] += torch.bincount(
                    bin_indices[~labels], minlength=num_bins
                )

    configured = {
        "epitope": float(configured_epi_threshold),
        "paratope": float(configured_para_threshold),
    }
    thresholds = {}
    statistics = {}
    for target_name in ("epitope", "paratope"):
        try:
            threshold, target_statistics = _select_binary_threshold(
                histograms[target_name]["positive"],
                histograms[target_name]["negative"],
                num_bins,
                objective,
                target_name,
            )
        except ValueError as exc:
            threshold = configured[target_name]
            target_statistics = {
                "objective": "fixed",
                "threshold": threshold,
                "threshold_source": "configured",
                "selection_split": None,
                "fallback_reason": str(exc),
                "num_bins": num_bins,
            }
            print(f"WARNING: {exc}; using configured threshold {threshold:.4f}.")
        thresholds[target_name] = threshold
        statistics[target_name] = target_statistics
    return thresholds, statistics


def save_test_results_csv(
    summary_dir,
    model_name,
    run_id,
    split_method,
    test_loss,
    test_metrics,
    test_loss_comp,
    edge_threshold,
    edge_threshold_source,
    epi_threshold,
    epi_threshold_source,
    para_threshold,
    para_threshold_source,
    total_time_s,
):
    """Write one flat, machine-readable row while preserving text logging."""
    summary_dir = Path(summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)
    output_path = summary_dir / f"{model_name}_test_results.csv"
    values = {
        "run_id": str(run_id),
        "model": str(model_name),
        "split_method": str(split_method),
        "test_loss": float(test_loss),
        "edge_threshold": float(edge_threshold),
        "edge_threshold_source": str(edge_threshold_source),
        "epitope_threshold": float(epi_threshold),
        "epitope_threshold_source": str(epi_threshold_source),
        "paratope_threshold": float(para_threshold),
        "paratope_threshold_source": str(para_threshold_source),
        "total_time_s": float(total_time_s),
    }
    for prefix, metrics in (("test_", test_metrics), ("test_loss_", test_loss_comp)):
        for key, value in metrics.items():
            values[f"{prefix}{key}"] = (
                value.item() if hasattr(value, "item") else value
            )
    with open(output_path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values.keys()))
        writer.writeheader()
        writer.writerow(values)
    print(f"→ Test summary saved to {output_path}")
    return output_path





def get_run_id(cfg):
    """Generate unique run ID"""
    if cfg.get("run_id"):
        return str(cfg.run_id)
    return f"{cfg.dataset.graph_type}_{time.strftime('%Y%m%d-%H%M%S')}"


@hydra.main(version_base="1.3", config_path=None, config_name=None)
def main(cfg: DictConfig):
    """Main training function with end-to-end pre-training"""
    start_time = time.time()
    device = get_device(cfg)
    # print(cfg)
    
    # Resolve repository-relative data, split, and checkpoint paths from this
    # file. An explicit environment override supports external server mounts.
    project_root_override = os.environ.get("EPIFORMER_PROJECT_ROOT")
    if project_root_override:
        proj_dir = Path(project_root_override).expanduser().resolve()
    else:
        proj_dir = Path(__file__).resolve().parent.parent
    print(f"Project root: {proj_dir}")
    checkpoint_base_dir = (
        proj_dir / Path(cfg.callbacks.model_checkpoint.dirpath)
    )

    # Handle resume functionality
    checkpoint = None
    if cfg.resume:
        if not cfg.get("run_id"):
            raise ValueError("resume=true requires a non-empty run_id")
        run_id = str(cfg.run_id)
        checkpoint_filename = f"{cfg.model.name}_last.pt"
        checkpoint_candidates = [
            checkpoint_base_dir / run_id / checkpoint_filename,
            # Backward compatibility: older trainer versions appended run_id
            # both before and inside ModelCheckpoint.
            checkpoint_base_dir / run_id / run_id / checkpoint_filename,
        ]
        checkpoint_path = next(
            (path for path in checkpoint_candidates if path.is_file()), None
        )
        if checkpoint_path is None:
            attempted = "\n".join(f"  - {path}" for path in checkpoint_candidates)
            raise FileNotFoundError(
                f"No checkpoint found for run {run_id}. Tried:\n{attempted}"
            )

        print(f"Resuming from checkpoint: {checkpoint_path}")
        checkpoint = ModelCheckpoint.load_checkpoint(checkpoint_path, device)
        # Use seed from checkpoint for reproducibility
        seed = checkpoint['config'].get('seed', cfg.seed)
    else:
        seed = cfg.seed
        run_id = get_run_id(cfg)
        cfg.run_id = run_id

    
    print(f"EpiFuse - Run ID: {run_id}")
    if str(cfg.model.name) in {
        "epiformer_surface",
        "epiformer_surfbind_features",
        "epifuse_refined",
        "epifuse_interface_gate",
        "epifuse_surface_context",
        "epifuse_paired_transport",
        "epifuse_paired_transport_v2",
    }:
        print(f"Surface diagnostic revision: {SURFACE_DIAGNOSTIC_REVISION}")
    print(f"Using device: {device}")
    
    seed_everything(seed)  # Use the correct seed variable

    # print(proj_dir)
    
    # Select dataset based on model graph type
    graph_type = cfg.dataset.graph_type
    
    if graph_type == "raad-plm":
        # RAAD with PLM-specific embedding
        plm_type = cfg.dataset.plm_type
        dataset_filename = getattr(cfg.dataset, plm_type)
        print(f"Using RAAD dataset with {plm_type}: {dataset_filename}")
    
    configured_dataset_path = getattr(cfg.dataset, "data_path", None)
    if configured_dataset_path:
        dataset_path = Path(str(configured_dataset_path)).expanduser()
        if not dataset_path.is_absolute():
            dataset_path = proj_dir / dataset_path
    else:
        dataset_path = proj_dir / "data/asep/m3epi" / dataset_filename

    print(f"Loading dataset from: {dataset_path}")
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_path}. "
            "Set dataset.data_path for an explicit dataset file, or place the "
            "file under <project-root>/data/asep/m3epi/."
        )
    full_data = load_data(str(dataset_path))
    print(f"Dataset contains {len(full_data)} complexes")
    
    # Mode-specific data handling
    if cfg.mode.mode == "dev":
        full_data = full_data[:cfg.mode.data.dev_subset]
    
    # TODO: STEP 1: Enhanced Data Split with AsEP paper compatibility
    print("\n=== STEP 1: Data Split ===")
    print(f"Split method: {cfg.dataset.split.method}")
    
    # Get splits based on configuration
    split_dict_path = proj_dir / cfg.dataset.split.split_dict_path
    splits = get_dataset_splits(split_dict_path, len(full_data), cfg.dataset.split)
    
    # Validate splits
    validate_split_compatibility(len(full_data), splits, cfg.dataset.split.method)
    
    # Apply splits to dataset
    train_data, valid_data, test_data = apply_splits_to_dataset(full_data, splits)

    del full_data  # Delete the reference to the original full_data
    gc.collect()  # Explicitly trigger garbage collection
    
    # In test mode: combine train+val for training, use test for testing
    if cfg.mode.mode == "test":
        if len(valid_data) > 0:
            print("Test mode: Combining train+valid for training")
            train_data = train_data + valid_data  # Combine train+val
            valid_data = []  # No validation set
        # test_data remains unchanged
    
    print(f"Train: {len(train_data)}, Valid: {len(valid_data)}, Test: {len(test_data)}")
    
    # For backward compatibility, merge train+valid for cross-validation if no separate validation
    if cfg.mode.mode == "train" and len(valid_data) > 0:
        print("Train mode: Using train+valid for cross-validation, test set held out")
        cv_data = train_data + valid_data
    else:
        cv_data = train_data
    
    # Initialize wandb (optional)
    use_wandb = cfg.logging_method == "wandb" and WANDB_AVAILABLE
    if use_wandb:
        use_wandb = initialize_wandb(cfg)
    elif cfg.logging_method == "wandb" and not WANDB_AVAILABLE:
        print("Warning: wandb requested but not installed. Disabling wandb logging.")


    # Initialize checkpointing
    checkpoint_dir = checkpoint_base_dir / run_id
    checkpoint_dir.mkdir(parents=True, exist_ok=True)


    model = build_model(cfg, device)
    
    # TODO: STEP 3: Mode-aware Fine-tuning Training
    if cfg.mode.mode == "train":
        print("\n=== STEP 3: Training Mode (K-Fold Cross-Validation) ===")
        
        # Cross-validation setup
        kf = KFold(n_splits=cfg.hparams.train.kfolds, shuffle=True, random_state=cfg.seed)
        cv_splits = list(kf.split(cv_data))
        
    elif cfg.mode.mode == "test":
        print("\n=== STEP 3: Test Mode (Train/Test only, no validation) ===")
        
        # Train/test split only (no validation) - train_data already combined with valid_data above
        train_indices = list(range(len(train_data)))
        cv_splits = [(train_indices, [])]
        cv_data = train_data
        
    elif cfg.mode.mode in ["val", "debug"]:
        mode_name = "Validation Mode (Train/Val/Test)" if cfg.mode.mode == "val" else "Debug Mode (Train/Val/Test with monitoring)"
        print(f"\n=== STEP 3: {mode_name} ===")
        
        # Use predefined train/valid split
    
        train_indices = list(range(len(train_data)))
        valid_indices = list(range(len(train_data), len(train_data) + len(valid_data)))
        cv_splits = [(train_indices, valid_indices)]
        cv_data = train_data + valid_data
        
    else:
        print(f"\n=== STEP 3: Development Mode ===")
        # For dev mode, use simple split
        kf = KFold(n_splits=cfg.hparams.train.kfolds, shuffle=True, random_state=cfg.seed)
        cv_splits = list(kf.split(cv_data))
    
    all_results = []
    # Get WALLE edge cutoff from loss config if available
    walle_edge_cutoff = getattr(cfg.loss.walle, 'edge_cutoff', 3.39) if hasattr(cfg.loss, 'walle') else 3.39
    edge_cfg = cfg.loss.edge_prediction
    configured_edge_threshold = float(
        getattr(edge_cfg, "threshold", cfg.model.epi_threshold)
    )
    calibrate_edges = bool(getattr(edge_cfg, "calibrate_threshold", False))
    edge_threshold_objective = str(
        getattr(edge_cfg, "threshold_objective", "f1")
    ).lower()
    edge_threshold_bins = int(getattr(edge_cfg, "threshold_bins", 1001))
    node_threshold_cfg = getattr(cfg.model, "threshold_calibration", None)
    calibrate_nodes = bool(
        getattr(node_threshold_cfg, "enabled", False)
        if node_threshold_cfg is not None else False
    )
    node_threshold_objective = str(
        getattr(node_threshold_cfg, "objective", "mcc")
        if node_threshold_cfg is not None else "mcc"
    ).lower()
    node_threshold_bins = int(
        getattr(node_threshold_cfg, "bins", 1001)
        if node_threshold_cfg is not None else 1001
    )
    if calibrate_edges and cfg.mode.mode not in {"val", "debug"}:
        print(
            "WARNING: Edge-threshold calibration is only allowed in val/debug "
            "mode, where validation data is held out from training. Using the "
            "configured fixed edge threshold instead."
        )
        calibrate_edges = False
    if calibrate_nodes and cfg.mode.mode not in {"val", "debug"}:
        print(
            "WARNING: Node-threshold calibration is only allowed in val/debug "
            "mode, where validation data is held out from training. Using the "
            "configured node thresholds instead."
        )
        calibrate_nodes = False
    metrics = HierarchicalMetrics(
        cfg.model.epi_threshold,
        cfg.model.para_threshold,
        walle_edge_cutoff,
        edge_threshold=configured_edge_threshold,
    ).to(device)
    
    
    early_stopping_cfg = cfg.callbacks.early_stopping
    monitor_name = str(getattr(early_stopping_cfg, "monitor", "val_loss"))
    monitor_mode = str(getattr(early_stopping_cfg, "mode", "min")).lower()
    if monitor_mode not in {"min", "max"}:
        raise ValueError(
            f"callbacks.early_stopping.mode must be 'min' or 'max', got {monitor_mode}"
        )
    print(
        f"Checkpoint/early stopping monitor: {monitor_name} "
        f"({monitor_mode}; patience={early_stopping_cfg.patience}, "
        f"min_delta={early_stopping_cfg.min_delta})"
    )

    model_ckpt = ModelCheckpoint(
        dirpath=checkpoint_base_dir,
        run_id=run_id,
        filename=cfg.model.name,
        monitor=monitor_name,
        mode=monitor_mode,
        save_top_k=1,
        config=cfg
    )


    # Resume state if applicable
    start_fold = 0
    start_epoch = 1
    if checkpoint:
        start_fold = checkpoint.get('fold', 0)
        start_epoch = checkpoint.get('epoch', 1) + 1
        print(f"Resuming at fold {start_fold}, epoch {start_epoch}")
    
    # TODO: Mode-aware cross-validation training
    num_folds = len(cv_splits)
    for fold_idx, (train_idx, val_idx) in enumerate(cv_splits):
        # Skip folds that are already completed during resume
        if checkpoint and fold_idx < start_fold:
            print(f"\n⏭️ Skipping completed fold {fold_idx+1}/{num_folds}")
            continue
            
        if cfg.mode.mode == "test":
            print(f"\n▶︎ Training on predefined train/valid split")
        else:
            print(f"\n▶︎ Fold {fold_idx+1}/{num_folds}")
        
        # Create fold datasets
        train_subset = [cv_data[i] for i in train_idx]
        val_subset = [cv_data[i] for i in val_idx]
        
        train_loader = create_dataloader(train_subset, cfg, cfg.hparams.train.batch_size, shuffle=True)
        val_loader = create_dataloader(val_subset, cfg, cfg.hparams.train.batch_size, shuffle=False)
        
        # Reinitialize model for each fold (load pre-trained weights if available)
        # fold_model = HierarchicalModelWithHeads(cfg).to(device)
        # fold_model.disable_pretraining()

        """
        initialize the epiformer model
        """
        # Opt-in controlled comparison: the preliminary model above may consume
        # a different number of random draws in different model variants.
        # Reset before the actual fold model so shared weights start identically.
        controlled_fold_init = os.environ.get(
            "EPIFORMER_CONTROLLED_FOLD_INIT", "false"
        ).lower() == "true"
        if controlled_fold_init:
            seed_everything(int(cfg.seed) + fold_idx)
        fold_model = build_model(cfg, device)
        if controlled_fold_init:
            # The optional surface branch also consumes random draws while the
            # fold model is built. Align subsequent dropout/augmentation draws.
            seed_everything(int(cfg.seed) + fold_idx)
            print(
                f"Controlled fold initialization: seed={int(cfg.seed) + fold_idx} "
                "before and after model construction"
            )
        
        surface_cfg = getattr(cfg.model.epiformer, "surface_patch", None)
        context_no_decay = (
            str(cfg.model.name) == "epifuse_surface_context"
            and bool(getattr(surface_cfg, "context_no_weight_decay", False))
        )
        if context_no_decay:
            context_params, other_params = [], []
            for name, param in fold_model.named_parameters():
                if not param.requires_grad:
                    continue
                if name == "surface_refiner.context_strength" or name.startswith(
                    "surface_refiner.context_encoder."
                ):
                    context_params.append(param)
                else:
                    other_params.append(param)
            if not context_params:
                raise RuntimeError("No surface-context parameters found for no-decay group")
            optimizer = Adam(
                [
                    {"params": other_params},
                    {"params": context_params, "weight_decay": 0.0},
                ],
                lr=cfg.hparams.train.learning_rate,
                weight_decay=cfg.hparams.train.weight_decay,
            )
            print(f"Surface context no-decay parameters: {len(context_params)}")
        else:
            optimizer = Adam(
                fold_model.parameters(),
                lr=cfg.hparams.train.learning_rate,
                weight_decay=cfg.hparams.train.weight_decay
            )

        if cfg.hparams.train.scheduler=="reduce_lr_on_plateau":
            scheduler = ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=True
            )

        elif cfg.hparams.train.scheduler=="cosine_annealing":
            # Cosine Annealing with Warm Restarts
            scheduler = CosineAnnealingWarmRestarts(
                optimizer,
                T_0=10,  # Initial restart period
                T_mult=1,  # Period multiplication factor
                eta_min=1e-7  # Minimum learning rate
            )
        
        elif cfg.hparams.train.scheduler=="one_cycle_lr":
            # One Cycle LR 
            scheduler = OneCycleLR(
                optimizer,
                max_lr=cfg.hparams.train.learning_rate,
                epochs=cfg.hparams.train.num_epochs,
                steps_per_epoch=len(train_loader),
                pct_start=0.3  # Spend 30% of training ramping up
            )
        
        # Initialize callbacks
        es = EarlyStopping(**cfg.callbacks.early_stopping)
        best_monitor_value = None
        best_val_loss = float('inf')
        best_val_metrics = None
        
        # Resume training if checkpoint exists and we're on the right fold
        if checkpoint and fold_idx == start_fold:
            fold_model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            # Load thresholds
            # fold_model.hierarchical_model.epi_threshold = checkpoint['epi_threshold']
            # fold_model.hierarchical_model.para_threshold = checkpoint['para_threshold']
            # Restore early stopping state if available
            if 'early_stopping' in checkpoint:
                es.load_state_dict(checkpoint['early_stopping'])
            # Restore best validation metrics
            best_monitor_value = checkpoint.get('best_monitor_value', None)
            best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            best_val_metrics = checkpoint.get('best_val_metrics', None)
            print(f"✓ Resumed model, optimizer, scheduler, thresholds, and callbacks from checkpoint")

        print(fold_model)
        
        # Fine-tuning loop - start from correct epoch if resuming
        start_epoch_fold = start_epoch if (checkpoint and fold_idx == start_fold) else 1
        for epoch in range(start_epoch_fold, cfg.hparams.train.num_epochs + 1):
            epoch_start = time.time()
            
            train_loss, train_metrics, train_loss_comp = train_epoch(
                fold_model, train_loader, optimizer, device, metrics, cfg, epoch
            )
            
            # Validate epoch only if not in test mode 
            if cfg.mode.mode != "test":
                val_loss, val_metrics, val_loss_comp = validate_epoch(
                    fold_model, val_loader, device, metrics, cfg, epoch
                )
                # Fixed thresholds (0.5) used for validation
                
            else:
                # In test mode: skip validation completely 
                val_loss = 0.0
                val_metrics = {}
                val_loss_comp = {}
            
            epoch_time = time.time() - epoch_start
            
            # Log to wandb
            if use_wandb:
                log_data = {
                    "run_id": run_id,
                    "fold": fold_idx,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "epoch_time": epoch_time,
                    "learning_rate": optimizer.param_groups[0]['lr'],
                    **{f"train_{k}": v for k, v in train_metrics.items()},
                    **{f"train_{k}": v for k, v in train_loss_comp.items()}
                }
                
                # Add validation metrics only if not in test mode
                if cfg.mode.mode != "test":
                    log_data["val_loss"] = val_loss
                    log_data.update({f"val_{k}": v for k, v in val_metrics.items()})
                    log_data.update({f"val_{k}": v for k, v in val_loss_comp.items()})
                
                wandb.log(log_data)
            
            # Print epoch summary
            if cfg.mode.mode != "test":
                print(f"Epoch {epoch:03d} | Time: {epoch_time:.1f}s | LR: {optimizer.param_groups[0]['lr']:.2e}")
                print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            else:
                print(f"Epoch {epoch:03d} | Time: {epoch_time:.1f}s | LR: {optimizer.param_groups[0]['lr']:.2e}")
                print(f"Train Loss: {train_loss:.4f}")

            # Print loss components only if not in test mode
            if cfg.mode.mode != "test":
                print("=== Loss Components ===")
                print(f"Train: " + " | ".join([f"{k}: {v:.4f}" for k, v in train_loss_comp.items()]))
                print(f"Val: " + " | ".join([f"{k}: {v:.4f}" for k, v in val_loss_comp.items()]))

            print("Train Edge Metrics: " + " | ".join([f"{k}: {v:.4f}" for k, v in train_metrics.items() if k.startswith('edge_')]))
            print("Train Epitope Metrics: " + " | ".join([f"{k}: {v:.4f}" for k, v in train_metrics.items() if k.startswith('epitope_')]))
            print("Train Paratope Metrics: " + " | ".join([f"{k}: {v:.4f}" for k, v in train_metrics.items() if k.startswith('paratope_')]))
            
            # Print validation metrics only if not in test mode
            if cfg.mode.mode != "test":
                print("Val Edge Metrics: " + " | ".join([f"{k}: {v:.4f}" for k, v in val_metrics.items() if k.startswith('edge_')]))
                print("Val Epitope Metrics: " + " | ".join([f"{k}: {v:.4f}" for k, v in val_metrics.items() if k.startswith('epitope_')]))
                print("Val Paratope Metrics: " + " | ".join([f"{k}: {v:.4f}" for k, v in val_metrics.items() if k.startswith('paratope_')]))
            
            # Print confusion matrix components
            if cfg.mode.mode != "test":
                print("=== Confusion Matrix Components ===")  
                print(f"Train Epitope - TP: {train_metrics.get('epitope_tp', 0):.0f} | FP: {train_metrics.get('epitope_fp', 0):.0f} | TN: {train_metrics.get('epitope_tn', 0):.0f} | FN: {train_metrics.get('epitope_fn', 0):.0f}")
                print(f"Train Paratope - TP: {train_metrics.get('paratope_tp', 0):.0f} | FP: {train_metrics.get('paratope_fp', 0):.0f} | TN: {train_metrics.get('paratope_tn', 0):.0f} | FN: {train_metrics.get('paratope_fn', 0):.0f}")
                print(f"Val Epitope - TP: {val_metrics.get('epitope_tp', 0):.0f} | FP: {val_metrics.get('epitope_fp', 0):.0f} | TN: {val_metrics.get('epitope_tn', 0):.0f} | FN: {val_metrics.get('epitope_fn', 0):.0f}")
                print(f"Val Paratope - TP: {val_metrics.get('paratope_tp', 0):.0f} | FP: {val_metrics.get('paratope_fp', 0):.0f} | TN: {val_metrics.get('paratope_tn', 0):.0f} | FN: {val_metrics.get('paratope_fn', 0):.0f}")
          
            
            # Save checkpoint and update best model only if not in test mode
            if cfg.mode.mode != "test":
                monitor_value = _resolve_validation_monitor(
                    monitor_name,
                    val_loss,
                    val_metrics,
                    val_loss_comp,
                )
                print(
                    f"Validation monitor {monitor_name}: "
                    f"{monitor_value:.6f} ({monitor_mode})"
                )
                monitor_is_best = _monitor_improved(
                    monitor_value,
                    best_monitor_value,
                    monitor_mode,
                )
                checkpoint_best_monitor_value = (
                    monitor_value if monitor_is_best else best_monitor_value
                )
                checkpoint_best_val_loss = (
                    val_loss if monitor_is_best else best_val_loss
                )
                checkpoint_best_val_metrics = (
                    val_metrics if monitor_is_best else best_val_metrics
                )
                model_ckpt.save(
                    model=fold_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    fold=fold_idx,
                    value=monitor_value,
                    other_states={
                        'early_stopping': es.state_dict(),
                        'monitor_name': monitor_name,
                        'monitor_mode': monitor_mode,
                        'monitor_value': monitor_value,
                        'best_monitor_value': checkpoint_best_monitor_value,
                        'best_val_loss': checkpoint_best_val_loss,
                        'best_val_metrics': checkpoint_best_val_metrics,
                        'best_epi_threshold': cfg.model.epi_threshold,
                        'best_para_threshold': cfg.model.para_threshold,
                    }
                )
                
                # Update best model and early stopping
                if monitor_is_best:
                    best_monitor_value = monitor_value
                    best_val_loss = val_loss
                    best_val_metrics = val_metrics
                
                scheduler.step(val_loss)
                
                # Early stopping
                if es(monitor_value):
                    print(f"Early stopping triggered at epoch {epoch}")
                    break
            else:
                # In test mode: keep the last model, no early stopping 
                scheduler.step(train_loss)  # Use training loss for scheduler
        
        # Store best results from this fold only if not in test mode
        if cfg.mode.mode != "test":
            if best_val_metrics:
                final_metrics = {
                    k: (v.cpu().item() if isinstance(v, torch.Tensor) else v)
                    for k, v in best_val_metrics.items()
                }
                all_results.append(final_metrics)
        else:
            # In test mode: use the last trained model for testing 
            model = fold_model

    
    # Report CV results only if not in test mode 
    if cfg.mode.mode != "test" and all_results:
        avg = {k: np.mean([m[k] for m in all_results]) for k in all_results[0]}
        std = {k: np.std([m[k] for m in all_results]) for k in all_results[0]}
        
        if cfg.mode.mode == "train":
            print("\n=== Cross-Validation Results ===")
            for k in avg:
                print(f"{k}: {avg[k]:.4f} ± {std[k]:.4f}")
            
            if use_wandb:
                wandb.log({f"cv_{k}": avg[k] for k in avg})
                wandb.log({f"cv_{k}_std": std[k] for k in std})
        else:
            print("\n=== Development Results ===")
            for k in avg:
                print(f"{k}: {avg[k]:.4f} ± {std[k]:.4f}")
    
    # Test on hold-out set if in test mode 
    if cfg.mode.mode == "test":
        # After training completes
        model_ckpt.save(
            model=fold_model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            fold=fold_idx,
            value=val_loss,
            other_states={
                'best_epi_threshold': cfg.model.epi_threshold,
                'best_para_threshold': cfg.model.para_threshold,
            }
        )

        test_loader = create_dataloader(test_data, cfg, cfg.hparams.train.batch_size, shuffle=False)
        
        # Test mode has no validation split, so configured thresholds are used.
        print("\n=== Using Configured Thresholds (Test Mode) ===")
        print(f"Epitope threshold: {cfg.model.epi_threshold:.3f}")
        print(f"Paratope threshold: {cfg.model.para_threshold:.3f}")
        print(f"Edge threshold: {configured_edge_threshold:.3f}")
        
        test_loss, test_metrics, test_loss_comp = validate_epoch(
            model, test_loader, device, metrics, cfg, epoch=999
        )
        
        print("\n=== Test Results ===")
        print(f"Test Loss: {test_loss:.4f}")
        for k, v in test_metrics.items():
            print(f"{k}: {v:.4f}")
        
        if use_wandb:
            wandb.log({
                "test_loss": test_loss,
                **{f"test_{k}": v for k, v in test_metrics.items()},
                **{f"test_{k}": v for k, v in test_loss_comp.items()}
            })
        summary_dir = checkpoint_dir / "summary"
        summary_dir.mkdir(parents=True, exist_ok=True)
        node_threshold_statistics = {
            "epitope": {
                "objective": "fixed",
                "threshold": float(cfg.model.epi_threshold),
                "threshold_source": "configured",
                "selection_split": None,
            },
            "paratope": {
                "objective": "fixed",
                "threshold": float(cfg.model.para_threshold),
                "threshold_source": "configured",
                "selection_split": None,
            },
        }
        with open(summary_dir / "node_thresholds.json", "w") as file:
            json.dump(node_threshold_statistics, file, indent=2)
        save_test_results_csv(
            summary_dir,
            cfg.model.name,
            run_id,
            cfg.dataset.split.method,
            test_loss,
            test_metrics,
            test_loss_comp,
            configured_edge_threshold,
            "configured",
            cfg.model.epi_threshold,
            "configured",
            cfg.model.para_threshold,
            "configured",
            time.time() - start_time,
        )
        return  # Skip the final test evaluation for test mode
    
    # TODO: STEP 5: Final Test Evaluation (for other modes)
    print("\n=== STEP 5: Final Test Evaluation ===")
    
    # Load best model (only for non-test modes)
    model, optimizer, scheduler = model_ckpt.load_best_model(model, optimizer, scheduler, device)

    calibration_loader = None
    if (calibrate_edges or calibrate_nodes) and len(valid_data) > 0:
        calibration_loader = create_dataloader(
            valid_data,
            cfg,
            cfg.hparams.train.batch_size,
            shuffle=False,
        )

    best_edge_threshold = configured_edge_threshold
    edge_threshold_statistics = {
        "objective": "fixed",
        "threshold": best_edge_threshold,
        "threshold_source": "configured",
        "selection_split": None,
    }
    if calibrate_edges:
        if len(valid_data) == 0:
            print(
                "WARNING: Edge threshold calibration requested without a validation "
                "set; using the configured fixed threshold."
            )
        else:
            best_edge_threshold, edge_threshold_statistics = calibrate_edge_threshold(
                model,
                calibration_loader,
                device,
                metrics,
                num_bins=edge_threshold_bins,
                objective=edge_threshold_objective,
            )
            print("\n=== Validation-calibrated Edge Threshold ===")
            print(f"Objective: {edge_threshold_objective}")
            print(f"Edge threshold: {best_edge_threshold:.4f}")
            print(
                "Validation: "
                f"F1={edge_threshold_statistics['f1']:.4f} | "
                f"MCC={edge_threshold_statistics['mcc']:.4f} | "
                f"Precision={edge_threshold_statistics['precision']:.4f} | "
                f"Recall={edge_threshold_statistics['recall']:.4f}"
            )
    
    best_epi_threshold = float(cfg.model.epi_threshold)
    best_para_threshold = float(cfg.model.para_threshold)
    node_threshold_statistics = {
        "epitope": {
            "objective": "fixed",
            "threshold": best_epi_threshold,
            "threshold_source": "configured",
            "selection_split": None,
        },
        "paratope": {
            "objective": "fixed",
            "threshold": best_para_threshold,
            "threshold_source": "configured",
            "selection_split": None,
        },
    }
    if calibrate_nodes:
        if calibration_loader is None:
            print(
                "WARNING: Node threshold calibration requested without a validation "
                "set; using the configured node thresholds."
            )
        else:
            node_thresholds, node_threshold_statistics = calibrate_node_thresholds(
                model,
                calibration_loader,
                device,
                best_epi_threshold,
                best_para_threshold,
                num_bins=node_threshold_bins,
                objective=node_threshold_objective,
            )
            best_epi_threshold = node_thresholds["epitope"]
            best_para_threshold = node_thresholds["paratope"]
            print("\n=== Validation-calibrated Node Thresholds ===")
            print(f"Objective: {node_threshold_objective}")
            for target_name in ("epitope", "paratope"):
                stats = node_threshold_statistics[target_name]
                print(
                    f"{target_name.capitalize()} threshold: "
                    f"{stats['threshold']:.4f} ({stats['threshold_source']})"
                )
                if stats["threshold_source"] == "validation":
                    print(
                        f"  Validation: F1={stats['f1']:.4f} | "
                        f"MCC={stats['mcc']:.4f} | "
                        f"Precision={stats['precision']:.4f} | "
                        f"Recall={stats['recall']:.4f}"
                    )

    test_loader = create_dataloader(test_data, cfg, cfg.hparams.train.batch_size, shuffle=False)

    print(f"\n=== Thresholds Used for Final Test ===")
    print(f"Epitope threshold: {best_epi_threshold:.3f}")
    print(f"Paratope threshold: {best_para_threshold:.3f}")
    print(f"Edge threshold: {best_edge_threshold:.4f}")
    
    # Freeze the validation-selected thresholds before touching the test set.
    walle_edge_cutoff = getattr(cfg.loss.walle, 'edge_cutoff', 3.39) if hasattr(cfg.loss, 'walle') else 3.39
    test_metrics_obj = HierarchicalMetrics(
        best_epi_threshold,
        best_para_threshold,
        walle_edge_cutoff,
        edge_threshold=best_edge_threshold,
    ).to(device)
    
    # Evaluate the test set once with the frozen thresholds.
    test_loss, test_metrics, test_loss_comp = validate_epoch(
        model, test_loader, device, test_metrics_obj, cfg, epoch=999
    )
    
    print(f"\nTest Loss: {test_loss:.4f}")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")
    
    # TODO: Add confusion matrix components to final test reporting
    print("=== Final Test Confusion Matrix ===")
    print(f"Epitope - TP: {test_metrics.get('epitope_tp', 0):.0f} | FP: {test_metrics.get('epitope_fp', 0):.0f} | TN: {test_metrics.get('epitope_tn', 0):.0f} | FN: {test_metrics.get('epitope_fn', 0):.0f}")
    print(f"Paratope - TP: {test_metrics.get('paratope_tp', 0):.0f} | FP: {test_metrics.get('paratope_fp', 0):.0f} | TN: {test_metrics.get('paratope_tn', 0):.0f} | FN: {test_metrics.get('paratope_fn', 0):.0f}")
    print(f"Edge - TP: {test_metrics.get('edge_tp', 0):.0f} | FP: {test_metrics.get('edge_fp', 0):.0f} | TN: {test_metrics.get('edge_tn', 0):.0f} | FN: {test_metrics.get('edge_fn', 0):.0f}")
    
    # Log test results to wandb
    if use_wandb:
        wandb.log({
            # "threshold": model.hierarchical_model.epi_threshold,
            "test_loss": test_loss,
            **{f"test_{k}": v for k, v in test_metrics.items()},
            **{f"test_{k}": v for k, v in test_loss_comp.items()}
        })
    
    # Save test results summary
    summary_dir = checkpoint_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    edge_threshold_file = summary_dir / "edge_threshold.json"
    with open(edge_threshold_file, "w") as file:
        json.dump(edge_threshold_statistics, file, indent=2)
    node_threshold_file = summary_dir / "node_thresholds.json"
    with open(node_threshold_file, "w") as file:
        json.dump(node_threshold_statistics, file, indent=2)
    save_test_results_csv(
        summary_dir,
        cfg.model.name,
        run_id,
        cfg.dataset.split.method,
        test_loss,
        test_metrics,
        test_loss_comp,
        best_edge_threshold,
        edge_threshold_statistics["threshold_source"],
        best_epi_threshold,
        node_threshold_statistics["epitope"]["threshold_source"],
        best_para_threshold,
        node_threshold_statistics["paratope"]["threshold_source"],
        time.time() - start_time,
    )
    
    # Generate embedding visualizations for debug mode
    if cfg.mode.mode == "debug" and getattr(cfg.mode, 'save_embeddings', True):
        print("\n=== Generating Embedding Visualizations ===")
        
        try:
            # Get embeddings from test set with best model
            model.eval()
            ag_embeddings, ab_embeddings = [], []
            epi_labels, para_labels = [], []
            
            with torch.no_grad():
                for batch in test_loader:
                    batch = batch.to(device)
                    
                    # Get encoder outputs (before decoder)
                    ag_out, _ = model.hierarchical_model.ag_encoder(batch, 'ag')
                    ab_out, _ = model.hierarchical_model.ab_encoder(batch, 'ab')
                    
                    ag_embeddings.append(ag_out.cpu())
                    ab_embeddings.append(ab_out.cpu())
                    
                    # Get labels
                    epi_labels.append(batch['ag_res'].y.cpu())
                    para_labels.append(batch['ab_res'].y.cpu())
            
            
            # Concatenate all embeddings
            ag_embeddings = torch.cat(ag_embeddings, dim=0)
            ab_embeddings = torch.cat(ab_embeddings, dim=0)
            epi_labels = torch.cat(epi_labels, dim=0)
            para_labels = torch.cat(para_labels, dim=0)
            
            
            # Save visualizations
            embedding_dir = checkpoint_dir / "embeddings"
            save_embedding_plots(
                ag_embeddings, ab_embeddings, epi_labels, para_labels,
                str(embedding_dir), "final"
            )
            
            print(f"✓ Embedding visualizations saved to {embedding_dir}")
            
        except Exception as e:
            print(f"Warning: Could not generate embedding visualizations: {e}")
    
    # Cleanup
    if use_wandb:
        wandb.finish()
    
    print(f"\n✓ V3 End-to-End training pipeline completed in {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    main()
