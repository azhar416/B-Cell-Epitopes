import json
from pathlib import Path
from copy import copy
import random

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch import nn
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)
from torch.utils.data import DataLoader, Subset, TensorDataset
from tqdm.auto import tqdm

from Deprecated.TF.CFG import CFG
from Deprecated.TF.dataset import (
    DIPEPTIDE_COLUMNS,
    DESCRIPTOR_COLUMNS,
    grouped_split_indices,
    cross_validation_splits,
    scale_dipeptide_features,
    scale_descriptor_features,
    stratified_split_indices,
)
from Deprecated.TF.model import (
    ESM2ForClassification,
    ProtBertForClassification,
    ProtT5ForClassification,
    load_protein_encoder,
    pool_protein_embeddings,
)
from Deprecated.TF.oversampling import smote_resample


CLASSIFIER_TYPES = {
    "pooled_mlp",
    "cnn",
    "attention_pooling",
    "bigru",
}


class BinaryFocalLoss(nn.Module):
    """Binary focal loss for probabilities produced by a sigmoid model."""

    def __init__(self, alpha=0.75, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1.")
        if gamma < 0:
            raise ValueError("gamma must be non-negative.")
        if not 0 <= label_smoothing < 0.5:
            raise ValueError("label_smoothing must be in the range [0, 0.5).")
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, probabilities, targets):
        probabilities = probabilities.reshape(-1).clamp(
            min=torch.finfo(probabilities.dtype).eps,
            max=1 - torch.finfo(probabilities.dtype).eps,
        )
        targets = targets.to(dtype=probabilities.dtype).reshape(-1)
        if probabilities.shape != targets.shape:
            raise ValueError("Probabilities and targets must have matching shapes.")

        if self.label_smoothing > 0:
            smoothed_targets = torch.where(
                targets == 1,
                1.0 - self.label_smoothing,
                self.label_smoothing,
            )
        else:
            smoothed_targets = targets

        binary_cross_entropy = nn.functional.binary_cross_entropy(
            probabilities,
            smoothed_targets,
            reduction="none",
        )
        probability_of_correct_class = torch.where(
            targets == 1,
            probabilities,
            1 - probabilities,
        )
        alpha_factor = torch.where(
            targets == 1,
            self.alpha,
            1 - self.alpha,
        )
        loss = alpha_factor * (1 - probability_of_correct_class).pow(
            self.gamma
        ) * binary_cross_entropy
        return loss.mean()


class SmoothBCELoss(nn.Module):
    """Binary cross-entropy loss with optional label smoothing."""

    def __init__(self, label_smoothing=0.0):
        super().__init__()
        if not 0 <= label_smoothing < 0.5:
            raise ValueError("label_smoothing must be in the range [0, 0.5).")
        self.label_smoothing = label_smoothing

    def forward(self, probabilities, targets):
        probabilities = probabilities.reshape(-1).clamp(
            min=torch.finfo(probabilities.dtype).eps,
            max=1 - torch.finfo(probabilities.dtype).eps,
        )
        targets = targets.to(dtype=probabilities.dtype).reshape(-1)
        if probabilities.shape != targets.shape:
            raise ValueError("Probabilities and targets must have matching shapes.")

        if self.label_smoothing > 0:
            smoothed_targets = torch.where(
                targets == 1,
                1.0 - self.label_smoothing,
                self.label_smoothing,
            )
        else:
            smoothed_targets = targets

        return nn.functional.binary_cross_entropy(
            probabilities,
            smoothed_targets,
        )


class EmbeddingClassifier(nn.Module):
    """MLP head trained on frozen protein-encoder embeddings and descriptors."""

    def __init__(self, input_size):
        super().__init__()
        hidden_size = min(512, max(128, input_size // 2))
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, features):
        return torch.sigmoid(self.layers(features)).squeeze(-1)


def _build_loss_function(cfg):
    loss_name = cfg.LOSS_FUNCTION.lower()
    label_smoothing = getattr(cfg, "LABEL_SMOOTHING", 0.0)
    if loss_name == "bce":
        return SmoothBCELoss(label_smoothing=label_smoothing)
    if loss_name == "binary_focal":
        return BinaryFocalLoss(
            alpha=cfg.FOCAL_ALPHA,
            gamma=cfg.FOCAL_GAMMA,
            label_smoothing=label_smoothing,
        )
    raise ValueError(
        "LOSS_FUNCTION must be either 'bce' or 'binary_focal'; "
        f"received {cfg.LOSS_FUNCTION!r}."
    )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_loader(dataset, cfg, shuffle, device):
    return DataLoader(
        dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )


def _build_model(cfg):
    cfg.validate()
    model_classes = {
        "protbert": ProtBertForClassification,
        "esm2": ESM2ForClassification,
        "prott5": ProtT5ForClassification,
    }
    model_type = cfg.MODEL_TYPE.lower()
    if model_type not in model_classes:
        raise ValueError("MODEL_TYPE must be 'protbert', 'esm2', or 'prott5'.")
    lora_target_modules = (
        cfg.PROTT5_LORA_TARGET_MODULES
        if model_type == "prott5"
        else cfg.LORA_TARGET_MODULES
    )
    return model_classes[model_type](
        model_name=cfg.MODEL_NAME,
        use_lora=cfg.USE_LORA,
        lora_rank=cfg.LORA_RANK,
        lora_alpha=cfg.LORA_ALPHA,
        lora_dropout=cfg.LORA_DROPOUT,
        lora_target_modules=lora_target_modules,
        feature_fusion=cfg.FEATURE_FUSION,
        classifier_type=getattr(cfg, "CLASSIFIER_TYPE", "pooled_mlp"),
        cnn_channels=getattr(cfg, "CNN_CHANNELS", 128),
        cnn_dropout=getattr(cfg, "CNN_DROPOUT", 0.3),
        classifier_hidden_size=getattr(cfg, "CLASSIFIER_HIDDEN_SIZE", None),
        classifier_dropout=getattr(cfg, "CLASSIFIER_DROPOUT", 0.5),
        num_features=len(DESCRIPTOR_COLUMNS),
        cross_attention_heads=getattr(cfg, "CROSS_ATTENTION_HEADS", 8),
        cross_attention_dropout=getattr(cfg, "CROSS_ATTENTION_DROPOUT", 0.1),
        feature_fusion_dropout=getattr(cfg, "FEATURE_FUSION_DROPOUT", 0.1),
        late_fusion_dropout=getattr(cfg, "LATE_FUSION_DROPOUT", 0.5),
        low_rank_bilinear_dim=getattr(cfg, "LOW_RANK_BILINEAR_DIM", 32),
        use_dipeptide_features=getattr(
            cfg,
            "USE_DIPEPTIDE_FEATURES",
            False,
        ),
        num_dipeptide_features=len(DIPEPTIDE_COLUMNS),
        msd_samples=cfg.MSD_SAMPLES if cfg.MSD_ENABLED else 1,
        msd_dropout=cfg.MSD_DROPOUT,
    )


def _validate_classifier_type(cfg):
    classifier_type = getattr(cfg, "CLASSIFIER_TYPE", "pooled_mlp")
    if not isinstance(classifier_type, str):
        raise ValueError("CLASSIFIER_TYPE must be a string.")
    classifier_type = classifier_type.lower()
    if classifier_type not in CLASSIFIER_TYPES:
        raise ValueError(
            "CLASSIFIER_TYPE must be pooled_mlp, cnn, attention_pooling, or bigru."
        )
    cfg.CLASSIFIER_TYPE = classifier_type
    cnn_channels = getattr(cfg, "CNN_CHANNELS", 128)
    cnn_dropout = getattr(cfg, "CNN_DROPOUT", 0.3)
    if classifier_type == "cnn":
        if cnn_channels != "legacy" and (
            not isinstance(cnn_channels, int) or cnn_channels < 1
        ):
            raise ValueError(
                "CNN_CHANNELS must be a positive integer or 'legacy'."
            )
        if not 0 <= cnn_dropout < 1:
            raise ValueError("CNN_DROPOUT must be in the range [0, 1).")
    return classifier_type


def _binary_metrics(targets, probabilities, threshold):
    targets = np.concatenate(targets).astype(np.int64, copy=False)
    probabilities = np.concatenate(probabilities)
    predictions = probabilities >= threshold
    positives = targets == 1
    negatives = ~positives

    true_positive = int(np.count_nonzero(predictions & positives))
    true_negative = int(np.count_nonzero(~predictions & negatives))
    false_positive = int(np.count_nonzero(predictions & negatives))
    false_negative = int(np.count_nonzero(~predictions & positives))

    positive_count = int(positives.sum())
    negative_count = len(targets) - positive_count
    if positive_count and negative_count:
        order = np.argsort(probabilities, kind="mergesort")
        sorted_probabilities = probabilities[order]
        _, starts, counts = np.unique(
            sorted_probabilities,
            return_index=True,
            return_counts=True,
        )
        ranks = np.empty(len(targets), dtype=np.float64)
        for start, count in zip(starts, counts):
            ranks[order[start : start + count]] = (
                start + 1 + (count - 1) / 2
            )
        auc = (
            ranks[positives].sum() - positive_count * (positive_count + 1) / 2
        ) / (positive_count * negative_count)
    else:
        auc = float("nan")

    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(positive_count, 1)
    accuracy = (true_positive + true_negative) / max(len(targets), 1)
    specificity = true_negative / max(negative_count, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    mcc_denominator = np.sqrt(
        (true_positive + false_positive)
        * (true_positive + false_negative)
        * (true_negative + false_positive)
        * (true_negative + false_negative)
    )
    mcc = (
        (true_positive * true_negative - false_positive * false_negative)
        / mcc_denominator
        if mcc_denominator
        else 0.0
    )
    pr_auc = (
        float(average_precision_score(targets, probabilities))
        if positive_count
        else float("nan")
    )
    return {
        "auc": float(auc),
        "pr_auc": pr_auc,
        "accuracy": accuracy,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "tn": true_negative,
        "fp": false_positive,
        "fn": false_negative,
        "tp": true_positive,
        "balanced_accuracy": (recall + specificity) / 2,
        "mcc": float(mcc),
        "confusion_matrix": [
            [true_negative, false_positive],
            [false_negative, true_positive],
        ],
    }


def _save_evaluation_plots(targets, probabilities, threshold, output_dir):
    """Save validation ROC/precision-recall curves and a confusion-matrix heatmap."""
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = probabilities >= threshold
    matrix = np.asarray(
        [
            [
                np.count_nonzero((targets == 0) & ~predictions),
                np.count_nonzero((targets == 0) & predictions),
            ],
            [
                np.count_nonzero((targets == 1) & ~predictions),
                np.count_nonzero((targets == 1) & predictions),
            ],
        ],
        dtype=np.int64,
    )

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    false_positive_rate, true_positive_rate, _ = roc_curve(targets, probabilities)
    roc_auc = _binary_metrics([targets], [probabilities], threshold)["auc"]
    axes[0].plot(
        false_positive_rate,
        true_positive_rate,
        label=f"ROC-AUC = {roc_auc:.3f}",
        color="tab:blue",
    )
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axes[0].set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="Validation ROC curve",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axes[0].legend(loc="lower right")

    precision, recall, _ = precision_recall_curve(targets, probabilities)
    pr_auc = average_precision_score(targets, probabilities)
    axes[1].plot(recall, precision, label=f"Average precision = {pr_auc:.3f}")
    axes[1].set(
        xlabel="Recall",
        ylabel="Precision",
        title="Validation precision-recall curve",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axes[1].legend(loc="best")
    figure.tight_layout()
    curves_path = output_dir / "evaluation_curves.png"
    figure.savefig(curves_path, dpi=160, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Negative (0)", "Positive (1)"],
        yticklabels=["Negative (0)", "Positive (1)"],
        xlabel="Predicted label",
        ylabel="True label",
        title=f"Validation confusion matrix (threshold={threshold:g})",
    )
    midpoint = matrix.max() / 2 if matrix.size else 0
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > midpoint else "black",
            )
    figure.colorbar(image, ax=axis, label="Examples")
    figure.tight_layout()
    matrix_path = output_dir / "confusion_matrix.png"
    figure.savefig(matrix_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return {
        "evaluation_curves": str(curves_path),
        "confusion_matrix": str(matrix_path),
    }


def _save_training_history_plot(history, output_dir):
    """Save per-epoch training and validation loss and classification metrics."""
    if not history:
        raise ValueError("Training history must contain at least one epoch.")
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = [record["epoch"] for record in history]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(
        epochs,
        [record["train_loss"] for record in history],
        marker="o",
        label="Training",
    )
    if "validation_loss" in history[0]:
        axes[0].plot(
            epochs,
            [record["validation_loss"] for record in history],
            marker="o",
            label="Validation",
        )
    axes[0].set(
        xlabel="Epoch",
        ylabel="Loss",
        title="Training and validation loss",
    )
    axes[0].legend()

    metric_specs = (
        ("ROC-AUC", "auc"),
        ("PR-AUC", "pr_auc"),
        ("Accuracy", "accuracy"),
        ("Recall", "recall"),
        ("Precision", "precision"),
        ("F1", "f1"),
        ("Balanced accuracy", "balanced_accuracy"),
        ("MCC", "mcc"),
    )
    for label, metric in metric_specs:
        train_key = f"train_{metric}"
        validation_key = f"validation_{metric}"
        if train_key in history[0]:
            axes[1].plot(
                epochs,
                [record[train_key] for record in history],
                marker="o",
                label=f"Training {label}",
            )
        if validation_key in history[0]:
            axes[1].plot(
                epochs,
                [record[validation_key] for record in history],
                marker="o",
                linestyle="--",
                label=f"Validation {label}",
            )
    axes[1].set(
        xlabel="Epoch",
        ylabel="Score",
        title="Training and validation metrics",
    )
    axes[1].legend(ncol=2, fontsize="small")
    figure.tight_layout()
    plot_path = output_dir / "training_validation_history.png"
    figure.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return str(plot_path)


def train_model(
    train_dataset,
    cfg=None,
    model=None,
    device=None,
    checkpoint_path=None,
    seed=None,
    validation_dataset=None,
    feature_preprocessing=None,
    fold_number=None,
    n_splits=None,
):
    """Train for fixed epochs and optionally log validation metrics each epoch."""
    cfg = cfg or CFG()
    _validate_classifier_type(cfg)
    if cfg.EPOCHS < 1:
        raise ValueError("EPOCHS must be at least 1.")
    if cfg.BATCH_SIZE < 1:
        raise ValueError("BATCH_SIZE must be at least 1.")
    if cfg.EARLY_STOPPING_PATIENCE < 1:
        raise ValueError("EARLY_STOPPING_PATIENCE must be at least 1.")
    if cfg.EARLY_STOPPING_MIN_DELTA < 0:
        raise ValueError("EARLY_STOPPING_MIN_DELTA must be non-negative.")
    if cfg.SCHEDULER_PATIENCE < 0:
        raise ValueError("SCHEDULER_PATIENCE must be non-negative.")
    if not 0 < cfg.SCHEDULER_FACTOR < 1:
        raise ValueError("SCHEDULER_FACTOR must be between 0 and 1.")
    if cfg.SCHEDULER_MIN_LR < 0:
        raise ValueError("SCHEDULER_MIN_LR must be non-negative.")
    if not isinstance(cfg.FEATURE_FUSION, str):
        raise ValueError("FEATURE_FUSION must be a string.")
    cfg.FEATURE_FUSION = cfg.FEATURE_FUSION.lower()
    if cfg.FEATURE_FUSION not in {
        "sequence_only",
        "weighted_concat",
        "cross_attention",
        "se",
        "gmu",
        "film",
        "late_fusion",
        "low_rank_bilinear",
        "gated_residual",
    }:
        raise ValueError(
            "FEATURE_FUSION must be sequence_only, weighted_concat, "
            "cross_attention, se, gmu, film, late_fusion, "
            "low_rank_bilinear, or gated_residual."
        )
    low_rank_bilinear_dim = getattr(cfg, "LOW_RANK_BILINEAR_DIM", 32)
    if (
        not isinstance(low_rank_bilinear_dim, int)
        or isinstance(low_rank_bilinear_dim, bool)
        or low_rank_bilinear_dim < 1
    ):
        raise ValueError("LOW_RANK_BILINEAR_DIM must be a positive integer.")
    for name, default in (
        ("CROSS_ATTENTION_DROPOUT", 0.1),
        ("FEATURE_FUSION_DROPOUT", 0.1),
        ("LATE_FUSION_DROPOUT", 0.5),
    ):
        dropout = getattr(cfg, name, default)
        if not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
            raise ValueError(f"{name} must be in [0, 1).")
    if not isinstance(cfg.MSD_SAMPLES, int) or cfg.MSD_SAMPLES < 1:
        raise ValueError("MSD_SAMPLES must be a positive integer.")
    if cfg.MSD_ENABLED and cfg.MSD_SAMPLES < 2:
        raise ValueError("MSD_SAMPLES must be at least 2 when MSD is enabled.")
    if not 0 <= cfg.MSD_DROPOUT < 1:
        raise ValueError("MSD_DROPOUT must be in the range [0, 1).")

    set_seed(cfg.SEED if seed is None else seed)
    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if len(train_dataset) == 0:
        raise ValueError("A non-empty train_dataset is required.")
    print("Training configuration:")
    print(f"  Model: {cfg.MODEL_TYPE} ({cfg.MODEL_NAME})")
    print(f"  Dataset: {cfg.DATASET_NAME}")
    print(f"  Training examples: {len(train_dataset):,}")
    print(f"  Loss function: {cfg.LOSS_FUNCTION}")
    print(f"  Classifier: {cfg.CLASSIFIER_TYPE}")
    protein_context_msg = (
        f"enabled ({cfg.FLANKING_SIZE} residues flanking)"
        if getattr(cfg, "USE_PROTEIN_FEATURES", False)
        else "disabled"
    )
    print(f"  Protein context (Option B): {protein_context_msg}")
    msd_status = (
        f"enabled ({cfg.MSD_SAMPLES} samples)"
        if cfg.MSD_ENABLED
        else "disabled"
    )
    print(f"  Feature fusion: {cfg.FEATURE_FUSION}")
    print(f"  Multi-sample dropout: {msd_status}")
    print(f"  Loss function: {cfg.LOSS_FUNCTION}")
    if cfg.LOSS_FUNCTION.lower() == "binary_focal":
        print(
            f"    Focal alpha={cfg.FOCAL_ALPHA}, gamma={cfg.FOCAL_GAMMA}"
        )
    label_smoothing = getattr(cfg, "LABEL_SMOOTHING", 0.0)
    if label_smoothing > 0:
        print(f"    Label smoothing: {label_smoothing:g}")
    print(f"  LoRA: {'enabled' if cfg.USE_LORA else 'disabled'}")
    print(
        "  LoRA config: "
        f"rank={cfg.LORA_RANK}, alpha={cfg.LORA_ALPHA}, "
        f"dropout={cfg.LORA_DROPOUT}"
        if cfg.USE_LORA
        else "  LoRA config: not active"
    )
    print(
        "  Learning rates: "
        f"head={cfg.HEAD_LEARNING_RATE:g}, "
        f"LoRA={cfg.LORA_LEARNING_RATE:g}, "
        f"weight_decay={cfg.WEIGHT_DECAY:g}"
        if cfg.USE_LORA
        else (
            f"  Learning rates: head={cfg.HEAD_LEARNING_RATE:g}, "
            f"encoder={cfg.ENCODER_LEARNING_RATE:g}, "
            f"weight_decay={cfg.WEIGHT_DECAY:g}"
            if not cfg.FREEZE_ENCODER
            else f"  Learning rate: head={cfg.HEAD_LEARNING_RATE:g}, weight_decay={cfg.WEIGHT_DECAY:g}"
        )
    )
    print(f"  Epochs: {cfg.EPOCHS}")
    if validation_dataset is not None:
        print(
            "  Early stopping: validation ROC-AUC, "
            f"patience={cfg.EARLY_STOPPING_PATIENCE}, "
            f"min_delta={cfg.EARLY_STOPPING_MIN_DELTA:g}"
        )

    model = model or _build_model(cfg)
    if isinstance(model, nn.DataParallel):
        model = model.module
    if cfg.CLASSIFIER_TYPE == "cnn":
        cnn_channels = getattr(
            model,
            "cnn_channels",
            getattr(cfg, "CNN_CHANNELS", 128),
        )
        print(
            f"  CNN channels per kernel: {cnn_channels}; "
            f"CNN dropout: {getattr(cfg, 'CNN_DROPOUT', 0.3):g}"
        )
    print("Model architecture:")
    print(model)
    model_uses_lora = getattr(model, "use_lora", False)
    if cfg.USE_LORA and not model_uses_lora:
        raise ValueError(
            "USE_LORA is enabled, but the supplied model was not created with LoRA."
        )
    if not cfg.USE_LORA and model_uses_lora:
        raise ValueError(
            "The supplied model uses LoRA, but USE_LORA is disabled in CFG."
        )

    if cfg.USE_LORA:
        adapter_parameters = []
        for name, parameter in model.bert.named_parameters():
            is_adapter = "lora_" in name
            parameter.requires_grad = is_adapter
            if is_adapter:
                adapter_parameters.append(parameter)
        if not adapter_parameters:
            raise ValueError("LoRA is enabled, but no adapter parameters were found.")
    elif cfg.FREEZE_ENCODER:
        for parameter in model.bert.parameters():
            parameter.requires_grad = False
        model.bert.eval()
    else:
        for parameter in model.bert.parameters():
            parameter.requires_grad = True

    device_ids = []
    if (
        cfg.USE_MULTI_GPU
        and device.type == "cuda"
        and torch.cuda.device_count() > 1
    ):
        primary_device = (
            device.index
            if device.index is not None
            else torch.cuda.current_device()
        )
        device_ids = [primary_device] + [
            index
            for index in range(torch.cuda.device_count())
            if index != primary_device
        ]
        device = torch.device("cuda", primary_device)

    model.to(device)
    train_loader = _make_loader(train_dataset, cfg, shuffle=True, device=device)
    train_evaluation_loader = _make_loader(
        train_dataset,
        cfg,
        shuffle=False,
        device=device,
    )
    validation_loader = (
        _make_loader(validation_dataset, cfg, shuffle=False, device=device)
        if validation_dataset is not None
        else None
    )
    criterion = _build_loss_function(cfg)

    encoder_parameters = [
        parameter
        for parameter in model.bert.parameters()
        if parameter.requires_grad
    ]
    classifier_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("bert.") and parameter.requires_grad
    ]
    optimizer_parameters = []
    if encoder_parameters:
        optimizer_parameters.append(
            {
                "params": encoder_parameters,
                "lr": (
                    cfg.LORA_LEARNING_RATE
                    if cfg.USE_LORA
                    else cfg.ENCODER_LEARNING_RATE
                ),
            }
        )
    if classifier_parameters:
        optimizer_parameters.append(
            {
                "params": classifier_parameters,
                "lr": cfg.HEAD_LEARNING_RATE,
            }
        )
    if not optimizer_parameters:
        raise ValueError("The model has no trainable parameters.")

    optimizer = torch.optim.AdamW(
        optimizer_parameters,
        weight_decay=cfg.WEIGHT_DECAY,
    )
    scheduler_monitor = (
        "validation ROC-AUC"
        if validation_loader is not None
        else "training loss"
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max" if validation_loader is not None else "min",
        factor=cfg.SCHEDULER_FACTOR,
        patience=cfg.SCHEDULER_PATIENCE,
        min_lr=cfg.SCHEDULER_MIN_LR,
    )
    print(
        "  Learning-rate scheduler: ReduceLROnPlateau "
        f"(monitor={scheduler_monitor}, factor={cfg.SCHEDULER_FACTOR}, "
        f"patience={cfg.SCHEDULER_PATIENCE})"
    )

    if device_ids:
        model = nn.DataParallel(
            model,
            device_ids=device_ids,
            output_device=device_ids[0],
        )
        print(f"Training across {len(device_ids)} GPUs: {device_ids}")
    else:
        print(f"Training on {device}")

    base_model = model.module if isinstance(model, nn.DataParallel) else model
    history = []
    best_validation_auc = float("-inf")
    best_epoch = None
    best_model_state = None
    epochs_without_improvement = 0
    checkpoint_path = Path(checkpoint_path or cfg.CHECKPOINT_PATH)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg.EPOCHS):
        model.train()
        if cfg.FREEZE_ENCODER and not cfg.USE_LORA:
            base_model.bert.eval()
        total_loss = 0.0
        example_count = 0
        epoch_targets = []
        epoch_probabilities = []
        progress_bar = tqdm(
            train_loader,
            desc=(
                f"Fold {fold_number}/{n_splits} | Epoch {epoch + 1}/{cfg.EPOCHS}"
                if fold_number is not None
                else f"Epoch {epoch + 1}/{cfg.EPOCHS}"
            ),
            unit="batch",
        )
        for batch in progress_bar:
            labels = batch.pop("labels").to(device, non_blocking=True)
            inputs = {
                key: value.to(device, non_blocking=True)
                for key, value in batch.items()
            }

            optimizer.zero_grad(set_to_none=True)
            probabilities = model(**inputs)
            loss = criterion(probabilities, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg.GRADIENT_CLIP_NORM,
            )
            optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            example_count += batch_size
            epoch_targets.append(labels.detach().cpu().numpy())
            epoch_probabilities.append(probabilities.detach().cpu().numpy())
            metrics = _binary_metrics(
                epoch_targets,
                epoch_probabilities,
                cfg.PREDICTION_THRESHOLD,
            )
            progress_bar.set_postfix(
                batch_loss=f"{loss.item():.4f}",
                avg_optimization_loss=f"{total_loss / example_count:.4f}",
                online_auc=f"{metrics['auc']:.4f}",
                online_recall=f"{metrics['recall']:.4f}",
                online_precision=f"{metrics['precision']:.4f}",
                online_accuracy=f"{metrics['accuracy']:.4f}",
            )

        epoch_loss = total_loss / example_count
        metrics = _binary_metrics(
            epoch_targets,
            epoch_probabilities,
            cfg.PREDICTION_THRESHOLD,
        )
        training_metrics = _evaluate_dataset(
            model=model,
            data_loader=train_evaluation_loader,
            criterion=criterion,
            cfg=cfg,
            device=device,
        )
        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": training_metrics["loss"],
            "training_optimization_loss": epoch_loss,
            "train_auc": training_metrics["auc"],
            "train_pr_auc": training_metrics["pr_auc"],
            "train_accuracy": training_metrics["accuracy"],
            "train_recall": training_metrics["recall"],
            "train_precision": training_metrics["precision"],
            "train_f1": training_metrics["f1"],
            "train_tn": training_metrics["tn"],
            "train_fp": training_metrics["fp"],
            "train_fn": training_metrics["fn"],
            "train_tp": training_metrics["tp"],
            "train_balanced_accuracy": training_metrics["balanced_accuracy"],
            "train_mcc": training_metrics["mcc"],
        }
        validation_metrics = None
        if validation_loader is not None:
            validation_metrics = _evaluate_dataset(
                model=model,
                data_loader=validation_loader,
                criterion=criterion,
                cfg=cfg,
                device=device,
            )
            epoch_record.update(
                {
                    f"validation_{name}": validation_metrics[name]
                    for name in (
                        "loss",
                        "auc",
                        "pr_auc",
                        "accuracy",
                        "recall",
                        "precision",
                        "f1",
                        "tn",
                        "fp",
                        "fn",
                        "tp",
                        "balanced_accuracy",
                        "mcc",
                    )
                }
            )
            validation_auc = validation_metrics["auc"]
            if not np.isfinite(validation_auc):
                raise ValueError(
                    "Validation ROC-AUC is undefined; the validation set must "
                    "contain both classes."
                )
            if validation_auc > (
                best_validation_auc + cfg.EARLY_STOPPING_MIN_DELTA
            ):
                best_validation_auc = validation_auc
                best_epoch = epoch + 1
                best_model_state = {
                    name: value.detach().cpu().clone()
                    for name, value in base_model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            epoch_record["best_validation_auc"] = best_validation_auc
            epoch_record["early_stopping_wait"] = epochs_without_improvement
            scheduler.step(validation_auc)
        else:
            scheduler.step(epoch_loss)
        epoch_record["learning_rates"] = [
            float(group["lr"]) for group in optimizer.param_groups
        ]
        history.append(epoch_record)
        fold_label = (
            f"Fold {fold_number}/{n_splits} | "
            if fold_number is not None
            else ""
        )
        print(
            f"{fold_label}Epoch {epoch + 1}/{cfg.EPOCHS} - "
            f"train_loss: {training_metrics['loss']:.4f}, "
            f"train_auc: {training_metrics['auc']:.4f}, "
            f"train_pr_auc: {training_metrics['pr_auc']:.4f}, "
            f"train_accuracy: {training_metrics['accuracy']:.4f}, "
            f"train_recall: {training_metrics['recall']:.4f}, "
            f"train_precision: {training_metrics['precision']:.4f}, "
            f"train_f1: {training_metrics['f1']:.4f}, "
            f"train_tn: {training_metrics['tn']}, "
            f"train_fp: {training_metrics['fp']}, "
            f"train_fn: {training_metrics['fn']}, "
            f"train_tp: {training_metrics['tp']}, "
            f"train_balanced_accuracy: "
            f"{training_metrics['balanced_accuracy']:.4f}, "
            f"train_mcc: {training_metrics['mcc']:.4f}"
            + (
                ""
                if validation_metrics is None
                else (
                    f", validation_loss: {validation_metrics['loss']:.4f}, "
                    f"validation_auc: {validation_metrics['auc']:.4f}, "
                    f"validation_pr_auc: {validation_metrics['pr_auc']:.4f}, "
                    f"validation_accuracy: "
                    f"{validation_metrics['accuracy']:.4f}, "
                    f"validation_recall: {validation_metrics['recall']:.4f}, "
                    f"validation_precision: {validation_metrics['precision']:.4f}, "
                    f"validation_f1: {validation_metrics['f1']:.4f}, "
                    f"validation_tn: {validation_metrics['tn']}, "
                    f"validation_fp: {validation_metrics['fp']}, "
                    f"validation_fn: {validation_metrics['fn']}, "
                    f"validation_tp: {validation_metrics['tp']}, "
                    f"validation_balanced_accuracy: "
                    f"{validation_metrics['balanced_accuracy']:.4f}, "
                    f"validation_mcc: {validation_metrics['mcc']:.4f}"
                )
            )
        )
        if (
            validation_loader is not None
            and epochs_without_improvement >= cfg.EARLY_STOPPING_PATIENCE
        ):
            print(
                "Early stopping: validation ROC-AUC did not improve for "
                f"{cfg.EARLY_STOPPING_PATIENCE} consecutive epochs."
            )
            break
    if best_model_state is not None:
        base_model.load_state_dict(best_model_state)
        print(
            f"Restored best model from epoch {best_epoch} "
            f"(validation ROC-AUC={best_validation_auc:.4f})."
        )
    torch.save(
        {
            "model_state_dict": base_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history,
            "model_name": cfg.MODEL_NAME,
            "model_type": cfg.MODEL_TYPE,
            "feature_fusion": cfg.FEATURE_FUSION,
            "cross_attention_heads": getattr(cfg, "CROSS_ATTENTION_HEADS", 8),
            "cross_attention_dropout": getattr(
                cfg,
                "CROSS_ATTENTION_DROPOUT",
                0.1,
            ),
            "feature_fusion_dropout": getattr(
                cfg,
                "FEATURE_FUSION_DROPOUT",
                0.1,
            ),
            "late_fusion_dropout": getattr(cfg, "LATE_FUSION_DROPOUT", 0.5),
            "low_rank_bilinear_dim": getattr(
                cfg,
                "LOW_RANK_BILINEAR_DIM",
                32,
            ),
            "classifier_type": cfg.CLASSIFIER_TYPE,
            "cnn_channels": getattr(model, "cnn_channels", None),
            "cnn_channels_setting": getattr(cfg, "CNN_CHANNELS", 128),
            "cnn_dropout": getattr(cfg, "CNN_DROPOUT", 0.3),
            "msd_enabled": cfg.MSD_ENABLED,
            "msd_samples": cfg.MSD_SAMPLES if cfg.MSD_ENABLED else 1,
            "msd_dropout": cfg.MSD_DROPOUT,
            "descriptor_columns": list(DESCRIPTOR_COLUMNS),
            "use_dipeptide_features": getattr(
                cfg,
                "USE_DIPEPTIDE_FEATURES",
                False,
            ),
            "dipeptide_columns": (
                list(DIPEPTIDE_COLUMNS)
                if getattr(cfg, "USE_DIPEPTIDE_FEATURES", False)
                else None
            ),
            "feature_preprocessing": feature_preprocessing,
            "loss_function": cfg.LOSS_FUNCTION,
            "label_smoothing": getattr(cfg, "LABEL_SMOOTHING", 0.0),
            "weight_decay": cfg.WEIGHT_DECAY,
            "lora_learning_rate": cfg.LORA_LEARNING_RATE if cfg.USE_LORA else None,
            "freeze_encoder": cfg.FREEZE_ENCODER,
            "use_lora": cfg.USE_LORA,
            "use_protein_features": getattr(cfg, "USE_PROTEIN_FEATURES", False),
            "flanking_size": getattr(cfg, "FLANKING_SIZE", 5),
            "lora_rank": cfg.LORA_RANK if cfg.USE_LORA else None,
            "lora_alpha": cfg.LORA_ALPHA if cfg.USE_LORA else None,
            "lora_dropout": cfg.LORA_DROPOUT if cfg.USE_LORA else None,
            "lora_target_modules": (
                (
                    cfg.PROTT5_LORA_TARGET_MODULES
                    if cfg.MODEL_TYPE.lower() == "prott5"
                    else cfg.LORA_TARGET_MODULES
                )
                if cfg.USE_LORA
                else None
            ),
            "epochs_trained": len(history),
            "best_epoch": best_epoch,
            "best_validation_auc": (
                best_validation_auc if best_epoch is not None else None
            ),
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint to {checkpoint_path}")
    return model, history


def _train_embedding_smote_split(
    dataset,
    cfg,
    device,
    split_indices=None,
    split_strategy_override=None,
    fold_number=None,
):
    """Split by dataset protocol, then train on frozen embeddings with SMOTE."""
    if cfg.EPOCHS < 1:
        raise ValueError("EPOCHS must be at least 1.")
    if cfg.BATCH_SIZE < 1:
        raise ValueError("BATCH_SIZE must be at least 1.")
    if dataset.descriptor_features is None:
        raise ValueError("Embedding-SMOTE mode requires descriptor features.")
    if cfg.USE_LORA:
        print("Embedding-SMOTE mode uses a frozen pretrained encoder; LoRA is ignored.")
    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    labels = dataset.labels.detach().cpu().numpy().astype(np.int64)
    groups = getattr(dataset, "group_ids", None)
    if groups is None:
        raise ValueError("Dataset splitting requires dataset.group_ids.")
    if split_indices is not None:
        train_indices, validation_indices = split_indices
        split_strategy = split_strategy_override or "cross_validation"
    elif cfg.DATASET_NAME.lower() == "sars":
        train_indices, validation_indices = stratified_split_indices(
            labels,
            validation_size=cfg.VALIDATION_SIZE,
            random_state=cfg.SEED,
        )
        split_strategy = "stratified_peptide_holdout"
    else:
        train_indices, validation_indices = grouped_split_indices(
            labels,
            groups,
            validation_size=cfg.VALIDATION_SIZE,
            random_state=cfg.SEED,
        )
        split_strategy = "protein_group_holdout"
    train_class_counts = np.bincount(labels[train_indices], minlength=2)
    class_counts = train_class_counts
    if class_counts.min() <= cfg.SMOTE_K_NEIGHBORS:
        raise ValueError(
            "SMOTE_K_NEIGHBORS must be smaller than the minority-class "
            "count in the training split "
            f"({class_counts.min()})."
        )

    encoder = load_protein_encoder(
        cfg.MODEL_TYPE,
        cfg.MODEL_NAME,
    ).to(device)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False

    sequence_loader = DataLoader(
        dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    embedding_batches = []
    with torch.inference_mode():
        for batch in tqdm(sequence_loader, desc="Embedding peptides"):
            model_inputs = {
                key: value.to(device, non_blocking=True)
                for key, value in batch.items()
                if key in {"input_ids", "attention_mask", "token_type_ids"}
            }
            if (
                "token_type_ids" in model_inputs
                and encoder.config.model_type != "bert"
            ):
                model_inputs.pop("token_type_ids")
            outputs = encoder(**model_inputs)
            special_tokens_mask = batch.get("special_tokens_mask")
            embedding_batches.append(
                pool_protein_embeddings(
                    outputs.last_hidden_state,
                    model_inputs.get("attention_mask"),
                    cfg.MODEL_TYPE,
                    special_tokens_mask.to(device, non_blocking=True)
                    if special_tokens_mask is not None
                    else None,
                )
                .cpu()
                .numpy()
            )
    sequence_embeddings = np.concatenate(embedding_batches).astype(np.float32)
    del encoder, sequence_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()

    raw_descriptors = dataset.descriptor_features.detach().cpu().numpy()
    descriptor_imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True,
    )
    descriptor_imputer.fit(raw_descriptors[train_indices])
    imputed_descriptors = descriptor_imputer.transform(raw_descriptors)
    feature_blocks = [sequence_embeddings, imputed_descriptors]
    if getattr(cfg, "USE_DIPEPTIDE_FEATURES", False):
        if dataset.dipeptide_features is None:
            raise ValueError(
                "USE_DIPEPTIDE_FEATURES=True, but the dataset has no DPC "
                "features. Prepare it with cfg=cfg."
            )
        dpc_imputer = SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        )
        raw_dipeptides = dataset.dipeptide_features.detach().cpu().numpy()
        dpc_imputer.fit(raw_dipeptides[train_indices])
        imputed_dipeptides = dpc_imputer.transform(raw_dipeptides)
        feature_blocks.append(imputed_dipeptides)
    all_features = np.concatenate(
        feature_blocks,
        axis=1,
    )
    feature_scaler = StandardScaler()
    feature_scaler.fit(all_features[train_indices])
    scaled_features = feature_scaler.transform(all_features).astype(np.float32)
    original_size = len(labels)
    fit_features, fit_labels, synthetic_count = smote_resample(
        scaled_features[train_indices],
        labels[train_indices],
        enabled=cfg.USE_SMOTE,
        random_state=cfg.SEED,
        k_neighbors=cfg.SMOTE_K_NEIGHBORS,
    )
    fit_features = torch.tensor(
        fit_features,
        dtype=torch.float32,
    )
    fit_labels = torch.tensor(
        fit_labels,
        dtype=torch.float32,
    )
    train_features = torch.tensor(
        scaled_features[train_indices],
        dtype=torch.float32,
    )
    train_labels = torch.tensor(labels[train_indices], dtype=torch.float32)
    validation_features = torch.tensor(
        scaled_features[validation_indices],
        dtype=torch.float32,
    )
    validation_labels = torch.tensor(
        labels[validation_indices],
        dtype=torch.float32,
    )
    split_description = (
        "Peptide-stratified"
        if split_strategy == "stratified_peptide_holdout"
        else "Protein-group"
    )
    print(
        f"{split_description} split: train={len(train_indices):,} "
        f"({len(train_indices) / original_size:.1%}, "
        f"{np.unique(groups[train_indices]).size:,} proteins), "
        f"validation={len(validation_indices):,} "
        f"({len(validation_indices) / original_size:.1%}, "
        f"{np.unique(groups[validation_indices]).size:,} proteins)."
    )
    if split_strategy == "stratified_peptide_holdout":
        print("SARS train and validation rows may share the same protein.")
    print(
        "Training-only embedding SMOTE: "
        f"{len(train_indices):,} -> {len(fit_labels):,} training examples "
        f"({synthetic_count:,} synthetic); validation remains untouched."
    )
    print(
        "Embedding-SMOTE mode trains an MLP on frozen encoder embeddings plus "
        "scaled descriptors; sequence fine-tuning and configured feature-fusion "
        "layers are not used. Imputation and scaling are fit on training proteins."
    )

    train_dataset = TensorDataset(
        fit_features,
        fit_labels,
    )
    train_eval_dataset = TensorDataset(
        train_features,
        train_labels,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    train_eval_loader = DataLoader(
        train_eval_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    validation_dataset = TensorDataset(
        validation_features,
        validation_labels,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    model = EmbeddingClassifier(fit_features.shape[1]).to(device)
    criterion = _build_loss_function(cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.HEAD_LEARNING_RATE,
        weight_decay=cfg.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=cfg.SCHEDULER_FACTOR,
        patience=cfg.SCHEDULER_PATIENCE,
        min_lr=cfg.SCHEDULER_MIN_LR,
    )

    def evaluate(data_loader):
        model.eval()
        losses = []
        targets = []
        probabilities = []
        with torch.inference_mode():
            for batch_features, batch_labels in data_loader:
                batch_features = batch_features.to(device, non_blocking=True)
                batch_labels = batch_labels.to(device, non_blocking=True)
                batch_probabilities = model(batch_features)
                losses.append(
                    criterion(batch_probabilities, batch_labels).item()
                    * batch_labels.size(0)
                )
                targets.append(batch_labels.cpu().numpy())
                probabilities.append(batch_probabilities.cpu().numpy())
        all_targets = np.concatenate(targets)
        all_probabilities = np.concatenate(probabilities)
        return {
            "loss": float(sum(losses) / len(all_targets)),
            **_binary_metrics(
                [all_targets],
                [all_probabilities],
                cfg.PREDICTION_THRESHOLD,
            ),
        }, all_targets, all_probabilities

    history = []
    best_validation_auc = float("-inf")
    best_epoch = None
    best_model_state = None
    epochs_without_improvement = 0
    for epoch in range(cfg.EPOCHS):
        model.train()
        for batch_features, batch_labels in tqdm(
            train_loader,
            desc=f"Embedding MLP epoch {epoch + 1}/{cfg.EPOCHS}",
            leave=False,
        ):
            batch_features = batch_features.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            probabilities = model(batch_features)
            loss = criterion(probabilities, batch_labels)
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg.GRADIENT_CLIP_NORM,
            )
            optimizer.step()

        train_metrics, _, _ = evaluate(train_eval_loader)
        validation_metrics, _, _ = evaluate(validation_loader)
        validation_auc = validation_metrics["auc"]
        if not np.isfinite(validation_auc):
            raise ValueError("Validation ROC-AUC is undefined.")
        scheduler.step(validation_auc)
        record = {
            "epoch": epoch + 1,
            "train_loss": train_metrics["loss"],
            "train_auc": train_metrics["auc"],
            "train_pr_auc": train_metrics["pr_auc"],
            "train_accuracy": train_metrics["accuracy"],
            "train_recall": train_metrics["recall"],
            "train_precision": train_metrics["precision"],
            "train_f1": train_metrics["f1"],
            "train_tn": train_metrics["tn"],
            "train_fp": train_metrics["fp"],
            "train_fn": train_metrics["fn"],
            "train_tp": train_metrics["tp"],
            "train_balanced_accuracy": train_metrics["balanced_accuracy"],
            "train_mcc": train_metrics["mcc"],
            **{
                f"validation_{key}": value
                for key, value in validation_metrics.items()
            },
            "learning_rates": [
                float(group["lr"]) for group in optimizer.param_groups
            ],
        }
        history.append(record)
        print(
            f"Embedding MLP epoch {epoch + 1}/{cfg.EPOCHS} - "
            f"train_loss: {train_metrics['loss']:.4f}, "
            f"train_auc: {train_metrics['auc']:.4f}, "
            f"train_pr_auc: {train_metrics['pr_auc']:.4f}, "
            f"train_accuracy: {train_metrics['accuracy']:.4f}, "
            f"train_recall: {train_metrics['recall']:.4f}, "
            f"train_precision: {train_metrics['precision']:.4f}, "
            f"train_f1: {train_metrics['f1']:.4f}, "
            f"train_tn: {train_metrics['tn']}, "
            f"train_fp: {train_metrics['fp']}, "
            f"train_fn: {train_metrics['fn']}, "
            f"train_tp: {train_metrics['tp']}, "
            f"train_balanced_accuracy: "
            f"{train_metrics['balanced_accuracy']:.4f}, "
            f"train_mcc: {train_metrics['mcc']:.4f}, "
            f"validation_loss: {validation_metrics['loss']:.4f}, "
            f"validation_auc: {validation_auc:.4f}, "
            f"validation_pr_auc: {validation_metrics['pr_auc']:.4f}, "
            f"validation_accuracy: {validation_metrics['accuracy']:.4f}, "
            f"validation_recall: {validation_metrics['recall']:.4f}, "
            f"validation_precision: {validation_metrics['precision']:.4f}, "
            f"validation_f1: {validation_metrics['f1']:.4f}, "
            f"validation_tn: {validation_metrics['tn']}, "
            f"validation_fp: {validation_metrics['fp']}, "
            f"validation_fn: {validation_metrics['fn']}, "
            f"validation_tp: {validation_metrics['tp']}, "
            f"validation_balanced_accuracy: "
            f"{validation_metrics['balanced_accuracy']:.4f}, "
            f"validation_mcc: {validation_metrics['mcc']:.4f}"
        )
        if validation_auc > (
            best_validation_auc + cfg.EARLY_STOPPING_MIN_DELTA
        ):
            best_validation_auc = validation_auc
            best_epoch = epoch + 1
            best_model_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= cfg.EARLY_STOPPING_PATIENCE:
            print(
                "Early stopping: validation ROC-AUC did not improve for "
                f"{cfg.EARLY_STOPPING_PATIENCE} consecutive epochs."
            )
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    train_metrics, _, _ = evaluate(train_eval_loader)
    validation_metrics, validation_targets, validation_probabilities = evaluate(
        validation_loader
    )
    output_dir = Path(cfg.CHECKPOINT_PATH).parent
    history_plot = _save_training_history_plot(history, output_dir)
    evaluation_plots = _save_evaluation_plots(
        validation_targets,
        validation_probabilities,
        cfg.PREDICTION_THRESHOLD,
        output_dir,
    )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_type": "embedding_mlp",
            "classifier_type": "pooled_mlp",
            "encoder_name": cfg.MODEL_NAME,
            "input_size": int(fit_features.shape[1]),
            "descriptor_columns": list(DESCRIPTOR_COLUMNS),
            "use_dipeptide_features": getattr(
                cfg,
                "USE_DIPEPTIDE_FEATURES",
                False,
            ),
            "dipeptide_columns": (
                list(DIPEPTIDE_COLUMNS)
                if getattr(cfg, "USE_DIPEPTIDE_FEATURES", False)
                else None
            ),
            "use_smote": cfg.USE_SMOTE,
            "smote_k_neighbors": cfg.SMOTE_K_NEIGHBORS,
            "feature_scaler_mean": feature_scaler.mean_,
            "feature_scaler_scale": feature_scaler.scale_,
            "descriptor_imputer_statistics": descriptor_imputer.statistics_,
            "dipeptide_imputer_statistics": (
                dpc_imputer.statistics_
                if getattr(cfg, "USE_DIPEPTIDE_FEATURES", False)
                else None
            ),
            "best_epoch": best_epoch,
            "best_validation_auc": best_validation_auc,
            "history": history,
        },
        cfg.CHECKPOINT_PATH,
    )
    print(f"Saved embedding-SMOTE checkpoint to {cfg.CHECKPOINT_PATH}")
    return {
        "model": model,
        "history": history,
        "training_metrics": train_metrics,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "train_class_counts": train_class_counts,
        "fit_class_counts": np.bincount(
            fit_labels.numpy().astype(int),
            minlength=2,
        ),
        "validation_class_counts": np.bincount(
            labels[validation_indices].astype(int),
            minlength=2,
        ),
        "validation_metrics": validation_metrics,
        "training_history_plot": history_plot,
        "evaluation_plots": evaluation_plots,
        "feature_fusion": "embedding_concatenation",
        "training_mode": "protein_split_embedding_mlp",
        "split_strategy": split_strategy,
        "fold": fold_number,
        "n_original_examples": original_size,
        "n_examples_after_smote": len(fit_labels),
        "n_synthetic_examples": synthetic_count,
        "train_protein_count": int(np.unique(groups[train_indices]).size),
        "validation_protein_count": int(
            np.unique(groups[validation_indices]).size
        ),
        "validation_contains_synthetic_examples": False,
        "validation_metrics_interpretation": (
            (
                "Validation is a stratified peptide-level holdout; the same "
                "source protein may occur in both partitions. Imputation, "
                "scaling, and SMOTE use only training rows."
            )
            if split_strategy == "stratified_peptide_holdout"
            else (
                "Validation contains only original rows from proteins "
                "excluded from training; imputation, scaling, and SMOTE use "
                "only training rows."
            )
        ),
        "classifier_type": "pooled_mlp",
        "best_epoch": best_epoch,
        "validation_targets": validation_targets,
        "validation_probabilities": validation_probabilities,
    }


def _train_validation_fold(
    dataset,
    cfg=None,
    device=None,
    model_factory=None,
    split_indices=None,
    split_strategy_override=None,
    fold_number=None,
):
    """Train and evaluate one specified cross-validation fold."""
    cfg = cfg or CFG()
    classifier_type = _validate_classifier_type(cfg)
    if not hasattr(dataset, "labels"):
        raise TypeError("dataset must expose a labels attribute.")
    use_dipeptide_features = getattr(cfg, "USE_DIPEPTIDE_FEATURES", False)
    if not isinstance(use_dipeptide_features, bool):
        raise ValueError("USE_DIPEPTIDE_FEATURES must be a boolean.")
    if use_dipeptide_features and getattr(dataset, "dipeptide_features", None) is None:
        raise ValueError(
            "USE_DIPEPTIDE_FEATURES=True, but the dataset has no DPC features. "
            "Prepare it with cfg=cfg."
        )
    if not use_dipeptide_features and getattr(dataset, "dipeptide_features", None) is not None:
        raise ValueError(
            "The dataset contains DPC features, but USE_DIPEPTIDE_FEATURES=False."
        )
    if classifier_type != "pooled_mlp" and cfg.USE_SMOTE:
        raise ValueError(
            "Alternative classifier heads require USE_SMOTE=False; "
            "the embedding-SMOTE workflow uses its own MLP classifier."
        )
    if cfg.USE_SMOTE:
        if model_factory is not None:
            raise ValueError(
                "model_factory is not supported in embedding-SMOTE mode."
            )
        set_seed(cfg.SEED)
        return _train_embedding_smote_split(
            dataset=dataset,
            cfg=cfg,
            device=device,
            split_indices=split_indices,
            split_strategy_override=split_strategy_override,
            fold_number=fold_number,
        )
    labels = dataset.labels.detach().cpu().numpy().reshape(-1)
    groups = getattr(dataset, "group_ids", None)
    if groups is None:
        raise ValueError("Dataset splitting requires dataset.group_ids.")
    if split_indices is not None:
        train_indices, validation_indices = split_indices
        split_strategy = split_strategy_override or "cross_validation"
    elif cfg.DATASET_NAME.lower() == "sars":
        train_indices, validation_indices = stratified_split_indices(
            labels,
            validation_size=cfg.VALIDATION_SIZE,
            random_state=cfg.SEED,
        )
        split_strategy = "stratified_peptide_holdout"
    else:
        train_indices, validation_indices = grouped_split_indices(
            labels,
            groups,
            validation_size=cfg.VALIDATION_SIZE,
            random_state=cfg.SEED,
        )
        split_strategy = "protein_group_holdout"
    model_dataset = copy(dataset)
    imputer, scaler = scale_descriptor_features(model_dataset, train_indices)
    feature_preprocessing = {
        "imputer_statistics": imputer.statistics_,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
    }
    if getattr(cfg, "USE_DIPEPTIDE_FEATURES", False):
        if model_dataset.dipeptide_features is None:
            raise ValueError(
                "USE_DIPEPTIDE_FEATURES=True, but the dataset has no DPC "
                "features. Prepare it with cfg=cfg."
            )
        dpc_imputer, dpc_scaler = scale_dipeptide_features(
            model_dataset,
            train_indices,
        )
        feature_preprocessing["dipeptide_imputer_statistics"] = (
            dpc_imputer.statistics_
        )
        feature_preprocessing["dipeptide_scaler_mean"] = dpc_scaler.mean_
        feature_preprocessing["dipeptide_scaler_scale"] = dpc_scaler.scale_
    train_subset = Subset(model_dataset, train_indices.tolist())
    validation_subset = Subset(model_dataset, validation_indices.tolist())
    split_description = (
        "Peptide-stratified"
        if split_strategy == "stratified_peptide_holdout"
        else "Protein-group"
    )
    print(
        f"{split_description} split: train={len(train_indices):,} "
        f"({len(train_indices) / len(dataset):.1%}, "
        f"{np.unique(groups[train_indices]).size:,} proteins), "
        f"validation={len(validation_indices):,} "
        f"({len(validation_indices) / len(dataset):.1%}, "
        f"{np.unique(groups[validation_indices]).size:,} proteins)"
    )
    if split_strategy == "stratified_peptide_holdout":
        print("SARS train and validation rows may share the same protein.")
    model, history = train_model(
        train_dataset=train_subset,
        cfg=cfg,
        model=model_factory() if model_factory is not None else None,
        device=device,
        checkpoint_path=cfg.CHECKPOINT_PATH,
        seed=cfg.SEED,
        validation_dataset=validation_subset,
        feature_preprocessing=feature_preprocessing,
    )
    history_plot = _save_training_history_plot(
        history,
        Path(cfg.CHECKPOINT_PATH).parent,
    )
    evaluation_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    validation_metrics = _evaluate_dataset(
        model=model,
        data_loader=_make_loader(
            validation_subset,
            cfg,
            shuffle=False,
            device=evaluation_device,
        ),
        criterion=_build_loss_function(cfg),
        cfg=cfg,
        device=evaluation_device,
        return_predictions=True,
    )
    training_metrics = _evaluate_dataset(
        model=model,
        data_loader=_make_loader(
            train_subset,
            cfg,
            shuffle=False,
            device=evaluation_device,
        ),
        criterion=_build_loss_function(cfg),
        cfg=cfg,
        device=evaluation_device,
    )
    validation_targets = validation_metrics.pop("targets")
    validation_probabilities = validation_metrics.pop("probabilities")
    evaluation_plots = _save_evaluation_plots(
        validation_targets,
        validation_probabilities,
        cfg.PREDICTION_THRESHOLD,
        Path(cfg.CHECKPOINT_PATH).parent,
    )
    return {
        "model": model,
        "history": history,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "split_strategy": split_strategy,
        "train_protein_count": int(np.unique(groups[train_indices]).size),
        "validation_protein_count": int(
            np.unique(groups[validation_indices]).size
        ),
        "train_validation_proteins_overlap": bool(
            set(groups[train_indices]) & set(groups[validation_indices])
        ),
        "train_class_counts": np.bincount(labels[train_indices].astype(int), minlength=2),
        "validation_class_counts": np.bincount(
            labels[validation_indices].astype(int),
            minlength=2,
        ),
        "training_metrics": training_metrics,
        "validation_metrics": validation_metrics,
        "validation_targets": validation_targets,
        "validation_probabilities": validation_probabilities,
        "fold": fold_number,
        "training_history_plot": history_plot,
        "evaluation_plots": evaluation_plots,
        "feature_fusion": cfg.FEATURE_FUSION,
        "classifier_type": cfg.CLASSIFIER_TYPE,
        "descriptor_columns": list(DESCRIPTOR_COLUMNS),
        "use_dipeptide_features": getattr(
            cfg,
            "USE_DIPEPTIDE_FEATURES",
            False,
        ),
    }


def train_validation_split(
    dataset,
    cfg=None,
    device=None,
    model_factory=None,
):
    """Train and evaluate five stratified folds, grouping proteins for B-cell."""
    cfg = cfg or CFG()
    _validate_classifier_type(cfg)
    if not hasattr(dataset, "labels"):
        raise TypeError("dataset must expose a labels attribute.")
    labels = dataset.labels.detach().cpu().numpy().reshape(-1).astype(np.int64)
    groups = getattr(dataset, "group_ids", None)
    if groups is None:
        raise ValueError("Dataset splitting requires dataset.group_ids.")
    folds, split_strategy = cross_validation_splits(
        labels,
        groups,
        cfg.DATASET_NAME,
        n_splits=5,
        random_state=cfg.SEED,
    )
    base_checkpoint_path = Path(cfg.CHECKPOINT_PATH)
    fold_results = []
    for fold_number, fold_split in enumerate(folds, 1):
        fold_cfg = copy(cfg)
        fold_directory = (
            base_checkpoint_path.parent
            / "cross_validation"
            / f"fold_{fold_number}"
        )
        fold_cfg.CHECKPOINT_PATH = str(
            fold_directory / base_checkpoint_path.name
        )
        fold_cfg.SEED = cfg.SEED + fold_number - 1
        fold_results.append(
            _train_validation_fold(
                dataset=dataset,
                cfg=fold_cfg,
                device=device,
                model_factory=model_factory,
                split_indices=fold_split,
                split_strategy_override=split_strategy,
                fold_number=fold_number,
            )
        )
        print(
            f"Fold {fold_number}/5 training ROC-AUC="
            f"{fold_results[-1]['training_metrics']['auc']:.4f}, "
            f"evaluation ROC-AUC="
            f"{fold_results[-1]['validation_metrics']['auc']:.4f}."
        )

    prediction_frames = []
    for fold_number, result in enumerate(fold_results, 1):
        validation_indices = result["validation_indices"]
        prediction_frames.append(
            pd.DataFrame(
                {
                    "fold": fold_number,
                    "parent_protein_id": np.asarray(groups)[validation_indices],
                    "target": result["validation_targets"],
                    "probability": result["validation_probabilities"],
                }
            )
        )
    out_of_fold_predictions = pd.concat(prediction_frames, ignore_index=True)
    output_directory = base_checkpoint_path.parent / "cross_validation"
    output_directory.mkdir(parents=True, exist_ok=True)
    predictions_path = output_directory / "out_of_fold_predictions.csv"
    out_of_fold_predictions.to_csv(predictions_path, index=False)
    pooled_metrics = _binary_metrics(
        [out_of_fold_predictions["target"].to_numpy()],
        [out_of_fold_predictions["probability"].to_numpy()],
        cfg.PREDICTION_THRESHOLD,
    )
    metric_names = [
        metric
        for metric, value in fold_results[0]["validation_metrics"].items()
        if np.isscalar(value)
    ]
    mean_validation_metrics = {
        metric: float(
            np.mean(
                [result["validation_metrics"][metric] for result in fold_results]
            )
        )
        for metric in metric_names
    }
    std_validation_metrics = {
        metric: float(
            np.std(
                [result["validation_metrics"][metric] for result in fold_results]
            )
        )
        for metric in metric_names
    }
    training_metric_names = [
        metric
        for metric, value in fold_results[0]["training_metrics"].items()
        if np.isscalar(value)
    ]
    mean_training_metrics = {
        metric: float(
            np.mean(
                [result["training_metrics"][metric] for result in fold_results]
            )
        )
        for metric in training_metric_names
    }
    std_training_metrics = {
        metric: float(
            np.std(
                [result["training_metrics"][metric] for result in fold_results]
            )
        )
        for metric in training_metric_names
    }
    report = {
        "dataset_name": cfg.DATASET_NAME,
        "split_strategy": split_strategy,
        "n_splits": 5,
        "fold_metrics": [
            {
                "fold": fold_number,
                "training_metrics": result["training_metrics"],
                "validation_metrics": result["validation_metrics"],
                "training_history_plot": result["training_history_plot"],
                "evaluation_plots": result["evaluation_plots"],
            }
            for fold_number, result in enumerate(fold_results, 1)
        ],
        "mean_training_metrics": mean_training_metrics,
        "std_training_metrics": std_training_metrics,
        "mean_validation_metrics": mean_validation_metrics,
        "std_validation_metrics": std_validation_metrics,
        "validation_metrics": pooled_metrics,
        "out_of_fold_predictions": str(predictions_path),
        "train_validation_proteins_overlap": (
            cfg.DATASET_NAME.lower() == "sars"
        ),
        "validation_metrics_interpretation": (
            "Pooled out-of-fold predictions from stratified peptide folds. "
            "The same SARS protein is present in all folds."
            if cfg.DATASET_NAME.lower() == "sars"
            else "Pooled out-of-fold predictions from five stratified "
            "protein-group folds with no protein crossing folds."
        ),
    }
    metrics_path = output_directory / "cross_validation_metrics.json"
    report["metrics_path"] = str(metrics_path)
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"5-fold CV complete ({split_strategy}); "
        f"pooled ROC-AUC={pooled_metrics['auc']:.4f}, "
        f"PR-AUC={pooled_metrics['pr_auc']:.4f}."
    )
    print(f"Cross-validation metrics saved to {metrics_path}")
    return report


def _evaluate_dataset(
    model,
    data_loader,
    criterion,
    cfg,
    device,
    return_predictions=False,
):
    model.eval()
    total_loss = 0.0
    example_count = 0
    all_targets = []
    all_probabilities = []
    with torch.no_grad():
        for batch in data_loader:
            labels = batch.pop("labels").to(device, non_blocking=True)
            inputs = {
                key: value.to(device, non_blocking=True)
                for key, value in batch.items()
            }
            probabilities = model(**inputs)
            loss = criterion(probabilities, labels)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            example_count += batch_size
            all_targets.append(labels.cpu().numpy())
            all_probabilities.append(probabilities.cpu().numpy())

    if example_count == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    metrics = _binary_metrics(
        all_targets,
        all_probabilities,
        cfg.PREDICTION_THRESHOLD,
    )
    results = {
        "loss": total_loss / example_count,
        **metrics,
    }
    if return_predictions:
        results["targets"] = np.concatenate(all_targets)
        results["probabilities"] = np.concatenate(all_probabilities)
    return results


def evaluate_model(model, validation_dataset, cfg=None, device=None):
    """Evaluate a trained model on the held-out validation dataset."""
    cfg = cfg or CFG()
    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(device)
    validation_loader = _make_loader(
        validation_dataset,
        cfg,
        shuffle=False,
        device=device,
    )
    validation_metrics = _evaluate_dataset(
        model=model,
        data_loader=validation_loader,
        criterion=_build_loss_function(cfg),
        cfg=cfg,
        device=device,
    )
    return {
        f"validation_{name}": value
        for name, value in validation_metrics.items()
    }