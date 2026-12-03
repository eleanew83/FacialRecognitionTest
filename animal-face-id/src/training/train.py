"""Closed-set training entry points."""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import numpy as np
from torch import optim

from src.config.base import TrainingConfig, load_config
from src.datasets.dataset_registry import build_dataloader
from src.models.backbones import build_backbone
from src.models.losses import build_classifier_head, build_loss, class_balanced_weights
from src.training.sex_auxiliary import (
    UNKNOWN_SEX, auxiliary_sex_loss, build_sex_head, sex_confusion, sex_labels, sex_metrics, sex_settings,
)


def _prepare_device(device_str: str) -> torch.device:
    if device_str == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


def _set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_topk(logits: torch.Tensor, targets: torch.Tensor, topk: Tuple[int, ...] = (1, 5)) -> Dict[int, float]:
    """Return top-k correct counts keyed by k."""
    maxk = min(max(topk), logits.size(1))
    _, pred = logits.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    results = {}
    for k in topk:
        k = min(k, maxk)
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        results[k] = correct_k.item()
    return results


def _run_phase(
    model,
    head,
    dataloader,
    criterion,
    device: torch.device,
    head_type: str,
    optimizer=None,
    scaler: torch.cuda.amp.GradScaler | None = None,
    grad_clip: float | None = None,
    use_amp: bool = False,
    sex_head=None,
    sex_targets=None,
    sex_weight: float = 0.0,
) -> Dict[str, Any]:
    train_mode = optimizer is not None
    model.train(train_mode)
    head.train(train_mode)
    if sex_head is not None:
        if sex_targets is None:
            raise ValueError('Auxiliary sex targets are required.')
        sex_head.train(train_mode)
    auxiliary_confusion = torch.zeros(2, 2, dtype=torch.long)
    total_joint_loss = total_sex_loss = sex_known = 0

    total_loss = 0.0
    total_samples = 0
    total_top1 = 0.0
    total_top5 = 0.0

    for batch in dataloader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.set_grad_enabled(train_mode), torch.cuda.amp.autocast(enabled=use_amp):
            embeddings = model(images)
            if head_type == "arcface":
                # Margin applied for the LOSS only — this is the ArcFace training objective.
                logits = head(embeddings, labels)
            else:
                logits = head(embeddings)
            loss = criterion(logits, labels)
            joint_loss = loss
            if sex_head is not None:
                sex_logits = sex_head(embeddings)
                targets = sex_targets[labels]
                sex_loss = auxiliary_sex_loss(sex_logits, targets)
                joint_loss = loss + sex_weight * sex_loss

        # Accuracy is measured on margin-free logits, i.e. how the model is actually
        # scored at inference. Applying the margin here would need the labels and
        # would penalise the true class, understating accuracy (train and val alike).
        with torch.no_grad():
            if head_type == "arcface":
                metric_logits = head.logits_eval(embeddings)
            else:
                metric_logits = logits

        if train_mode:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(joint_loss).backward()
                if grad_clip is not None:
                    scaler.unscale_(optimizer)
                    parameters = list(model.parameters()) + list(head.parameters())
                    if sex_head is not None:
                        parameters += list(sex_head.parameters())
                    torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                joint_loss.backward()
                if grad_clip is not None:
                    parameters = list(model.parameters()) + list(head.parameters())
                    if sex_head is not None:
                        parameters += list(sex_head.parameters())
                    torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
                optimizer.step()

        batch_size = labels.size(0)
        total_samples += batch_size
        total_loss += loss.item() * batch_size
        if sex_head is not None:
            known = int((targets != UNKNOWN_SEX).sum().item())
            total_joint_loss += joint_loss.item() * batch_size
            total_sex_loss += sex_loss.item() * known
            sex_known += known
            auxiliary_confusion += sex_confusion(sex_logits.detach(), targets)
        topk = _compute_topk(metric_logits, labels, topk=(1, 5))
        total_top1 += topk[1]
        total_top5 += topk.get(5, 0.0)

    metrics = {
        "loss": total_loss / max(total_samples, 1),
        "top1": total_top1 / max(total_samples, 1),
    }
    if dataloader.dataset and getattr(dataloader.dataset, "class_to_idx", None):  # type: ignore[attr-defined]
        num_classes = len(getattr(dataloader.dataset, "class_to_idx"))
    else:
        num_classes = None
    if num_classes is None or num_classes >= 5:
        metrics["top5"] = total_top5 / max(total_samples, 1)
    if sex_head is not None:
        metrics.update(total_loss=total_joint_loss / max(total_samples, 1),
                       sex_loss=total_sex_loss / sex_known if sex_known else None,
                       **sex_metrics(auxiliary_confusion, total_samples))
    return metrics


def _save_checkpoint(
    path: Path,
    model,
    head,
    optimizer,
    epoch: int,
    best_metric: float,
    config: dict[str, Any],
    class_names=None,
    sex_head=None,
    sex_weight=None,
    sex_label_info=None,
) -> None:
    payload = {
        "epoch": epoch,
        "best_top1": best_metric,
        "model_state": model.state_dict(),
        "head_state": head.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": config,
        "class_names": list(class_names) if class_names is not None else None,
    }
    if sex_head is not None:
        payload['auxiliary_heads'] = {'sex': {'state_dict': sex_head.state_dict(),
            'class_names': ['female', 'male'], 'loss_weight': sex_weight,
            'label_metadata': sex_label_info, 'input': 'shared_normalized_embedding'}}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _append_metrics_csv(
    csv_path: Path,
    epoch: int,
    lr: float,
    train_metrics: Dict[str, float],
    val_metrics: Dict[str, float],
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["epoch", "lr", "train_loss", "train_top1", "train_top5", "val_loss", "val_top1", "val_top5"]
    row = {
        "epoch": epoch,
        "lr": lr,
        "train_loss": train_metrics.get("loss"),
        "train_top1": train_metrics.get("top1"),
        "train_top5": train_metrics.get("top5"),
        "val_loss": val_metrics.get("loss"),
        "val_top1": val_metrics.get("top1"),
        "val_top5": val_metrics.get("top5"),
    }
    if 'sex_loss' in train_metrics:
        for phase, metrics in [('train', train_metrics), ('val', val_metrics)]:
            for field in ('total_loss', 'sex_loss', 'sex_accuracy', 'sex_balanced_accuracy',
                          'sex_coverage', 'sex_known_samples', 'sex_unknown_samples'):
                key = phase + '_' + field
                headers.append(key)
                row[key] = metrics[field]
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def train_closed_set(config: dict[str, Any] | TrainingConfig) -> None:
    """Run the closed-set baseline training loop."""
    if isinstance(config, TrainingConfig):
        config = config.as_dict()
    data_cfg = config["data"]
    model_cfg = config["model"]
    trainer_cfg = config["trainer"]
    run_name = config.get("name", "macaque-face-id")
    sex_weight = sex_settings(config)

    _set_seed(trainer_cfg.get("seed"))

    train_loader = build_dataloader(
        name=data_cfg.get("dataset_name", "macaque_faces"),
        split="train",
        config=data_cfg,
    )
    val_loader = build_dataloader(
        name=data_cfg.get("dataset_name", "macaque_faces"),
        split="val",
        config=data_cfg,
    )

    class_names = list(getattr(train_loader.dataset, "classes", []))
    if class_names and len(class_names) != data_cfg.get("num_classes"):
        raise ValueError(f"num_classes={data_cfg.get('num_classes')} disagrees with {len(class_names)} dataset identities")
    if class_names and class_names != list(val_loader.dataset.classes):
        raise ValueError("Training and validation classifier label orders disagree")

    model = build_backbone(
        model_name=model_cfg.get("backbone", "resnet18"),
        embedding_dim=model_cfg.get("embedding_dim", 256),
        pretrained=model_cfg.get("pretrained", True),
    )
    head_type = model_cfg.get("head", "linear")
    head = build_classifier_head(
        head_type=head_type,
        embedding_dim=model_cfg.get("embedding_dim", 256),
        num_classes=data_cfg.get("num_classes", 1),
        margin=model_cfg.get("margin", 0.5),
        scale=model_cfg.get("scale", 30.0),
    )
    loss_name = trainer_cfg.get("loss", "cross_entropy")
    device = _prepare_device(trainer_cfg.get("device", "cuda"))
    sex_head = sex_targets = sex_label_info = None
    if sex_weight is not None:
        sex_targets, sex_label_info = sex_labels(class_names, data_cfg['identity_registry'])
        if any(n == 0 for n in sex_label_info['identity_counts'].values()):
            raise ValueError('Sex-head training requires known examples of both sexes.')
        sex_head = build_sex_head(model_cfg.get('embedding_dim', 256)).to(device)
        sex_targets = sex_targets.to(device)
        print(f'[Auxiliary sex] weight={sex_weight}; labels={sex_label_info}', flush=True)

    # Long-tail recognition loss: per-class weights from training-set frequencies.
    class_weight = None
    if loss_name in {"class_balanced", "weighted_ce", "cb"}:
        dataset = train_loader.dataset
        class_to_idx = getattr(dataset, "class_to_idx")
        counts_by_name = Counter(s["id"] for s in getattr(dataset, "samples"))
        counts = [counts_by_name.get(name, 0) for name, _ in
                  sorted(class_to_idx.items(), key=lambda kv: kv[1])]
        class_weight = class_balanced_weights(
            counts,
            scheme=trainer_cfg.get("cb_scheme", "effective_number"),
            beta=trainer_cfg.get("cb_beta", 0.999),
        ).to(device)
        print(
            f"[LTR loss] {loss_name} (scheme={trainer_cfg.get('cb_scheme', 'effective_number')}, "
            f"beta={trainer_cfg.get('cb_beta', 0.999)}) | "
            f"weight range [{class_weight.min():.3f}, {class_weight.max():.3f}] over {len(counts)} classes"
        )
    criterion = build_loss(loss_name, weight=class_weight)

    model.to(device)
    head.to(device)

    params = list(model.parameters()) + list(head.parameters())
    if sex_head is not None:
        params += list(sex_head.parameters())
    optimizer = optim.AdamW(
        params,
        lr=trainer_cfg.get("lr", 3e-4),
        weight_decay=trainer_cfg.get("weight_decay", 0.01),
    )
    max_epochs = trainer_cfg.get("max_epochs", 10)

    scheduler = None
    scheduler_name = trainer_cfg.get("scheduler", None)
    if scheduler_name == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs, eta_min=trainer_cfg.get("min_lr", 0.0),
        )
    elif scheduler_name == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=trainer_cfg.get("step_size", 10),
            gamma=trainer_cfg.get("gamma", 0.1),
        )

    use_amp = bool(trainer_cfg.get("amp", device.type == "cuda"))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    grad_clip = trainer_cfg.get("grad_clip", 1.0)

    checkpoint_dir = Path(trainer_cfg.get("checkpoint_dir", "artifacts"))
    best_path = checkpoint_dir / f"{run_name}_best.pt"
    last_path = checkpoint_dir / f"{run_name}_last.pt"
    metrics_csv = checkpoint_dir / f"{run_name}_metrics.csv"
    best_top1 = 0.0

    for epoch in range(1, max_epochs + 1):
        train_metrics = _run_phase(
            model=model,
            head=head,
            dataloader=train_loader,
            criterion=criterion,
            device=device,
            head_type=head_type,
            optimizer=optimizer,
            scaler=scaler,
            grad_clip=grad_clip,
            use_amp=use_amp,
            sex_head=sex_head, sex_targets=sex_targets, sex_weight=sex_weight or 0.0,
        )
        val_metrics = _run_phase(
            model=model,
            head=head,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            head_type=head_type,
            optimizer=None,
            scaler=None,
            grad_clip=None,
            use_amp=False,
            sex_head=sex_head, sex_targets=sex_targets, sex_weight=sex_weight or 0.0,
        )

        lr_current = optimizer.param_groups[0]["lr"]
        print(
            f"[Epoch {epoch}/{max_epochs}] "
            f"lr={lr_current:.6g} | "
            f"train_loss={train_metrics['loss']:.4f} top1={train_metrics['top1']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} top1={val_metrics['top1']:.4f}"
        )
        if sex_head is not None:
            display = lambda value: 'n/a' if value is None else f'{value:.4f}'
            print(f"  sex CE train={display(train_metrics['sex_loss'])} val={display(val_metrics['sex_loss'])} | "
                  f"sex balanced accuracy train={display(train_metrics['sex_balanced_accuracy'])} "
                  f"val={display(val_metrics['sex_balanced_accuracy'])} | "
                  f"joint loss train={train_metrics['total_loss']:.4f} val={val_metrics['total_loss']:.4f}", flush=True)

        if scheduler is not None:
            scheduler.step()

        _append_metrics_csv(metrics_csv, epoch, lr_current, train_metrics, val_metrics)

        # Save checkpoints
        if val_metrics["top1"] >= best_top1:
            best_top1 = val_metrics["top1"]
            _save_checkpoint(best_path, model, head, optimizer, epoch, best_top1, config, class_names,
                             sex_head, sex_weight, sex_label_info)
        _save_checkpoint(last_path, model, head, optimizer, epoch, best_top1, config, class_names,
                         sex_head, sex_weight, sex_label_info)

    print(f"Best val top-1: {best_top1:.4f}")
    print(f"Checkpoints saved to: {best_path} (best), {last_path} (last)")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train macaque face ID model.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_macaque_arcface_aug2.yaml",
        help="Path to YAML config.",
    )
    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()
    cfg = load_config(args.config)
    train_closed_set(cfg)


if __name__ == "__main__":
    main()
