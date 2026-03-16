#!/usr/bin/env python3
"""
LSA64 training + prototype evaluation (clean, consolidated).
- Per-class split: 10 test, 4 val, and 36 train (disjoint; no overlap)
- Default PyTorch collate (dataset returns (joints,bones,label,mask,video_id))
- AMP training (GradScaler + autocast)
- Cosine LR with warmup
- Per-class split histograms in logs
- Saves best backbone & head

Assumes:
  config['data'] = {
      'annotation_file': 'gcn/utils/LSA64_signer.json',
      'keypoint_dir':    'gcn/data/LSA_keypoints/',
      'bone_dir':        'gcn/data/LSA_keypoints_bonestream/',
      'num_classes': 64,
      'num_joints': 75,
      'num_bones': 77,
      'max_len': 256,
      'in_channels': 3,
  }

  dataset: data.wlasl_dataset.WLASLDataset
  model:   models.gcn_feature_extractor.GCNFeatureExtractor
"""
import argparse
import os
import logging
from datetime import datetime
from collections import defaultdict
import json
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from torch import amp

from data.wlasl_dataset import WLASLDataset
from models.gcn_feature_extractor import GCNFeatureExtractor

# -------------------- utils --------------------

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def setup_logger(config):
    log_dir = 'logs'
    os.makedirs(log_dir, exist_ok=True)
    experiment_name = config['training']['experiment_name']
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(log_dir, f"{experiment_name}_LSA64_Experiment_{timestamp}.log")
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(message)s',
                        handlers=[logging.FileHandler(log_filename), logging.StreamHandler()])
    return logging.getLogger()

def make_run_dir(cfg, stream: str, seed: int) -> Path:
    root = cfg.get('training', {}).get('output_root', 'runs')
    exp = cfg['training'].get('experiment_name', 'experiment')
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(root) / "LSA64" / f"{exp}_stream-{stream}_seed-{seed}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    # Save resolved config snapshot for reproducibility
    with open(run_dir / "config_snapshot.yml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return run_dir

def save_split_indices(run_dir: Path, train_subset: Subset, val_subset: Subset, test_subset: Subset) -> None:
    payload = {
        "train_indices": list(map(int, train_subset.indices)),
        "val_indices": list(map(int, val_subset.indices)),
        "test_indices": list(map(int, test_subset.indices)),
    }
    with open(run_dir / "split_indices.json", "w") as f:
        json.dump(payload, f, indent=2)

def save_metrics_json(run_dir: Path, metrics: dict) -> None:
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

def save_per_class_csv(run_dir: Path, per_class_acc: np.ndarray, per_class_total: np.ndarray) -> None:
    out = run_dir / "per_class_accuracy.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class_idx", "accuracy", "support"])
        for i, (a, n) in enumerate(zip(per_class_acc, per_class_total)):
            w.writerow([i, float(a), int(n)])

def save_confusion_matrix_png(run_dir: Path, conf: np.ndarray, title: str) -> None:
    fig = plt.figure(figsize=(10, 8))
    plt.imshow(conf, interpolation='nearest')
    plt.title(title)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(run_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)

def set_seed(seed=123):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

# exact 36/4/10 per-class (all disjoint)
def split_lsa64_exact(dataset, train_per_class=36, val_per_class=4, test_per_class=10, seed=123):
    rng = np.random.default_rng(seed)
    per_class = defaultdict(list)
    for idx, s in enumerate(dataset.samples):
        # dataset.samples assumed (joint_path, bone_path, label, video_id)
        label = s[2]
        per_class[label].append(idx)

    train_idx, val_idx, test_idx = [], [], []
    for y, idxs in per_class.items():
        idxs = np.array(sorted(idxs))
        need = test_per_class + val_per_class + train_per_class
        if len(idxs) < need:
            raise ValueError(f"class {y} has only {len(idxs)} samples; need >= {need}")

        test_sel = rng.choice(idxs, size=test_per_class, replace=False)
        remain = np.array([i for i in idxs if i not in set(test_sel)])

        val_sel = rng.choice(remain, size=val_per_class, replace=False)
        remain2 = np.array([i for i in remain if i not in set(val_sel)])

        train_sel = rng.choice(remain2, size=train_per_class, replace=False)
        train_final = train_sel.tolist()

        test_idx.extend(test_sel.tolist())
        val_idx.extend(val_sel.tolist())
        train_idx.extend(train_final)

    return Subset(dataset, sorted(train_idx)), Subset(dataset, sorted(val_idx)), Subset(dataset, sorted(test_idx))

def apply_stream_mask(xj: torch.Tensor, xb: torch.Tensor, stream: str):
    if stream == "joint":
        xb = torch.zeros_like(xb)
    elif stream == "bone":
        xj = torch.zeros_like(xj)
    return xj, xb

def vectorized_prototype_eval(model, train_loader, test_loader, device, metric="cosine", stream="joint_bone"):
    """
    Build class prototypes from train_loader, then evaluate on test_loader.
    Works with batches (joints,bones,label,mask,video_id).
    """
    model.eval()
    use_amp = amp_is_enabled(device, {'training': {}}) if isinstance(device, torch.device) else False
    with torch.no_grad():
        # build prototypes
        by_label_sum = {}
        by_label_cnt = {}
        for batch in tqdm(train_loader, desc="Building Prototypes", leave=False):
            xj, xb, y, mask, _ = batch
            xj, xb, y = xj.to(device), xb.to(device), y.to(device)
            mask = mask.to(device)
            xj, xb = apply_stream_mask(xj, xb, stream)
            with amp.autocast("cuda", enabled=use_amp):
                emb = model(xj, xb, src_key_padding_mask=mask)  # [B,D]
            for e, yi in zip(emb, y):
                yi = yi.item()
                if yi not in by_label_sum:
                    by_label_sum[yi] = e.detach().clone()
                    by_label_cnt[yi] = 1
                else:
                    by_label_sum[yi] += e.detach().clone()
                    by_label_cnt[yi] += 1

        labels_sorted = sorted(by_label_sum.keys())
        proto = torch.stack([by_label_sum[k] / by_label_cnt[k] for k in labels_sorted], dim=0).to(device)  # [C,D]

        # eval
        top1 = 0
        n = 0
        for batch in tqdm(test_loader, desc="Evaluating Test Set", leave=False):
            xj, xb, y, mask, _ = batch
            xj, xb, y = xj.to(device), xb.to(device), y.to(device)
            mask = mask.to(device)
            xj, xb = apply_stream_mask(xj, xb, stream)
            with amp.autocast("cuda", enabled=use_amp):
                q = model(xj, xb, src_key_padding_mask=mask)  # [B,D]
            if metric == "cosine":
                qn = torch.nn.functional.normalize(q, dim=1)
                pn = torch.nn.functional.normalize(proto, dim=1)
                dist = 1.0 - torch.matmul(qn, pn.t())  # cosine distance
            else:
                dist = torch.cdist(q, proto)  # euclidean
            pred = dist.argmin(dim=1)
            proto_labels = torch.tensor(labels_sorted, device=y.device)
            pred_labels = proto_labels[pred]
            top1 += (pred_labels == y).sum().item()
            n += y.size(0)

        return 100.0 * top1 / max(1, n)

# -------------------- training --------------------

def build_scheduler_with_warmup(optimizer, total_epochs, warmup_epochs=5):
    def lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / max(1, warmup_epochs)
        # cosine from 1.0 -> 0.0 over remaining epochs
        progress = (ep - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
        return 0.5 * (1.0 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def amp_is_enabled(device, cfg):
    return (device.type == "cuda") and cfg.get('training', {}).get('amp', True)

def train_feature_extractor(model, classifier, train_loader, val_loader, device, cfg, logger):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
    params = list(model.parameters()) + list(classifier.parameters())
    optimizer = optim.AdamW(params,
                            lr=cfg['training']['learning_rate'],
                            weight_decay=cfg['training']['weight_decay'])
    total_epochs = cfg['training']['epochs']
    warmup_epochs = cfg['training'].get('warmup_epochs', 5)
    scheduler = build_scheduler_with_warmup(optimizer, total_epochs, warmup_epochs)

    use_amp = amp_is_enabled(device, cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    patience = cfg['training'].get('patience', 10)
    best_val = -1.0
    bad = 0
    best = None

    for epoch in range(1, total_epochs + 1):
        model.train(); classifier.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{total_epochs}"):
            xj, xb, y, mask, _ = batch
            xj, xb, y = xj.to(device), xb.to(device), y.to(device)
            mask = mask.to(device)
            xj, xb = apply_stream_mask(xj, xb, cfg.get('data', {}).get('stream', 'joint_bone'))

            optimizer.zero_grad(set_to_none=True)
            with amp.autocast("cuda", enabled=use_amp):
                emb = model(xj, xb, src_key_padding_mask=mask)  # [B,D]
                logits = classifier(emb)                        # [B,C]
                loss = criterion(logits, y)
                if not torch.isfinite(loss):
                    bad = {
                        "loss_nan": torch.isnan(loss).item(),
                        "loss_inf": torch.isinf(loss).item(),
                        "logits_nan": torch.isnan(logits).any().item(),
                        "emb_nan": torch.isnan(emb).any().item(),
                    }
                    logging.error(f"Non-finite loss; skipping step. Stats={bad}")
                    continue
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()

        # quick validation
        model.eval(); classifier.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                xj, xb, y, mask, _ = batch
                xj, xb, y = xj.to(device), xb.to(device), y.to(device)
                mask = mask.to(device)
                xj, xb = apply_stream_mask(xj, xb, cfg.get('data', {}).get('stream', 'joint_bone'))
                with amp.autocast("cuda", enabled=use_amp):
                    logits = classifier(model(xj, xb, src_key_padding_mask=mask))
                pred = logits.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        val_acc = 100.0 * correct / max(1, total)
        logger.info(f"Epoch {epoch}: train_loss={running/max(1,len(train_loader)):.4f}  val_acc={val_acc:.2f}%  lr={optimizer.param_groups[0]['lr']:.6f}")
        scheduler.step()

        if val_acc > best_val:
            best_val = val_acc
            bad = 0
            best = {"model": model.state_dict(), "head": classifier.state_dict()}
        else:
            bad += 1
            if bad >= patience:
                logger.info("Early stopping.")
                break

    return best

# -------------------- main --------------------

def split_histogram(subset, name, full_dataset, logger):
    counts = defaultdict(int)
    for idx in subset.indices:
        _, _, y, _ = full_dataset.samples[idx]
        counts[y] += 1
    logger.info(f"{name} per-class counts (class_idx:count): " + ", ".join([f"{k}:{counts[k]}" for k in sorted(counts)]))

def _safe_video_id(sample):
    try:
        return str(sample[3])
    except Exception:
        return ""

def _safe_signer_id(sample):
    # Prefer explicit signer field at index 4 if present; else infer from video_id prefix.
    try:
        if len(sample) >= 5 and sample[4] is not None:
            return str(sample[4])
    except Exception:
        pass
    vid = _safe_video_id(sample)
    if not vid:
        return None
    for sep in ["_", "-", "/"]:
        if sep in vid:
            return vid.split(sep)[0]
    return None

def split_integrity_checks(full_dataset, train_subset, val_subset, test_subset, logger):
    def vids(idxs):
        return [_safe_video_id(full_dataset.samples[i]) for i in idxs]
    def signers(idxs):
        out = []
        for i in idxs:
            sid = _safe_signer_id(full_dataset.samples[i])
            if sid is not None:
                out.append(sid)
        return out

    train_vids = set(vids(train_subset.indices))
    val_vids = set(vids(val_subset.indices))
    test_vids = set(vids(test_subset.indices))

    dup_tv = train_vids.intersection(val_vids)
    dup_tt = train_vids.intersection(test_vids)
    dup_vt = val_vids.intersection(test_vids)
    if dup_tv or dup_tt or dup_vt:
        logger.warning(
            f"[SPLIT WARNING] Duplicate video_id overlap: train∩val={len(dup_tv)}, train∩test={len(dup_tt)}, val∩test={len(dup_vt)}"
        )
    else:
        logger.info("Split integrity: no overlapping video_id across train/val/test.")

    train_signers = set(signers(train_subset.indices))
    val_signers = set(signers(val_subset.indices))
    test_signers = set(signers(test_subset.indices))
    if train_signers or val_signers or test_signers:
        ov_train_test = train_signers.intersection(test_signers)
        ov_train_val = train_signers.intersection(val_signers)
        ov_val_test = val_signers.intersection(test_signers)
        logger.info(
            f"Signer-id availability: train={len(train_signers)} val={len(val_signers)} test={len(test_signers)}"
        )
        if ov_train_test or ov_train_val or ov_val_test:
            logger.warning(
                f"[SPLIT WARNING] Signer overlap (heuristic): train∩test={len(ov_train_test)}, train∩val={len(ov_train_val)}, val∩test={len(ov_val_test)}"
            )
        else:
            logger.info("Split integrity (heuristic): no signer overlap across splits.")
    else:
        logger.info("Signer-id not available; signer-overlap check skipped.")

def evaluate_head(model, classifier, loader, device, cfg, stream: str, num_classes: int, topk=(1, 5)):
    model.eval(); classifier.eval()
    use_amp = amp_is_enabled(device, cfg)
    kmax = max(topk)
    correct_at = {k: 0 for k in topk}
    total = 0
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    per_class_total = np.zeros((num_classes,), dtype=np.int64)
    per_class_correct = np.zeros((num_classes,), dtype=np.int64)

    with torch.no_grad():
        for batch in loader:
            xj, xb, y, mask, _ = batch
            xj, xb, y = xj.to(device), xb.to(device), y.to(device)
            mask = mask.to(device)
            xj, xb = apply_stream_mask(xj, xb, stream)

            with amp.autocast("cuda", enabled=use_amp):
                logits = classifier(model(xj, xb, src_key_padding_mask=mask))

            _, pred_topk = torch.topk(logits, k=kmax, dim=1)
            for k in topk:
                correct_at[k] += (pred_topk[:, :k] == y.unsqueeze(1)).any(dim=1).sum().item()
            pred1 = pred_topk[:, 0]

            y_cpu = y.detach().cpu().numpy()
            p_cpu = pred1.detach().cpu().numpy()
            for yt, yp in zip(y_cpu, p_cpu):
                conf[int(yt), int(yp)] += 1
                per_class_total[int(yt)] += 1
                if int(yt) == int(yp):
                    per_class_correct[int(yt)] += 1

            total += y.size(0)

    metrics = {f"top{k}": 100.0 * correct_at[k] / max(1, total) for k in topk}

    f1s = []
    for c in range(num_classes):
        tp = conf[c, c]
        fp = conf[:, c].sum() - tp
        fn = conf[c, :].sum() - tp
        denom = (2 * tp + fp + fn)
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        f1s.append(f1)
    metrics["macro_f1"] = float(np.mean(f1s))

    per_class_acc = np.divide(per_class_correct, np.maximum(1, per_class_total))
    return metrics, conf, per_class_acc, per_class_total

def main(args):
    config = load_config(args.config)
    seed = args.seed if args.seed is not None else config.get('training', {}).get('seed', 123)
    set_seed(seed)
    logger = setup_logger(config)
    stream = args.stream if args.stream is not None else config.get('data', {}).get('stream', 'joint_bone')
    config.setdefault('data', {})['stream'] = stream
    run_dir = make_run_dir(config, stream=stream, seed=seed)
    logger.info(f"Run dir: {run_dir}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("--- LSA64 Training with Prototype Evaluation ---")
    logger.info(f"Using device: {device}")

    # Load all LSA64 videos via 'train' (LSA64 JSON often puts all under one split)
    full_dataset = WLASLDataset(config, 'all')

    # exact splits: 36 train / 4 val / 10 test per class (all disjoint)
    train_dataset, val_dataset, test_dataset = split_lsa64_exact(
        full_dataset,
        train_per_class=36,
        val_per_class=4,
        test_per_class=10,
        seed=seed,
    )

    logger.info(f"Full: {len(full_dataset)} | Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")
    split_histogram(train_dataset, "TRAIN", full_dataset, logger)
    split_histogram(val_dataset,   "VAL",   full_dataset, logger)
    split_histogram(test_dataset,  "TEST",  full_dataset, logger)

    split_integrity_checks(full_dataset, train_dataset, val_dataset, test_dataset, logger)
    if config.get('training', {}).get('save_split_indices', True):
        save_split_indices(run_dir, train_dataset, val_dataset, test_dataset)

    # DataLoaders (default collate)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['evaluation']['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['evaluation']['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    # One-batch sanity (shapes & mask dtype)
    for batch in train_loader:
        xj, xb, y, mask, vid = batch
        assert xj.ndim == 4 and xj.shape[2] == config['data']['num_joints'] and xj.shape[-1] == config['data']['in_channels'], f"joints batch shape: {xj.shape}"
        assert xb.ndim == 4 and xb.shape[2] == config['data']['num_bones'] and xb.shape[-1] == config['data']['in_channels'], f"bones batch shape: {xb.shape}"
        assert mask.dtype == torch.bool, f"mask dtype: {mask.dtype}"
        break

    # quick mask padding ratio log
    pad_ratio = mask.float().mean().item()
    logger.info(f"First-batch pad ratio: {pad_ratio:.3f}")

    model = GCNFeatureExtractor(config).to(device)
    classifier = nn.Linear(config['model']['transformer']['hidden_dim'], config['data']['num_classes']).to(device)

    best = train_feature_extractor(model, classifier, train_loader, val_loader, device, config, logger)
    if best is not None:
        model.load_state_dict(best["model"])
        classifier.load_state_dict(best["head"])

    # Prototype evaluation on test set (cosine)
    proto_acc = vectorized_prototype_eval(model, train_loader, test_loader, device, metric="cosine", stream=stream)
    logger.info(f"Prototype Test Accuracy (cosine): {proto_acc:.2f}%")

    # Supervised head accuracy on test set
    topk = tuple(config.get('training', {}).get('topk', [1, 5]))
    head_metrics, conf, per_class_acc, per_class_total = evaluate_head(
        model,
        classifier,
        test_loader,
        device,
        config,
        stream=stream,
        num_classes=config['data']['num_classes'],
        topk=topk,
    )
    logger.info("Head Test Metrics: " + ", ".join([f"{k}={v:.2f}" for k, v in head_metrics.items()]))

    # Save checkpoints
    os.makedirs(config['training']['checkpoint_path'], exist_ok=True)
    base = os.path.join(config['training']['checkpoint_path'], config['training']['experiment_name'])
    torch.save(model.state_dict(), base + "_best_backbone.pth")
    torch.save(classifier.state_dict(), base + "_best_head.pth")
    # Save a transfer-ready bundle (backbone + config + class mapping)
    bundle = {
        'backbone_state_dict': model.state_dict(),
        'config': config,
        'class_to_idx': full_dataset.gloss_to_idx,
        'num_classes': config['data']['num_classes'],
        'notes': 'Backbone is GCN+Transformer feature extractor; use as init for WLASL fine-tuning.'
    }
    torch.save(bundle, base + "_transfer_bundle.pt")
    logger.info(f"Saved transfer bundle to: {base}_transfer_bundle.pt")
    logger.info(f"Saved checkpoints to: {base}_best_backbone.pth / {base}_best_head.pth")

    # Also save into the run directory
    torch.save(model.state_dict(), str(run_dir / "best_backbone.pth"))
    torch.save(classifier.state_dict(), str(run_dir / "best_head.pth"))
    torch.save(bundle, str(run_dir / "transfer_bundle.pt"))

    metrics_payload = {
        **head_metrics,
        "prototype_top1": float(proto_acc),
        "seed": int(seed),
        "stream": stream,
        "train_size": int(len(train_dataset)),
        "val_size": int(len(val_dataset)),
        "test_size": int(len(test_dataset)),
    }
    save_metrics_json(run_dir, metrics_payload)
    if config.get('training', {}).get('save_per_class_csv', True):
        save_per_class_csv(run_dir, per_class_acc, per_class_total)
    if config.get('training', {}).get('save_confusion_matrix', True):
        save_confusion_matrix_png(run_dir, conf, title=f"LSA64 Confusion Matrix ({stream})")
    logger.info(f"Saved run artifacts to: {run_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run LSA64 Training + Prototype Evaluation (consolidated).")
    parser.add_argument('--config', type=str, default='gcn/configs/lsa64.yml',
                        help='Path to the LSA64 configuration file.')
    parser.add_argument('--seed', type=int, default=None, help='Random seed (overrides config training.seed if set).')
    parser.add_argument('--stream', type=str, default=None, choices=['joint_bone', 'joint', 'bone'], help='Stream ablation mode.')
    args = parser.parse_args()
    main(args)
