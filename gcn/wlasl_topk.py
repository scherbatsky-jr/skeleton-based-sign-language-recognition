
# wlasl_topk.py
# -----------------------------------------------------------------------------
# WLASL fine-tuning (frozen / partial / full) with Top-1/3/5 evaluation.
# Parity with original tuning script + robust collate + early stopping,
# checkpointing, CSV logging, optional linear probe, and top-k metrics for
# both prototype and supervised-head evaluations.
# -----------------------------------------------------------------------------
import argparse, os, json, csv, yaml, logging, shutil

# Ensure matplotlib cache dir is writable on HPC / shared filesystems
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
try:
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
except Exception:
    pass
from datetime import datetime
from typing import Tuple, Dict, Any

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from tqdm import tqdm

from models.gcn_feature_extractor import GCNFeatureExtractor
from data.wlasl_dataset import WLASLDataset

# ---------- Prototype bank (EMA) & optional cosine head ----------

class PrototypeBank(torch.nn.Module):
    """
    Multi-prototype EMA bank.  Each class keeps K sub-prototypes (K>=1).
    Embeddings are assigned to the nearest sub-prototype within their class
    (online K-means), then that sub-prototype is EMA-updated.

    mu:   [C, K, D]  — running means (unnormalized internally, normalized on use)
    seen: [C, K]     — sample counts per sub-prototype
    """
    def __init__(self, num_classes: int, feat_dim: int, device: torch.device,
                 momentum: float = 0.1, num_sub_prototypes: int = 1):
        super().__init__()
        self.m = momentum
        self.K = num_sub_prototypes
        self.register_buffer("mu",   torch.zeros(num_classes, num_sub_prototypes, feat_dim, device=device))
        self.register_buffer("seen", torch.zeros(num_classes, num_sub_prototypes, dtype=torch.long, device=device))

    @torch.no_grad()
    def update(self, feats: torch.Tensor, y: torch.Tensor):
        """Assign each sample to its nearest sub-prototype within its class, then EMA-update."""
        f = torch.nn.functional.normalize(feats, dim=1)  # [B, D]
        C, K, D = self.mu.shape

        for cls in y.unique():
            c = int(cls.item())
            mask = (y == cls)
            f_cls = f[mask]  # [Nc, D]

            if self.seen[c].sum() == 0:
                # First time seeing this class: seed sub-prototypes
                # If we have >= K samples, pick K spread-out seeds; else replicate
                Nc = f_cls.shape[0]
                if Nc >= K:
                    # Farthest-point seeding for better initial spread
                    seeds = torch.zeros(K, D, device=f.device, dtype=f.dtype)
                    seeds[0] = f_cls[0]
                    for ki in range(1, K):
                        # distance to nearest existing seed
                        dists = 1.0 - f_cls @ seeds[:ki].t()  # [Nc, ki]
                        min_dists = dists.min(dim=1).values     # [Nc]
                        seeds[ki] = f_cls[min_dists.argmax()]
                    self.mu[c] = seeds
                else:
                    self.mu[c] = f_cls[0].unsqueeze(0).expand(K, -1).clone()
                self.seen[c] = 1
                continue

            # Assign each sample to its nearest sub-prototype (cosine similarity)
            mu_c = torch.nn.functional.normalize(self.mu[c], dim=1, eps=1e-6)  # [K, D]
            sim = f_cls @ mu_c.t()  # [Nc, K]
            assign = sim.argmax(dim=1)  # [Nc]

            for ki in range(K):
                ki_mask = (assign == ki)
                if ki_mask.sum() == 0:
                    continue
                f_ki = f_cls[ki_mask].mean(0)  # [D]
                self.mu[c, ki] = (1 - self.m) * self.mu[c, ki] + self.m * f_ki
                self.seen[c, ki] += int(ki_mask.sum())

    def cosine_logits(self, feats: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """Cosine similarity to all sub-prototypes, max-pooled over K per class. Returns [B, C]."""
        f = torch.nn.functional.normalize(feats, dim=1, eps=1e-6)         # [B, D]
        C, K, D = self.mu.shape
        p = torch.nn.functional.normalize(self.mu.view(C * K, D), dim=1, eps=1e-6)  # [C*K, D]
        sim_all = f @ p.t()                                                # [B, C*K]
        sim_all = sim_all.view(feats.shape[0], C, K)                       # [B, C, K]
        sim_max = sim_all.max(dim=2).values                                # [B, C]
        return sim_max / max(1e-6, temperature)

    def nearest_mu(self, feats: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """For each sample, return the nearest sub-prototype of its true class. Returns [B, D]."""
        f = torch.nn.functional.normalize(feats, dim=1, eps=1e-6)  # [B, D]
        mu_y = self.mu[y]  # [B, K, D]
        mu_y_n = torch.nn.functional.normalize(mu_y, dim=2, eps=1e-6)
        sim = torch.bmm(mu_y_n, f.unsqueeze(2)).squeeze(2)  # [B, K]
        best_k = sim.argmax(dim=1)  # [B]
        return mu_y[torch.arange(f.shape[0], device=f.device), best_k]  # [B, D]


class CosineHead(torch.nn.Module):
    """
    Optional classifier aligned with cosine prototypes: normalize features & weights.
    """
    def __init__(self, in_dim: int, num_classes: int, s: float = 16.0):
        super().__init__()
        self.W = torch.nn.Parameter(torch.empty(num_classes, in_dim))
        torch.nn.init.kaiming_uniform_(self.W, a=math.sqrt(5))
        self.s = s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.normalize(x, dim=1)
        w = torch.nn.functional.normalize(self.W, dim=1)
        return self.s * (x @ w.t())

# ======================= Utilities =======================
def init_weights(m):
    if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
        if m.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(m.bias, -bound, bound)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight); nn.init.zeros_(m.bias)


def set_seed(seed=123):
    import os, random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

def _seed_worker(worker_id):
    import random, numpy as np, torch
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def setup_logger(experiment_name: str, mode: str) -> logging.Logger:
    os.makedirs("logs", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join("logs", f"{experiment_name}_fine_tune_{mode}_{ts}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
    )
    logger = logging.getLogger()
    logger.info(f"Logging to {log_path}")
    return logger

# ---------- Thesis-ready run directory and artifact helpers ----------
def make_run_dir(cfg: Dict[str, Any], mode: str, seed: int, stream: str = "joint_bone") -> Path:
    root = cfg.get("training", {}).get("output_root", "runs")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp = cfg.get("training", {}).get("experiment_name", "experiment")
    run_dir = Path(root) / "wlasl_experiments" / f"{exp}_mode-{mode}_stream-{stream}_seed-{seed}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    # snapshot config
    with open(run_dir / "config_snapshot.yml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return run_dir

def save_metrics_json(run_dir: Path, payload: Dict[str, Any]) -> None:
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(payload, f, indent=2)

def save_per_class_csv(run_dir: Path, idx_to_gloss: Dict[int, str], per_class_n: np.ndarray, per_class_hit: np.ndarray) -> None:
    out = run_dir / "head_per_class.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class_idx","class_gloss","n","correct","acc_pct"])
        for i in range(len(per_class_n)):
            n = int(per_class_n[i]); c = int(per_class_hit[i])
            acc = (100.0 * c / n) if n > 0 else 0.0
            w.writerow([i, idx_to_gloss.get(i, str(i)), n, c, f"{acc:.2f}"])

def save_confusion_png(run_dir: Path, conf: np.ndarray, idx_to_gloss: Dict[int, str], title: str) -> None:
    fig = plt.figure(figsize=(10, 8))
    plt.imshow(conf, interpolation='nearest')
    plt.title(title)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(run_dir / "head_confusion_matrix.png", dpi=200)
    plt.close(fig)

def infer_num_classes(annotation_file: str) -> int:
    with open(annotation_file, "r") as f:
        data = json.load(f)
    return len(data)

def amp_is_enabled(device: torch.device, cfg: Dict[str, Any]) -> bool:
    if device.type != "cuda":
        return False
    return bool(cfg.get("training", {}).get("use_amp", True))


# =================== Robustness Evaluation Sweep ===================
import copy

def _deepcopy_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    # yaml.safe_load produces plain containers, but keep a defensive deep copy
    return copy.deepcopy(cfg)


def _set_corruption_cfg(cfg: Dict[str, Any], corruption: Dict[str, Any]) -> Dict[str, Any]:
    """Return a new cfg with data corruption settings applied.

    Expected corruption keys (all optional):
      - enable: bool
      - name: str (used for logging)
      - mode: str in {"noise","occlusion","noise_occlusion"}
      - noise_std: float (Gaussian noise std applied to x,y,conf)
      - noise_prob: float (per-joint probability)
      - occlusion_prob: float (per-joint probability to zero-out)
      - occlusion_mode: str in {"zero","drop"} (dataset decides exact behavior)
      - seed: int

    The dataset is responsible for implementing the corruption based on cfg["data"]["corruption"].
    """
    new_cfg = _deepcopy_cfg(cfg)
    new_cfg.setdefault("data", {})
    new_cfg["data"]["corruption"] = {
        # Keep both keys for forward/backward compatibility across dataset implementations
        "enable": bool(corruption.get("enable", True)),
        "enabled": bool(corruption.get("enable", True)),

        # Ensure robustness sweep corrupts TEST only (no val leakage)
        "apply_to": ["test"],
        "deterministic": True,
        "seed": int(corruption.get("seed", int(new_cfg.get("training", {}).get("seed", 123)))),

        # Sweep parameters (wlasl_topk schema)
        "name": str(corruption.get("name", "corruption")),
        "mode": str(corruption.get("mode", "noise")),
        "noise_std": float(corruption.get("noise_std", 0.0)),
        "noise_prob": float(corruption.get("noise_prob", 1.0)),
        "occlusion_prob": float(corruption.get("occlusion_prob", 0.0)),
        "occlusion_mode": str(corruption.get("occlusion_mode", "conf")),

        # Optional structured occlusion controls (dataset may ignore if unsupported)
        "occlusion_joints": corruption.get("occlusion_joints", None),
        "occlusion_temporal": corruption.get("occlusion_temporal", None),
        "occlusion_burst_frac": corruption.get("occlusion_burst_frac", None),
    }
    return new_cfg


def run_robustness_eval_sweep(model: nn.Module,
                              head: nn.Module,
                              device: torch.device,
                              logger: logging.Logger,
                              cfg: Dict[str, Any],
                              idx_to_gloss: Dict[int, str],
                              run_dir: Path,
                              exp_name: str,
                              mode: str) -> Dict[str, Any]:
    """Run a small robustness sweep over corruption settings.

    This function is non-invasive: it builds fresh DataLoaders for each corruption setting
    using a cfg copy. Training is not repeated.

    Config schema (all optional):
      evaluation:
        robustness:
          enabled: false
          settings:
            - {name: "noise_0p01", mode: "noise", noise_std: 0.01, noise_prob: 1.0}
            - {name: "occ_0p2", mode: "occlusion", occlusion_prob: 0.2, occlusion_mode: "zero"}

    Results are saved to run_dir/robustness_summary.json.
    """
    rob_cfg = cfg.get("evaluation", {}).get("robustness", {})
    if not bool(rob_cfg.get("enabled", False)):
        return {}

    settings = rob_cfg.get("settings", [])
    if not isinstance(settings, list) or len(settings) == 0:
        logger.warning("[Robustness] enabled=True but no settings provided; skipping.")
        return {}

    logger.info("Running robustness evaluation sweep (noise/occlusion) on test split...")

    out = {
        "protocol": {
            "split": "test",
            "notes": "Each condition re-builds the test DataLoader with cfg.data.corruption applied.",
        },
        "conditions": []
    }

    # Ensure eval mode
    model.eval(); head.eval()

    # For each condition, build fresh loaders with modified cfg
    for cond in settings:
        if not isinstance(cond, dict):
            continue
        name = str(cond.get("name", "condition"))
        cond_cfg = _set_corruption_cfg(cfg, cond)

        # Build loaders with the condition config
        train_loader_c, val_loader_c, test_loader_c, train_ds_c, val_ds_c, test_ds_c, idx_to_gloss_c = build_loaders(cond_cfg)
        # Prefer original idx_to_gloss when available
        idx_map = idx_to_gloss if idx_to_gloss else idx_to_gloss_c

        logger.info(f"[Robustness] Condition={name} | corruption={cond_cfg.get('data', {}).get('corruption', {})}")

        proto_metric = cond_cfg.get("evaluation", {}).get("prototype_metric", "cosine")
        save_prefix = f"{exp_name}_WLASL_{mode}_{name}"

        proto_topk = evaluate_proto_topk(
            model, train_loader_c, test_loader_c, device, logger, cond_cfg,
            idx_to_gloss=idx_map, save_json_prefix=save_prefix, metric=proto_metric
        )
        head_topk = evaluate_head_topk(
            model, head, test_loader_c, device, logger, cond_cfg,
            idx_to_gloss=idx_map, save_json_prefix=save_prefix
        )

        out["conditions"].append({
            "name": name,
            "corruption": cond_cfg.get("data", {}).get("corruption", {}),
            "prototype_topk": {k: float(v) for k, v in proto_topk.items() if not str(k).startswith("_")},
            "head_topk": {k: float(v) for k, v in head_topk.items() if not str(k).startswith("_")},
        })

    # Persist
    try:
        with open(run_dir / "robustness_summary.json", "w") as f:
            json.dump(out, f, indent=2)
        logger.info(f"Saved robustness sweep summary to: {run_dir / 'robustness_summary.json'}")
    except Exception as e:
        logger.warning(f"Could not save robustness sweep summary: {e}")

    return out


# ---------- Stream masking for ablations ----------

def apply_stream_mask(xj: torch.Tensor, xb: torch.Tensor, stream: str):
    """Mask inputs for stream ablations.

    stream:
      - 'joint_bone': use both streams (no masking)
      - 'joint':      zero out bones
      - 'bone':       zero out joints
    """
    stream = str(stream)
    if stream == "joint":
        xb = torch.zeros_like(xb)
    elif stream == "bone":
        xj = torch.zeros_like(xj)
    return xj, xb


# =================== Episodic Few-Shot Evaluation ===================

def _get_dataset_targets_fast(ds) -> np.ndarray:
    """Best-effort retrieval of labels without forcing full tensor loads.
    Falls back to calling __getitem__ if needed.
    """
    for attr in ["targets", "labels", "y"]:
        if hasattr(ds, attr):
            try:
                t = getattr(ds, attr)
                if isinstance(t, (list, tuple)):
                    return np.array(list(map(int, t)), dtype=np.int64)
                if isinstance(t, np.ndarray):
                    return t.astype(np.int64)
                if torch.is_tensor(t):
                    return t.detach().cpu().numpy().astype(np.int64)
            except Exception:
                pass

    # Try common internal annotation containers
    for attr in ["samples", "items", "data", "ann", "annotations"]:
        if hasattr(ds, attr):
            try:
                container = getattr(ds, attr)
                if isinstance(container, list) and len(container) > 0:
                    # try dict-like
                    if isinstance(container[0], dict):
                        for key in ["label", "y", "class", "class_id"]:
                            if key in container[0]:
                                return np.array([int(x.get(key)) for x in container], dtype=np.int64)
                    # try tuple-like (j,b,y,...)
                    if isinstance(container[0], (list, tuple)) and len(container[0]) >= 3:
                        return np.array([int(x[2]) for x in container], dtype=np.int64)
            except Exception:
                pass

    # Last resort (may be slower): call __getitem__ and take y
    ys = np.zeros(len(ds), dtype=np.int64)
    for i in range(len(ds)):
        try:
            item = ds[i]
            ys[i] = int(item[2])
        except Exception:
            ys[i] = -1
    return ys


def _build_class_index(ds, num_classes: int) -> Dict[int, np.ndarray]:
    y = _get_dataset_targets_fast(ds)
    out: Dict[int, list] = {c: [] for c in range(num_classes)}
    for i, yi in enumerate(y.tolist()):
        if 0 <= int(yi) < num_classes:
            out[int(yi)].append(i)
    return {c: np.array(v, dtype=np.int64) for c, v in out.items()}


def _embed_indices(model: nn.Module,
                   ds,
                   indices: np.ndarray,
                   device: torch.device,
                   cfg: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (embeddings[D], labels) for the provided dataset indices."""
    if indices.size == 0:
        return torch.empty((0, int(cfg["model"]["transformer"]["hidden_dim"])), device=device), torch.empty((0,), dtype=torch.long, device=device)

    subset = Subset(ds, indices.tolist())
    bs = int(cfg.get("evaluation", {}).get("batch_size", 32))
    loader = DataLoader(subset, batch_size=bs, shuffle=False, num_workers=4,
                        worker_init_fn=_seed_worker, collate_fn=wlasl_collate_safe)

    use_amp = amp_is_enabled(device, cfg)
    stream = str(cfg.get("data", {}).get("stream", "joint_bone"))

    embs = []
    ys = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            xj, xb, y, mask, _ = batch
            xj = _sanitize_feats(xj).to(device, non_blocking=True)
            xb = _sanitize_feats(xb).to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True).bool()
            xj, xb = apply_stream_mask(xj, xb, stream)
            with torch.amp.autocast('cuda', enabled=use_amp):
                e = model(xj, xb, src_key_padding_mask=mask)
            embs.append(e)
            ys.append(y)

    return torch.cat(embs, 0), torch.cat(ys, 0)


def episodic_fewshot_eval(model: nn.Module,
                          train_ds,
                          test_ds,
                          device: torch.device,
                          logger: logging.Logger,
                          cfg: Dict[str, Any],
                          shots_list=None,
                          episodes: int = None,
                          queries_per_class: int = None,
                          metric: str = None,
                          seed: int = 123) -> Dict[str, Any]:
    """True episodic few-shot evaluation.

    Protocol (fixed classes):
      - Support: sample K shots per class from TRAIN split
      - Query: sample Q per class from TEST split (or use all if fewer than Q)
      - Repeat for `episodes` episodes with different supports.

    Returns a dict keyed by shots, containing mean/std for top1/top3/top5.
    """
    num_classes = int(cfg["data"]["num_classes"])

    epi_cfg = cfg.get("evaluation", {}).get("episodic", {})
    if shots_list is None:
        shots_list = epi_cfg.get("shots_list", [1, 3, 5])
    if episodes is None:
        episodes = int(epi_cfg.get("episodes", 50))
    if queries_per_class is None:
        queries_per_class = int(epi_cfg.get("queries_per_class", 1))
    if metric is None:
        metric = str(epi_cfg.get("metric", cfg.get("evaluation", {}).get("prototype_metric", "cosine")))

    # Build per-class index pools
    train_idx = _build_class_index(train_ds, num_classes)
    test_idx = _build_class_index(test_ds, num_classes)

    # Check minimum availability
    min_train = min((len(v) for v in train_idx.values()), default=0)
    min_test = min((len(v) for v in test_idx.values()), default=0)
    logger.info(f"[Episodic] Train min per-class={min_train} | Test min per-class={min_test}")

    rng = np.random.default_rng(int(seed))

    def _topk_acc_from_scores(scores: torch.Tensor, y_true: torch.Tensor, ks=(1,3,5)) -> Dict[str, float]:
        maxk = max(ks)
        _, pred = scores.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(y_true.view(1, -1).expand_as(pred))
        out = {}
        for k in ks:
            out[f"top{k}"] = float(correct[:k].reshape(-1).float().sum().item())
        out["denom"] = float(y_true.size(0))
        return out

    results: Dict[str, Any] = {
        "protocol": {
            "support_split": "train",
            "query_split": "test",
            "episodes": int(episodes),
            "queries_per_class": int(queries_per_class),
            "metric": metric,
            "seed": int(seed),
            "shots_list": list(map(int, shots_list)),
        },
        "shots": {}
    }

    for K in list(map(int, shots_list)):
        if min_train < K:
            logger.warning(f"[Episodic] Skipping K={K}: some classes have < {K} train samples.")
            continue

        acc_ep = {"top1": [], "top3": [], "top5": []}

        for ep in range(1, int(episodes) + 1):
            support_indices = []
            query_indices = []

            for c in range(num_classes):
                tr_pool = train_idx[c]
                te_pool = test_idx[c]

                # Support: K from train
                s = rng.choice(tr_pool, size=K, replace=False)
                support_indices.append(s)

                # Query: Q from test (use all if fewer)
                if len(te_pool) == 0:
                    continue
                qn = min(int(queries_per_class), len(te_pool))
                q = rng.choice(te_pool, size=qn, replace=False)
                query_indices.append(q)

            support_indices = np.concatenate(support_indices, 0) if len(support_indices) else np.zeros((0,), dtype=np.int64)
            query_indices = np.concatenate(query_indices, 0) if len(query_indices) else np.zeros((0,), dtype=np.int64)

            # Embed support and build prototypes
            sup_emb, sup_y = _embed_indices(model, train_ds, support_indices, device, cfg)
            if sup_emb.numel() == 0:
                logger.warning("[Episodic] Empty support embeddings; skipping episode.")
                continue

            D = sup_emb.size(1)
            proto = torch.zeros((num_classes, D), device=device)
            cnt = torch.zeros((num_classes,), device=device)
            for e, yi in zip(sup_emb, sup_y):
                proto[int(yi.item())] += e
                cnt[int(yi.item())] += 1
            cnt = torch.clamp(cnt, min=1.0)
            proto = proto / cnt.unsqueeze(1)
            # Ensure consistent dtype for distance computations (AMP may yield fp16)
            proto = proto.float()

            # Embed queries
            qry_emb, qry_y = _embed_indices(model, test_ds, query_indices, device, cfg)
            if qry_emb.numel() == 0:
                logger.warning("[Episodic] Empty query embeddings; skipping episode.")
                continue
            # Ensure consistent dtype for distance computations (AMP may yield fp16)
            qry_emb = qry_emb.float()
            # Scores
            if metric == "cosine":
                qn = torch.nn.functional.normalize(qry_emb, dim=1)
                pn = torch.nn.functional.normalize(proto, dim=1)
                scores = qn @ pn.t()
            else:
                # negative distance so "topk" matches highest-score logic
                scores = -torch.cdist(qry_emb, proto)

            counts = _topk_acc_from_scores(scores, qry_y, ks=(1,3,5))
            denom = max(1.0, counts["denom"])
            acc_ep["top1"].append(100.0 * counts["top1"] / denom)
            acc_ep["top3"].append(100.0 * counts["top3"] / denom)
            acc_ep["top5"].append(100.0 * counts["top5"] / denom)

        def _mean_std(xs: list) -> Tuple[float, float]:
            if len(xs) == 0:
                return 0.0, 0.0
            arr = np.array(xs, dtype=np.float64)
            return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)

        m1, s1 = _mean_std(acc_ep["top1"])
        m3, s3 = _mean_std(acc_ep["top3"])
        m5, s5 = _mean_std(acc_ep["top5"])

        results["shots"][str(K)] = {
            "episodes_ran": int(len(acc_ep["top1"])),
            "top1_mean": m1,
            "top1_std": s1,
            "top3_mean": m3,
            "top3_std": s3,
            "top5_mean": m5,
            "top5_std": s5,
        }

        logger.info(
            f"[Episodic K={K}] top1={m1:.2f}±{s1:.2f}  top3={m3:.2f}±{s3:.2f}  top5={m5:.2f}±{s5:.2f}  (episodes={results['shots'][str(K)]['episodes_ran']})"
        )

    return results

# ======================= Collate =========================

def wlasl_collate_safe(batch):
    """
    Accepts elements of: (joints, bones, label, mask, video_id)
    Filters malformed samples; enforces 75 joints / 77 bones.
    Returns empty tensors to let DataLoader retry if a batch is unusable.
    """
    J, B, Y, M, V = [], [], [], [], []
    for item in batch:
        if len(item) < 3:
            continue
        j, b, y = item[0], item[1], item[2]
        m = item[3] if len(item) >= 4 and torch.is_tensor(item[3]) and item[3].dtype == torch.bool else None
        v = item[4] if len(item) >= 5 else None
        if j.ndim != 3 or b.ndim != 3:
            continue
        if j.size(1) != 75 or b.size(1) != 77:
            continue
        J.append(j); B.append(b); Y.append(y)
        if m is not None: M.append(m)
        if v is not None: V.append(v)
    if len(J) == 0:
        return (torch.empty(0), torch.empty(0), torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.bool), [])
    return (torch.stack(J, 0), torch.stack(B, 0), torch.stack(Y, 0),
            torch.stack(M, 0) if len(M) > 0 else torch.zeros((len(J), J[0].size(0)), dtype=torch.bool),
            V)

# ======================= Data ===========================

def build_loaders(cfg: Dict[str, Any]):
    # allow parity with earlier runs
    recompute = bool(cfg.get("data", {}).get("force_recompute_bones_after_aug", True))

    # Optional robustness corruptions (noise and occlusion) are carried in cfg["data"]["corruption"].
    # The dataset owns the implementation; the training loop stays unchanged.
    robustness_spec = cfg.get("data", {}).get("corruption", None)

    train_ds = WLASLDataset(
        cfg, split="train", assume_pre_norm=True,
        force_recompute_bones_after_aug=recompute,
        robustness=robustness_spec,
    )
    val_ds   = WLASLDataset(
        cfg, split="val", assume_pre_norm=True,
        force_recompute_bones_after_aug=False,
        robustness=robustness_spec,
    )
    test_ds  = WLASLDataset(
        cfg, split="test", assume_pre_norm=True,
        force_recompute_bones_after_aug=False,
        robustness=robustness_spec,
    )

    tr_bs = int(cfg["training"]["batch_size"])
    ev_bs = int(cfg["evaluation"]["batch_size"])

    seed = int(cfg.get("training", {}).get("seed", 123))
    g = torch.Generator(); g.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=tr_bs, shuffle=True,
                              num_workers=4, worker_init_fn=_seed_worker,
                              generator=g, collate_fn=wlasl_collate_safe)
    val_loader   = DataLoader(val_ds,   batch_size=ev_bs, shuffle=False,
                              num_workers=4, worker_init_fn=_seed_worker,
                              generator=g, collate_fn=wlasl_collate_safe)
    test_loader  = DataLoader(test_ds,  batch_size=ev_bs, shuffle=False,
                              num_workers=4, worker_init_fn=_seed_worker,
                              generator=g, collate_fn=wlasl_collate_safe)

    if hasattr(train_ds, "gloss_to_idx") and train_ds.gloss_to_idx:
        idx_to_gloss = {v: k for k, v in train_ds.gloss_to_idx.items()}
    else:
        idx_to_gloss = {}

    return (train_loader, val_loader, test_loader,
            train_ds, val_ds, test_ds, idx_to_gloss)


# ======================= Freezing =======================

def freeze_for_mode(model: nn.Module, mode: str, logger: logging.Logger, partial_layers: int = 1):
    """mode in {"frozen","partial","full"}."""
    # Freeze all by default
    for p in model.parameters():
        p.requires_grad = False

    if mode == "frozen":
        logger.info("Mode=frozen: backbone frozen; only head will train.")
        return

    if mode == "partial":
        unfrozen = []
        if hasattr(model, "transformer_encoder"):
            L = len(model.transformer_encoder.layers)
            start = max(0, L - partial_layers)
            for li in range(start, L):
                for _, p in model.transformer_encoder.layers[li].named_parameters():
                    p.requires_grad = True
                unfrozen.append(f"transformer_encoder.layers[{li}]")
        if hasattr(model, "embedding_head"):
            for p in model.embedding_head.parameters():
                p.requires_grad = True
            unfrozen.append("embedding_head")
        logger.info(f"Mode=partial: unfrozen -> {', '.join(unfrozen)}")
        return

    if mode == "full":
        for p in model.parameters():
            p.requires_grad = True
        logger.info("Mode=full: all backbone params trainable.")

# =================== Top-k helpers ======================

def _topk_from_logits(logits: torch.Tensor, targets: torch.Tensor, ks=(1,3,5)) -> Dict[str, float]:
    maxk = max(ks)
    _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()  # [maxk,B]
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    out = {f"top{k}": correct[:k].reshape(-1).float().sum().item() for k in ks}
    out["denom"] = targets.size(0)
    return out

def _acc_pct(counts: Dict[str, float], ks=(1,3,5)) -> Dict[str, float]:
    denom = max(1.0, float(counts.get("denom", 0.0)))
    return {f"top{k}": 100.0 * float(counts.get(f"top{k}", 0.0)) / denom for k in ks}

# =================== Train / Probe ======================

def run_linear_probe(model: nn.Module,
                     train_loader: DataLoader,
                     val_loader: DataLoader,
                     device: torch.device,
                     cfg: Dict[str, Any],
                     logger: logging.Logger) -> nn.Linear:
    in_dim = cfg["model"]["transformer"]["hidden_dim"]
    num_classes = cfg["data"]["num_classes"]
    head = nn.Linear(in_dim, num_classes).to(device)

    # freeze backbone
    for p in model.parameters():
        p.requires_grad = False

    opt = optim.AdamW(head.parameters(), lr=float(cfg["training"].get("probe_lr", 1e-3)),
                      weight_decay=float(cfg["training"].get("probe_wd", 0.01)))
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    epochs = int(cfg["training"].get("probe_epochs", 3))
    use_amp = amp_is_enabled(device, cfg)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    stream = str(cfg.get("data", {}).get("stream", "joint_bone"))

    logger.info(f"--- Linear Probe ({epochs} epochs) ---")
    for ep in range(1, epochs + 1):
        head.train(); run=0.0
        for batch in tqdm(train_loader, desc=f"Linear-Probe Epoch {ep}/{epochs}"):
            xj, xb, y, mask, _ = batch
            xj = _sanitize_feats(xj).to(device)
            xb = _sanitize_feats(xb).to(device)
            y = y.to(device)
            mask = mask.to(device)
            xj, xb = apply_stream_mask(xj, xb, stream)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                emb = model(xj, xb, src_key_padding_mask=mask)
                logits = head(emb)
                loss = crit(logits, y)

            # Skip bad batches rather than contaminating weights
            if not torch.isfinite(loss):
                logger.warning(f"[LinearProbe] Non-finite loss detected; skipping batch. loss={loss}")
                opt.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            run += float(loss.detach().item())

        # quick val
        head.eval(); corr=tot=0
        with torch.no_grad():
            for batch in val_loader:
                xj, xb, y, mask, _ = batch
                xj = _sanitize_feats(xj).to(device)
                xb = _sanitize_feats(xb).to(device)
                y = y.to(device)
                mask = mask.to(device)
                xj, xb = apply_stream_mask(xj, xb, stream)
                try:
                    logits = head(model(xj, xb, src_key_padding_mask=mask))
                except RuntimeError as e:
                    msg = str(e)
                    if "NaN/Inf detected" in msg or "nan" in msg.lower() or "inf" in msg.lower():
                        logger.warning(f"[Val] Skipping batch due to numerical issue: {e}")
                        continue
                    raise
                pred = logits.argmax(1)
                corr += (pred == y).sum().item(); tot += y.size(0)
        logger.info(f"Linear Probe Epoch {ep}: train_loss={run/len(train_loader):.4f} val_acc={100.0*corr/max(1,tot):.2f}%")
    return head

# =================== Fine-tuning ========================

def train_finetune(model: nn.Module,
                   head: nn.Module,
                   train_loader: DataLoader,
                   val_loader: DataLoader,
                   device: torch.device,
                   cfg: Dict[str, Any],
                   logger: logging.Logger,
                   mode: str,
                   proto_bank: "PrototypeBank") -> Dict[str, Any]:
    # Optim groups
    params = []
    backbone_params = [p for p in model.parameters() if p.requires_grad]
    if len(backbone_params) > 0:
        params.append({"params": backbone_params, "lr": float(cfg["training"].get("backbone_lr", 5e-5))})
    params.append({"params": head.parameters(), "lr": float(cfg["training"].get("head_lr", 1e-3))})

    opt = optim.AdamW(params, weight_decay=float(cfg["training"].get("weight_decay", 0.01)))
    sch = optim.lr_scheduler.StepLR(opt,
                                    step_size=int(cfg["training"].get("lr_scheduler_step", 10)),
                                    gamma=float(cfg["training"].get("lr_scheduler_gamma", 0.5)))
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    use_amp = amp_is_enabled(device, cfg)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    stream = str(cfg.get("data", {}).get("stream", "joint_bone"))
    epochs   = int(cfg["training"].get("fine_tune_epochs", 20))
    patience = int(cfg["training"].get("patience", 15))

    # NEW: proto-aware loss weights
    lambda_kd     = float(cfg["training"].get("lambda_proto_kd", 0.2))
    lambda_center = float(cfg["training"].get("lambda_center",   0.01))
    kd_temp       = float(cfg["training"].get("proto_kd_temperature", 1.0))

    no_proto_update = bool(cfg.get("training", {}).get("no_proto_update", False))

    best_val = -1.0
    bad = 0
    best = None

    logger.info(f"--- Fine-Tuning ({mode}) for {epochs} epochs (proto-aware) ---")
    logger.info(f"lambda_proto_kd={lambda_kd}  lambda_center={lambda_center}  kd_T={kd_temp}")

    for ep in range(1, epochs + 1):
        model.train(); head.train(); run=0.0
        for batch in tqdm(train_loader, desc=f"Fine-Tuning Epoch {ep}/{epochs}"):
            xj, xb, y, mask, _ = batch
            xj = _sanitize_feats(xj).to(device)
            xb = _sanitize_feats(xb).to(device)
            y = y.to(device)
            mask = mask.to(device)
            xj, xb = apply_stream_mask(xj, xb, stream)

            opt.zero_grad(set_to_none=True)
            try:
                with torch.amp.autocast('cuda', enabled=use_amp):
                    emb = model(xj, xb, src_key_padding_mask=mask)     # [B,D]
                    logits_head = head(emb)                            # [B,C]
                    loss_ce = crit(logits_head, y)
                    loss_kd = torch.tensor(0.0, device=device)
                    loss_center = torch.tensor(0.0, device=device)

                    if lambda_kd > 0.0:
                        # --- prototype distillation (KD) ---
                        with torch.no_grad():
                            logits_proto = proto_bank.cosine_logits(emb.detach(), temperature=kd_temp)  # [B,C]
                            logits_proto = torch.nan_to_num(logits_proto, nan=0.0, posinf=0.0, neginf=0.0)
                            p_proto = torch.nn.functional.softmax(logits_proto, dim=1)
                        log_p_head = torch.nn.functional.log_softmax(logits_head / kd_temp, dim=1)
                        loss_kd = torch.nn.functional.kl_div(log_p_head, p_proto, reduction="batchmean") * (kd_temp * kd_temp)

                    if lambda_center > 0.0:
                        # --- center pull (align emb to its nearest sub-prototype) ---
                        emb_n = torch.nn.functional.normalize(emb, dim=1, eps=1e-6)
                        mu_y = proto_bank.nearest_mu(emb.detach(), y)  # [B, D]
                        mu_y = torch.nn.functional.normalize(mu_y, dim=1, eps=1e-6)
                        loss_center = (1.0 - (emb_n * mu_y).sum(1)).mean()

                    loss = loss_ce + lambda_kd * loss_kd + lambda_center * loss_center
            except RuntimeError as e:
                # Occasionally, augmentation or upstream preprocessing can yield NaN/Inf.
                # Skip the batch rather than crashing the entire run.
                msg = str(e)
                if "NaN/Inf detected" in msg or "nan" in msg.lower() or "inf" in msg.lower():
                    logger.warning(f"[Train] Skipping batch due to numerical issue: {e}")
                    opt.zero_grad(set_to_none=True)
                    continue
                raise

            # Skip bad batches rather than contaminating weights
            if not torch.isfinite(loss):
                logger.warning(f"[Train] Non-finite loss detected; skipping batch. loss={loss}")
                opt.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            run += float(loss.detach().item())

            # update prototypes with the current batch (EMA in bank)
            with torch.no_grad():
                if not no_proto_update:
                    proto_bank.update(emb, y)

        # validation (head-only)
        model.eval(); head.eval(); corr=tot=0
        with torch.no_grad():
            for batch in val_loader:
                xj, xb, y, mask, _ = batch
                xj = _sanitize_feats(xj).to(device)
                xb = _sanitize_feats(xb).to(device)
                y = y.to(device)
                mask = mask.to(device)
                xj, xb = apply_stream_mask(xj, xb, stream)
                try:
                    logits = head(model(xj, xb, src_key_padding_mask=mask))
                except RuntimeError as e:
                    msg = str(e)
                    if "NaN/Inf detected" in msg or "nan" in msg.lower() or "inf" in msg.lower():
                        logger.warning(f"[Val] Skipping batch due to numerical issue: {e}")
                        continue
                    raise
                pred = logits.argmax(1)
                corr += (pred == y).sum().item(); tot += y.size(0)
        val_acc = 100.0 * corr / max(1, tot)
        sch.step()

        logger.info(f"Fine-Tuning Epoch {ep}: avg_loss={run/len(train_loader):.4f}  val_acc={val_acc:.2f}%")
        if val_acc > best_val:
            best_val = val_acc; bad = 0
            best = {"model": model.state_dict(), "head": head.state_dict(), "bank_mu": proto_bank.mu.detach().clone(), "bank_seen": proto_bank.seen.detach().clone()}
        else:
            bad += 1
            if bad >= patience:
                logger.info("Early stopping.")
                break

    # keep last bank state (for possible logging); weights restored below
    return best if best is not None else {"model": model.state_dict(), "head": head.state_dict(), "bank_mu": proto_bank.mu.detach().clone(), "bank_seen": proto_bank.seen.detach().clone()}


# =================== Evaluation =========================

def _sanitize_feats(x: torch.Tensor, clamp=1e4) -> torch.Tensor:
    x = x.float()
    x = torch.nan_to_num(x, nan=0.0, posinf=clamp, neginf=-clamp)
    return x.clamp_(-clamp, clamp)

def evaluate_head_topk(model: nn.Module,
                       head: nn.Module,
                       loader: DataLoader,
                       device: torch.device,
                       logger: logging.Logger,
                       cfg: Dict[str, Any],
                       idx_to_gloss: Dict[int, str],
                       save_json_prefix: str) -> Dict[str, float]:
    model.eval(); head.eval()
    use_amp = amp_is_enabled(device, cfg)
    stream = str(cfg.get("data", {}).get("stream", "joint_bone"))
    ks = (1,3,5)
    counts = {f"top{k}":0.0 for k in ks}; counts["denom"]=0.0

    num_classes = int(cfg["data"]["num_classes"])
    per_class_n   = np.zeros(num_classes, dtype=np.int64)
    per_class_hit = np.zeros(num_classes, dtype=np.int64)
    # confusion: rows=true, cols=pred
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    save_probs = bool(cfg.get("evaluation", {}).get("save_head_probs", False))
    save_conf  = bool(cfg.get("evaluation", {}).get("save_head_confusion", False))
    save_pcsv  = bool(cfg.get("evaluation", {}).get("save_head_per_class", False))

    predictions = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating Head (Top-k)"):
            xj, xb, y, mask, vids = batch
            xj, xb, y, mask = xj.to(device), xb.to(device), y.to(device), mask.to(device)
            xj, xb = apply_stream_mask(xj, xb, stream)
            with torch.amp.autocast('cuda', enabled=use_amp):
                emb = model(xj, xb, src_key_padding_mask=mask)
                logits = head(emb)

            # top-k metrics (overall)
            d = _topk_from_logits(logits, y)
            for k in ks: counts[f"top{k}"] += d[f"top{k}"]
            counts["denom"] += d["denom"]

            # per-class + confusion
            preds = logits.argmax(1)                  # [B]
            for yi, pi in zip(y.tolist(), preds.tolist()):
                if 0 <= yi < num_classes:
                    per_class_n[yi] += 1
                    if yi == pi: per_class_hit[yi] += 1
                    if 0 <= pi < num_classes:
                        confusion[yi, pi] += 1

            # per-sample logging (+ optional probs)
            top5 = logits.topk(5, dim=1, largest=True, sorted=True)
            top5_idx = top5.indices                    # [B,5]
            if save_probs:
                top5_prob = torch.softmax(logits, dim=1).gather(1, top5_idx)  # [B,5]
            for i in range(y.size(0)):
                true_idx = int(y[i].item())
                t5_idx = [int(x) for x in top5_idx[i].tolist()]
                rec = {
                    "video_id": vids[i] if i < len(vids) else "",
                    "true_idx": true_idx,
                    "true_gloss": idx_to_gloss.get(true_idx, str(true_idx)),
                    "pred_idx": t5_idx[0],
                    "pred_gloss": idx_to_gloss.get(t5_idx[0], str(t5_idx[0])),
                    "top5_idx": t5_idx,
                    "top5_gloss": [idx_to_gloss.get(t, str(t)) for t in t5_idx],
                }
                if save_probs:
                    rec["top5_probs"] = [float(p) for p in top5_prob[i].tolist()]
                predictions.append(rec)

    # summary metrics
    pct = _acc_pct(counts)
    # macro Top-1 over classes with at least 1 sample
    valid = per_class_n > 0
    macro_top1 = (100.0 * (per_class_hit[valid] / per_class_n[valid]).mean()) if valid.any() else 0.0
    pct["macro_top1"] = float(macro_top1)

    # save head predictions JSON
    os.makedirs("logs", exist_ok=True)
    head_json = f"{save_json_prefix}_head_predictions.json"
    with open(os.path.join("logs", head_json), "w") as f:
        json.dump(predictions, f, indent=2)
    logger.info(f"[Head] Top-1={pct['top1']:.2f}%  Top-3={pct['top3']:.2f}%  Top-5={pct['top5']:.2f}%  Macro Top-1={pct['macro_top1']:.2f}%")
    logger.info(f"Saved head predictions JSON to logs/{head_json}")

    # optional: confusion matrix CSV
    if save_conf:
        import csv as _csv
        cm_path = os.path.join("logs", f"{save_json_prefix}_head_confusion.csv")
        with open(cm_path, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["true\\pred"] + [idx_to_gloss.get(i, str(i)) for i in range(num_classes)])
            for i in range(num_classes):
                row = [idx_to_gloss.get(i, str(i))] + confusion[i].tolist()
                w.writerow(row)
        logger.info(f"Saved head confusion matrix to {cm_path}")

    # optional: per-class CSV
    if save_pcsv:
        pc_path = os.path.join("logs", f"{save_json_prefix}_head_per_class.csv")
        with open(pc_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["class_idx","class_gloss","n","correct","acc_pct"])
            for i in range(num_classes):
                n = int(per_class_n[i]); c = int(per_class_hit[i])
                acc = (100.0 * c / n) if n > 0 else 0.0
                w.writerow([i, idx_to_gloss.get(i, str(i)), n, c, f"{acc:.2f}"])
        logger.info(f"Saved head per-class metrics to {pc_path}")

    return {
        **pct,
        "_per_class_n": per_class_n,
        "_per_class_hit": per_class_hit,
        "_confusion": confusion,
    }


def evaluate_proto_topk(model: nn.Module,
                        train_loader: DataLoader,
                        test_loader: DataLoader,
                        device: torch.device,
                        logger: logging.Logger,
                        cfg: Dict[str, Any],
                        idx_to_gloss: Dict[int, str],
                        save_json_prefix: str,
                        metric: str = "cosine") -> Dict[str, float]:
    model.eval()
    use_amp = amp_is_enabled(device, cfg)
    with torch.no_grad():
        ev_bs = int(cfg["evaluation"]["batch_size"])
        g = torch.Generator(); g.manual_seed(int(cfg.get("training", {}).get("seed", 123)))
        train_proto_ds = WLASLDataset(cfg, split="train",
                                    assume_pre_norm=True,
                                    force_recompute_bones_after_aug=False)
        train_proto_loader = DataLoader(train_proto_ds, batch_size=ev_bs, shuffle=False,
                                        num_workers=4, worker_init_fn=_seed_worker,
                                        generator=g, collate_fn=wlasl_collate_safe)
        # build multi-prototypes (K sub-prototypes per class via mini-batch K-means)
        K_sub = int(cfg.get("training", {}).get("num_sub_prototypes", 1))
        stream = str(cfg.get("data", {}).get("stream", "joint_bone"))

        # Pass 1: collect all embeddings per class
        class_embs = {}  # {class_idx: list of [D] tensors}
        for batch in tqdm(train_proto_loader, desc="Building Prototypes"):
            xj, xb, y, mask, _ = batch
            xj   = _sanitize_feats(xj).to(device, non_blocking=True)
            xb   = _sanitize_feats(xb).to(device, non_blocking=True)
            y    = y.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True).bool()
            xj, xb = apply_stream_mask(xj, xb, stream)
            try:
                with torch.amp.autocast('cuda', enabled=False):
                    emb = model(xj, xb, src_key_padding_mask=mask)
            except Exception as e:
                logger.warning(f"[Proto] Skipping batch due to error: {e}")
                continue
            for e_i, yi in zip(emb, y):
                yi = yi.item()
                if yi not in class_embs:
                    class_embs[yi] = []
                class_embs[yi].append(e_i.detach())

        labels_sorted = sorted(class_embs.keys())
        if len(labels_sorted) == 0:
            logger.error("No prototypes built (empty train set).")
            return {"top1":0.0, "top3":0.0, "top5":0.0}

        # Pass 2: K-means within each class to get K sub-prototypes
        C = len(labels_sorted)
        D = class_embs[labels_sorted[0]][0].shape[0]
        proto = torch.zeros(C, K_sub, D, device=device)  # [C, K, D]
        for ci, cls in enumerate(labels_sorted):
            embs = torch.stack(class_embs[cls], 0)  # [Nc, D]
            embs = nn.functional.normalize(embs, dim=1, eps=1e-6)
            Nc = embs.shape[0]
            if Nc <= K_sub:
                # Fewer samples than K: replicate the mean
                proto[ci] = embs.mean(0).unsqueeze(0).expand(K_sub, -1)
                continue
            # Farthest-point seeding
            centers = torch.zeros(K_sub, D, device=device)
            centers[0] = embs[0]
            for ki in range(1, K_sub):
                dists = 1.0 - embs @ centers[:ki].t()  # [Nc, ki]
                min_dists = dists.min(dim=1).values
                centers[ki] = embs[min_dists.argmax()]
            # 5 iterations of K-means refinement
            for _ in range(5):
                sim = embs @ nn.functional.normalize(centers, dim=1, eps=1e-6).t()  # [Nc, K]
                assign = sim.argmax(dim=1)
                for ki in range(K_sub):
                    ki_mask = (assign == ki)
                    if ki_mask.sum() > 0:
                        centers[ki] = embs[ki_mask].mean(0)
            proto[ci] = centers
        proto_labels = torch.tensor(labels_sorted, device=device)
        logger.info(f"Built {C} class prototypes with K={K_sub} sub-prototypes each.")

        counts = {"top1":0.0, "top3":0.0, "top5":0.0, "denom":0.0}
        predictions = []
        # Flatten for similarity: [C*K, D]
        proto_flat = nn.functional.normalize(proto.view(C * K_sub, D), dim=1, eps=1e-6)
        for batch in tqdm(test_loader, desc="Testing with Prototypes (Top-k)"):
            xj, xb, y, mask, vids = batch
            xj   = _sanitize_feats(xj).to(device, non_blocking=True)
            xb   = _sanitize_feats(xb).to(device, non_blocking=True)
            y    = y.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True).bool()
            xj, xb = apply_stream_mask(xj, xb, stream)

            with torch.amp.autocast('cuda', enabled=False):
                q = model(xj, xb, src_key_padding_mask=mask)

            if metric == "cosine":
                qn = nn.functional.normalize(q, dim=1, eps=1e-6)  # [B, D]
                sim_all = qn @ proto_flat.t()                      # [B, C*K]
                sim = sim_all.view(q.shape[0], C, K_sub).max(dim=2).values  # [B, C] max over K
                ranks = sim.argsort(1, descending=True)
            else:
                # For euclidean: min distance over K sub-prototypes
                proto_flat_unnorm = proto.view(C * K_sub, D)
                dist_all = torch.cdist(q, proto_flat_unnorm)        # [B, C*K]
                dist = dist_all.view(q.shape[0], C, K_sub).min(dim=2).values  # [B, C]
                ranks = dist.argsort(1, descending=False)
            ranked_labels = proto_labels[ranks]  # [B,C]
            # top-k metrics
            for k in (1,3,5):
                topk = ranked_labels[:, :k]
                match = (topk == y.unsqueeze(1)).any(1).float().sum().item()
                counts[f"top{k}"] += match
            counts["denom"] += y.size(0)
            # per-sample prediction logging
            top5_lbls = ranked_labels[:, :5]  # [B,5]
            for i in range(y.size(0)):
                true_idx = int(y[i].item())
                top5_list = [int(x.item()) for x in top5_lbls[i]]
                predictions.append({
                    "video_id": vids[i] if i < len(vids) else "",
                    "true_idx": true_idx,
                    "true_gloss": idx_to_gloss.get(true_idx, str(true_idx)),
                    "pred_idx": top5_list[0],
                    "pred_gloss": idx_to_gloss.get(top5_list[0], str(top5_list[0])),
                    "top5_idx": top5_list,
                    "top5_gloss": [idx_to_gloss.get(t, str(t)) for t in top5_list]
                })
    # save JSON
    os.makedirs("logs", exist_ok=True)
    proto_json = f"{save_json_prefix}_proto_predictions.json"
    with open(os.path.join("logs", proto_json), "w") as f:
        json.dump(predictions, f, indent=2)
    pct = _acc_pct(counts)
    logger.info(f"[Prototypes-{metric}] Top-1={pct['top1']:.2f}%  Top-3={pct['top3']:.2f}%  Top-5={pct['top5']:.2f}%")
    logger.info(f"Saved prototype predictions JSON to logs/{proto_json}")
    return pct

# =================== Results logging ====================


def save_run_row(csv_path: str, row: Dict[str, Any]):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


# ---------------- Transfer bundle save helper -----------------
def save_transfer_bundle(bundle_path: str,
                         cfg: Dict[str, Any],
                         backbone: nn.Module,
                         head: nn.Module,
                         class_to_idx: Dict[str, int],
                         extra: Dict[str, Any] = None):
    """
    Save a single portable bundle for downstream inference / live demo.

    IMPORTANT (PyTorch 2.6+): torch.load defaults weights_only=True. To keep this bundle
    compatible with safe loading, we store only Python primitives and torch tensors.
    """
    # Ensure cfg is plain Python types (yaml.safe_load already is)
    cfg_plain = cfg

    bundle = {
        "config": cfg_plain,
        "backbone_state_dict": backbone.state_dict(),
        "head_state_dict": head.state_dict(),
        "class_to_idx": class_to_idx if class_to_idx is not None else {},
        "num_classes": int(cfg_plain["data"]["num_classes"]),
        "num_joints": int(cfg_plain["data"]["num_joints"]),
        "num_bones": int(cfg_plain["data"]["num_bones"]),
        "in_channels": int(cfg_plain["data"]["in_channels"]),
        "max_len": int(cfg_plain["data"]["max_len"]),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    if extra:
        # only include extra if JSON-serializable primitives
        bundle["extra"] = extra

    os.makedirs(os.path.dirname(bundle_path), exist_ok=True)
    torch.save(bundle, bundle_path)

# =================== Main ===============================

def main(args):
    cfg = load_config(args.config)
    seed = int(args.seed) if args.seed is not None else int(cfg.get("training", {}).get("seed", 123))
    set_seed(seed)

    ann = cfg["data"]["annotation_file"]
    if "num_classes" not in cfg["data"] or not cfg["data"]["num_classes"]:
        cfg["data"]["num_classes"] = infer_num_classes(ann)

    mode = args.mode.lower() # frozen | partial | full
    partial_layers = int(args.partial_layers)

    # Apply CLI overrides for ablations and thesis experiments BEFORE run dir snapshot
    if args.from_scratch:
        cfg.setdefault("training", {})["from_scratch"] = True
    if args.lsa_ckpt is not None:
        cfg.setdefault("training", {})["lsa64_backbone_ckpt"] = args.lsa_ckpt
    if args.lambda_kd is not None:
        cfg.setdefault("training", {})["lambda_proto_kd"] = float(args.lambda_kd)
    if args.lambda_center is not None:
        cfg.setdefault("training", {})["lambda_center"] = float(args.lambda_center)
    if args.proto_bank_momentum is not None:
        cfg.setdefault("training", {})["proto_bank_momentum"] = float(args.proto_bank_momentum)
    if getattr(args, "num_sub_prototypes", None) is not None:
        cfg.setdefault("training", {})["num_sub_prototypes"] = int(args.num_sub_prototypes)
    if args.no_proto_update:
        cfg.setdefault("training", {})["no_proto_update"] = True
    if getattr(args, "stream", None) is not None:
        cfg.setdefault("data", {})["stream"] = str(args.stream)
    # ensure seed in cfg for loaders
    cfg.setdefault("training", {})["seed"] = int(seed)

    # CLI/config experiment name
    exp_name = cfg["training"]["experiment_name"]
    logger = setup_logger(exp_name, mode)

    # Create run directory and snapshot config
    stream_for_dir = str(cfg.get("data", {}).get("stream", "joint_bone"))
    run_dir = make_run_dir(cfg, mode=mode, seed=seed, stream=stream_for_dir)
    logger.info(f"Run dir: {run_dir}")
    logger.info(f"Annotation: {ann}")
    logger.info(f"Classes (inferred): {cfg['data']['num_classes']}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # (CLI overrides block removed; handled above)

    # Data
    train_loader, val_loader, test_loader, train_ds, val_ds, test_ds, idx_to_gloss = build_loaders(cfg)

    # Model + head
    model = GCNFeatureExtractor(cfg).to(device)

    hidden_dim  = int(cfg["model"]["transformer"]["hidden_dim"])
    num_classes = int(cfg["data"]["num_classes"])
    use_cosine_head = bool(cfg["training"].get("cosine_head", False))
    if use_cosine_head:
        head = CosineHead(hidden_dim, num_classes, s=float(cfg["training"].get("cosine_head_scale", 16.0))).to(device)
        logger.info("Using CosineHead (normalized classifier).")
    else:
        head = nn.Linear(hidden_dim, num_classes).to(device)

    # Load LSA64 backbone unless from_scratch is requested
    from_scratch = bool(cfg["training"].get("from_scratch", False))
    lsa_ckpt = cfg["training"].get("lsa64_backbone_ckpt", cfg["training"].get("lsa64_checkpoint", ""))
    if from_scratch:
        logger.info("From-scratch training: initializing backbone and head weights.")
        # simple sane init
        def _init(m):
            if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if getattr(m, "bias", None) is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
                    bound = 1 / math.sqrt(max(1,fan_in))
                    nn.init.uniform_(m.bias, -bound, bound)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
        model.apply(_init); head.apply(_init)
    else:
        if not os.path.exists(lsa_ckpt):
            raise FileNotFoundError(f"Pretrained LSA64 backbone not found: {lsa_ckpt}")
        sd = torch.load(lsa_ckpt, map_location=device)
        model.load_state_dict(sd, strict=True)
        logger.info(f"Loaded pretrained backbone from: {lsa_ckpt}")

    # Prototype bank (EMA) used during training
    proto_bank = PrototypeBank(num_classes=num_classes,
                               feat_dim=hidden_dim,
                               device=device,
                               momentum=float(cfg["training"].get("proto_bank_momentum", 0.1)),
                               num_sub_prototypes=int(cfg["training"].get("num_sub_prototypes", 1)))

    # Optional quick linear probe
    if args.linear_probe:
        _ = run_linear_probe(model, train_loader, val_loader, device, cfg, logger)

    # Freezing policy
    freeze_for_mode(model, mode, logger, partial_layers=partial_layers)

    # Eval-only path: load a saved transfer bundle and skip training.
    if args.eval_only:
        bundle_path = cfg.get("evaluation", {}).get("bundle_path", "")
        if not bundle_path or not os.path.exists(bundle_path):
            raise FileNotFoundError(
                f"--eval_only requires evaluation.bundle_path in config pointing to a valid transfer bundle .pt. Got: {bundle_path}"
            )
        bundle = torch.load(bundle_path, map_location=device)
        model.load_state_dict(bundle["backbone_state_dict"], strict=True)
        head.load_state_dict(bundle["head_state_dict"], strict=True)
        logger.info(f"Loaded eval bundle from: {bundle_path}")
        # run standard eval below (no training)

    # Train with validation + early stopping (prototype-aware)
    if not args.eval_only:
        best = train_finetune(model, head, train_loader, val_loader, device, cfg, logger, mode, proto_bank)
        model.load_state_dict(best["model"]); head.load_state_dict(best["head"])

    # Evaluate Top-k
    proto_metric = cfg["evaluation"].get("prototype_metric", "cosine")
    save_prefix = f"{exp_name}_WLASL_{mode}"
    proto_topk = evaluate_proto_topk(model, train_loader, test_loader, device, logger, cfg,
                                     idx_to_gloss=idx_to_gloss, save_json_prefix=save_prefix, metric=proto_metric)
    head_topk  = evaluate_head_topk(model, head, test_loader, device, logger, cfg,
                                    idx_to_gloss=idx_to_gloss, save_json_prefix=save_prefix)
    
    # Optional robustness evaluation sweep (noise/occlusion) on TEST only (no retraining)
    robustness_summary = run_robustness_eval_sweep(
        model=model,
        head=head,
        device=device,
        logger=logger,
        cfg=cfg,
        idx_to_gloss=idx_to_gloss,
        run_dir=run_dir,
        exp_name=exp_name,
        mode=mode,
    )

    # Persist robustness outputs even if the rest of the metrics saving logic is unchanged
    if robustness_summary:
        try:
            with open(run_dir / "robustness_summary.json", "w") as f:
                json.dump(robustness_summary, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save robustness_summary.json: {e}")

    # Save checkpoints
    ckpt_dir = cfg["training"].get("checkpoint_path", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    base = f"{exp_name}_WLASL_{mode}"
    torch.save(model.state_dict(), os.path.join(ckpt_dir, f"{base}_backbone.pth"))
    torch.save(head.state_dict(),  os.path.join(ckpt_dir, f"{base}_head.pth"))
    logger.info(f"Saved checkpoints to: {ckpt_dir}/{base}_backbone.pth and _head.pth")

    # Save portable transfer bundle for inference/live demo
    # Prefer dataset mapping if available; otherwise fall back to numeric labels.
    if hasattr(train_ds, "gloss_to_idx") and train_ds.gloss_to_idx:
        class_to_idx = dict(train_ds.gloss_to_idx)
    else:
        class_to_idx = {str(i): i for i in range(num_classes)}

    bundle_path = os.path.join(ckpt_dir, f"{base}_transfer_bundle.pt")
    save_transfer_bundle(
        bundle_path=bundle_path,
        cfg=cfg,
        backbone=model,
        head=head,
        class_to_idx=class_to_idx,
        extra={
            "experiment_name": exp_name,
            "mode": mode,
            "partial_layers": partial_layers,
            "annotation_file": ann,
        }
    )
    logger.info(f"Saved transfer bundle to: {bundle_path}")

    # CSV row for tables
    results_csv = cfg.get("results_csv", "results/wlasl_runs.csv")
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment": exp_name,
        "mode": mode,
        "partial_layers": partial_layers,
        "backbone_lr": cfg["training"].get("backbone_lr", 5e-5),
        "head_lr": cfg["training"].get("head_lr", 1e-3),
        "weight_decay": cfg["training"].get("weight_decay", 0.01),
        "epochs": cfg["training"].get("fine_tune_epochs", 20),
        "proto_top1": f"{proto_topk['top1']:.2f}",
        "proto_top3": f"{proto_topk['top3']:.2f}",
        "proto_top5": f"{proto_topk['top5']:.2f}",
        "head_top1":  f"{head_topk['top1']:.2f}",
        "head_top3":  f"{head_topk['top3']:.2f}",
        "head_top5":  f"{head_topk['top5']:.2f}",
    }
    save_run_row(results_csv, row)
    logger.info(f"Appended results row to {results_csv}")

    # Small JSON summary (optional)
    os.makedirs("logs", exist_ok=True)
    summary_path = os.path.join("logs", f"{exp_name}_WLASL_{mode}_topk_summary.json")
    def _json_safe_metrics(d: Dict[str, Any]) -> Dict[str, Any]:
        out = {}
        for k, v in d.items():
            if str(k).startswith("_"):
                continue
            if isinstance(v, (np.floating, np.integer)):
                out[k] = v.item()
            elif torch.is_tensor(v):
                out[k] = v.detach().cpu().item() if v.numel() == 1 else None
            else:
                out[k] = float(v) if isinstance(v, (int, float)) else v
        # remove any None placeholders
        return {k: v for k, v in out.items() if v is not None}

    with open(summary_path, "w") as f:
        json.dump(
            {
                "prototype_topk": _json_safe_metrics(proto_topk),
                "head_topk": _json_safe_metrics(head_topk),
            },
            f,
            indent=2,
        )
    logger.info(f"Saved Top-k summary to: {summary_path}")

    # Save thesis-ready artifacts
    metrics_payload = {
        "experiment": exp_name,
        "mode": mode,
        "seed": int(seed),
        "from_scratch": bool(cfg["training"].get("from_scratch", False)),
        "lsa64_backbone_ckpt": cfg["training"].get("lsa64_backbone_ckpt", cfg["training"].get("lsa64_checkpoint", "")),
        "lambda_proto_kd": float(cfg["training"].get("lambda_proto_kd", 0.2)),
        "lambda_center": float(cfg["training"].get("lambda_center", 0.01)),
        "proto_bank_momentum": float(cfg["training"].get("proto_bank_momentum", 0.1)),
        "num_sub_prototypes": int(cfg["training"].get("num_sub_prototypes", 1)),
        "no_proto_update": bool(cfg["training"].get("no_proto_update", False)),
        "proto_metric": str(proto_metric),
        "prototype_topk": {k: float(v) for k, v in proto_topk.items()},
        "head_topk": {k: float(v) for k, v in head_topk.items() if not k.startswith("_")},
    }
    save_metrics_json(run_dir, metrics_payload)

    # Confusion + per-class (head)
    conf = head_topk.get("_confusion", None)
    per_n = head_topk.get("_per_class_n", None)
    per_hit = head_topk.get("_per_class_hit", None)
    if isinstance(conf, np.ndarray):
        save_confusion_png(run_dir, conf, idx_to_gloss, title=f"WLASL Head Confusion ({exp_name}, {mode})")
    if isinstance(per_n, np.ndarray) and isinstance(per_hit, np.ndarray):
        save_per_class_csv(run_dir, idx_to_gloss, per_n, per_hit)

    # Copy checkpoints and bundle into run dir
    try:
        shutil.copy2(os.path.join(ckpt_dir, f"{base}_backbone.pth"), run_dir / f"{base}_backbone.pth")
        shutil.copy2(os.path.join(ckpt_dir, f"{base}_head.pth"), run_dir / f"{base}_head.pth")
        shutil.copy2(bundle_path, run_dir / Path(bundle_path).name)
    except Exception as e:
        logger.warning(f"Could not copy checkpoints into run_dir: {e}")

    # Copy logs artifacts to run_dir
    try:
        shutil.copy2(summary_path, run_dir / Path(summary_path).name)
        shutil.copy2(os.path.join("logs", f"{save_prefix}_head_predictions.json"), run_dir / f"{save_prefix}_head_predictions.json")
        shutil.copy2(os.path.join("logs", f"{save_prefix}_proto_predictions.json"), run_dir / f"{save_prefix}_proto_predictions.json")
    except Exception as e:
        logger.warning(f"Could not copy log artifacts into run_dir: {e}")


    # ---------------- Episodic few-shot evaluation (optional) ----------------
    run_epi = bool(args.episodic_eval) or bool(cfg.get("evaluation", {}).get("run_episodic", False))
    if run_epi:
        epi_cfg = cfg.get("evaluation", {}).get("episodic", {})
        epi_seed = int(epi_cfg.get("seed", seed))
        shots_list = epi_cfg.get("shots_list", [1, 3, 5])
        episodes = int(epi_cfg.get("episodes", 50))
        qpc = int(epi_cfg.get("queries_per_class", 1))
        metric = str(epi_cfg.get("metric", cfg.get("evaluation", {}).get("prototype_metric", "cosine")))

        logger.info("Running episodic few-shot evaluation (support=train, query=test)...")
        epi_res = episodic_fewshot_eval(
            model=model,
            train_ds=train_ds,
            test_ds=test_ds,
            device=device,
            logger=logger,
            cfg=cfg,
            shots_list=shots_list,
            episodes=episodes,
            queries_per_class=qpc,
            metric=metric,
            seed=epi_seed,
        )

        # Save episodic results into run_dir
        with open(run_dir / "episodic_metrics.json", "w") as f:
            json.dump(epi_res, f, indent=2)
        logger.info(f"Saved episodic few-shot metrics to: {run_dir / 'episodic_metrics.json'}")

        # Also merge a summary into the main metrics.json payload (non-destructive)
        try:
            metrics_path = run_dir / "metrics.json"
            if metrics_path.exists():
                with open(metrics_path, "r") as f:
                    base_metrics = json.load(f)
            else:
                base_metrics = {}
            base_metrics["episodic_fewshot"] = epi_res
            with open(metrics_path, "w") as f:
                json.dump(base_metrics, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not merge episodic metrics into metrics.json: {e}")


if __name__ == "__main__":
    p = argparse.ArgumentParser("WLASL Fine-Tuning (frozen / partial / full) with Top-k eval")
    p.add_argument("--config", type=str, default="gcn/configs/wlasl.yml")
    p.add_argument("--mode", type=str, choices=["frozen","partial","full"], default="full")
    p.add_argument("--partial_layers", type=int, default=1,
                   help="How many final transformer layers to unfreeze in partial mode")
    p.add_argument("--linear_probe", action="store_true",
                   help="Run a quick linear probe before fine-tuning")
    
    # Thesis/ablation CLI overrides
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--from_scratch", action="store_true", help="Override config: train from scratch (do not load LSA64 backbone).")
    p.add_argument("--lsa_ckpt", type=str, default=None, help="Override config: path to pretrained LSA64 backbone .pth")
    p.add_argument("--lambda_kd", type=float, default=None, help="Override config: lambda_proto_kd (set 0 to disable KD).")
    p.add_argument("--lambda_center", type=float, default=None, help="Override config: lambda_center (set 0 to disable center-pull).")
    p.add_argument("--proto_bank_momentum", type=float, default=None, help="Override config: proto_bank_momentum. Set 0 to freeze prototypes; set 1 for no-EMA (batch means only).")
    p.add_argument("--num_sub_prototypes", type=int, default=3, help="Override config: num_sub_prototypes (K). Number of sub-prototypes per class. Default 1 (original behavior). Set 2-3 for multi-variant classes.")
    p.add_argument("--no_proto_update", action="store_true", help="Disable prototype bank updates during training (ablation / CE-only).")
    p.add_argument("--stream", type=str, default=None, choices=["joint_bone", "joint", "bone"],
                   help="Override config: data.stream for single-stream ablations.")
    p.add_argument("--episodic_eval", action="store_true", help="Run true episodic few-shot eval (support=train, query=test) after training.")
    p.add_argument("--eval_only", action="store_true", help="Skip training and only run evaluation using the checkpoint specified in config (evaluation.bundle_path).")
    args = p.parse_args()
    main(args)
