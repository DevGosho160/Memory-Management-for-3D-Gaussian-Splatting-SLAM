"""Offline FT-Transformer Training, SHAP/Integrated-Gradients Analysis, and 2-Layer MLP Distillation.

Workflow:
  1. Loads logged SLAM heuristic snapshots along with memory/trajectory state context
     (`memory_fullness`, `map_size_norm`, `trajectory_progress`).
  2. Trains an FT-Transformer (Feature Tokenizer + Transformer encoder over feature tokens)
     to model non-linear interactions between per-Gaussian pruning heuristics and SLAM state.
  3. Runs Integrated Gradients and Interventional SHAP attribution analysis on held-out
     validation snapshots, including regime breakdowns across trajectory progress and memory fullness.
  4. Distills the trained FT-Transformer into a lightweight 2-layer MLP (`DistilledPruningMLP`)
     and saves a self-contained model checkpoint for fast, low-VRAM live SLAM execution.
"""

import glob
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .surrogate_trainer import (
    DEFAULT_UNIFORM_WEIGHTS,
    HEURISTIC_DISPLAY_NAMES,
    HEURISTIC_NAMES,
    _collect_snapshot_files,
    _transform_snapshot_target,
    coefficients_to_deployment_weights,
    evaluate_predictions,
    fit_ridge_cv,
    split_by_group,
    standardize_features,
    _safe_spearman,
)


CONTEXT_FEATURE_NAMES: List[str] = [
    "memory_fullness",
    "map_size_norm",
    "trajectory_progress",
]

ALL_TRANSFORMER_FEATURES: List[str] = list(HEURISTIC_NAMES) + list(CONTEXT_FEATURE_NAMES)

FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    **HEURISTIC_DISPLAY_NAMES,
    "memory_fullness": "Memory Fullness Ratio",
    "map_size_norm": "Map Size Scale (log N)",
    "trajectory_progress": "Trajectory Progress",
}


def compute_context_feature_vector(
    memory_fullness: float = 0.5,
    num_gaussians: int = 50000,
    frame_idx: int = 0,
) -> np.ndarray:
    """Builds the deterministic 3D SLAM context vector in bounded [0.0, 1.5] range."""
    mf = float(np.clip(float(memory_fullness), 0.0, 1.5))
    ms = float(np.clip(math.log1p(max(0, int(num_gaussians))) / math.log1p(250_000.0), 0.0, 1.5))
    tp = float(np.clip(math.log1p(max(0, int(frame_idx))) / math.log1p(3000.0), 0.0, 1.5))
    return np.array([mf, ms, tp], dtype=np.float32)


def _infer_collection_vram_limits(snapshot_source: Union[str, Sequence[str]]) -> Dict[str, float]:
    """Reads per-segment worker vram_limit_gb from sibling collection_summary.json files if present."""
    limits: Dict[str, float] = {}
    sources = list(snapshot_source) if isinstance(snapshot_source, (list, tuple)) else [snapshot_source]
    candidate_dirs = set()
    for src in sources:
        abs_src = os.path.abspath(src)
        if os.path.isfile(abs_src):
            abs_src = os.path.dirname(abs_src)
        candidate_dirs.add(abs_src)
        candidate_dirs.add(os.path.dirname(abs_src))

    for d in candidate_dirs:
        csum = os.path.join(d, "collection_summary.json")
        if os.path.isfile(csum):
            try:
                with open(csum, "r", encoding="utf-8") as f:
                    rows = json.load(f)
                if isinstance(rows, list):
                    for row in rows:
                        seg = row.get("segment_name")
                        lim = row.get("vram_limit_gb")
                        if seg and lim is not None:
                            limits[str(seg)] = float(lim)
            except Exception:
                pass
    return limits


@dataclass
class ContextualSnapshotDataset:
    """Snapshot dataset packing 7 heuristic scores + 3 memory/trajectory state features."""

    X: np.ndarray
    y: np.ndarray
    y_raw: np.ndarray
    groups: np.ndarray
    heuristic_names: List[str]
    feature_names: List[str]
    snapshot_metadata: List[Dict[str, Any]]
    target_transform: str


def load_contextual_snapshots(
    snapshot_source: Union[str, Sequence[str]],
    max_samples_per_snapshot: Optional[int] = 8000,
    target_transform: str = "log1p",
    default_vram_limit_gb: float = 8.0,
    seed: int = 42,
    min_opacity_filter: float = 0.0,
) -> ContextualSnapshotDataset:
    """Loads surrogate snapshots and augments each Gaussian row with SLAM state context."""
    files = _collect_snapshot_files(snapshot_source)
    if not files:
        raise FileNotFoundError(f"No surrogate snapshot files found under: {snapshot_source}")

    inferred_limits = _infer_collection_vram_limits(snapshot_source)
    rng = np.random.default_rng(seed)

    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    y_raw_list: List[np.ndarray] = []
    group_list: List[np.ndarray] = []
    metas: List[Dict[str, Any]] = []
    heur_names = list(HEURISTIC_NAMES)

    for gid, fpath in enumerate(files):
        payload = torch.load(fpath, map_location="cpu")
        X_heur = payload["scores"].numpy().astype(np.float64)
        y_snap_raw = payload["taylor_importance"].numpy().astype(np.float64).reshape(-1)
        if "heuristic_names" in payload and len(payload["heuristic_names"]) == X_heur.shape[1]:
            heur_names = list(payload["heuristic_names"])

        n_orig = min(X_heur.shape[0], y_snap_raw.shape[0])
        if n_orig == 0:
            continue
        X_heur = X_heur[:n_orig]
        y_snap_raw = y_snap_raw[:n_orig]
        if float(min_opacity_filter) > 0.0 and "opacity" in heur_names:
            op_idx = heur_names.index("opacity")
            keep = X_heur[:, op_idx] >= float(min_opacity_filter)
            X_heur = X_heur[keep]
            y_snap_raw = y_snap_raw[keep]
        n = len(y_snap_raw)
        if n == 0:
            continue
        y_snap = _transform_snapshot_target(y_snap_raw, mode=target_transform)

        if max_samples_per_snapshot is not None and n > int(max_samples_per_snapshot):
            k = int(max_samples_per_snapshot)
            idx = rng.choice(n, size=k, replace=False)
            X_heur = X_heur[idx]
            y_snap = y_snap[idx]
            y_snap_raw = y_snap_raw[idx]

        meta = dict(payload.get("metadata", {}))
        seg_name = str(meta.get("segment_name", ""))
        vram_mb = float(meta.get("vram_allocated_mb", 0.0))
        num_gaussians = int(meta.get("num_gaussians", n))
        frame_idx = int(meta.get("frame_idx", 0))

        if "memory_fullness" in meta and meta["memory_fullness"] is not None:
            mem_fullness = float(meta["memory_fullness"])
        else:
            lim_gb = meta.get("vram_limit_gb")
            if lim_gb is None:
                lim_gb = inferred_limits.get(seg_name, default_vram_limit_gb)
            lim_mb = max(float(lim_gb) * 1024.0, 1.0)
            mem_fullness = vram_mb / lim_mb

        ctx_vec = compute_context_feature_vector(
            memory_fullness=mem_fullness,
            num_gaussians=num_gaussians,
            frame_idx=frame_idx,
        )
        ctx_mat = np.broadcast_to(ctx_vec.astype(np.float64), (len(y_snap), len(CONTEXT_FEATURE_NAMES))).copy()
        X_full = np.hstack([X_heur, ctx_mat])

        meta["snapshot_file"] = fpath
        meta["group_id"] = gid
        meta["num_samples_used"] = int(len(y_snap))
        meta["num_gaussians_total"] = int(n_orig)
        meta["num_gaussians_after_opacity_filter"] = int(n)
        meta["min_opacity_filter"] = float(min_opacity_filter)
        meta["memory_fullness"] = round(float(ctx_vec[0]), 6)
        meta["map_size_norm"] = round(float(ctx_vec[1]), 6)
        meta["trajectory_progress"] = round(float(ctx_vec[2]), 6)

        X_list.append(X_full)
        y_list.append(y_snap)
        y_raw_list.append(y_snap_raw)
        group_list.append(np.full(len(y_snap), gid, dtype=np.int64))
        metas.append(meta)

    if not X_list:
        raise ValueError(f"Loaded 0 valid samples from snapshot files: {files}")

    return ContextualSnapshotDataset(
        X=np.vstack(X_list),
        y=np.concatenate(y_list),
        y_raw=np.concatenate(y_raw_list),
        groups=np.concatenate(group_list),
        heuristic_names=heur_names,
        feature_names=list(heur_names) + list(CONTEXT_FEATURE_NAMES),
        snapshot_metadata=metas,
        target_transform=target_transform,
    )


# ---------------------------------------------------------------------------
# FT-Transformer Model & Distilled 2-Layer MLP Architecture
# ---------------------------------------------------------------------------

class FeatureTokenizer(nn.Module):
    """Per-feature linear tokenizer: token_j = x_j * W_j + b_j in R^{d_token}."""

    def __init__(self, num_features: int, d_token: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_features, d_token))
        self.bias = nn.Parameter(torch.empty(num_features, d_token))
        bound = 1.0 / math.sqrt(max(d_token, 1))
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, d) -> (B, d, d_token)
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class FTTransformerPruner(nn.Module):
    """FT-Transformer scoring non-linear interactions across pruning heuristics & SLAM state."""

    def __init__(
        self,
        num_features: int = len(ALL_TRANSFORMER_FEATURES),
        d_token: int = 48,
        n_heads: int = 4,
        n_layers: int = 2,
        ffn_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_features = int(num_features)
        self.d_token = int(d_token)
        self.tokenizer = FeatureTokenizer(self.num_features, self.d_token)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.d_token))
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_token,
            nhead=int(n_heads),
            dim_feedforward=int(ffn_dim),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=int(n_layers))
        self.head_norm = nn.LayerNorm(self.d_token)
        self.head = nn.Sequential(
            nn.Linear(self.d_token, self.d_token),
            nn.GELU(),
            nn.Linear(self.d_token, 1),
        )

    def forward(self, x_std: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x_std)
        cls = self.cls_token.expand(x_std.shape[0], -1, -1)
        seq = torch.cat([cls, tokens], dim=1)
        encoded = self.encoder(seq)
        cls_out = self.head_norm(encoded[:, 0, :])
        return self.head(cls_out).squeeze(-1)


class DistilledPruningMLP(nn.Module):
    """Lightweight 2-layer MLP distilled from FT-Transformer for live vectorized SLAM pruning."""

    def __init__(
        self,
        feature_names: Sequence[str] = ALL_TRANSFORMER_FEATURES,
        hidden_dim: int = 64,
        feat_mean: Optional[np.ndarray] = None,
        feat_std: Optional[np.ndarray] = None,
        z_clip: float = 4.5,
    ):
        super().__init__()
        self.feature_names = list(feature_names)
        in_dim = len(self.feature_names)
        self.hidden_dim = int(hidden_dim)
        self.z_clip = float(z_clip)

        mean_t = (
            torch.as_tensor(feat_mean, dtype=torch.float32)
            if feat_mean is not None
            else torch.zeros(in_dim, dtype=torch.float32)
        )
        std_t = (
            torch.as_tensor(feat_std, dtype=torch.float32)
            if feat_std is not None
            else torch.ones(in_dim, dtype=torch.float32)
        )
        safe_std = torch.where(std_t > 1e-10, std_t, torch.ones_like(std_t))
        const_mask = (std_t <= 1e-10).to(torch.float32)

        self.register_buffer("feat_mean", mean_t)
        self.register_buffer("feat_std", safe_std)
        self.register_buffer("active_mask", 1.0 - const_mask)

        # Two hidden layers (Layer 1 + Layer 2) followed by scalar importance projection
        self.net = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def normalize_inputs(self, x_raw: torch.Tensor) -> torch.Tensor:
        z = (x_raw - self.feat_mean) / self.feat_std
        z = z * self.active_mask
        if self.z_clip > 0:
            z = torch.clamp(z, -self.z_clip, self.z_clip)
        return z

    def forward_standardized(self, x_std: torch.Tensor) -> torch.Tensor:
        if self.z_clip > 0:
            x_std = torch.clamp(x_std, -self.z_clip, self.z_clip)
        return self.net(x_std).squeeze(-1)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        return self.forward_standardized(self.normalize_inputs(x_raw))

    @torch.no_grad()
    def predict_scores(
        self,
        scores_dict: Dict[str, torch.Tensor],
        context_features: Optional[Dict[str, float]] = None,
        chunk_size: int = 65536,
    ) -> torch.Tensor:
        """Scores all Gaussians safely in chunks for negligible VRAM overhead in live SLAM."""
        first_t = next(iter(scores_dict.values()))
        n = int(first_t.shape[0])
        device = first_t.device
        if n == 0:
            return torch.zeros(0, dtype=torch.float32, device=device)

        ctx = context_features or {}
        cols: List[torch.Tensor] = []
        for name in self.feature_names:
            if name in scores_dict and scores_dict[name] is not None:
                cols.append(scores_dict[name].detach().to(device=device, dtype=torch.float32).reshape(-1))
            elif name == "gaussian_size" and "bit_size" in scores_dict:
                cols.append(scores_dict["bit_size"].detach().to(device=device, dtype=torch.float32).reshape(-1))
            elif name in ctx:
                val = float(ctx[name])
                cols.append(torch.full((n,), val, dtype=torch.float32, device=device))
            else:
                cols.append(torch.full((n,), float(self.feat_mean[len(cols)].item()), dtype=torch.float32, device=device))

        x_raw = torch.stack(cols, dim=1)
        if next(self.parameters()).device != device:
            self.to(device)
        was_training = self.training
        self.eval()

        out = torch.empty(n, dtype=torch.float32, device=device)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            out[start:end] = self.forward(x_raw[start:end])

        if was_training:
            self.train()
        return out


def save_distilled_mlp(
    model: DistilledPruningMLP,
    output_path: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Saves self-contained DistilledPruningMLP checkpoint (.pt)."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    payload = {
        "model_type": "distilled_2layer_mlp",
        "feature_names": list(model.feature_names),
        "hidden_dim": int(model.hidden_dim),
        "z_clip": float(model.z_clip),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metadata": metadata or {},
    }
    torch.save(payload, output_path)
    return output_path


def load_distilled_mlp(
    model_path: str,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[DistilledPruningMLP, Dict[str, Any]]:
    """Loads a saved DistilledPruningMLP checkpoint."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Distilled MLP model file not found: {model_path}")
    payload = torch.load(model_path, map_location="cpu")
    # Loading frozen weights must not advance the SLAM process's CPU RNG.
    with torch.random.fork_rng(devices=[]):
        model = DistilledPruningMLP(
            feature_names=payload["feature_names"],
            hidden_dim=int(payload.get("hidden_dim", 64)),
            z_clip=float(payload.get("z_clip", 4.5)),
        )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    if device is not None:
        model.to(device)
    return model, dict(payload.get("metadata", {}))


# ---------------------------------------------------------------------------
# Optimization & Knowledge Distillation Helpers
# ---------------------------------------------------------------------------

def _within_group_pairwise_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    groups: torch.Tensor,
    num_pairs: int = 2048,
) -> torch.Tensor:
    """Differentiable pairwise margin-ranking loss encouraging within-snapshot top-k ordering."""
    b = pred.shape[0]
    if b < 4:
        return pred.new_tensor(0.0)
    idx_i = torch.randint(0, b, (num_pairs,), device=pred.device)
    idx_j = torch.randint(0, b, (num_pairs,), device=pred.device)
    same_group = (groups[idx_i] == groups[idx_j])
    diff = target[idx_i] - target[idx_j]
    valid = same_group & (diff.abs() > 0.02)
    if not torch.any(valid):
        # Cross-snapshot fallback when mini-batch holds mostly distinct groups
        valid = diff.abs() > 0.02
    if not torch.any(valid):
        return pred.new_tensor(0.0)

    dp = pred[idx_i[valid]] - pred[idx_j[valid]]
    dt = diff[valid]
    sign = torch.sign(dt)
    # Smooth logistic pairwise ranking loss weighted by true rank gap
    return torch.mean(F.softplus(-sign * dp * 6.0) * dt.abs().clamp(max=1.0))


@torch.no_grad()
def _batched_predict(
    model: nn.Module,
    X_std: np.ndarray,
    device: torch.device,
    batch_size: int = 16384,
    use_mlp_std: bool = False,
) -> np.ndarray:
    was_training = model.training
    model.eval()
    n = X_std.shape[0]
    preds = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = torch.from_numpy(X_std[start:end]).to(device=device, dtype=torch.float32)
        yb = model.forward_standardized(xb) if use_mlp_std else model(xb)
        preds[start:end] = yb.detach().cpu().numpy().astype(np.float64)
    if was_training:
        model.train()
    return preds


def train_ft_transformer(
    X_tr_std: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_va_std: np.ndarray,
    y_va: np.ndarray,
    g_va: np.ndarray,
    epochs: int = 10,
    batch_size: int = 4096,
    lr: float = 1.5e-3,
    d_token: int = 48,
    n_heads: int = 4,
    n_layers: int = 2,
    ffn_dim: int = 128,
    dropout: float = 0.10,
    rank_loss_weight: float = 0.25,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Tuple[FTTransformerPruner, Dict[str, Any]]:
    """Trains FT-Transformer on standardized snapshot features + targets."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = FTTransformerPruner(
        num_features=X_tr_std.shape[1],
        d_token=d_token,
        n_heads=n_heads,
        n_layers=n_layers,
        ffn_dim=ffn_dim,
        dropout=dropout,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    x_tr_t = torch.from_numpy(X_tr_std.astype(np.float32))
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32))
    g_tr_t = torch.from_numpy(g_tr.astype(np.int64))
    n_train = len(y_tr)
    eff_batch = min(int(batch_size), max(64, n_train // 16))

    best_score = -float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: List[Dict[str, float]] = []

    for ep in range(1, int(epochs) + 1):
        model.train()
        perm = torch.randperm(n_train)
        ep_loss = 0.0
        n_steps = 0

        for start in range(0, n_train, eff_batch):
            idx = perm[start : start + eff_batch]
            if len(idx) < 8:
                continue
            xb = x_tr_t[idx].to(dev, non_blocking=False)
            yb = y_tr_t[idx].to(dev, non_blocking=False)
            gb = g_tr_t[idx].to(dev, non_blocking=False)

            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            reg_loss = F.smooth_l1_loss(pred, yb, beta=0.05)
            rank_loss = _within_group_pairwise_loss(pred, yb, gb)
            loss = reg_loss + rank_loss_weight * rank_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            ep_loss += float(loss.item())
            n_steps += 1

        scheduler.step()

        va_pred = _batched_predict(model, X_va_std, device=dev)
        va_metrics = evaluate_predictions(y_va, va_pred, groups=g_va)
        score_key = va_metrics["spearman_rho"] + 0.25 * va_metrics["r2"]
        history.append({
            "epoch": ep,
            "train_loss": round(ep_loss / max(n_steps, 1), 6),
            "val_r2": round(va_metrics["r2"], 5),
            "val_spearman": round(va_metrics["spearman_rho"], 5),
            "val_bottom20_recall": round(va_metrics["bottom_20_recall"], 5),
        })
        if score_key > best_score:
            best_score = score_key
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(dev)
    model.eval()
    return model, {"history": history, "device": str(dev)}


def distill_ft_to_mlp(
    teacher_model: FTTransformerPruner,
    feature_names: Sequence[str],
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    X_tr_std: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_va_std: np.ndarray,
    y_va: np.ndarray,
    g_va: np.ndarray,
    hidden_dim: int = 64,
    epochs: int = 16,
    batch_size: int = 8192,
    lr: float = 3e-3,
    teacher_blend: float = 0.75,
    rank_loss_weight: float = 0.25,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Tuple[DistilledPruningMLP, Dict[str, Any]]:
    """Distills FT-Transformer into a fast 2-layer MLP on snapshot inputs + synthetic memory-regime probes."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Teacher soft predictions on real training snapshots
    teacher_tr_pred = _batched_predict(teacher_model, X_tr_std, device=dev)
    teacher_va_pred = _batched_predict(teacher_model, X_va_std, device=dev)

    # Augment distillation targets with boundary memory_fullness probes (0.5 -> 1.0)
    # so the student 2-layer MLP stays calibrated under tight VRAM limits too.
    X_distill = X_tr_std.astype(np.float32)
    y_soft = (teacher_blend * teacher_tr_pred + (1.0 - teacher_blend) * y_tr).astype(np.float32)
    g_distill = g_tr.astype(np.int64)

    if "memory_fullness" in feature_names:
        mf_idx = list(feature_names).index("memory_fullness")
        n_probe = min(len(X_tr_std) // 4, 60000)
        if n_probe >= 64 and feat_std[mf_idx] > 1e-10:
            rng = np.random.default_rng(seed + 17)
            sel = rng.choice(len(X_tr_std), size=n_probe, replace=False)
            X_probe = X_tr_std[sel].copy().astype(np.float32)
            # Sample realistic pruning fullness [0.35, 1.05] in standardized space
            probe_mf_raw = rng.uniform(0.35, 1.05, size=n_probe)
            probe_mf_std = np.clip((probe_mf_raw - feat_mean[mf_idx]) / feat_std[mf_idx], -4.5, 4.5)
            X_probe[:, mf_idx] = probe_mf_std.astype(np.float32)
            probe_teacher = _batched_predict(teacher_model, X_probe, device=dev).astype(np.float32)
            X_distill = np.vstack([X_distill, X_probe])
            y_soft = np.concatenate([y_soft, probe_teacher])
            g_distill = np.concatenate([g_distill, g_tr[sel]])

    student = DistilledPruningMLP(
        feature_names=feature_names,
        hidden_dim=hidden_dim,
        feat_mean=feat_mean,
        feat_std=feat_std,
        z_clip=4.5,
    ).to(dev)

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    x_t = torch.from_numpy(X_distill)
    y_t = torch.from_numpy(y_soft)
    g_t = torch.from_numpy(g_distill)
    n_dist = len(y_soft)
    eff_batch = min(int(batch_size), max(64, n_dist // 24))

    best_score = -float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    for _ in range(int(epochs)):
        student.train()
        perm = torch.randperm(n_dist)
        for start in range(0, n_dist, eff_batch):
            idx = perm[start : start + eff_batch]
            if len(idx) < 8:
                continue
            xb = x_t[idx].to(dev, non_blocking=False)
            yb = y_t[idx].to(dev, non_blocking=False)
            gb = g_t[idx].to(dev, non_blocking=False)

            optimizer.zero_grad(set_to_none=True)
            pred = student.forward_standardized(xb)
            distill_loss = F.smooth_l1_loss(pred, yb, beta=0.04)
            rank_loss = _within_group_pairwise_loss(pred, yb, gb)
            loss = distill_loss + rank_loss_weight * rank_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        va_student = _batched_predict(student, X_va_std, device=dev, use_mlp_std=True)
        m_true = evaluate_predictions(y_va, va_student, groups=g_va)
        fidelity_rho = _safe_spearman(teacher_va_pred, va_student)
        key = m_true["spearman_rho"] + 0.5 * fidelity_rho
        if key > best_score:
            best_score = key
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    student.load_state_dict(best_state)
    student.eval()

    va_student = _batched_predict(student, X_va_std, device=dev, use_mlp_std=True)
    teacher_fidelity_r2 = float(
        1.0 - np.sum((teacher_va_pred - va_student) ** 2) / max(np.sum((teacher_va_pred - teacher_va_pred.mean()) ** 2), 1e-12)
    )
    teacher_fidelity_rho = _safe_spearman(teacher_va_pred, va_student)

    return student, {
        "teacher_val_metrics": evaluate_predictions(y_va, teacher_va_pred, groups=g_va),
        "student_val_metrics": evaluate_predictions(y_va, va_student, groups=g_va),
        "distillation_fidelity_r2": round(teacher_fidelity_r2, 5),
        "distillation_fidelity_spearman": round(teacher_fidelity_rho, 5),
        "teacher_va_pred": teacher_va_pred,
        "student_va_pred": va_student,
    }


# ---------------------------------------------------------------------------
# Pure-PyTorch Attribution Analysis: Integrated Gradients & Interventional SHAP
# ---------------------------------------------------------------------------

def compute_integrated_gradients(
    model: nn.Module,
    X_std: np.ndarray,
    baseline_std: Optional[np.ndarray] = None,
    n_steps: int = 24,
    batch_size: int = 512,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Computes Integrated Gradients: IG_j(x) = (x_j - x'_j) * int_0^1 dF(x' + a(x-x'))/dx_j da."""
    dev = device or next(model.parameters()).device
    model.eval()
    n, d = X_std.shape
    base = np.zeros(d, dtype=np.float32) if baseline_std is None else np.asarray(baseline_std, dtype=np.float32).reshape(d)
    base_t = torch.from_numpy(base).to(dev).unsqueeze(0)

    # Midpoint Riemann rule over alpha in (0, 1) satisfies exact path integration
    alphas = (torch.arange(n_steps, dtype=torch.float32, device=dev) + 0.5) / float(n_steps)
    attrs = np.zeros((n, d), dtype=np.float64)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = torch.from_numpy(X_std[start:end].astype(np.float32)).to(dev)
        diff = xb - base_t
        grad_sum = torch.zeros_like(xb)

        for a in alphas:
            interp = (base_t + a * diff).detach().requires_grad_(True)
            out = model(interp).sum()
            (grad_x,) = torch.autograd.grad(out, interp)
            grad_sum += grad_x.detach()

        ig = diff * (grad_sum / float(n_steps))
        attrs[start:end] = ig.cpu().numpy().astype(np.float64)

    return attrs


@torch.no_grad()
def compute_shap_attributions(
    model: nn.Module,
    X_std: np.ndarray,
    background_std: np.ndarray,
    n_permutations: int = 48,
    batch_size: int = 512,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Computes antithetic Monte-Carlo Interventional SHAP marginal contributions per feature."""
    dev = device or next(model.parameters()).device
    model.eval()
    rng = np.random.default_rng(seed)

    n, d = X_std.shape
    n_bg = len(background_std)
    bg_t = torch.from_numpy(background_std.astype(np.float32)).to(dev)
    shap_vals = np.zeros((n, d), dtype=np.float64)

    # Pairs (perm, reversed_perm) halve variance on Shapley estimation
    half_p = max(1, n_permutations // 2)
    perms: List[np.ndarray] = []
    for _ in range(half_p):
        p = rng.permutation(d)
        perms.append(p)
        perms.append(p[::-1].copy())

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        bs = end - start
        xb = torch.from_numpy(X_std[start:end].astype(np.float32)).to(dev)
        acc = torch.zeros((bs, d), dtype=torch.float32, device=dev)

        for p in perms:
            bg_idx = torch.randint(0, n_bg, (bs,), device=dev)
            curr = bg_t[bg_idx].clone()
            prev_pred = model(curr)

            # Evaluate all d incremental additions in a single batched pass
            step_inputs = []
            for j in p:
                curr = curr.clone()
                curr[:, j] = xb[:, j]
                step_inputs.append(curr)
            all_inputs = torch.cat(step_inputs, dim=0)
            all_preds = model(all_inputs).view(d, bs)

            for step_pos, j in enumerate(p):
                cur_pred = all_preds[step_pos]
                acc[:, j] += (cur_pred - prev_pred)
                prev_pred = cur_pred

        shap_vals[start:end] = (acc / float(len(perms))).cpu().numpy().astype(np.float64)

    return shap_vals


def _regime_attribution_breakdown(
    attrs: np.ndarray,
    X_raw: np.ndarray,
    feature_names: Sequence[str],
    context_col_name: str,
    bins: Sequence[Tuple[str, float, float]],
) -> List[Dict[str, Any]]:
    """Computes normalized % mean |attribution| across slices of a context variable."""
    if context_col_name not in feature_names:
        return []
    col_idx = list(feature_names).index(context_col_name)
    col_vals = X_raw[:, col_idx]
    out: List[Dict[str, Any]] = []

    for label, lo, hi in bins:
        mask = (col_vals >= lo) & (col_vals <= hi)
        if np.sum(mask) < 10:
            continue
        mean_abs = np.mean(np.abs(attrs[mask]), axis=0)
        tot = float(np.sum(mean_abs))
        shares = {
            fname: round(float(mean_abs[j] / tot * 100.0) if tot > 1e-12 else 0.0, 2)
            for j, fname in enumerate(feature_names)
        }
        out.append({
            "regime": label,
            "sample_count": int(np.sum(mask)),
            "shares_pct": shares,
        })
    return out


# ---------------------------------------------------------------------------
# End-to-End Pipeline & Reporting
# ---------------------------------------------------------------------------

def train_and_analyze_transformer_and_mlp(
    dataset: ContextualSnapshotDataset,
    val_fraction: float = 0.25,
    seed: int = 42,
    ft_epochs: int = 10,
    ft_d_token: int = 48,
    ft_n_heads: int = 4,
    ft_n_layers: int = 2,
    ft_batch_size: int = 4096,
    mlp_hidden_dim: int = 64,
    mlp_epochs: int = 16,
    n_attr_samples: int = 2048,
    n_shap_permutations: int = 40,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Trains FT-Transformer, analyzes IG + SHAP + regime interactions, and distills 2-layer MLP."""
    t_start = time.perf_counter()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_idx, val_idx = split_by_group(dataset, val_fraction=val_fraction, seed=seed)
    X_tr, X_va = dataset.X[train_idx], dataset.X[val_idx]
    y_tr, y_va = dataset.y[train_idx], dataset.y[val_idx]
    g_tr, g_va = dataset.groups[train_idx], dataset.groups[val_idx]

    X_tr_std, X_va_std, feat_mean, feat_std = standardize_features(X_tr, X_va)

    # 1. Train FT-Transformer on 7 heuristics + 3 state/memory context features
    t_ft = time.perf_counter()
    ft_model, ft_train_info = train_ft_transformer(
        X_tr_std=X_tr_std,
        y_tr=y_tr,
        g_tr=g_tr,
        X_va_std=X_va_std,
        y_va=y_va,
        g_va=g_va,
        epochs=ft_epochs,
        batch_size=ft_batch_size,
        d_token=ft_d_token,
        n_heads=ft_n_heads,
        n_layers=ft_n_layers,
        seed=seed,
        device=dev,
    )
    ft_train_time_s = time.perf_counter() - t_ft

    # 2. Integrated Gradients & Interventional SHAP Attribution on held-out validation samples
    rng = np.random.default_rng(seed + 101)
    n_eval = min(int(n_attr_samples), len(X_va_std))
    eval_sel = rng.choice(len(X_va_std), size=n_eval, replace=False) if len(X_va_std) > n_eval else np.arange(len(X_va_std))
    X_attr_std = X_va_std[eval_sel]
    X_attr_raw = X_va[eval_sel]

    bg_sel = rng.choice(len(X_tr_std), size=min(128, len(X_tr_std)), replace=False)
    X_bg_std = X_tr_std[bg_sel]

    ig_attrs = compute_integrated_gradients(
        model=ft_model,
        X_std=X_attr_std,
        baseline_std=np.zeros(X_attr_std.shape[1], dtype=np.float32),
        n_steps=24,
        batch_size=512,
        device=dev,
    )
    shap_attrs = compute_shap_attributions(
        model=ft_model,
        X_std=X_attr_std,
        background_std=X_bg_std,
        n_permutations=n_shap_permutations,
        batch_size=256,
        seed=seed,
        device=dev,
    )

    ig_mean_abs = np.mean(np.abs(ig_attrs), axis=0)
    shap_mean_abs = np.mean(np.abs(shap_attrs), axis=0)
    ig_tot = max(float(np.sum(ig_mean_abs)), 1e-12)
    shap_tot = max(float(np.sum(shap_mean_abs)), 1e-12)

    # Uniform baseline validation metrics over only the 7 heuristic columns
    heur_count = len(dataset.heuristic_names)
    u_vec = np.array([DEFAULT_UNIFORM_WEIGHTS.get(h, 1.0 / heur_count) for h in dataset.heuristic_names], dtype=np.float64)
    uniform_va_pred = X_va[:, :heur_count] @ u_vec
    uniform_val_metrics = evaluate_predictions(y_va, uniform_va_pred, groups=g_va)

    # 3. Distill FT-Transformer into lightweight 2-layer MLP
    t_dist = time.perf_counter()
    mlp_model, distill_info = distill_ft_to_mlp(
        teacher_model=ft_model,
        feature_names=dataset.feature_names,
        feat_mean=feat_mean,
        feat_std=feat_std,
        X_tr_std=X_tr_std,
        y_tr=y_tr,
        g_tr=g_tr,
        X_va_std=X_va_std,
        y_va=y_va,
        g_va=g_va,
        hidden_dim=mlp_hidden_dim,
        epochs=mlp_epochs,
        seed=seed,
        device=dev,
    )
    distill_time_s = time.perf_counter() - t_dist

    # Build feature contribution ranking table (using combined SHAP + IG)
    ranking_rows: List[Dict[str, Any]] = []
    for j, fname in enumerate(dataset.feature_names):
        ig_share = float(ig_mean_abs[j] / ig_tot * 100.0)
        shap_share = float(shap_mean_abs[j] / shap_tot * 100.0)
        # Heuristic-specific Spearman on validation
        rho = _safe_spearman(X_attr_raw[:, j], y_va[eval_sel])
        # Signed effect slope of SHAP wrt feature value
        shap_dir = float(np.sign(np.cov(X_attr_std[:, j], shap_attrs[:, j])[0, 1])) if np.std(X_attr_std[:, j]) > 1e-9 else 0.0
        ranking_rows.append({
            "feature": fname,
            "display_name": FEATURE_DISPLAY_NAMES.get(fname, fname),
            "is_context": fname in CONTEXT_FEATURE_NAMES,
            "shap_mean_abs": round(float(shap_mean_abs[j]), 6),
            "shap_share_pct": round(shap_share, 2),
            "ig_mean_abs": round(float(ig_mean_abs[j]), 6),
            "ig_share_pct": round(ig_share, 2),
            "combined_share_pct": round(0.5 * (shap_share + ig_share), 2),
            "shap_direction": "+" if shap_dir >= 0 else "-",
            "univariate_spearman": round(rho, 4),
        })
    ranking_rows.sort(key=lambda r: r["shap_share_pct"], reverse=True)

    # Regime breakdowns revealing when heuristics matter
    mf_col = X_attr_raw[:, dataset.feature_names.index("memory_fullness")]
    mf_q1, mf_q2 = np.quantile(mf_col, [0.33, 0.67])
    memory_regimes = _regime_attribution_breakdown(
        shap_attrs,
        X_attr_raw,
        dataset.feature_names,
        "memory_fullness",
        [
            (f"Low Memory Fullness (<={mf_q1:.2f})", -1.0, float(mf_q1)),
            (f"Medium Memory Fullness ({mf_q1:.2f}-{mf_q2:.2f})", float(mf_q1), float(mf_q2)),
            (f"High Memory Fullness (>={mf_q2:.2f})", float(mf_q2), 2.0),
        ],
    )

    tp_col = X_attr_raw[:, dataset.feature_names.index("trajectory_progress")]
    tp_q1, tp_q2 = np.quantile(tp_col, [0.33, 0.67])
    trajectory_regimes = _regime_attribution_breakdown(
        shap_attrs,
        X_attr_raw,
        dataset.feature_names,
        "trajectory_progress",
        [
            ("Early Trajectory", -1.0, float(tp_q1)),
            ("Mid Trajectory", float(tp_q1), float(tp_q2)),
            ("Late / Loop-Closure Stage", float(tp_q2), 2.0),
        ],
    )

    upstream_va_pred = (
        X_va[:, dataset.feature_names.index("opacity")]
        if "opacity" in dataset.feature_names
        else np.zeros(len(y_va), dtype=np.float64)
    )
    heur_cols = [dataset.feature_names.index(h) for h in HEURISTIC_NAMES if h in dataset.feature_names]
    heur_names_used = [h for h in HEURISTIC_NAMES if h in dataset.feature_names]
    if heur_cols:
        X_tr_h_std, _, _, h_feat_std = standardize_features(X_tr[:, heur_cols], X_va[:, heur_cols])
        ridge_model = fit_ridge_cv(X_tr_h_std, y_tr, g_tr, feature_std=h_feat_std)
        ridge_weights = coefficients_to_deployment_weights(
            ridge_model["coef_std"], h_feat_std, heur_names_used
        )
        w_ridge = np.array([ridge_weights.get(h, 0.0) for h in heur_names_used], dtype=np.float64)
        ridge_va_pred = X_va[:, heur_cols] @ w_ridge
    else:
        ridge_va_pred = np.zeros(len(y_va), dtype=np.float64)

    total_time_s = time.perf_counter() - t_start
    diagnostics_cache = {
        "y_va": y_va,
        "g_va": g_va,
        "teacher_va_pred": distill_info.pop("teacher_va_pred"),
        "student_va_pred": distill_info.pop("student_va_pred"),
        "ridge_va_pred": ridge_va_pred,
        "uniform_va_pred": uniform_va_pred,
        "upstream_va_pred": upstream_va_pred,
    }

    return {
        "metadata": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_pipeline_time_s": round(total_time_s, 3),
            "ft_training_time_s": round(ft_train_time_s, 3),
            "distillation_time_s": round(distill_time_s, 3),
            "device": str(dev),
            "target_transform": dataset.target_transform,
            "num_snapshots": len(dataset.snapshot_metadata),
            "num_total_samples": int(len(dataset.y)),
            "num_train_samples": int(len(train_idx)),
            "num_val_samples": int(len(val_idx)),
            "feature_names": list(dataset.feature_names),
            "ft_architecture": {
                "d_token": ft_d_token,
                "n_heads": ft_n_heads,
                "n_layers": ft_n_layers,
                "epochs": ft_epochs,
            },
            "mlp_architecture": {
                "input_dim": len(dataset.feature_names),
                "hidden_dim": mlp_hidden_dim,
                "layers": 2,
                "epochs": mlp_epochs,
            },
        },
        "models": {
            "ft_transformer": distill_info["teacher_val_metrics"],
            "distilled_2layer_mlp": distill_info["student_val_metrics"],
            "uniform_baseline": uniform_val_metrics,
        },
        "distillation": {
            "fidelity_r2": distill_info["distillation_fidelity_r2"],
            "fidelity_spearman": distill_info["distillation_fidelity_spearman"],
        },
        "training_history": ft_train_info["history"],
        "attribution_ranking": ranking_rows,
        "memory_fullness_regimes": memory_regimes,
        "trajectory_stage_regimes": trajectory_regimes,
        "_ft_model": ft_model,
        "_mlp_model": mlp_model,
        "_diagnostics_cache": diagnostics_cache,
    }


def save_transformer_analysis_artifacts(
    result: Dict[str, Any],
    output_dir: str,
    repo_default_mlp_path: Optional[str] = None,
) -> Dict[str, str]:
    """Persists trained 2-layer MLP model file, FT-Transformer report, JSON analysis, and figures."""
    os.makedirs(output_dir, exist_ok=True)
    ft_model = result.pop("_ft_model", None)
    mlp_model = result.pop("_mlp_model", None)
    cache = result.pop("_diagnostics_cache", None)

    mlp_path = os.path.join(output_dir, "distilled_pruner_mlp.pt")
    if mlp_model is not None:
        mlp_meta = {
            "generated_at": result["metadata"]["generated_at"],
            "feature_names": result["metadata"]["feature_names"],
            "distillation": result["distillation"],
            "student_val_metrics": result["models"]["distilled_2layer_mlp"],
            "attribution_ranking": result["attribution_ranking"],
        }
        save_distilled_mlp(mlp_model, mlp_path, metadata=mlp_meta)
        if repo_default_mlp_path:
            save_distilled_mlp(mlp_model, repo_default_mlp_path, metadata=mlp_meta)

    ft_path = os.path.join(output_dir, "ft_transformer_teacher.pt")
    if ft_model is not None:
        torch.save(
            {
                "arch": result["metadata"]["ft_architecture"],
                "feature_names": result["metadata"]["feature_names"],
                "state_dict": {k: v.detach().cpu() for k, v in ft_model.state_dict().items()},
            },
            ft_path,
        )

    analysis_path = os.path.join(output_dir, "ft_transformer_analysis.json")
    with open(analysis_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    meta = result["metadata"]
    ranking = result["attribution_ranking"]
    m_ft = result["models"]["ft_transformer"]
    m_mlp = result["models"]["distilled_2layer_mlp"]
    m_unif = result["models"]["uniform_baseline"]

    md = [
        "# FT-Transformer Heuristic Interaction & Distilled 2-Layer MLP Report",
        "",
        f"- **Generated**: {meta['generated_at']}",
        f"- **Device**: `{meta['device']}`",
        f"- **Snapshots / Samples**: {meta['num_snapshots']} snapshots ({meta['num_total_samples']:,} Gaussians: {meta['num_train_samples']:,} train / {meta['num_val_samples']:,} val)",
        f"- **FT-Transformer**: `d_token={meta['ft_architecture']['d_token']}`, `{meta['ft_architecture']['n_layers']}` layers, `{meta['ft_architecture']['n_heads']}` heads ({meta['ft_training_time_s']:.2f}s)",
        f"- **Distilled Student**: 2-Layer MLP (`{meta['mlp_architecture']['input_dim']} -> {meta['mlp_architecture']['hidden_dim']} -> {meta['mlp_architecture']['hidden_dim']} -> 1`, {meta['distillation_time_s']:.2f}s)",
        f"- **Distillation Fidelity (MLP vs FT-Transformer)**: $R^2={result['distillation']['fidelity_r2']:.4f}$, Spearman $\\rho={result['distillation']['fidelity_spearman']:+.4f}$",
        "",
        "## 1. Held-Out Validation Performance",
        "",
        "| Model | Val $R^2$ | Spearman $\\rho$ | Bottom-20% Pruning Recall | Top-20% Preservation |",
        "| :--- | :--- | :--- | :--- | :--- |",
        f"| **FT-Transformer (Teacher)** | {m_ft['r2']:.4f} | {m_ft['spearman_rho']:+.4f} | {m_ft['bottom_20_recall']*100:.1f}% | {m_ft['top_20_preservation']*100:.1f}% |",
        f"| **Distilled 2-Layer MLP (Live)** | {m_mlp['r2']:.4f} | {m_mlp['spearman_rho']:+.4f} | {m_mlp['bottom_20_recall']*100:.1f}% | {m_mlp['top_20_preservation']*100:.1f}% |",
        f"| **Uniform Linear Baseline** | - | {m_unif['spearman_rho']:+.4f} | {m_unif['bottom_20_recall']*100:.1f}% | {m_unif['top_20_preservation']*100:.1f}% |",
        "",
        "## 2. Per-Feature Attribution Analysis (Interventional SHAP & Integrated Gradients)",
        "",
        "| Rank | Input Feature | Type | SHAP Share (%) | IG Share (%) | Mean $|\\text{SHAP}|$ | Mean $|\\text{IG}|$ | Direction | Univ. Spearman $\\rho$ |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for rank, row in enumerate(ranking, 1):
        ftype = "Context" if row["is_context"] else "Heuristic"
        md.append(
            f"| {rank} | {row['display_name']} (`{row['feature']}`) | {ftype} | "
            f"{row['shap_share_pct']:.1f}% | {row['ig_share_pct']:.1f}% | "
            f"{row['shap_mean_abs']:.5f} | {row['ig_mean_abs']:.5f} | "
            f"`{row['shap_direction']}` | {row['univariate_spearman']:+.3f} |"
        )

    for section_title, reg_rows in [
        ("## 3. When Heuristics Matter: Memory Fullness Regimes (SHAP Share %)", result.get("memory_fullness_regimes", [])),
        ("## 4. When Heuristics Matter: Trajectory Stage Regimes (SHAP Share %)", result.get("trajectory_stage_regimes", [])),
    ]:
        if reg_rows:
            md.extend(["", section_title, ""])
            h_cols = [h for h in HEURISTIC_NAMES]
            header = "| Regime | Samples | " + " | ".join(HEURISTIC_DISPLAY_NAMES.get(h, h) for h in h_cols) + " |"
            sep = "| :--- | :--- | " + " | ".join(":---" for _ in h_cols) + " |"
            md.extend([header, sep])
            for rr in reg_rows:
                vals = " | ".join(f"{rr['shares_pct'].get(h, 0.0):.1f}%" for h in h_cols)
                md.append(f"| {rr['regime']} | {rr['sample_count']:,} | {vals} |")

    report_path = os.path.join(output_dir, "ft_transformer_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    plot_paths: Dict[str, str] = {}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Plot 1: SHAP vs Integrated Gradients Attribution Ranking
        fig, ax = plt.subplots(figsize=(10.5, 5.5))
        disp_names = [r["display_name"] for r in ranking]
        y_pos = np.arange(len(disp_names))[::-1]
        h_bar = 0.36
        ax.barh(y_pos + h_bar / 2, [r["shap_share_pct"] for r in ranking], h_bar, label="Interventional SHAP (%)", color="#1f77b4")
        ax.barh(y_pos - h_bar / 2, [r["ig_share_pct"] for r in ranking], h_bar, label="Integrated Gradients (%)", color="#2ca02c")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(disp_names, fontsize=10)
        ax.set_xlabel("Attribution Share (%)", fontsize=11, fontweight="bold")
        ax.set_title("FT-Transformer Feature Attribution (SHAP vs Integrated Gradients)", fontsize=12, fontweight="bold")
        ax.legend(frameon=True)
        ax.grid(True, axis="x", linestyle=":", alpha=0.6)
        plt.tight_layout()
        p1 = os.path.join(output_dir, "ft_heuristic_attribution.png")
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        plot_paths["attribution_plot"] = p1

        # Plot 2: Regime Shift Heatmap (Trajectory Stage & Memory Fullness)
        trajs = result.get("trajectory_stage_regimes", [])
        mems = result.get("memory_fullness_regimes", [])
        if trajs or mems:
            panels = [(t, r) for (t, r) in [("Memory Fullness Regimes", mems), ("Trajectory Stage Regimes", trajs)] if r]
            fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 5.0))
            if len(panels) == 1:
                axes = [axes]
            for ax_p, (ptitle, reg_list) in zip(axes, panels):
                mat = np.array([[rr["shares_pct"].get(h, 0.0) for rr in reg_list] for h in HEURISTIC_NAMES], dtype=np.float64)
                im = ax_p.imshow(mat, aspect="auto", cmap="YlGnBu")
                ax_p.set_yticks(np.arange(len(HEURISTIC_NAMES)))
                ax_p.set_yticklabels([HEURISTIC_DISPLAY_NAMES.get(h, h) for h in HEURISTIC_NAMES], fontsize=9)
                ax_p.set_xticks(np.arange(len(reg_list)))
                ax_p.set_xticklabels([rr["regime"] for rr in reg_list], rotation=15, ha="right", fontsize=9)
                ax_p.set_title(ptitle, fontsize=11, fontweight="bold")
                for i in range(mat.shape[0]):
                    for j in range(mat.shape[1]):
                        ax_p.text(j, i, f"{mat[i, j]:.1f}%", ha="center", va="center", fontsize=8, color="black" if mat[i, j] < mat.max() * 0.65 else "white")
                fig.colorbar(im, ax=ax_p, label="SHAP Share (%)")
            plt.tight_layout()
            p2 = os.path.join(output_dir, "ft_context_regime_heatmap.png")
            fig.savefig(p2, dpi=150)
            plt.close(fig)
            plot_paths["regime_heatmap_plot"] = p2

        # Plot 3: Bottom-k Pruning Alignment (FT-Transformer vs Distilled 2-Layer MLP vs Upstream)
        if cache is not None:
            fig, ax = plt.subplots(figsize=(8.5, 5))
            ks = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
            y_va = cache["y_va"]
            g_va = cache["g_va"]
            ft_rec = [evaluate_predictions(y_va, cache["teacher_va_pred"], groups=g_va, bottom_k_frac=k)["bottom_20_recall"] * 100.0 for k in ks]
            mlp_rec = [evaluate_predictions(y_va, cache["student_va_pred"], groups=g_va, bottom_k_frac=k)["bottom_20_recall"] * 100.0 for k in ks]

            ax.plot([k * 100 for k in ks], ft_rec, "o-", linewidth=2.2, label="FT-Transformer (Teacher)", color="#9467bd")
            ax.plot([k * 100 for k in ks], mlp_rec, "^-", linewidth=2.2, label="Distilled 2-Layer MLP (Live)", color="#2ca02c")
            if "ridge_va_pred" in cache:
                ridge_rec = [evaluate_predictions(y_va, cache["ridge_va_pred"], groups=g_va, bottom_k_frac=k)["bottom_20_recall"] * 100.0 for k in ks]
                ax.plot([k * 100 for k in ks], ridge_rec, "v--", linewidth=2.0, label="Custom Linear (Ridge)", color="#1f77b4")
            if "upstream_va_pred" in cache:
                up_rec = [evaluate_predictions(y_va, cache["upstream_va_pred"], groups=g_va, bottom_k_frac=k)["bottom_20_recall"] * 100.0 for k in ks]
                ax.plot([k * 100 for k in ks], up_rec, "d-.", linewidth=1.8, label="Upstream MonoGS (Opacity-Only)", color="#d62728")
            ax.set_xlabel("Pruning Budget Fraction (% Lowest-Scored Gaussians Evicted)", fontsize=10, fontweight="bold")
            ax.set_ylabel("Overlap with True Lowest-Taylor-Sensitivity (%)", fontsize=10, fontweight="bold")
            ax.set_title("Distilled 2-Layer MLP Fidelity & Taylor Sensitivity Alignment", fontsize=12, fontweight="bold")
            ax.legend(frameon=True)
            ax.grid(True, linestyle=":", alpha=0.6)
            plt.tight_layout()
            p3 = os.path.join(output_dir, "ft_distillation_fidelity.png")
            fig.savefig(p3, dpi=150)
            plt.close(fig)
            plot_paths["distillation_plot"] = p3
    except Exception as e:
        print(f"[TransformerPruner] Plotting warning: {e}")

    if ft_model is not None:
        result["_ft_model"] = ft_model
    if mlp_model is not None:
        result["_mlp_model"] = mlp_model
    if cache is not None:
        result["_diagnostics_cache"] = cache

    return {
        "mlp_model_path": mlp_path,
        "ft_model_path": ft_path,
        "analysis_json": analysis_path,
        "report_md": report_path,
        **plot_paths,
    }
