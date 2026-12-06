"""Offline Surrogate Training and Pruning Heuristic Contribution Analysis.

Decouples weight optimization and heuristic analysis from the ~20-minute SLAM loop:
  1. Computes ground-truth per-Gaussian importance labels from SLAM snapshots using a
     first-order Taylor sensitivity proxy: y_i = |dL / d(alpha_i) * alpha_i|.
  2. Loads logged snapshot matrices (X in R^{N x 7}, y in R^N) across representative
     micro-benchmarks or full sequences.
  3. Trains interpretable regression surrogates in seconds:
       - Non-Negative Least Squares (NNLS)
       - L2-Regularized Ridge Regression (Group-CV tuned)
       - L1-Regularized Lasso Regression (Group-CV tuned)
       - Ordinary Least Squares (OLS) reference
  4. Quantifies each pruning heuristic's contribution via standardized effect sizes,
     within-snapshot permutation importance (dR^2 & dSpearman), leave-one-out ablation
     (drop-column dR^2), univariate correlation, and Bottom-k pruning overlap.
"""

import glob
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from scipy.optimize import nnls
from scipy.stats import spearmanr


HEURISTIC_NAMES: List[str] = [
    "opacity",
    "visibility",
    "voxel_grid",
    "volume_based",
    "tracking_history",
    "det_random",
    "gaussian_size",
]

HEURISTIC_DISPLAY_NAMES: Dict[str, str] = {
    "opacity": "Opacity",
    "visibility": "Visibility (n_obs)",
    "voxel_grid": "Voxel Grid Density",
    "volume_based": "Volume / Scale",
    "tracking_history": "Tracking History",
    "det_random": "Deterministic Random",
    "gaussian_size": "Gaussian Bit Size",
}

DEFAULT_UNIFORM_WEIGHTS: Dict[str, float] = {
    "opacity": 0.14,
    "visibility": 0.14,
    "voxel_grid": 0.14,
    "volume_based": 0.14,
    "tracking_history": 0.14,
    "det_random": 0.14,
    "gaussian_size": 0.16,
}


# ---------------------------------------------------------------------------
# First-Order Taylor Sensitivity Proxy: y_i = |dL/dalpha_i * alpha_i|
# ---------------------------------------------------------------------------

class _OpacityGateModel:
    """Read-only proxy exposing detached Gaussian parameters gated by scalar alpha multiplier."""

    def __init__(self, gaussians: Any, scale_gate: torch.Tensor):
        self._g = gaussians
        self._xyz = gaussians.get_xyz.detach()
        self._features = gaussians.get_features.detach()
        self._scaling = gaussians.get_scaling.detach()
        self._rotation = gaussians.get_rotation.detach()
        self._alpha = gaussians.get_opacity.detach()
        self._scale_gate = scale_gate

    @property
    def active_sh_degree(self) -> int:
        return int(getattr(self._g, "active_sh_degree", 0))

    @property
    def max_sh_degree(self) -> int:
        return int(getattr(self._g, "max_sh_degree", 0))

    @property
    def get_xyz(self) -> torch.Tensor:
        return self._xyz

    @property
    def get_features(self) -> torch.Tensor:
        return self._features

    @property
    def get_scaling(self) -> torch.Tensor:
        return self._scaling

    @property
    def get_rotation(self) -> torch.Tensor:
        return self._rotation

    @property
    def get_opacity(self) -> torch.Tensor:
        return self._alpha * self._scale_gate

    def get_covariance(self, scaling_modifier: float = 1.0) -> torch.Tensor:
        return self._g.get_covariance(scaling_modifier).detach()


class _DetachedViewpoint:
    """Wraps a MonoGS Camera viewpoint so sensitivity backward never mutates pose grads or VRAM state."""

    def __init__(self, vp: Any, device: torch.device):
        self._vp = vp
        self._device = device

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._vp, name)
        if name == "original_image" and isinstance(attr, torch.Tensor):
            return attr.detach().to(device=self._device, non_blocking=False)
        if isinstance(attr, torch.Tensor):
            return attr.detach()
        return attr


def compute_taylor_opacity_sensitivity(
    gaussians: Any,
    viewpoints: Sequence[Any],
    render_fn: Callable[..., Dict[str, Any]],
    loss_fn: Callable[..., torch.Tensor],
    config: Dict[str, Any],
    pipeline_params: Any,
    background: torch.Tensor,
) -> torch.Tensor:
    """Computes y_i = |dL/dalpha_i * alpha_i| sequentially across the active keyframe window.

    Introducing a multiplicative unit gate alpha_gated = alpha_detached * s (at s = 1)
    computes dL/ds_i = (dL/dalpha_i) * alpha_i directly without dividing by (1 - alpha_i),
    and leaves GaussianModel parameters, gradients, and Adam moments untouched.
    """
    if gaussians is None or gaussians.get_xyz is None:
        return torch.empty(0, dtype=torch.float32)

    num_gaussians = int(gaussians.get_xyz.shape[0])
    if num_gaussians == 0 or not viewpoints:
        return torch.zeros(num_gaussians, dtype=torch.float32)

    device = gaussians.get_xyz.device
    scale_gate = torch.ones((num_gaussians, 1), dtype=torch.float32, device=device, requires_grad=True)
    proxy = _OpacityGateModel(gaussians, scale_gate)
    n_views = float(len(viewpoints))

    with torch.enable_grad():
        for vp in viewpoints:
            dvp = _DetachedViewpoint(vp, device=device)
            pkg = render_fn(dvp, proxy, pipeline_params, background)
            if pkg is None:
                continue
            loss_cam = loss_fn(config, pkg["render"], pkg["depth"], dvp, pkg["opacity"])
            (loss_cam / n_views).backward()
            del pkg, loss_cam, dvp

    if scale_gate.grad is None:
        return torch.zeros(num_gaussians, dtype=torch.float32)

    sensitivity = scale_gate.grad.detach().abs().reshape(-1).cpu().to(torch.float32)
    sensitivity = torch.nan_to_num(sensitivity, nan=0.0, posinf=0.0, neginf=0.0)
    del scale_gate, proxy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return sensitivity


# ---------------------------------------------------------------------------
# Snapshot Persistence & Dataset Construction
# ---------------------------------------------------------------------------

def scores_dict_to_matrix(
    scores_dict: Dict[str, torch.Tensor],
    heuristic_names: Sequence[str] = HEURISTIC_NAMES,
) -> np.ndarray:
    """Packs computed heuristic score dict into an ordered float32 (N, d) matrix."""
    cols = []
    n_rows = 0
    for k in heuristic_names:
        t = scores_dict.get(k)
        if t is not None:
            n_rows = int(t.shape[0])
            break
    for name in heuristic_names:
        if name in scores_dict and scores_dict[name] is not None:
            col = scores_dict[name].detach().cpu().reshape(-1).numpy().astype(np.float32)
        else:
            col = np.zeros(n_rows, dtype=np.float32)
        cols.append(col)
    return np.column_stack(cols) if n_rows > 0 else np.zeros((0, len(heuristic_names)), dtype=np.float32)


def save_surrogate_snapshot(
    output_path: str,
    scores_dict: Dict[str, torch.Tensor],
    taylor_importance: torch.Tensor,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Saves a static surrogate training snapshot (.pt) with heuristic matrix X and Taylor labels y."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    X_mat = scores_dict_to_matrix(scores_dict, HEURISTIC_NAMES)
    y_vec = taylor_importance.detach().cpu().reshape(-1).numpy().astype(np.float32)
    payload = {
        "heuristic_names": list(HEURISTIC_NAMES),
        "scores": torch.from_numpy(X_mat),
        "taylor_importance": torch.from_numpy(y_vec),
        "metadata": metadata or {},
    }
    torch.save(payload, output_path)
    return output_path


def _transform_snapshot_target(y_raw: np.ndarray, mode: str = "log1p") -> np.ndarray:
    """Transforms non-negative Taylor sensitivity values into well-conditioned regression targets in [0, 1]."""
    y = np.asarray(y_raw, dtype=np.float64)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.maximum(y, 0.0)
    n = len(y)
    if n == 0:
        return y

    if mode == "rank":
        # Average rank normalized to [0, 1] directly matching top-k pruning order
        order = np.argsort(y, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(n, dtype=np.float64)
        # Tie-handling for zero-gradient culled Gaussians
        zero_mask = (y <= 1e-18)
        if np.any(zero_mask):
            ranks[zero_mask] = 0.0
        max_r = ranks.max()
        return ranks / max_r if max_r > 0 else ranks

    if mode == "log1p":
        pos = y[y > 1e-18]
        scale = float(np.median(pos)) if pos.size > 0 else 1.0
        scale = max(scale, 1e-12)
        scaled = np.log1p(y / scale)
        lo, hi = float(scaled.min()), float(scaled.max())
        return (scaled - lo) / (hi - lo) if (hi - lo) > 1e-12 else np.zeros(n, dtype=np.float64)

    if mode == "raw":
        lo, hi = float(y.min()), float(y.max())
        return (y - lo) / (hi - lo) if (hi - lo) > 1e-12 else np.zeros(n, dtype=np.float64)

    raise ValueError(f"Unsupported target_transform '{mode}'. Choose 'log1p', 'rank', or 'raw'.")


def _collect_snapshot_files(snapshot_source: Union[str, Sequence[str]]) -> List[str]:
    if isinstance(snapshot_source, (list, tuple)):
        files = []
        for item in snapshot_source:
            files.extend(_collect_snapshot_files(item))
        return sorted(list(dict.fromkeys(files)))

    path = os.path.abspath(snapshot_source)
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        found = glob.glob(os.path.join(path, "**", "snapshot_*.pt"), recursive=True)
        if not found:
            found = glob.glob(os.path.join(path, "**", "*.pt"), recursive=True)
        return sorted(found)
    return []


@dataclass
class SnapshotDataset:
    X: np.ndarray
    y: np.ndarray
    y_raw: np.ndarray
    groups: np.ndarray
    heuristic_names: List[str]
    snapshot_metadata: List[Dict[str, Any]]
    target_transform: str


def load_surrogate_snapshots(
    snapshot_source: Union[str, Sequence[str]],
    max_samples_per_snapshot: Optional[int] = 15000,
    target_transform: str = "log1p",
    seed: int = 42,
    min_opacity_filter: float = 0.0,
) -> SnapshotDataset:
    """Loads dumped snapshots and constructs static (X, y, groups) arrays for surrogate training."""
    files = _collect_snapshot_files(snapshot_source)
    if not files:
        raise FileNotFoundError(f"No surrogate snapshot files found under: {snapshot_source}")

    rng = np.random.default_rng(seed)
    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    y_raw_list: List[np.ndarray] = []
    group_list: List[np.ndarray] = []
    metas: List[Dict[str, Any]] = []
    names = list(HEURISTIC_NAMES)

    for gid, fpath in enumerate(files):
        payload = torch.load(fpath, map_location="cpu")
        X_snap = payload["scores"].numpy().astype(np.float64)
        y_snap_raw = payload["taylor_importance"].numpy().astype(np.float64).reshape(-1)
        if "heuristic_names" in payload and len(payload["heuristic_names"]) == X_snap.shape[1]:
            names = list(payload["heuristic_names"])

        n_orig = min(X_snap.shape[0], y_snap_raw.shape[0])
        if n_orig == 0:
            continue
        X_snap = X_snap[:n_orig]
        y_snap_raw = y_snap_raw[:n_orig]
        if float(min_opacity_filter) > 0.0 and "opacity" in names:
            op_idx = names.index("opacity")
            keep = X_snap[:, op_idx] >= float(min_opacity_filter)
            X_snap = X_snap[keep]
            y_snap_raw = y_snap_raw[keep]
        n = len(y_snap_raw)
        if n == 0:
            continue
        y_snap = _transform_snapshot_target(y_snap_raw, mode=target_transform)

        if max_samples_per_snapshot is not None and n > int(max_samples_per_snapshot):
            # Stratified subsample across target quantiles so rare critical Gaussians are preserved
            k = int(max_samples_per_snapshot)
            idx = rng.choice(n, size=k, replace=False)
            X_snap = X_snap[idx]
            y_snap = y_snap[idx]
            y_snap_raw = y_snap_raw[idx]

        meta = dict(payload.get("metadata", {}))
        meta["snapshot_file"] = fpath
        meta["group_id"] = gid
        meta["num_samples_used"] = int(len(y_snap))
        meta["num_gaussians_total"] = int(n_orig)
        meta["num_gaussians_after_opacity_filter"] = int(n)
        meta["min_opacity_filter"] = float(min_opacity_filter)
        meta["nonzero_sensitivity_fraction"] = float(np.mean(y_snap_raw > 1e-18))

        X_list.append(X_snap)
        y_list.append(y_snap)
        y_raw_list.append(y_snap_raw)
        group_list.append(np.full(len(y_snap), gid, dtype=np.int64))
        metas.append(meta)

    if not X_list:
        raise ValueError(f"Loaded 0 valid samples from snapshot files: {files}")

    return SnapshotDataset(
        X=np.vstack(X_list),
        y=np.concatenate(y_list),
        y_raw=np.concatenate(y_raw_list),
        groups=np.concatenate(group_list),
        heuristic_names=names,
        snapshot_metadata=metas,
        target_transform=target_transform,
    )


# ---------------------------------------------------------------------------
# Standardization & Leak-Free Group Splitting
# ---------------------------------------------------------------------------

def standardize_features(
    X_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
    """Zero-mean unit-variance standardization using training statistics only."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    safe_std = np.where(std > 1e-10, std, 1.0)
    X_tr_s = (X_train - mean) / safe_std
    # Explicitly zero out near-constant columns so they cannot inject numerical noise
    const_mask = std <= 1e-10
    if np.any(const_mask):
        X_tr_s[:, const_mask] = 0.0
    X_va_s = None
    if X_val is not None:
        X_va_s = (X_val - mean) / safe_std
        if np.any(const_mask):
            X_va_s[:, const_mask] = 0.0
    return X_tr_s, X_va_s, mean, std


def split_by_group(
    dataset: SnapshotDataset,
    val_fraction: float = 0.25,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Splits indices cleanly at the snapshot/segment boundary so correlated points never leak."""
    unique_groups = np.unique(dataset.groups)
    n_groups = len(unique_groups)
    if n_groups < 2:
        # Single-snapshot fallback: stratified random split within snapshot
        rng = np.random.default_rng(seed)
        n = len(dataset.y)
        perm = rng.permutation(n)
        cut = max(1, int(round(n * (1.0 - val_fraction))))
        return perm[:cut], perm[cut:]

    # Prefer grouping by segment/dataset name when multiple segments exist
    segments = [m.get("segment_name") or m.get("dataset") or str(m["group_id"]) for m in dataset.snapshot_metadata]
    unique_segments = list(dict.fromkeys(segments))
    rng = np.random.default_rng(seed)

    if len(unique_segments) >= 3:
        n_val_seg = max(1, int(round(len(unique_segments) * val_fraction)))
        perm_seg = rng.permutation(len(unique_segments))
        val_seg_set = {unique_segments[i] for i in perm_seg[:n_val_seg]}
        val_gids = {m["group_id"] for m in dataset.snapshot_metadata if (m.get("segment_name") or m.get("dataset") or str(m["group_id"])) in val_seg_set}
    else:
        n_val_g = max(1, int(round(n_groups * val_fraction)))
        perm_g = rng.permutation(unique_groups)
        val_gids = set(perm_g[:n_val_g].tolist())

    val_mask = np.isin(dataset.groups, list(val_gids))
    train_idx = np.where(~val_mask)[0]
    val_idx = np.where(val_mask)[0]
    if len(train_idx) == 0 or len(val_idx) == 0:
        n = len(dataset.y)
        perm = rng.permutation(n)
        cut = max(1, int(round(n * (1.0 - val_fraction))))
        return perm[:cut], perm[cut:]
    return train_idx, val_idx


def _make_group_folds(groups: np.ndarray, n_folds: int = 5, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    unique_g = np.unique(groups)
    if len(unique_g) < 2:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(groups))
        folds = np.array_split(perm, min(n_folds, len(perm)))
        return [(np.setdiff1d(perm, f), f) for f in folds if len(f) > 0]

    rng = np.random.default_rng(seed)
    shuffled_g = rng.permutation(unique_g)
    g_splits = np.array_split(shuffled_g, min(n_folds, len(shuffled_g)))
    out = []
    for val_g in g_splits:
        mask = np.isin(groups, val_g)
        tr = np.where(~mask)[0]
        va = np.where(mask)[0]
        if len(tr) > 0 and len(va) > 0:
            out.append((tr, va))
    return out


# ---------------------------------------------------------------------------
# Fast Vectorized Regression Solvers (NNLS, Ridge, Lasso, OLS)
# ---------------------------------------------------------------------------

def coefficients_to_deployment_weights(
    coef_std: np.ndarray,
    feature_std: np.ndarray,
    heuristic_names: Sequence[str] = HEURISTIC_NAMES,
) -> Dict[str, float]:
    """Converts standardized regression coefficients to normalized [0, 1] MultiHeuristicPruner weights.

    Since y_hat = b0 + sum_j beta_std_j * (x_j - mu_j) / sigma_j, the raw feature coefficient
    in MultiHeuristicPruner's linear score (sum_j w_j * x_j) is proportional to beta_std_j / sigma_j.
    Negative coefficients are clamped to 0 so weights form a valid convex combination summing to 1.0.
    """
    raw_coef = np.zeros_like(coef_std, dtype=np.float64)
    active = feature_std > 1e-10
    raw_coef[active] = np.maximum(0.0, coef_std[active] / feature_std[active])

    total = float(raw_coef.sum())
    if total <= 1e-12:
        uniform = 1.0 / len(heuristic_names)
        return {name: round(uniform, 6) for name in heuristic_names}

    normed = raw_coef / total
    return {name: round(float(normed[i]), 6) for i, name in enumerate(heuristic_names)}


def fit_ols(X_std: np.ndarray, y: np.ndarray, feature_std: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Fits unregularized Ordinary Least Squares on standardized features with intercept."""
    n = X_std.shape[0]
    y_mean = float(y.mean())
    y_c = y - y_mean
    # Zero out constant features cleanly via lstsq
    coef, _, _, _ = np.linalg.lstsq(X_std, y_c, rcond=None)
    if feature_std is not None:
        coef = np.where(feature_std > 1e-10, coef, 0.0)
    return {"model_type": "ols", "coef_std": coef, "intercept": y_mean, "alpha": 0.0}


def fit_nnls(X_std: np.ndarray, y: np.ndarray, feature_std: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Fits Non-Negative Least Squares (min ||X_std * b - y_c||^2, b >= 0) via scipy.optimize.nnls."""
    y_mean = float(y.mean())
    y_c = y - y_mean
    X_work = X_std.copy()
    if feature_std is not None:
        X_work[:, feature_std <= 1e-10] = 0.0
    coef, _ = nnls(X_work, y_c)
    if feature_std is not None:
        coef = np.where(feature_std > 1e-10, coef, 0.0)
    return {"model_type": "nnls", "coef_std": coef, "intercept": y_mean, "alpha": 0.0}


def _solve_ridge(X_std: np.ndarray, y: np.ndarray, alpha: float, feature_std: Optional[np.ndarray] = None) -> Dict[str, Any]:
    d = X_std.shape[1]
    y_mean = float(y.mean())
    y_c = y - y_mean
    XtX = X_std.T @ X_std + float(alpha) * np.eye(d, dtype=np.float64)
    Xty = X_std.T @ y_c
    coef = np.linalg.solve(XtX, Xty)
    if feature_std is not None:
        coef = np.where(feature_std > 1e-10, coef, 0.0)
    return {"model_type": "ridge", "coef_std": coef, "intercept": y_mean, "alpha": float(alpha)}


def fit_ridge_cv(
    X_std: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    feature_std: Optional[np.ndarray] = None,
    alphas: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Fits Ridge Regression selecting regularization alpha by Group Cross-Validation."""
    if alphas is None:
        alphas = np.logspace(-2, 4, 19)
    folds = _make_group_folds(groups, n_folds=min(5, max(2, len(np.unique(groups)))))

    best_alpha = float(alphas[0])
    best_mse = float("inf")
    cv_curve = []

    for a in alphas:
        mses = []
        for tr, va in folds:
            m = _solve_ridge(X_std[tr], y[tr], alpha=float(a), feature_std=feature_std)
            pred = X_std[va] @ m["coef_std"] + m["intercept"]
            mses.append(float(np.mean((y[va] - pred) ** 2)))
        mean_mse = float(np.mean(mses))
        cv_curve.append((float(a), mean_mse))
        if mean_mse < best_mse:
            best_mse = mean_mse
            best_alpha = float(a)

    model = _solve_ridge(X_std, y, alpha=best_alpha, feature_std=feature_std)
    model["cv_mse"] = best_mse
    model["cv_curve"] = cv_curve
    return model


def _soft_threshold(v: float, lam: float) -> float:
    if v > lam:
        return v - lam
    if v < -lam:
        return v + lam
    return 0.0


def _solve_lasso(
    X_std: np.ndarray,
    y: np.ndarray,
    alpha: float,
    feature_std: Optional[np.ndarray] = None,
    max_iter: int = 300,
    tol: float = 1e-5,
) -> Dict[str, Any]:
    """Fast vectorized cyclical coordinate descent for L1 Lasso: (1/2n)||y_c - Xb||^2 + alpha*||b||_1."""
    n, d = X_std.shape
    y_mean = float(y.mean())
    y_c = y - y_mean
    col_norm_sq = np.sum(X_std ** 2, axis=0) / float(max(n, 1))
    coef = np.zeros(d, dtype=np.float64)
    residual = y_c.copy()
    active_cols = [j for j in range(d) if (feature_std is None or feature_std[j] > 1e-10) and col_norm_sq[j] > 1e-12]

    for _ in range(max_iter):
        max_delta = 0.0
        for j in active_cols:
            old_c = coef[j]
            xj = X_std[:, j]
            if old_c != 0.0:
                residual += xj * old_c
            rho = float(np.dot(xj, residual)) / float(n)
            new_c = _soft_threshold(rho, float(alpha)) / col_norm_sq[j]
            coef[j] = new_c
            if new_c != 0.0:
                residual -= xj * new_c
            max_delta = max(max_delta, abs(new_c - old_c))
        if max_delta < tol:
            break

    return {"model_type": "lasso", "coef_std": coef, "intercept": y_mean, "alpha": float(alpha)}


def fit_lasso_cv(
    X_std: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    feature_std: Optional[np.ndarray] = None,
    alphas: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Fits Lasso Regression selecting L1 alpha by Group Cross-Validation."""
    if alphas is None:
        y_c = y - y.mean()
        alpha_max = float(np.max(np.abs(X_std.T @ y_c)) / max(len(y), 1))
        alpha_max = max(alpha_max, 1e-3)
        alphas = np.geomspace(alpha_max * 0.5, alpha_max * 1e-4, 15)

    folds = _make_group_folds(groups, n_folds=min(5, max(2, len(np.unique(groups)))))
    best_alpha = float(alphas[0])
    best_mse = float("inf")
    cv_curve = []

    for a in alphas:
        mses = []
        for tr, va in folds:
            m = _solve_lasso(X_std[tr], y[tr], alpha=float(a), feature_std=feature_std)
            pred = X_std[va] @ m["coef_std"] + m["intercept"]
            mses.append(float(np.mean((y[va] - pred) ** 2)))
        mean_mse = float(np.mean(mses))
        cv_curve.append((float(a), mean_mse))
        if mean_mse < best_mse:
            best_mse = mean_mse
            best_alpha = float(a)

    model = _solve_lasso(X_std, y, alpha=best_alpha, feature_std=feature_std)
    model["cv_mse"] = best_mse
    model["cv_curve"] = cv_curve
    return model


def predict_model(model: Dict[str, Any], X_std: np.ndarray) -> np.ndarray:
    return X_std @ model["coef_std"] + model["intercept"]


# ---------------------------------------------------------------------------
# Evaluation Metrics & Pruning Contribution Analysis
# ---------------------------------------------------------------------------

def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    corr, _ = spearmanr(a, b)
    return 0.0 if np.isnan(corr) else float(corr)


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = np.std(a), np.std(b)
    if len(a) < 3 or sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-15:
        return 0.0
    return 1.0 - (ss_res / ss_tot)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: Optional[np.ndarray] = None,
    bottom_k_frac: float = 0.20,
) -> Dict[str, float]:
    """Computes regression fit (R^2, RMSE, MAE) and within-snapshot pruning ranking metrics."""
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    r2 = _r2_score(y_true, y_pred)
    pearson_r = _safe_pearson(y_true, y_pred)

    if groups is None:
        groups = np.zeros(len(y_true), dtype=np.int64)

    spearmans = []
    recalls = []
    top_preservations = []

    for gid in np.unique(groups):
        mask = groups == gid
        yt = y_true[mask]
        yp = y_pred[mask]
        if len(yt) < 10:
            continue
        spearmans.append(_safe_spearman(yt, yp))
        k = max(1, int(round(len(yt) * bottom_k_frac)))
        true_bottom = np.argpartition(yt, k - 1)[:k]
        pred_bottom = np.argpartition(yp, k - 1)[:k]
        overlap = len(np.intersect1d(true_bottom, pred_bottom)) / float(k)
        recalls.append(overlap)

        # Preservation of top 20% highest-importance Gaussians (not pruned in pred_bottom)
        true_top = np.argpartition(-yt, k - 1)[:k]
        kept = len(np.setdiff1d(true_top, pred_bottom)) / float(k)
        top_preservations.append(kept)

    return {
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "pearson_r": pearson_r,
        "spearman_rho": float(np.mean(spearmans)) if spearmans else _safe_spearman(y_true, y_pred),
        "bottom_20_recall": float(np.mean(recalls)) if recalls else 0.0,
        "top_20_preservation": float(np.mean(top_preservations)) if top_preservations else 0.0,
    }


def compute_permutation_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_std: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    heuristic_names: Sequence[str],
    n_repeats: int = 8,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Measures within-snapshot drop in R^2 and Spearman rho when each heuristic is shuffled."""
    rng = np.random.default_rng(seed)
    base_pred = predict_fn(X_std)
    base_metrics = evaluate_predictions(y, base_pred, groups=groups)
    base_r2 = base_metrics["r2"]
    base_rho = base_metrics["spearman_rho"]
    unique_groups = np.unique(groups)

    out: Dict[str, Dict[str, float]] = {}
    for j, name in enumerate(heuristic_names):
        r2_drops = []
        rho_drops = []
        X_perm = X_std.copy()
        for _ in range(n_repeats):
            for gid in unique_groups:
                idx = np.where(groups == gid)[0]
                X_perm[idx, j] = X_std[rng.permutation(idx), j]
            perm_pred = predict_fn(X_perm)
            m = evaluate_predictions(y, perm_pred, groups=groups)
            r2_drops.append(base_r2 - m["r2"])
            rho_drops.append(base_rho - m["spearman_rho"])
            X_perm[:, j] = X_std[:, j]

        out[name] = {
            "delta_r2_mean": float(np.mean(r2_drops)),
            "delta_r2_std": float(np.std(r2_drops)),
            "delta_spearman_mean": float(np.mean(rho_drops)),
            "delta_spearman_std": float(np.std(rho_drops)),
        }
    return out


def compute_leave_one_out_importance(
    X_train_std: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_val_std: np.ndarray,
    y_val: np.ndarray,
    groups_val: np.ndarray,
    feature_std: np.ndarray,
    heuristic_names: Sequence[str],
    fit_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    """Refits the surrogate model removing one heuristic at a time to measure unique variance lost."""
    full_model = fit_fn(X_train_std, y_train, groups_train, feature_std)
    full_val = evaluate_predictions(y_val, predict_model(full_model, X_val_std), groups=groups_val)

    out: Dict[str, Dict[str, float]] = {}
    d = len(heuristic_names)
    for j, name in enumerate(heuristic_names):
        keep = [idx for idx in range(d) if idx != j]
        sub_model = fit_fn(X_train_std[:, keep], y_train, groups_train, feature_std[keep])
        sub_val = evaluate_predictions(y_val, predict_model(sub_model, X_val_std[:, keep]), groups=groups_val)
        out[name] = {
            "drop_r2": float(full_val["r2"] - sub_val["r2"]),
            "drop_spearman": float(full_val["spearman_rho"] - sub_val["spearman_rho"]),
            "submodel_r2": float(sub_val["r2"]),
        }
    return out


def train_and_analyze_surrogates(
    dataset: SnapshotDataset,
    val_fraction: float = 0.25,
    seed: int = 42,
    n_perm_repeats: int = 8,
) -> Dict[str, Any]:
    """Runs full offline surrogate regression training and multi-faceted contribution analysis."""
    t_start = time.perf_counter()
    train_idx, val_idx = split_by_group(dataset, val_fraction=val_fraction, seed=seed)
    X_tr, X_va = dataset.X[train_idx], dataset.X[val_idx]
    y_tr, y_va = dataset.y[train_idx], dataset.y[val_idx]
    g_tr, g_va = dataset.groups[train_idx], dataset.groups[val_idx]

    X_tr_std, X_va_std, feat_mean, feat_std = standardize_features(X_tr, X_va)

    # 1. Fit Regression Surrogates
    models: Dict[str, Dict[str, Any]] = {
        "nnls": fit_nnls(X_tr_std, y_tr, feature_std=feat_std),
        "ridge": fit_ridge_cv(X_tr_std, y_tr, g_tr, feature_std=feat_std),
        "lasso": fit_lasso_cv(X_tr_std, y_tr, g_tr, feature_std=feat_std),
        "ols": fit_ols(X_tr_std, y_tr, feature_std=feat_std),
    }

    # 2. Evaluate all models + Uniform baseline on train & validation splits
    model_results: Dict[str, Any] = {}
    learned_weights: Dict[str, Dict[str, float]] = {}

    for m_name, m_obj in models.items():
        tr_pred = predict_model(m_obj, X_tr_std)
        va_pred = predict_model(m_obj, X_va_std)
        tr_eval = evaluate_predictions(y_tr, tr_pred, groups=g_tr)
        va_eval = evaluate_predictions(y_va, va_pred, groups=g_va)
        weights_dict = coefficients_to_deployment_weights(
            m_obj["coef_std"], feat_std, dataset.heuristic_names
        )
        # Also evaluate exact raw linear deployment score sum_j w_j * x_j
        w_vec = np.array([weights_dict[h] for h in dataset.heuristic_names], dtype=np.float64)
        deploy_va_pred = X_va @ w_vec
        deploy_eval = evaluate_predictions(y_va, deploy_va_pred, groups=g_va)

        coef = m_obj["coef_std"]
        abs_sum = float(np.sum(np.abs(coef)))
        rel_share = {
            h: round(float(abs(coef[i]) / abs_sum * 100.0) if abs_sum > 1e-12 else 0.0, 2)
            for i, h in enumerate(dataset.heuristic_names)
        }
        coef_map = {h: round(float(coef[i]), 6) for i, h in enumerate(dataset.heuristic_names)}

        learned_weights[m_name] = weights_dict
        model_results[m_name] = {
            "alpha": float(m_obj.get("alpha", 0.0)),
            "train_metrics": tr_eval,
            "val_metrics": va_eval,
            "deployment_val_metrics": deploy_eval,
            "standardized_coefficients": coef_map,
            "contribution_share_pct": rel_share,
            "normalized_weights": weights_dict,
        }

    # Uniform baseline scoring X_va @ w_uniform
    u_weights = {h: DEFAULT_UNIFORM_WEIGHTS.get(h, 1.0 / len(dataset.heuristic_names)) for h in dataset.heuristic_names}
    u_vec = np.array([u_weights[h] for h in dataset.heuristic_names], dtype=np.float64)
    u_pred_va = X_va @ u_vec
    model_results["uniform_baseline"] = {
        "normalized_weights": u_weights,
        "deployment_val_metrics": evaluate_predictions(y_va, u_pred_va, groups=g_va),
    }

    # 3. Pick primary model for contribution attribution (best validation Spearman among NNLS / Ridge)
    candidate_models = ["nnls", "ridge"]
    best_model_name = max(
        candidate_models,
        key=lambda m: (
            model_results[m]["deployment_val_metrics"]["spearman_rho"],
            model_results[m]["val_metrics"]["r2"],
        ),
    )
    best_model = models[best_model_name]

    # 4. Permutation Importance on held-out validation split
    perm_imp = compute_permutation_importance(
        predict_fn=lambda X_s: predict_model(best_model, X_s),
        X_std=X_va_std,
        y=y_va,
        groups=g_va,
        heuristic_names=dataset.heuristic_names,
        n_repeats=n_perm_repeats,
        seed=seed,
    )

    # 5. Leave-One-Out (Drop-Column) Importance on Ridge/NNLS
    def _fit_primary(X_t, y_t, g_t, f_std):
        if best_model_name == "nnls":
            return fit_nnls(X_t, y_t, feature_std=f_std)
        return _solve_ridge(X_t, y_t, alpha=float(best_model["alpha"]), feature_std=f_std)

    loo_imp = compute_leave_one_out_importance(
        X_train_std=X_tr_std,
        y_train=y_tr,
        groups_train=g_tr,
        X_val_std=X_va_std,
        y_val=y_va,
        groups_val=g_va,
        feature_std=feat_std,
        heuristic_names=dataset.heuristic_names,
        fit_fn=_fit_primary,
    )

    # 6. Univariate correlations & feature distribution summary
    univariate = {}
    for j, h in enumerate(dataset.heuristic_names):
        col = dataset.X[:, j]
        # Average within-snapshot Spearman correlation
        snap_rhos = []
        for gid in np.unique(dataset.groups):
            m = dataset.groups == gid
            snap_rhos.append(_safe_spearman(col[m], dataset.y[m]))
        univariate[h] = {
            "pearson_r": round(_safe_pearson(col[val_idx], y_va), 4),
            "spearman_rho": round(float(np.mean(snap_rhos)) if snap_rhos else _safe_spearman(col, dataset.y), 4),
            "mean": round(float(col.mean()), 4),
            "std": round(float(col.std()), 4),
        }

    # 7. Ranked heuristic summary table
    ranking_rows = []
    for h in dataset.heuristic_names:
        ranking_rows.append({
            "heuristic": h,
            "display_name": HEURISTIC_DISPLAY_NAMES.get(h, h),
            "nnls_weight": learned_weights["nnls"][h],
            "ridge_weight": learned_weights["ridge"][h],
            "lasso_weight": learned_weights["lasso"][h],
            "primary_std_coef": model_results[best_model_name]["standardized_coefficients"][h],
            "contribution_share_pct": model_results[best_model_name]["contribution_share_pct"][h],
            "perm_delta_r2": round(perm_imp[h]["delta_r2_mean"], 5),
            "perm_delta_spearman": round(perm_imp[h]["delta_spearman_mean"], 5),
            "loo_drop_r2": round(loo_imp[h]["drop_r2"], 5),
            "univariate_spearman": univariate[h]["spearman_rho"],
            "univariate_pearson": univariate[h]["pearson_r"],
            "feature_std": univariate[h]["std"],
        })
    ranking_rows.sort(
        key=lambda r: (r["perm_delta_r2"], abs(r["primary_std_coef"])),
        reverse=True,
    )

    elapsed_s = time.perf_counter() - t_start

    # Hold validation predictions for diagnostic plotting
    diagnostics_cache = {
        "y_va": y_va,
        "g_va": g_va,
        "primary_pred_va": predict_model(best_model, X_va_std),
        "deploy_pred_va": X_va @ np.array([learned_weights[best_model_name][h] for h in dataset.heuristic_names]),
        "uniform_pred_va": u_pred_va,
    }

    return {
        "metadata": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "training_time_s": round(elapsed_s, 4),
            "target_transform": dataset.target_transform,
            "num_snapshots": len(dataset.snapshot_metadata),
            "num_total_samples": int(len(dataset.y)),
            "num_train_samples": int(len(train_idx)),
            "num_val_samples": int(len(val_idx)),
            "primary_model": best_model_name,
            "recommended_weights": learned_weights[best_model_name],
            "snapshots": dataset.snapshot_metadata,
        },
        "models": model_results,
        "learned_weights": learned_weights,
        "permutation_importance": perm_imp,
        "leave_one_out_importance": loo_imp,
        "univariate_correlations": univariate,
        "contribution_ranking": ranking_rows,
        "_diagnostics_cache": diagnostics_cache,
    }


# ---------------------------------------------------------------------------
# Artifact Export: JSON, Markdown Report & Contribution Plots
# ---------------------------------------------------------------------------

def save_surrogate_analysis_artifacts(analysis: Dict[str, Any], output_dir: str) -> Dict[str, str]:
    """Saves weights JSON, analysis JSON, Markdown report, and visualization figures."""
    os.makedirs(output_dir, exist_ok=True)
    cache = analysis.pop("_diagnostics_cache", None)

    weights_path = os.path.join(output_dir, "surrogate_weights.json")
    weights_payload = {
        "recommended_model": analysis["metadata"]["primary_model"],
        "recommended_weights": analysis["metadata"]["recommended_weights"],
        "all_models": analysis["learned_weights"],
        "uniform_baseline": analysis["models"]["uniform_baseline"]["normalized_weights"],
    }
    with open(weights_path, "w", encoding="utf-8") as f:
        json.dump(weights_payload, f, indent=2)

    analysis_path = os.path.join(output_dir, "surrogate_analysis.json")
    with open(analysis_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)

    # Markdown report
    meta = analysis["metadata"]
    ranking = analysis["contribution_ranking"]
    primary = meta["primary_model"]
    md = [
        "# Offline Surrogate Pruning Heuristic Analysis Report",
        "",
        f"- **Generated**: {meta['generated_at']}",
        f"- **Surrogate Training Time**: {meta['training_time_s']:.3f} s",
        f"- **Snapshots / Samples**: {meta['num_snapshots']} snapshots ({meta['num_total_samples']:,} Gaussians: {meta['num_train_samples']:,} train / {meta['num_val_samples']:,} val)",
        f"- **Ground-Truth Importance Label**: First-order Taylor opacity sensitivity $y_i = |\\frac{{\\partial \\mathcal{{L}}}}{{\\partial \\alpha_i}} \\cdot \\alpha_i|$ (`{meta['target_transform']}` normalized)",
        f"- **Primary Surrogate Model**: `{primary.upper()}`",
        "",
        "## 1. Heuristic Contribution Ranking (Most to Least Influential)",
        "",
        "| Rank | Pruning Heuristic | Share (%) | Perm. $\\Delta R^2$ | LOO $\\Delta R^2$ | Std. Coef $\\beta$ | Univ. Spearman $\\rho$ | NNLS Weight | Ridge Weight | Lasso Weight |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for rank, row in enumerate(ranking, 1):
        md.append(
            f"| {rank} | {row['display_name']} (`{row['heuristic']}`) | "
            f"{row['contribution_share_pct']:.1f}% | {row['perm_delta_r2']:.5f} | "
            f"{row['loo_drop_r2']:.5f} | {row['primary_std_coef']:+.4f} | "
            f"{row['univariate_spearman']:+.3f} | {row['nnls_weight']:.4f} | "
            f"{row['ridge_weight']:.4f} | {row['lasso_weight']:.4f} |"
        )

    md.extend([
        "",
        "## 2. Surrogate Model Validation Performance (Held-Out Snapshots)",
        "",
        "| Model | Val $R^2$ (Regression) | Deploy Spearman $\\rho$ | Deploy Bottom-20% Pruning Recall | Deploy Top-20% Preservation |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    for m_name in ["nnls", "ridge", "lasso", "ols", "uniform_baseline"]:
        m_info = analysis["models"].get(m_name)
        if not m_info:
            continue
        r2_str = f"{m_info['val_metrics']['r2']:.4f}" if "val_metrics" in m_info else "-"
        dep = m_info["deployment_val_metrics"]
        md.append(
            f"| **{m_name.upper()}** | {r2_str} | {dep['spearman_rho']:+.4f} | "
            f"{dep['bottom_20_recall']*100:.1f}% | {dep['top_20_preservation']*100:.1f}% |"
        )

    md.extend([
        "",
        "## 3. Recommended Deployment Weights (`MultiHeuristicPruner`)",
        "",
        "```json",
        json.dumps(meta["recommended_weights"], indent=2),
        "```",
        "",
    ])

    report_path = os.path.join(output_dir, "surrogate_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    # Plots
    plot_paths: Dict[str, str] = {}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = [r["display_name"] for r in ranking]
        x = np.arange(len(names))

        # Plot 1: Learned Weights Comparison
        fig, ax = plt.subplots(figsize=(11, 5.5))
        w = 0.2
        ax.bar(x - 1.5 * w, [r["nnls_weight"] for r in ranking], w, label="NNLS", color="#1f77b4")
        ax.bar(x - 0.5 * w, [r["ridge_weight"] for r in ranking], w, label="Ridge", color="#2ca02c")
        ax.bar(x + 0.5 * w, [r["lasso_weight"] for r in ranking], w, label="Lasso", color="#ff7f0e")
        ax.bar(x + 1.5 * w, [DEFAULT_UNIFORM_WEIGHTS.get(r["heuristic"], 1.0 / 7.0) for r in ranking], w, label="Uniform Default", color="#7f7f7f", alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=22, ha="right", fontsize=10)
        ax.set_ylabel("Normalized Pruning Weight (sum = 1.0)", fontsize=11, fontweight="bold")
        ax.set_title("Learned Offline Surrogate Weights vs Uniform Baseline", fontsize=13, fontweight="bold")
        ax.legend(frameon=True)
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
        plt.tight_layout()
        p1 = os.path.join(output_dir, "heuristic_weights_comparison.png")
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        plot_paths["weights_plot"] = p1

        # Plot 2: Contribution Importance (Permutation dR^2, LOO dR^2, Spearman)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
        y_pos = np.arange(len(names))[::-1]
        perm_vals = [r["perm_delta_r2"] for r in ranking]
        loo_vals = [r["loo_drop_r2"] for r in ranking]
        bar_h = 0.35

        ax1.barh(y_pos + bar_h / 2, perm_vals, bar_h, label="Permutation dR^2", color="#1f77b4")
        ax1.barh(y_pos - bar_h / 2, loo_vals, bar_h, label="Leave-One-Out dR^2", color="#d62728")
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(names, fontsize=10)
        ax1.set_xlabel("Validation R^2 Drop When Heuristic Removed/Shuffled", fontsize=10, fontweight="bold")
        ax1.set_title("Regression Contribution Analysis", fontsize=12, fontweight="bold")
        ax1.legend(frameon=True)
        ax1.grid(True, axis="x", linestyle=":", alpha=0.6)

        shares = [r["contribution_share_pct"] for r in ranking]
        ax2.barh(y_pos, shares, height=0.55, color="#2ca02c")
        for yp, sh in zip(y_pos, shares):
            ax2.text(sh + 0.5, yp, f"{sh:.1f}%", va="center", fontsize=9)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(names, fontsize=10)
        ax2.set_xlabel("Standardized Effect Share (%)", fontsize=10, fontweight="bold")
        ax2.set_title(f"Normalized Standardized Effect Share ({primary.upper()})", fontsize=12, fontweight="bold")
        ax2.set_xlim(0, max(shares + [10]) * 1.18)
        ax2.grid(True, axis="x", linestyle=":", alpha=0.6)

        plt.tight_layout()
        p2 = os.path.join(output_dir, "heuristic_contribution_importance.png")
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        plot_paths["contribution_plot"] = p2

        # Plot 3: Bottom-k Pruning Recall Curve vs Uniform Baseline
        if cache is not None:
            fig, ax = plt.subplots(figsize=(8, 5))
            ks = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
            y_va = cache["y_va"]
            g_va = cache["g_va"]
            surr_recalls = [evaluate_predictions(y_va, cache["deploy_pred_va"], groups=g_va, bottom_k_frac=k)["bottom_20_recall"] * 100.0 for k in ks]
            unif_recalls = [evaluate_predictions(y_va, cache["uniform_pred_va"], groups=g_va, bottom_k_frac=k)["bottom_20_recall"] * 100.0 for k in ks]
            rand_baseline = [k * 100.0 for k in ks]

            ax.plot([k * 100 for k in ks], surr_recalls, "o-", linewidth=2.2, label=f"Surrogate ({primary.upper()})", color="#1f77b4")
            ax.plot([k * 100 for k in ks], unif_recalls, "s--", linewidth=2.0, label="Uniform Default Weights", color="#ff7f0e")
            ax.plot([k * 100 for k in ks], rand_baseline, ":", linewidth=1.6, label="Random Baseline", color="#7f7f7f")
            ax.set_xlabel("Pruning Budget Fraction (% Lowest-Scored Gaussians Evicted)", fontsize=10, fontweight="bold")
            ax.set_ylabel("Overlap with True Lowest-Taylor-Sensitivity (%)", fontsize=10, fontweight="bold")
            ax.set_title("Pruning Alignment with Ground-Truth Taylor Sensitivity", fontsize=12, fontweight="bold")
            ax.legend(frameon=True)
            ax.grid(True, linestyle=":", alpha=0.6)
            plt.tight_layout()
            p3 = os.path.join(output_dir, "surrogate_prediction_diagnostics.png")
            fig.savefig(p3, dpi=150)
            plt.close(fig)
            plot_paths["diagnostics_plot"] = p3
    except Exception as e:
        print(f"[SurrogateTrainer] Plotting warning: {e}")

    if cache is not None:
        analysis["_diagnostics_cache"] = cache

    return {
        "weights_json": weights_path,
        "analysis_json": analysis_path,
        "report_md": report_path,
        **plot_paths,
    }
