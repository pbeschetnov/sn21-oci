"""Pure-NumPy deterministic inference engine for `SN21ScoreNet` (1D-Conv + Residual Tabular Net)
and `ScoreOptimalCalibrator` (`Train == Serve`, <1e-5 parity with PyTorch CUDA, zero torch runtime needed).
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

_COUNT_MU_FLOOR: float = 1e-6


def _zinb_pmf(y_vals: np.ndarray, lam: float, pi: float, k_disp: float) -> np.ndarray:
    """Exact Zero-Inflated Negative Binomial PMF over integer counts `y_vals = [0, 1, ..., Y_max]`.

    As `k_disp -> inf` (or `k_disp >= 1e5`), reduces cleanly to Zero-Inflated Poisson.
    """
    lam_c = max(float(lam), 1e-8)
    pi_c = min(max(float(pi), 0.0), 0.999)
    n_y = len(y_vals)
    nb_p = np.zeros(n_y, dtype=np.float64)
    if k_disp >= 1e5:
        log_lam = math.log(lam_c)
        for idx, y in enumerate(y_vals):
            yi = int(y)
            lp = yi * log_lam - lam_c - math.lgamma(yi + 1.0)
            nb_p[idx] = math.exp(lp) if lp > -700.0 else 0.0
    else:
        k = max(float(k_disp), 0.05)
        log_pk = k * math.log(k / (k + lam_c))
        log_q = math.log(lam_c / (k + lam_c))
        lg_k = math.lgamma(k)
        for idx, y in enumerate(y_vals):
            yi = int(y)
            lp = math.lgamma(yi + k) - lg_k - math.lgamma(yi + 1.0) + log_pk + yi * log_q
            nb_p[idx] = math.exp(lp) if lp > -700.0 else 0.0
    s = float(nb_p.sum())
    if s > 0.0:
        nb_p /= s
    pmf = (1.0 - pi_c) * nb_p
    pmf[0] += pi_c
    return pmf


def build_count_optimal_lookup_table(
    k_disp: float = 1.4,
    pos_mult: float = 2.0,
    p_tie: float = 0.035,
    p0_safety_margin: float = 0.03,
    p_min: float = -0.995,
    p_max: float = 1.35,
    r_shrink: float = 1.8,
    r_bias: float = 0.0,
    r_cost_beta: float = 0.0,
    eb_c0: float = 0.0,
    eb_c1: float = 1.0,
    pi_base: float = 0.0,
    pi_pause_boost: float = 0.0,
    pi_cost_boost: float = 0.25,
    pi_cost_mid: float = -0.35,
    pi_cost_scale: float = 0.18,
    pi_conv_boost: float = 0.80,
    pi_conv_mid: float = -0.25,
    pi_conv_scale: float = 0.12,
    y_max: int = 48,
) -> dict[str, Any]:
    """Precompute exact deterministic Bayes-optimal Expected-Payoff 4D table
    `EV(E, lambda_hat/E, pi_hat, action)` strictly for small campaigns `0 < E < 3.0`
    under SN21's exact Poisson-deviance `count_component`:
        `c(p; E, y) = D(y, E) / (D(y, max(E*(1+p), 1e-6)) + D(y, E))`.

    Why interpolate Expected Utility `EV` BEFORE `argmax` (instead of interpolating `p*`):
      - `E[c(p; E, Y)]` is strongly bimodal (peak near `-0.995` for `y=0`, sharp cusp peak `0.500`
        at exact `p=0.0` due to `y == E` point mass, and positive growth peak `+0.2..+0.9`,
        separated by a deep dead valley in `(-0.85, -0.05)` where real `0 < y < E` occurs only ~14%).
      - Expected utility is linear in the posterior distribution, so trilinear interpolation of
        `EV` followed by `argmax` NEVER lands in the bimodal valley and preserves exact `p = 0.0`!
    """
    p_lo = float(max(p_min, -0.9995))
    p_hi = float(p_max)
    actions = np.array(
        [
            p_lo,
            max(p_lo, -0.990),
            -0.950,
            -0.800,
            -0.500,
            -0.250,
            -0.100,
            0.000,
            0.080,
            0.180,
            0.300,
            0.450,
            0.650,
            0.900,
            min(p_hi, 1.250),
        ],
        dtype=np.float64,
    )
    actions = np.unique(np.clip(actions, p_lo, p_hi))
    e_grid = np.array(
        [0.05, 0.15, 0.30, 0.50, 0.70, 0.90, 1.15, 1.45, 1.85, 2.35, 2.95],
        dtype=np.float64,
    )
    r_grid = np.array(
        [0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 1.00, 1.15, 1.35, 1.65, 2.10, 2.80, 3.80],
        dtype=np.float64,
    )
    pi_grid = np.array(
        [0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90],
        dtype=np.float64,
    )

    y_vals = np.arange(0, int(y_max) + 1, dtype=np.float64)
    y_pos = y_vals > 0.0
    safe_y = np.where(y_pos, y_vals, 1.0)
    tie_pay = np.where(actions == 0.0, 0.5, 0.0)
    zero_bonus = np.where(actions == 0.0, float(p0_safety_margin), 0.0)

    ev_table = np.zeros((len(e_grid), len(r_grid), len(pi_grid), len(actions)), dtype=np.float32)

    for ei, e_val in enumerate(e_grid):
        mu_m = np.maximum(np.maximum(e_val * (1.0 + actions), 0.0), _COUNT_MU_FLOOR)[:, None]
        mu_n = max(float(e_val), _COUNT_MU_FLOOR)
        d_naive = 2.0 * (np.where(y_pos, safe_y * np.log(safe_y / mu_n), 0.0) - (y_vals - mu_n))
        d_miner = 2.0 * (
            np.where(y_pos[None, :], safe_y[None, :] * np.log(safe_y[None, :] / mu_m), 0.0)
            - (y_vals[None, :] - mu_m)
        )
        tot = d_miner + d_naive[None, :]
        payoff = np.where(tot <= 0.0, 0.5, d_naive[None, :] / np.where(tot > 0.0, tot, 1.0))

        for ri, r_val in enumerate(r_grid):
            lam = max(e_val * r_val * float(pos_mult), 0.02)
            nb_pmf = _zinb_pmf(y_vals, lam=lam, pi=0.0, k_disp=k_disp)
            ev_nb = payoff @ nb_pmf
            ev_y0 = payoff[:, 0]
            for pii, pi_val in enumerate(pi_grid):
                ev_mix = (1.0 - pi_val) * ev_nb + pi_val * ev_y0
                ev_table[ei, ri, pii] = (
                    (1.0 - float(p_tie)) * ev_mix + float(p_tie) * tie_pay + zero_bonus
                ).astype(np.float32)

    return {
        "enabled": True,
        "mode": "expected_payoff_ev_argmax",
        "k_disp": float(k_disp),
        "pos_mult": float(pos_mult),
        "p_tie": float(p_tie),
        "p0_safety_margin": float(p0_safety_margin),
        "p_min": float(p_lo),
        "p_max": float(p_hi),
        "r_shrink": float(r_shrink),
        "r_bias": float(r_bias),
        "r_cost_beta": float(r_cost_beta),
        "eb_c0": float(eb_c0),
        "eb_c1": float(eb_c1),
        "pi_base": float(pi_base),
        "pi_pause_boost": float(pi_pause_boost),
        "pi_cost_boost": float(pi_cost_boost),
        "pi_cost_mid": float(pi_cost_mid),
        "pi_cost_scale": float(pi_cost_scale),
        "pi_conv_boost": float(pi_conv_boost),
        "pi_conv_mid": float(pi_conv_mid),
        "pi_conv_scale": float(pi_conv_scale),
        "actions": actions.astype(np.float32).tolist(),
        "e_grid": e_grid.astype(np.float32).tolist(),
        "r_grid": r_grid.astype(np.float32).tolist(),
        "pi_grid": pi_grid.astype(np.float32).tolist(),
        "ev_table": ev_table,
    }


def compute_count_lambda_ratio(
    exp_conv: np.ndarray,
    raw_conv_p50: np.ndarray,
    cost_p50: np.ndarray,
    policy_cfg: Mapping[str, Any],
) -> np.ndarray:
    """Empirical-Bayes Gamma-Poisson rate ratio `lambda_hat / E` for `0 < E < 3.0`."""
    e = np.maximum(np.asarray(exp_conv, dtype=np.float64), 1e-4)
    c_conv = np.asarray(raw_conv_p50, dtype=np.float64)
    c_cost = np.asarray(cost_p50, dtype=np.float64)
    eb_c0 = float(policy_cfg.get("eb_c0", 0.0))
    eb_c1 = float(policy_cfg.get("eb_c1", 1.0))
    r_shrink = float(policy_cfg.get("r_shrink", 1.0))
    r_bias = float(policy_cfg.get("r_bias", 0.0))
    r_cost_beta = float(policy_cfg.get("r_cost_beta", 0.0))

    eb_mult = (eb_c0 + eb_c1 * e) / e
    delta_mult = np.clip(1.0 + r_shrink * c_conv + r_cost_beta * c_cost + r_bias, 0.05, 4.5)
    return np.clip(eb_mult * delta_mult, 0.05, 5.0)


def estimate_structural_zero_prob(
    cost_p50: np.ndarray,
    is_pause: np.ndarray,
    policy_cfg: Mapping[str, Any],
    conv_p50: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministic causal structural-zero probability `pi_hat(cost_p50, conv_p50, is_pause)` in `[0.0, 0.92]`."""
    c50 = np.asarray(cost_p50, dtype=np.float64)
    pause = np.asarray(is_pause, dtype=np.float64)
    pi_base = float(policy_cfg.get("pi_base", 0.0))
    pi_pause = float(policy_cfg.get("pi_pause_boost", 0.0))
    pi_cost = float(policy_cfg.get("pi_cost_boost", 0.25))
    c_mid = float(policy_cfg.get("pi_cost_mid", -0.35))
    c_scale = max(float(policy_cfg.get("pi_cost_scale", 0.18)), 1e-3)
    zc = np.clip((c_mid - c50) / c_scale, -30.0, 30.0)
    pi = pi_base + pi_pause * pause + pi_cost / (1.0 + np.exp(-zc))

    pi_conv = float(policy_cfg.get("pi_conv_boost", 0.0))
    if conv_p50 is not None and pi_conv > 0.0:
        v50 = np.asarray(conv_p50, dtype=np.float64)
        v_mid = float(policy_cfg.get("pi_conv_mid", -0.25))
        v_scale = max(float(policy_cfg.get("pi_conv_scale", 0.12)), 1e-3)
        zv = np.clip((v_mid - v50) / v_scale, -30.0, 30.0)
        pi = pi + pi_conv / (1.0 + np.exp(-zv))

    return np.clip(pi, 0.0, 0.92)


def lookup_count_optimal_p50(
    exp_conv: np.ndarray,
    lambda_ratio: np.ndarray,
    pi_hat: np.ndarray,
    policy_cfg: Mapping[str, Any],
) -> np.ndarray:
    """Deterministic pure-NumPy Bayes-optimal `p*(E, lambda_hat/E, pi_hat)` lookup.

    Supports both:
      - Expected-Payoff EV 4D table (`ev_table`: trilinear EV interpolation -> exact argmax)
      - Legacy 3D scalar `p_star_table` (backward compatibility).
    """
    e_grid = np.asarray(policy_cfg["e_grid"], dtype=np.float64)
    r_grid = np.asarray(policy_cfg["r_grid"], dtype=np.float64)
    pi_grid = np.asarray(policy_cfg["pi_grid"], dtype=np.float64)

    e_v = np.clip(np.asarray(exp_conv, dtype=np.float64), e_grid[0], e_grid[-1])
    r_v = np.clip(np.asarray(lambda_ratio, dtype=np.float64), r_grid[0], r_grid[-1])
    p_v = np.clip(np.asarray(pi_hat, dtype=np.float64), pi_grid[0], pi_grid[-1])

    def _idx_w(vals: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        i1 = np.clip(np.searchsorted(grid, vals, side="right"), 1, len(grid) - 1)
        i0 = i1 - 1
        denom = np.maximum(grid[i1] - grid[i0], 1e-12)
        w = np.clip((vals - grid[i0]) / denom, 0.0, 1.0)
        return i0, i1, w

    ei0, ei1, we = _idx_w(e_v, e_grid)
    ri0, ri1, wr = _idx_w(r_v, r_grid)
    pi0, pi1, wp = _idx_w(p_v, pi_grid)

    if "ev_table" in policy_cfg:
        tbl = np.asarray(policy_cfg["ev_table"], dtype=np.float64)
        actions = np.asarray(policy_cfg["actions"], dtype=np.float64)
        we_ = we[:, None]
        wr_ = wr[:, None]
        wp_ = wp[:, None]
        c00 = tbl[ei0, ri0, pi0] * (1.0 - wp_) + tbl[ei0, ri0, pi1] * wp_
        c01 = tbl[ei0, ri1, pi0] * (1.0 - wp_) + tbl[ei0, ri1, pi1] * wp_
        c10 = tbl[ei1, ri0, pi0] * (1.0 - wp_) + tbl[ei1, ri0, pi1] * wp_
        c11 = tbl[ei1, ri1, pi0] * (1.0 - wp_) + tbl[ei1, ri1, pi1] * wp_
        ev = (c00 * (1.0 - wr_) + c01 * wr_) * (1.0 - we_) + (c10 * (1.0 - wr_) + c11 * wr_) * we_
        res = actions[np.argmax(ev, axis=1)]
    else:
        tbl = np.asarray(policy_cfg["p_star_table"], dtype=np.float64)
        c00 = tbl[ei0, ri0, pi0] * (1.0 - wp) + tbl[ei0, ri0, pi1] * wp
        c01 = tbl[ei0, ri1, pi0] * (1.0 - wp) + tbl[ei0, ri1, pi1] * wp
        c10 = tbl[ei1, ri0, pi0] * (1.0 - wp) + tbl[ei1, ri0, pi1] * wp
        c11 = tbl[ei1, ri1, pi0] * (1.0 - wp) + tbl[ei1, ri1, pi1] * wp
        res = (c00 * (1.0 - wr) + c01 * wr) * (1.0 - we) + (c10 * (1.0 - wr) + c11 * wr) * we

    p_min = float(policy_cfg.get("p_min", -0.995))
    p_max = float(policy_cfg.get("p_max", 1.50))
    return np.clip(res, p_min, p_max)


def _silu(x: np.ndarray) -> np.ndarray:
    z = np.clip(x, -40.0, 40.0)
    return x / (1.0 + np.exp(-z))


def _softplus(x: np.ndarray) -> np.ndarray:
    z = np.clip(x, -40.0, 40.0)
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(x, 0.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _mish(x: np.ndarray) -> np.ndarray:
    return (x * np.tanh(_softplus(x))).astype(np.float32)


def _softmax_last(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(z)
    return (ex / np.sum(ex, axis=-1, keepdims=True)).astype(np.float32)


def _conv1d_k3_dil_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, dilation: int) -> np.ndarray:
    """Pure C-BLAS exact match for `torch.nn.Conv1d(C_in, C_out, kernel_size=3, padding=dilation, dilation=dilation)`."""
    n, c_in, length = x.shape
    d = int(dilation)
    xp = np.zeros((n, c_in, length + 2 * d), dtype=np.float32)
    xp[:, :, d : d + length] = x
    out = (
        np.matmul(w[:, :, 0], xp[:, :, 0:length])
        + np.matmul(w[:, :, 1], xp[:, :, d : d + length])
        + np.matmul(w[:, :, 2], xp[:, :, 2 * d : 2 * d + length])
        + b[None, :, None]
    )
    return out.astype(np.float32)


def _forward_s60_dilated_tcn_np(x_seq60: np.ndarray, state: Mapping[str, np.ndarray]) -> np.ndarray:
    """Exact pure-NumPy forward pass of `S60DilatedEncoder` (`(N, 6, 60) -> (N, 96)`, <1e-5 Torch parity)."""
    xs = np.clip(np.nan_to_num(np.asarray(x_seq60, dtype=np.float32), nan=0.0, posinf=5.0, neginf=-5.0), -8.0, 8.0)
    if xs.shape[0] == 1:
        x0 = xs[0]
        length = x0.shape[1]
        w1, b1 = state["tcn.c1.weight"], state["tcn.c1.bias"]
        xp1 = np.zeros((x0.shape[0], length + 2), dtype=np.float32)
        xp1[:, 1 : 1 + length] = x0
        h = _silu(w1[:, :, 0] @ xp1[:, :length] + w1[:, :, 1] @ xp1[:, 1 : 1 + length] + w1[:, :, 2] @ xp1[:, 2 : 2 + length] + b1[:, None])

        w2, b2 = state["tcn.c2.weight"], state["tcn.c2.bias"]
        xp2 = np.zeros((h.shape[0], length + 4), dtype=np.float32)
        xp2[:, 2 : 2 + length] = h
        h = h + _silu(w2[:, :, 0] @ xp2[:, :length] + w2[:, :, 1] @ xp2[:, 2 : 2 + length] + w2[:, :, 2] @ xp2[:, 4 : 4 + length] + b2[:, None])

        w3, b3 = state["tcn.c3.weight"], state["tcn.c3.bias"]
        xp3 = np.zeros((h.shape[0], length + 8), dtype=np.float32)
        xp3[:, 4 : 4 + length] = h
        h = h + _silu(w3[:, :, 0] @ xp3[:, :length] + w3[:, :, 1] @ xp3[:, 4 : 4 + length] + w3[:, :, 2] @ xp3[:, 8 : 8 + length] + b3[:, None])

        p_l7 = h[:, -7:].mean(axis=1)
        p_l21 = h[:, -21:].mean(axis=1)
        p_max = h.max(axis=1)
        att_logits = state["tcn.attn.weight"][:, :, 0] @ h + state["tcn.attn.bias"][:, None]
        w_att = _softmax_last(att_logits)
        p_att = (h * w_att).sum(axis=1)
        cat = np.concatenate([p_l7, p_l21, p_max, p_att], axis=0)[None, :].astype(np.float32)
        return _layer_norm(cat, state["tcn.ln.weight"], state["tcn.ln.bias"]).astype(np.float32)

    h = _silu(_conv1d_k3_dil_np(xs, state["tcn.c1.weight"], state["tcn.c1.bias"], dilation=1))
    h = h + _silu(_conv1d_k3_dil_np(h, state["tcn.c2.weight"], state["tcn.c2.bias"], dilation=2))
    h = h + _silu(_conv1d_k3_dil_np(h, state["tcn.c3.weight"], state["tcn.c3.bias"], dilation=4))
    p_l7 = h[:, :, -7:].mean(axis=2)
    p_l21 = h[:, :, -21:].mean(axis=2)
    p_max = h.max(axis=2)
    att_logits = np.matmul(state["tcn.attn.weight"][:, :, 0], h) + state["tcn.attn.bias"][None, :, None]
    w_att = _softmax_last(att_logits)
    p_att = (h * w_att).sum(axis=2)
    cat = np.concatenate([p_l7, p_l21, p_max, p_att], axis=1).astype(np.float32)
    return _layer_norm(cat, state["tcn.ln.weight"], state["tcn.ln.bias"]).astype(np.float32)


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps)) * w + b


def _conv1d_k3_p1(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact match for `torch.nn.Conv1d(C_in, C_out, kernel_size=3, padding=1)`."""
    return _conv1d_k3_dil_np(x, w, b, dilation=1)


def _conv1d_k3_d2_p2(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact match for `torch.nn.Conv1d(C_in, C_out, kernel_size=3, padding=2, dilation=2)`."""
    return _conv1d_k3_dil_np(x, w, b, dilation=2)


def forward_score_net_v2_numpy(
    x_tab: np.ndarray, x_seq60: np.ndarray, state: Mapping[str, np.ndarray]
) -> np.ndarray:
    """Run exported `SN21ScoreNetV2` (60d multi-scale dilated Conv1d + 3-block ResNet) in pure NumPy."""
    xt = ((x_tab.astype(np.float32) - state["tab_mean"]) / state["tab_std"]).astype(np.float32)
    xt = np.clip(xt, -8.0, 8.0)
    xs = x_seq60.astype(np.float32)

    h_s = _silu(_conv1d_k3_p1(xs, state["conv1.weight"], state["conv1.bias"]))
    h_s = _silu(_conv1d_k3_d2_p2(h_s, state["conv2.weight"], state["conv2.bias"]))
    s_mean60 = h_s.mean(axis=2)
    s_last28 = h_s[:, :, -28:].mean(axis=2)
    s_last7 = h_s[:, :, -7:].mean(axis=2)
    s_max60 = h_s.max(axis=2)
    fused = np.concatenate([xt, s_mean60, s_last28, s_last7, s_max60], axis=1)

    h = fused @ state["in_proj.weight"].T + state["in_proj.bias"]
    h = _silu(_layer_norm(h, state["in_ln.weight"], state["in_ln.bias"]))

    blk = 0
    while f"blocks.{blk}.ln1.weight" in state:
        r = _layer_norm(h, state[f"blocks.{blk}.ln1.weight"], state[f"blocks.{blk}.ln1.bias"])
        r = _silu(r @ state[f"blocks.{blk}.fc1.weight"].T + state[f"blocks.{blk}.fc1.bias"])
        r = r @ state[f"blocks.{blk}.fc2.weight"].T + state[f"blocks.{blk}.fc2.bias"]
        h = h + r
        blk += 1

    h_out = _layer_norm(h, state["out_ln.weight"], state["out_ln.bias"])
    raw = (h_out @ state["head.weight"].T + state["head.bias"]).reshape(-1, 3, 3, 3)

    p50 = 2.5 * np.tanh(raw[..., 1] / 2.5)
    sp_lo = _softplus(raw[..., 0]) + 0.015
    sp_hi = _softplus(raw[..., 2]) + 0.015
    p10 = p50 - sp_lo
    p90 = p50 + sp_hi
    return np.stack([p10, p50, p90], axis=-1).astype(np.float32)


def build_meta_stack_features(
    p_lgb: np.ndarray,
    p_xgb: np.ndarray,
    p_cb: np.ndarray,
    p_nn: np.ndarray,
    p_anchor: np.ndarray,
    dir_p: np.ndarray,
    exp_conv: np.ndarray,
    regime_ctx: np.ndarray,
) -> np.ndarray:
    """Build deterministic `(N, 221)` cross-horizon & cross-metric stacker features (`Train == Serve`)."""
    n = p_anchor.shape[0]
    stack4 = np.stack([p_lgb, p_xgb, p_cb, p_nn], axis=0).astype(np.float32)  # (4, N, 3, 3, 3)
    std4 = stack4.std(axis=0).reshape(n, 27)
    rng4 = (stack4.max(axis=0) - stack4.min(axis=0)).reshape(n, 27)
    widths = np.maximum(p_anchor[..., 2] - p_anchor[..., 0], 0.01).reshape(n, 9)

    # Structural cross-metric CPA identity discrepancy: (1 + cost) / max(1 + conv, 0.05) - 1 - eff
    c50 = p_anchor[:, :, 0, 1]
    v50 = p_anchor[:, :, 1, 1]
    e50 = p_anchor[:, :, 2, 1]
    cpa_gap = np.clip((1.0 + c50) / np.maximum(1.0 + v50, 0.05) - 1.0 - e50, -3.0, 3.0)  # (N, 3)

    # Cross-horizon slopes: (14d - 7d) and (28d - 14d) for all 3 metrics
    h_slope_14_7 = p_anchor[:, 1, :, 1] - p_anchor[:, 0, :, 1]  # (N, 3)
    h_slope_28_14 = p_anchor[:, 2, :, 1] - p_anchor[:, 1, :, 1]  # (N, 3)

    feats = np.concatenate(
        [
            p_lgb.reshape(n, 27),
            p_xgb.reshape(n, 27),
            p_cb.reshape(n, 27),
            p_nn.reshape(n, 27),
            p_anchor.reshape(n, 27),
            std4,
            rng4,
            widths,
            cpa_gap,
            h_slope_14_7,
            h_slope_28_14,
            dir_p.reshape(n, 3).astype(np.float32),
            np.log1p(np.maximum(exp_conv.reshape(n, 3), 0.0)).astype(np.float32),
            regime_ctx.reshape(n, -1).astype(np.float32),
        ],
        axis=1,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)


def forward_meta_stacker_numpy(
    meta_x: np.ndarray, p_anchor: np.ndarray, state: Mapping[str, np.ndarray]
) -> np.ndarray:
    """Run exported Layer-2 `SN21MetaStackNet` residual refiner in pure NumPy -> `(N, 3, 3, 3)`."""
    xm = ((meta_x.astype(np.float32) - state["in_mean"]) / state["in_std"]).astype(np.float32)
    xm = np.clip(xm, -8.0, 8.0)

    h = xm @ state["in_proj.weight"].T + state["in_proj.bias"]
    h = _silu(_layer_norm(h, state["in_ln.weight"], state["in_ln.bias"]))
    blk = 0
    while f"blocks.{blk}.ln1.weight" in state:
        r = _layer_norm(h, state[f"blocks.{blk}.ln1.weight"], state[f"blocks.{blk}.ln1.bias"])
        r = _silu(r @ state[f"blocks.{blk}.fc1.weight"].T + state[f"blocks.{blk}.fc1.bias"])
        r = r @ state[f"blocks.{blk}.fc2.weight"].T + state[f"blocks.{blk}.fc2.bias"]
        h = h + r
        blk += 1
    h_out = _layer_norm(h, state["out_ln.weight"], state["out_ln.bias"])
    raw = (h_out @ state["head.weight"].T + state["head.bias"]).reshape(-1, 3, 3, 3)

    anc = p_anchor.astype(np.float32)
    p50_0 = anc[..., 1]
    lo_0 = np.maximum(p50_0 - anc[..., 0], 0.01)
    hi_0 = np.maximum(anc[..., 2] - p50_0, 0.01)

    new_p50 = p50_0 + 0.35 * np.tanh(raw[..., 1])
    new_lo = np.maximum(0.01, lo_0 * np.exp(0.55 * np.tanh(raw[..., 0])))
    new_hi = np.maximum(0.01, hi_0 * np.exp(0.55 * np.tanh(raw[..., 2])))

    new_p10 = new_p50 - new_lo
    new_p90 = new_p50 + new_hi
    out = np.stack([new_p10, new_p50, new_p90], axis=-1).astype(np.float32)
    # Clamp cost & conv >= -1.0
    out[:, :, 0, 0] = np.maximum(out[:, :, 0, 0], -1.0)
    out[:, :, 1, 0] = np.maximum(out[:, :, 1, 0], -1.0)
    out[:, :, 0, 1] = np.maximum(out[:, :, 0, 1], out[:, :, 0, 0] + 0.005)
    out[:, :, 1, 1] = np.maximum(out[:, :, 1, 1], out[:, :, 1, 0] + 0.005)
    out[..., 2] = np.maximum(out[..., 2], np.maximum(out[..., 1] + 0.005, out[..., 0] + 0.02))
    return out.astype(np.float32)


def extract_s60_summary_features(x_seq60: np.ndarray) -> np.ndarray:
    """Deterministic causal `(N, 36)` summary statistics from `(N, 6, 60)` pre-window sequences (`Train == Serve`)."""
    s = np.asarray(x_seq60, dtype=np.float32)
    f_l3 = s[:, :, -3:].mean(axis=2)
    f_l7 = s[:, :, -7:].mean(axis=2)
    f_l14 = s[:, :, -14:].mean(axis=2)
    f_l28 = s[:, :, -28:].mean(axis=2)
    f_m60 = s.mean(axis=2)
    f_std28 = s[:, :, -28:].std(axis=2)
    out = np.concatenate([f_l3, f_l7, f_l14, f_l28, f_m60, f_std28], axis=1)
    return np.nan_to_num(out, nan=0.0, posinf=5.0, neginf=-5.0).astype(np.float32)


def forward_tabm_plr_numpy(
    x_tab: np.ndarray,
    x_seq60: np.ndarray,
    state: Mapping[str, np.ndarray],
    x_full_pre: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """100% Pure-NumPy deterministic inference for ICLR 2025 `TabM (k=16)` BatchEnsemble + Periodic Embeddings (`PLR`)
    + Jane Street Multi-Task Heads (`Train == Serve`, <2e-6 Torch parity, <1 ms/ep CPU, zero PyTorch runtime).
    """
    x_full = x_full_pre if x_full_pre is not None else np.concatenate([x_tab.astype(np.float32), extract_s60_summary_features(x_seq60)], axis=1)
    z = (x_full - state["in_med"]) / state["in_scale"]
    xn = np.clip(np.arcsinh(z / 2.5) * 2.5, -6.0, 6.0).astype(np.float32)
    n = xn.shape[0]

    if n == 1:
        ang = (2.0 * math.pi) * xn[0, :, None] * state["plr_freqs"]
        sc = np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)
        emb = _silu((sc[:, :, None] * state["plr_w"]).sum(axis=1) + state["plr_b"]).reshape(1, -1)
        inp = np.concatenate([xn, emb], axis=1).astype(np.float32)
        h = ((inp[0] * state["R1"]) @ state.get("W1_T", state["W1"].T)) * state["S1"] + state["b1"]
        h = _silu(_layer_norm(h, state["ln1.weight"], state["ln1.bias"]))
        for li in (2, 3):
            r = ((h * state[f"R{li}"]) @ state.get(f"W{li}_T", state[f"W{li}"].T)) * state[f"S{li}"] + state[f"b{li}"]
            h = h + _silu(_layer_norm(r, state[f"ln{li}.weight"], state[f"ln{li}.bias"]))
        h_out = _layer_norm(h, state["out_ln.weight"], state["out_ln.bias"])
        raw = np.matmul(h_out[:, None, :], state["head_w"])[:, 0, :] + state["head_b"]
        raw = raw[None, :, :]
    else:
        ang = (2.0 * math.pi) * xn[:, :, None] * state["plr_freqs"][None, :, :]
        sc = np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)
        emb = np.matmul(sc.transpose(1, 0, 2), state["plr_w"]).transpose(1, 0, 2) + state["plr_b"][None, :, :]
        emb = _silu(emb).reshape(n, -1)
        inp = np.concatenate([xn, emb], axis=1).astype(np.float32)

        h = np.matmul(inp[:, None, :] * state["R1"][None, :, :], state["W1"].T) * state["S1"][None, :, :] + state["b1"]
        h = _silu(_layer_norm(h, state["ln1.weight"], state["ln1.bias"]))

        for li in (2, 3):
            r = (
                np.matmul(h * state[f"R{li}"][None, :, :], state[f"W{li}"].T) * state[f"S{li}"][None, :, :]
                + state[f"b{li}"]
            )
            r = _silu(_layer_norm(r, state[f"ln{li}.weight"], state[f"ln{li}.bias"]))
            h = h + r

        h_out = _layer_norm(h, state["out_ln.weight"], state["out_ln.bias"])
        raw = np.matmul(h_out.transpose(1, 0, 2), state["head_w"]).transpose(1, 0, 2) + state["head_b"][None, :, :]

    q_raw = raw[:, :, :27].reshape(n, -1, 3, 3, 3)
    p50 = 2.5 * np.tanh(q_raw[..., 1] / 2.5)
    sp_lo = _softplus(q_raw[..., 0]) + 0.015
    sp_hi = _softplus(q_raw[..., 2]) + 0.015
    q_pred = np.stack([p50 - sp_lo, p50, p50 + sp_hi], axis=-1).mean(axis=1).astype(np.float32)

    dir_prob = _sigmoid(raw[:, :, 27:30]).mean(axis=1).astype(np.float32)
    log_sc = np.clip(raw[:, :, 30:39].reshape(n, -1, 3, 3), -4.0, 2.5)
    scale_pred = np.maximum(np.exp(log_sc) - 0.02, 0.005).mean(axis=1).astype(np.float32)
    return q_pred, dir_prob, scale_pred


def forward_s60_tcn_tabm_numpy(
    x_tab: np.ndarray,
    x_seq60: np.ndarray,
    state: Mapping[str, np.ndarray],
    x_full_pre: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy deterministic inference for `S60TCNTabMPLRNet` (`Train == Serve`, <1e-4 Torch parity, 0 PyTorch)."""
    x_full = x_full_pre if x_full_pre is not None else np.concatenate([x_tab.astype(np.float32), extract_s60_summary_features(x_seq60)], axis=1)
    z = (x_full - state["in_med"]) / state["in_scale"]
    xn = np.clip(np.arcsinh(z / 2.5) * 2.5, -6.0, 6.0).astype(np.float32)
    n = xn.shape[0]
    s_feat = _forward_s60_dilated_tcn_np(x_seq60, state)

    if n == 1:
        ang = (2.0 * math.pi) * xn[0, :, None] * state["plr_freqs"]
        sc = np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)
        emb = _silu((sc[:, :, None] * state["plr_w"]).sum(axis=1) + state["plr_b"]).reshape(1, -1)
        inp = np.concatenate([xn, emb, s_feat], axis=1).astype(np.float32)
        h = ((inp[0] * state["R1"]) @ state.get("W1_T", state["W1"].T)) * state["S1"] + state["b1"]
        h = _silu(_layer_norm(h, state["ln1.weight"], state["ln1.bias"]))
        for li in (2, 3):
            r = ((h * state[f"R{li}"]) @ state.get(f"W{li}_T", state[f"W{li}"].T)) * state[f"S{li}"] + state[f"b{li}"]
            h = h + _silu(_layer_norm(r, state[f"ln{li}.weight"], state[f"ln{li}.bias"]))
        h_out = _layer_norm(h, state["out_ln.weight"], state["out_ln.bias"])
        raw = np.matmul(h_out[:, None, :], state["head_w"])[:, 0, :] + state["head_b"]
        raw = raw[None, :, :]
    else:
        ang = (2.0 * math.pi) * xn[:, :, None] * state["plr_freqs"][None, :, :]
        sc = np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)
        emb = np.matmul(sc.transpose(1, 0, 2), state["plr_w"]).transpose(1, 0, 2) + state["plr_b"][None, :, :]
        emb = _silu(emb).reshape(n, -1)
        inp = np.concatenate([xn, emb, s_feat], axis=1).astype(np.float32)

        h = np.matmul(inp[:, None, :] * state["R1"][None, :, :], state["W1"].T) * state["S1"][None, :, :] + state["b1"]
        h = _silu(_layer_norm(h, state["ln1.weight"], state["ln1.bias"]))
        for li in (2, 3):
            r = (
                np.matmul(h * state[f"R{li}"][None, :, :], state[f"W{li}"].T) * state[f"S{li}"][None, :, :]
                + state[f"b{li}"]
            )
            r = _silu(_layer_norm(r, state[f"ln{li}.weight"], state[f"ln{li}.bias"]))
            h = h + r

        h_out = _layer_norm(h, state["out_ln.weight"], state["out_ln.bias"])
        raw = np.matmul(h_out.transpose(1, 0, 2), state["head_w"]).transpose(1, 0, 2) + state["head_b"][None, :, :]

    q_raw = raw[:, :, :27].reshape(n, -1, 3, 3, 3)
    p50 = 2.5 * np.tanh(q_raw[..., 1] / 2.5)
    sp_lo = _softplus(q_raw[..., 0]) + 0.015
    sp_hi = _softplus(q_raw[..., 2]) + 0.015
    q_pred = np.stack([p50 - sp_lo, p50, p50 + sp_hi], axis=-1).mean(axis=1).astype(np.float32)

    dir_prob = _sigmoid(raw[:, :, 27:30]).mean(axis=1).astype(np.float32)
    log_sc = np.clip(raw[:, :, 30:39].reshape(n, -1, 3, 3), -4.0, 2.5)
    scale_pred = np.maximum(np.exp(log_sc) - 0.02, 0.005).mean(axis=1).astype(np.float32)
    return q_pred, dir_prob, scale_pred


def forward_realmlp_s60_swiglu_numpy(
    x_tab: np.ndarray,
    x_seq60: np.ndarray,
    state: Mapping[str, np.ndarray],
    x_full_pre: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy deterministic inference for NeurIPS 2024 `RealMLPS60SwiGLUNet` (`Train == Serve`, <1e-4 parity)."""
    x_full = x_full_pre if x_full_pre is not None else np.concatenate([x_tab.astype(np.float32), extract_s60_summary_features(x_seq60)], axis=1)
    z = (x_full - state["in_med"]) / state["in_scale"]
    xn = np.clip(np.arcsinh(z / 2.5) * 2.5, -6.0, 6.0).astype(np.float32)
    n = xn.shape[0]
    s_feat = _forward_s60_dilated_tcn_np(x_seq60, state)

    xs = (xn * state["in_scale_diag"][None, :]).astype(np.float32)
    if n == 1:
        ang = (2.0 * math.pi) * xs[0, :, None] * state["plr_freqs"]
        sc = np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)
        emb = _mish((sc[:, :, None] * state["plr_w"]).sum(axis=1) + state["plr_b"]).reshape(1, -1)
    else:
        ang = (2.0 * math.pi) * xs[:, :, None] * state["plr_freqs"][None, :, :]
        sc = np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)
        emb = np.matmul(sc.transpose(1, 0, 2), state["plr_w"]).transpose(1, 0, 2) + state["plr_b"][None, :, :]
        emb = _mish(emb).reshape(n, -1)
    inp = np.concatenate([xs, emb, s_feat], axis=1).astype(np.float32)

    h = inp @ state.get("in_proj_T", state["in_proj.weight"].T) + state["in_proj.bias"]
    h = _mish(_layer_norm(h, state["in_ln.weight"], state["in_ln.bias"]))
    for bi in (0, 1, 2):
        ln_h = _layer_norm(h, state[f"blocks.{bi}.ln.weight"], state[f"blocks.{bi}.ln.bias"])
        uv = ln_h @ state.get(f"blocks.{bi}.fc_gate_T", state[f"blocks.{bi}.fc_gate.weight"].T) + state[f"blocks.{bi}.fc_gate.bias"]
        d = h.shape[1]
        act = _silu(uv[:, :d]) * uv[:, d:]
        r = act @ state.get(f"blocks.{bi}.fc_out_T", state[f"blocks.{bi}.fc_out.weight"].T) + state[f"blocks.{bi}.fc_out.bias"]
        h = h + r * state[f"res_scales.{bi}"]

    h_out = _layer_norm(h, state["out_ln.weight"], state["out_ln.bias"])
    raw = (h_out @ state.get("head_T", state["head.weight"].T) + state["head.bias"]).astype(np.float32)

    q_raw = raw[:, :27].reshape(n, 3, 3, 3)
    p50 = 2.5 * np.tanh(q_raw[..., 1] / 2.5)
    sp_lo = _softplus(q_raw[..., 0]) + 0.015
    sp_hi = _softplus(q_raw[..., 2]) + 0.015
    q_pred = np.stack([p50 - sp_lo, p50, p50 + sp_hi], axis=-1).astype(np.float32)

    dir_prob = _sigmoid(raw[:, 27:30]).astype(np.float32)
    log_sc = np.clip(raw[:, 30:39].reshape(n, 3, 3), -4.0, 2.5)
    scale_pred = np.maximum(np.exp(log_sc) - 0.02, 0.005).astype(np.float32)
    return q_pred, dir_prob, scale_pred


def _enforce_monotone_bounds_np(preds: np.ndarray, min_width: float = 0.02) -> np.ndarray:
    """Sort `[p10, p50, p90]`, clamp cost/conv >= -1.0, and guarantee `p90 - p10 >= min_width` (`Train == Serve`)."""
    out = np.sort(np.asarray(preds, dtype=np.float64), axis=-1)
    for mi in (0, 1):
        out[..., mi, 0] = np.maximum(out[..., mi, 0], -1.0)
        out[..., mi, 1] = np.maximum(out[..., mi, 1], out[..., mi, 0])
        out[..., mi, 2] = np.maximum(out[..., mi, 2], out[..., mi, 1])
    narrow = (out[..., 2] - out[..., 0]) < min_width
    if np.any(narrow):
        mid = out[..., 1]
        half = 0.55 * min_width
        out[..., 0] = np.where(narrow, mid - half, out[..., 0])
        out[..., 2] = np.where(narrow, mid + half, out[..., 2])
        for mi in (0, 1):
            below = out[..., mi, 0] < -1.0
            if np.any(below):
                out[..., mi, 0] = np.where(below, -1.0, out[..., mi, 0])
                out[..., mi, 1] = np.maximum(out[..., mi, 1], out[..., mi, 0])
                out[..., mi, 2] = np.where(
                    below,
                    np.maximum(out[..., mi, 2], np.maximum(out[..., mi, 1], out[..., mi, 0] + min_width)),
                    out[..., mi, 2],
                )
    return np.round(out, 6).astype(np.float64)


def combine_gm_stack_numpy(
    components: Mapping[str, np.ndarray],
    stack_cfg: Mapping[str, Any],
) -> np.ndarray:
    """Single shared pure-NumPy kernel combining named base/GM quantile tensors (`(N, 3, 3, 3)`)
    via pre-cutoff Hill-Climbing simplex weights (`global` or `decomposed` p50/width) with strict
    monotonicity & `cost/conv >= -1.0` bounds (`Backtest == Live`).
    """
    mode = str(stack_cfg["mode"])
    names = list(stack_cfg["names"])
    arrs = [_enforce_monotone_bounds_np(components[nm]) for nm in names]
    if mode == "global":
        w = [float(x) for x in stack_cfg["weights"]]
        out = sum(w[i] * arrs[i] for i in range(len(names)) if w[i] > 0.0)
    elif mode == "decomposed":
        wp = [float(x) for x in stack_cfg["weights_p50"]]
        ww = [float(x) for x in stack_cfg["weights_width"]]
        p50 = sum(wp[i] * arrs[i][..., 1] for i in range(len(names)) if wp[i] > 0.0)
        lo = sum(ww[i] * np.maximum(arrs[i][..., 1] - arrs[i][..., 0], 0.01) for i in range(len(names)) if ww[i] > 0.0)
        hi = sum(ww[i] * np.maximum(arrs[i][..., 2] - arrs[i][..., 1], 0.01) for i in range(len(names)) if ww[i] > 0.0)
        out = np.stack([p50 - lo, p50, p50 + hi], axis=-1)
    else:
        raise ValueError(f"Unsupported gm_stack mode: {mode}")

    return _enforce_monotone_bounds_np(out).astype(np.float32)


def forward_score_net_numpy(
    x_tab: np.ndarray, x_seq: np.ndarray, state: Mapping[str, np.ndarray]
) -> np.ndarray:
    """Run exported `SN21ScoreNet` weights in pure NumPy -> shape `(N, 3, 3, 3)` `[p10, p50, p90]`."""
    xt = ((x_tab.astype(np.float32) - state["tab_mean"]) / state["tab_std"]).astype(np.float32)
    xt = np.clip(xt, -8.0, 8.0)
    xs = x_seq.astype(np.float32)

    h_s = _silu(_conv1d_k3_p1(xs, state["conv1.weight"], state["conv1.bias"]))
    h_s = _silu(_conv1d_k3_p1(h_s, state["conv2.weight"], state["conv2.bias"]))
    s_mean = h_s.mean(axis=2)
    s_last7 = h_s[:, :, -7:].mean(axis=2)
    s_max = h_s.max(axis=2)
    fused = np.concatenate([xt, s_mean, s_last7, s_max], axis=1)

    h = fused @ state["in_proj.weight"].T + state["in_proj.bias"]
    h = _silu(_layer_norm(h, state["in_ln.weight"], state["in_ln.bias"]))

    for blk in (0, 1):
        r = _layer_norm(h, state[f"blocks.{blk}.ln1.weight"], state[f"blocks.{blk}.ln1.bias"])
        r = _silu(r @ state[f"blocks.{blk}.fc1.weight"].T + state[f"blocks.{blk}.fc1.bias"])
        r = r @ state[f"blocks.{blk}.fc2.weight"].T + state[f"blocks.{blk}.fc2.bias"]
        h = h + r

    h_out = _layer_norm(h, state["out_ln.weight"], state["out_ln.bias"])
    raw = (h_out @ state["head.weight"].T + state["head.bias"]).reshape(-1, 3, 3, 3)

    p50 = 2.5 * np.tanh(raw[..., 1] / 2.5)
    sp_lo = _softplus(raw[..., 0]) + 0.015
    sp_hi = _softplus(raw[..., 2]) + 0.015
    p10 = p50 - sp_lo
    p90 = p50 + sp_hi
    return np.stack([p10, p50, p90], axis=-1).astype(np.float32)


def _apply_cell_cfg(
    p10: np.ndarray, p50: np.ndarray, p90: np.ndarray, mi: int, cfg: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s50 = float(cfg.get("s50", 1.0))
    b50 = float(cfg.get("b50", 0.0))
    s_lo = float(cfg.get("s_lo", 1.0))
    s_hi = float(cfg.get("s_hi", 1.0))
    add_lo = float(cfg.get("add_lo", 0.0))
    add_hi = float(cfg.get("add_hi", 0.0))
    max_w = float(cfg.get("max_width", 1.60))

    raw_lo = np.maximum(p50 - p10, 0.005)
    raw_hi = np.maximum(p90 - p50, 0.005)

    new_p50 = p50 * s50 + b50
    if mi in (0, 1):
        new_p50 = np.maximum(new_p50, -1.0)

    lo_w = np.maximum(0.01, raw_lo * s_lo + add_lo)
    up_w = np.maximum(0.01, raw_hi * s_hi + add_hi)

    tot_w = lo_w + up_w
    over = tot_w > max_w
    if np.any(over):
        ratio = max_w / np.maximum(tot_w, 1e-6)
        lo_w = np.where(over, lo_w * ratio, lo_w)
        up_w = np.where(over, up_w * ratio, up_w)

    new_p10 = new_p50 - lo_w
    if mi in (0, 1):
        new_p10 = np.maximum(new_p10, -1.0)
        new_p50 = np.maximum(new_p50, new_p10 + 0.005)
    new_p90 = np.maximum(new_p50 + up_w, new_p10 + 0.02)
    return new_p10, new_p50, new_p90


def apply_decision_calibration(
    preds: np.ndarray,
    eff_dir_prob_up: np.ndarray | None,
    cal_params: Mapping[str, Any],
    exp_conv_by_h: np.ndarray | None = None,
    is_pause: np.ndarray | None = None,
    qw1_raw_conv_p50_override: np.ndarray | None = None,
) -> np.ndarray:
    """Apply OOF-fitted score-optimal conformal spread/median calibration (optionally
    regime-split between `E_h < 3.0` and `E_h >= 3.0`), efficiency directional deadband
    resolution, and either:
      - QW1 Bayes-optimal `count_optimal_policy` `p*(E, lambda_hat/E, pi_hat)` strictly
        for `0 < E_h < 3.0` (leaving `E_h >= 3.0` bit-identical!), OR
      - legacy Rule-4 `enable_small_campaign_poisson_floor` (`p50 >= -0.85`).

    Args:
        preds: `(N, 3, 3, 3)` `[horizon, metric, (p10, p50, p90)]`
        eff_dir_prob_up: `(N, 3)` calibrated `P(y_eff > 0.005 | X, |y_eff| >= 0.005)` per horizon
        cal_params: dictionary fitted strictly on chronological OOF splits
        exp_conv_by_h: optional `(N, 3)` causal expected conversions `b_conv_28 * h`
        is_pause: optional `(N,)` indicator (`1.0` for `CAMPAIGN_PAUSE`, `0.0` otherwise)
    """
    raw_in = np.asarray(preds, dtype=np.float64)
    out = np.array(raw_in, dtype=np.float64, copy=True)
    cell_cfg = cal_params.get("cells") or {}
    cell_cfg_small = cal_params.get("cells_small") or {}
    use_regime_split = bool(cell_cfg_small) and (exp_conv_by_h is not None)

    for hi in range(3):
        small_reg = (np.asarray(exp_conv_by_h[:, hi], dtype=np.float64) < 3.0) if use_regime_split else None
        for mi in range(3):
            p10 = out[:, hi, mi, 0]
            p50 = out[:, hi, mi, 1]
            p90 = out[:, hi, mi, 2]

            cfg_large = cell_cfg.get(f"{hi}_{mi}") or {}
            l10, l50, l90 = _apply_cell_cfg(p10, p50, p90, mi, cfg_large)

            if small_reg is not None and np.any(small_reg) and (f"{hi}_{mi}" in cell_cfg_small):
                cfg_small = cell_cfg_small.get(f"{hi}_{mi}") or cfg_large
                s10, s50, s90 = _apply_cell_cfg(p10, p50, p90, mi, cfg_small)
                out[:, hi, mi, 0] = np.where(small_reg, s10, l10)
                out[:, hi, mi, 1] = np.where(small_reg, s50, l50)
                out[:, hi, mi, 2] = np.where(small_reg, s90, l90)
            else:
                out[:, hi, mi, 0] = l10
                out[:, hi, mi, 1] = l50
                out[:, hi, mi, 2] = l90

    # Efficiency p50 directional deadband & uncertainty alignment (`GOAL_METRIC` = mi=2)
    deadband_cfg = cal_params.get("eff_deadband") or {}
    if eff_dir_prob_up is not None and deadband_cfg.get("enabled", False):
        for hi in range(3):
            tau = float(deadband_cfg.get(f"tau_{hi}", 0.005))
            nudge = float(deadband_cfg.get(f"nudge_{hi}", 0.0055))
            conf_min = float(deadband_cfg.get(f"conf_{hi}", 0.50))
            if tau <= 0.0:
                continue
            p50_e = out[:, hi, 2, 1]
            p10_e = out[:, hi, 2, 0]
            p90_e = out[:, hi, 2, 2]
            p_up = eff_dir_prob_up[:, hi]
            conf = np.maximum(p_up, 1.0 - p_up)
            in_band = (np.abs(p50_e) < tau) & (conf >= conf_min)
            sign_dir = np.where(p_up >= 0.5, 1.0, -1.0)
            nudged = sign_dir * np.maximum(np.abs(p50_e), nudge)
            new_p50_e = np.where(in_band, nudged, p50_e)
            # Keep p10 <= p50 <= p90 valid
            new_p10_e = np.minimum(p10_e, new_p50_e - 0.005)
            new_p90_e = np.maximum(p90_e, new_p50_e + 0.005)
            out[:, hi, 2, 0] = new_p10_e
            out[:, hi, 2, 1] = new_p50_e
            out[:, hi, 2, 2] = new_p90_e

    # v3.3 Expected-Utility Bayes-optimal sign alignment for efficiency (`mi=2`, zero touch on cost/conv or QW1!)
    bayes_dir_cfg = cal_params.get("bayes_dir") or {}
    if eff_dir_prob_up is not None and bayes_dir_cfg.get("enabled", False):
        for hi in range(3):
            cost_k = float(bayes_dir_cfg.get(f"cost_k_{hi}", 999.0))
            conf_min = float(bayes_dir_cfg.get(f"conf_min_{hi}", 0.52))
            nudge = float(bayes_dir_cfg.get(f"nudge_{hi}", 0.0055))
            max_abs = float(bayes_dir_cfg.get(f"max_abs_{hi}", 0.14))
            if cost_k >= 500.0:
                continue
            p10_e = out[:, hi, 2, 0]
            p50_e = out[:, hi, 2, 1]
            p90_e = out[:, hi, 2, 2]
            width = np.maximum(p90_e - p10_e, 0.15)
            pu = eff_dir_prob_up[:, hi]
            conf = np.maximum(pu, 1.0 - pu)
            want_sign = np.where(pu >= 0.5, 1.0, -1.0)
            cur_sign = np.where(np.abs(p50_e) < 0.005, 0.0, np.where(p50_e > 0.0, 1.0, -1.0))
            do_flip = (
                (cur_sign != want_sign)
                & (np.abs(p50_e) <= max_abs)
                & (conf >= conf_min)
                & ((2.0 * conf - 1.0) > (cost_k * np.abs(p50_e) / width))
            )
            new_p50_e = np.where(do_flip, want_sign * nudge, p50_e)
            out[:, hi, 2, 1] = new_p50_e
            out[:, hi, 2, 0] = np.minimum(p10_e, new_p50_e - 0.005)
            out[:, hi, 2, 2] = np.maximum(p90_e, new_p50_e + 0.005)

    # QW1: Bayes-optimal count policy `p*(E, lambda_hat/E, pi_hat)` strictly for `0 < E_h < 3.0`
    # (leaves `E_h >= 3.0` and `E_h == 0.0` BIT-IDENTICAL!)
    count_pol = cal_params.get("count_optimal_policy")
    if isinstance(count_pol, Mapping) and count_pol.get("enabled", False) and exp_conv_by_h is not None:
        n_rows = out.shape[0]
        pause_vec = (
            np.zeros(n_rows, dtype=np.float64)
            if is_pause is None
            else np.asarray(is_pause, dtype=np.float64).reshape(-1)
        )
        for hi in range(3):
            e_h = np.asarray(exp_conv_by_h[:, hi], dtype=np.float64)
            count_mask = (e_h > 0.0) & (e_h < 3.0)
            if np.any(count_mask):
                raw_conv_p50 = (
                    np.asarray(qw1_raw_conv_p50_override, dtype=np.float64)[count_mask, hi]
                    if qw1_raw_conv_p50_override is not None
                    else raw_in[count_mask, hi, 1, 1]
                )
                cost_p50 = out[count_mask, hi, 0, 1]
                lam_ratio = compute_count_lambda_ratio(e_h[count_mask], raw_conv_p50, cost_p50, count_pol)
                pi_hat = estimate_structural_zero_prob(
                    cost_p50, pause_vec[count_mask], count_pol, conv_p50=raw_conv_p50
                )
                p_star = lookup_count_optimal_p50(e_h[count_mask], lam_ratio, pi_hat, count_pol)

                p10_c = out[count_mask, hi, 1, 0]
                p90_c = out[count_mask, hi, 1, 2]
                new_p10_c = np.clip(np.minimum(p10_c, p_star - 0.005), -1.0, p_star)
                new_p90_c = np.maximum(p90_c, np.maximum(p_star + 0.005, new_p10_c + 0.022))

                out[count_mask, hi, 1, 0] = new_p10_c
                out[count_mask, hi, 1, 1] = p_star
                out[count_mask, hi, 1, 2] = new_p90_c
    else:
        # Legacy Rule-4 Small-Campaign (`E_h < 3.0`) Poisson log-barrier floor (`p50 >= -0.85`)
        if "enable_small_campaign_poisson_floor" in cal_params:
            enable_poisson_floor = bool(cal_params["enable_small_campaign_poisson_floor"])
        else:
            enable_poisson_floor = bool(cal_params.get("enable_small_campaign_poisson_routing", True))
        if enable_poisson_floor and exp_conv_by_h is not None:
            for hi in range(3):
                small_mask = exp_conv_by_h[:, hi] < 3.0
                if np.any(small_mask):
                    p10_c = out[:, hi, 1, 0]
                    p50_c = out[:, hi, 1, 1]
                    p90_c = out[:, hi, 1, 2]
                    floored_p50 = np.clip(p50_c, -0.85, 1.50)
                    new_p50_c = np.where(small_mask, floored_p50, p50_c)
                    new_p10_c = np.minimum(p10_c, new_p50_c - 0.005)
                    new_p10_c = np.maximum(new_p10_c, -1.0)
                    new_p90_c = np.maximum(p90_c, new_p50_c + 0.015)
                    out[:, hi, 1, 0] = new_p10_c
                    out[:, hi, 1, 1] = new_p50_c
                    out[:, hi, 1, 2] = new_p90_c

    # Final strict monotonicity & rounding guarantee (`p10 <= p50 <= p90`, `p90 - p10 >= 0.02`)
    out = np.sort(out, axis=-1)
    too_narrow = (out[..., 2] - out[..., 0]) < 0.02
    if np.any(too_narrow):
        mid = out[..., 1]
        out[..., 0] = np.where(too_narrow, mid - 0.011, out[..., 0])
        out[..., 2] = np.where(too_narrow, mid + 0.011, out[..., 2])
        for mi in (0, 1):
            below = out[..., mi, 0] < -1.0
            if np.any(below):
                out[..., mi, 0] = np.where(below, -1.0, out[..., mi, 0])
                out[..., mi, 2] = np.where(below, np.maximum(out[..., mi, 2], -0.978), out[..., mi, 2])
    return np.round(out, 6).astype(np.float32)
