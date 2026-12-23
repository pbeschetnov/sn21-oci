"""Exact SN21 daily-stream validator scorer (`settle_day_flow.py` + `daily_score_flow.py`
+ `episode_average.py` + `standing_method.py` + `weight_curve.py` + `count_score.py`).

Replicates the live production daily-stream scoring pipeline with <1e-9 parity
(verified against upstream `hope/scoring/settle_day_flow.py` and real `2026-12-17`
published validator receipt entries). Does NOT use weekly-era `scorer.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Iterable, Mapping

import numpy as np

METRICS: tuple[str, str, str] = (
    "cost_delta_pct",
    "conversions_delta_pct",
    "efficiency_delta_pct",
)
QUANTILES: tuple[tuple[float, str], ...] = (
    (0.1, "p10"),
    (0.5, "p50"),
    (0.9, "p90"),
)

MIN_ENTRY_SCALE: float = 0.01
GOAL_METRIC: str = "efficiency_delta_pct"
P50_GOAL_SCALE: float = 0.40
INTERVAL_WIDTH_SCALE: float = 1.0
DIRECTION_FLAT_BAND: float = 0.005

W_QUANTILE: float = 0.50
W_COVERAGE: float = 0.10
W_DIRECTION: float = 0.15
W_GOAL: float = 0.15
W_TOTAL: float = W_QUANTILE + W_COVERAGE + W_DIRECTION + W_GOAL  # 0.90

COUNT_SHARE: float = 0.50
MU_FLOOR: float = 1e-6

DAILY_STREAM_HORIZONS: tuple[int, int, int] = (7, 14, 28)
DAILY_STREAM_HORIZON_WEIGHTS: dict[str, dict[str, float]] = {
    "high": {"7": 0.20, "14": 0.35, "28": 0.45},
    "medium": {"7": 0.15, "14": 0.30, "28": 0.55},
    "low": {"7": 0.00, "14": 0.20, "28": 0.80},
}
RESOLUTION_EPISODE_WEIGHT: dict[str, float] = {
    "high": 1.0,
    "medium": 0.7,
    "low": 0.4,
}


@dataclass(frozen=True)
class CurveParams:
    """Live SN21 curve parameters (amendments 2026-07-28, 2026-09-04, 2026-09-11)."""

    score_threshold: float = -1.0  # episode_relative mode threshold
    top_share: float = 0.50
    second_share: float = 0.25
    third_share: float = 0.10
    tail_decay: float = 0.80  # live tail decay in force from 2026-09-11
    max_earners: int = 20


LIVE_CURVE_PARAMS = CurveParams()


def pinball(actual: float, pred: float, q: float) -> float:
    d = actual - pred
    return max(q * d, (q - 1.0) * d)


def entry_components(pred: Mapping, actual: Mapping[str, float | None]) -> tuple[float, float]:
    """(quantile, v1_direction) components matching `settle_day_flow.entry_components`."""
    losses: list[float] = []
    scales: list[float] = []
    dir_hits = 0
    dir_total = 0
    for m in METRICS:
        a = actual.get(m)
        if a is None:
            continue
        trio = pred.get(m)
        if trio:
            for q, key in QUANTILES:
                losses.append(pinball(float(a), float(trio[key]), q))
            scales.append(abs(float(a)))
        if a != 0:
            dir_total += 1
            p50 = float(trio["p50"]) if trio else 0.0
            if p50 != 0 and (a > 0) == (p50 > 0):
                dir_hits += 1
    if not losses:
        return 0.0, 0.0
    scale = max(sum(scales) / len(scales), MIN_ENTRY_SCALE)
    quantile = max(0.0, 1.0 - (sum(losses) / len(losses)) / scale)
    direction = (dir_hits / dir_total) if dir_total else 0.0
    return round(quantile, 6), round(direction, 6)


def score_entry_v1(pred: Mapping, actual: Mapping[str, float | None]) -> float:
    """Gate v1 formula: 0.7 * quantile + 0.3 * direction (with unrounded internal terms)."""
    losses: list[float] = []
    scales: list[float] = []
    dir_hits = 0
    dir_total = 0
    for m in METRICS:
        a = actual.get(m)
        if a is None:
            continue
        trio = pred.get(m)
        if trio:
            for q, key in QUANTILES:
                losses.append(pinball(float(a), float(trio[key]), q))
            scales.append(abs(float(a)))
        if a != 0:
            dir_total += 1
            p50 = float(trio["p50"]) if trio else 0.0
            if p50 != 0 and (a > 0) == (p50 > 0):
                dir_hits += 1
    if not losses:
        return 0.0
    scale = max(sum(scales) / len(scales), MIN_ENTRY_SCALE)
    quantile = max(0.0, 1.0 - (sum(losses) / len(losses)) / scale)
    direction = (dir_hits / dir_total) if dir_total else 0.0
    return round(0.7 * quantile + 0.3 * direction, 6)


def coverage_score_single(trio: Mapping | None, actual: float) -> float:
    if not trio:
        return 0.0
    p10, p90 = float(trio["p10"]), float(trio["p90"])
    covered = 1.0 if p10 <= actual <= p90 else 0.0
    width_penalty = min(1.0, max(0.0, p90 - p10) / INTERVAL_WIDTH_SCALE)
    return max(0.0, covered - 0.5 * width_penalty)


def goal_p50_score_single(trio: Mapping | None, actual: float) -> float:
    if not trio:
        return 0.0
    return max(0.0, 1.0 - abs(float(trio["p50"]) - actual) / P50_GOAL_SCALE)


def goal_direction_score_single(trio: Mapping | None, actual: float) -> float:
    if not trio:
        return 0.0
    p50 = float(trio["p50"])
    sp = 0 if abs(p50) < DIRECTION_FLAT_BAND else (1 if p50 > 0 else -1)
    st = 0 if abs(actual) < DIRECTION_FLAT_BAND else (1 if actual > 0 else -1)
    if sp != st:
        return 0.0
    return 0.5 if sp == 0 else 1.0


def entry_components_v2(pred: Mapping, actual: Mapping[str, float | None]) -> dict[str, float | None]:
    """Exact four spec components matching `settle_day_flow.entry_components_v2`."""
    quantile, _ = entry_components(pred, actual)
    present = [m for m in METRICS if actual.get(m) is not None]
    coverage = (
        sum(coverage_score_single(pred.get(m), float(actual[m])) for m in present) / len(present)
        if present
        else 0.0
    )
    goal_trio = pred.get(GOAL_METRIC)
    goal_actual = actual.get(GOAL_METRIC)
    if goal_actual is None:
        return {
            "quantile": quantile,
            "coverage": round(coverage, 6),
            "direction": None,
            "goal": None,
        }
    ga = float(goal_actual)
    return {
        "quantile": quantile,
        "coverage": round(coverage, 6),
        "direction": round(goal_direction_score_single(goal_trio, ga), 6),
        "goal": round(goal_p50_score_single(goal_trio, ga), 6),
    }


def score_entry_v2(pred: Mapping, actual: Mapping[str, float | None]) -> float:
    """Exact live daily-stream per-(episode, horizon) score (`SN21_SETTLE_SCORING_V2=1`)."""
    c = entry_components_v2(pred, actual)
    if c["direction"] is None:
        blended = (W_QUANTILE * float(c["quantile"]) + W_COVERAGE * float(c["coverage"])) / (
            W_QUANTILE + W_COVERAGE
        )
        return round(max(0.0, min(1.0, blended)), 6)
    blended = (
        W_QUANTILE * float(c["quantile"])
        + W_COVERAGE * float(c["coverage"])
        + W_DIRECTION * float(c["direction"])
        + W_GOAL * float(c["goal"])
    ) / W_TOTAL
    return round(max(0.0, min(1.0, blended)), 6)


def poisson_deviance(y: float, mu: float) -> float:
    mu_c = max(float(mu), MU_FLOOR)
    y_c = max(float(y), 0.0)
    return 2.0 * ((y_c * math.log(y_c / mu_c) if y_c > 0 else 0.0) - (y_c - mu_c))


def count_component(pred: Mapping, expected: float, actual: float) -> float | None:
    trio = (pred or {}).get("conversions_delta_pct")
    if not trio or trio.get("p50") is None or not expected or expected <= 0:
        return None
    mu = max(float(expected) * (1.0 + float(trio["p50"])), 0.0)
    d_miner = poisson_deviance(actual, mu)
    d_naive = poisson_deviance(actual, expected)
    total = d_miner + d_naive
    if total <= 0:
        return 0.5
    return round(d_naive / total, 6)


def blend_count_score(entry_score: float, count_sc: float | None) -> float:
    if count_sc is None:
        return entry_score
    return round((1.0 - COUNT_SHARE) * entry_score + COUNT_SHARE * count_sc, 6)


def score_entry_v2_with_count(
    pred: Mapping,
    actual: Mapping[str, float | None],
    expected_conversions: float | None = None,
    actual_conversions: float | None = None,
) -> float:
    """Exact live `settle_day_flow.score_settled` score including Rule-4 small-campaign `count_score`."""
    sc = score_entry_v2(pred, actual)
    if (
        actual.get("conversions_delta_pct") is None
        and expected_conversions is not None
        and float(expected_conversions) > 0.0
        and actual_conversions is not None
    ):
        c_sc = count_component(pred, float(expected_conversions), float(actual_conversions))
        sc = blend_count_score(sc, c_sc)
    return sc


def _py_round6_array(a: np.ndarray) -> np.ndarray:
    return np.array([round(float(x), 6) for x in a], dtype=np.float64)


def count_component_batch_numpy(
    conv_p50: np.ndarray,
    expected_conversions: np.ndarray,
    actual_conversions: np.ndarray,
) -> np.ndarray:
    """Vectorized exact `count_score.count_component` (`<= 1e-9` parity with upstream)."""
    p50 = np.asarray(conv_p50, dtype=np.float64)
    exp_c = np.asarray(expected_conversions, dtype=np.float64)
    act_c = np.asarray(actual_conversions, dtype=np.float64)
    n = p50.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)

    valid = np.isfinite(p50) & np.isfinite(exp_c) & (exp_c > 0.0) & np.isfinite(act_c)
    if not np.any(valid):
        return out

    e = exp_c[valid]
    y = np.maximum(act_c[valid], 0.0)
    mu_m = np.maximum(np.maximum(e * (1.0 + p50[valid]), 0.0), MU_FLOOR)
    mu_n = np.maximum(e, MU_FLOOR)

    y_pos = y > 0.0
    safe_y = np.where(y_pos, y, 1.0)
    d_miner = 2.0 * (np.where(y_pos, safe_y * np.log(safe_y / mu_m), 0.0) - (y - mu_m))
    d_naive = 2.0 * (np.where(y_pos, safe_y * np.log(safe_y / mu_n), 0.0) - (y - mu_n))
    total = d_miner + d_naive
    raw = np.where(total <= 0.0, 0.5, d_naive / np.where(total > 0.0, total, 1.0))
    out[valid] = _py_round6_array(raw)
    return out


def invert_count_cell_from_miners(
    conv_p50: np.ndarray,
    v2_scores: np.ndarray,
    published_scores: np.ndarray,
) -> dict[str, float | bool | int | None]:
    """Analytically invert `(alpha = y / E, E_hat, y_hat)` for a single small-campaign
    `(episode, horizon)` receipt cell from multiple miners' `(conv_p50, v2_score, published_score)`.

    In `count_score.py`:
      - When `y == 0` and `E*(1 + p50) >= MU_FLOOR`: `c = 1 / (2 + p50)` (independent of `E`);
        if any miner predicts `p50 <= -1.0`, `mu = MU_FLOOR` also identifies `E`.
      - When `y == E` (`alpha == 1`): `c = 0.5` if `p50 == 0` else `0.0`.
      - When `y > 0, y != E` (`alpha = y / E`): for interior `p50 > -1 + MU_FLOOR / E`,
        `c(p; alpha) = g(alpha) / (2 * g(alpha) + p - alpha * ln(1 + p))` depends ONLY on `alpha`!
        If any miner hits `mu = MU_FLOOR` (`p50 <= -1.0`), `E` and `y = alpha * E` are BOTH uniquely identified.
    """
    p_raw = np.asarray(conv_p50, dtype=np.float64)
    v2_raw = np.asarray(v2_scores, dtype=np.float64)
    pub_raw = np.asarray(published_scores, dtype=np.float64)
    valid_m = np.isfinite(p_raw) & np.isfinite(v2_raw) & np.isfinite(pub_raw)
    p = p_raw[valid_m]
    v2 = v2_raw[valid_m]
    pub = pub_raw[valid_m]
    n = len(p)
    if n == 0:
        return {"is_count_blended": False, "n_miners": 0}

    diffs = np.abs(pub - v2)
    if float(np.max(diffs)) <= 1e-9:
        return {
            "is_count_blended": False,
            "n_miners": int(n),
            "max_abs_diff": float(np.max(diffs)),
        }

    def _eval_ey(e_val: float, y_val: float) -> float:
        c_hat = count_component_batch_numpy(p, np.full(n, e_val), np.full(n, y_val))
        b_hat = _py_round6_array((1.0 - COUNT_SHARE) * v2 + COUNT_SHARE * c_hat)
        return float(np.max(np.abs(b_hat - pub)))

    c_obs = 2.0 * pub - v2
    best_e = 1.0
    best_y = 0.0
    best_alpha = 0.0
    best_err = _eval_ey(1.0, 0.0)
    e_identifiable = False

    # Check if y == 0 and any miner hits floor p50 <= -0.999999 to solve E
    floor_mask = p <= -1.0 + 1e-6
    if best_err < 1e-3 and np.any(floor_mask):
        # For y=0 and mu=MU_FLOOR: c = E / (E + MU_FLOOR) => E = MU_FLOOR * c / (1 - c)
        c_fl = c_obs[floor_mask]
        valid_fl = (c_fl > 0.0) & (c_fl < 1.0 - 1e-7)
        if np.any(valid_fl):
            e_cands = MU_FLOOR * c_fl[valid_fl] / (1.0 - c_fl[valid_fl])
            e_med = float(np.clip(np.median(e_cands), 1e-5, 3.0))
            err_fl = _eval_ey(e_med, 0.0)
            if err_fl <= best_err:
                best_err = err_fl
                best_e = e_med
                best_y = 0.0
                e_identifiable = True

    # Candidate 2: y == E (alpha == 1.0); try both 1.0 and non-dyadic values in case of tiny |p50|~1e-9 float64 tie
    for e_eq in (1.0, 0.7, 1.4, 2.1, 2.7, 2.0 / 3.0):
        err_eq1 = _eval_ey(e_eq, e_eq)
        if err_eq1 < best_err:
            best_err = err_eq1
            best_e = e_eq
            best_y = e_eq
            best_alpha = 1.0
            e_identifiable = False
            if best_err <= 1e-9:
                break

    if best_err <= 1.5e-6:
        return {
            "is_count_blended": True,
            "n_miners": int(n),
            "alpha": float(best_alpha),
            "E_hat": float(best_e),
            "y_hat": float(best_y),
            "E_identifiable": bool(e_identifiable),
            "is_zero_y": bool(best_y == 0.0),
            "max_abs_diff": float(best_err),
        }

    # Candidate 3: Interior alpha = y / E > 0, alpha != 1 (check BOTH branches: (0, 1) and (1, +inf))
    interior = (p > -0.999) & np.isfinite(p) & np.isfinite(c_obs)
    if not np.any(interior):
        interior = np.isfinite(p) & np.isfinite(c_obs)
    p_in = p[interior]
    c_in = c_obs[interior]
    log1p_p = np.log(np.maximum(1.0 + p_in, 1e-9))

    def _loss_alpha_grid(alphas: np.ndarray) -> np.ndarray:
        a = alphas[:, None]  # (G, 1)
        g = a * np.log(a) - (a - 1.0)  # (G, 1)
        d_m = g + p_in[None, :] - a * log1p_p[None, :]
        tot = np.maximum(g + d_m, 1e-15)
        c_pred = g / tot
        return np.mean((c_pred - c_in[None, :]) ** 2, axis=1)

    # Dense log-grids on both branches including near alpha=1 (0.99999 and 1.00001)
    grid_lo = np.sort(np.unique(np.concatenate([np.geomspace(1e-5, 0.99, 250), 1.0 - np.geomspace(1e-6, 0.01, 120)])))
    grid_hi = np.sort(np.unique(np.concatenate([1.0 + np.geomspace(1e-6, 0.05, 120), np.geomspace(1.05, 5000.0, 350)])))
    cand_alphas: list[float] = []
    for grid in (grid_lo, grid_hi):
        losses = _loss_alpha_grid(grid)
        idx = int(np.argmin(losses))
        lo_b = float(grid[max(0, idx - 2)])
        hi_b = float(grid[min(len(grid) - 1, idx + 2)])
        # Golden-section refinement (pure NumPy/math, zero scipy overhead per cell!)
        inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
        a_l, b_r = lo_b, hi_b
        c_pt = b_r - inv_phi * (b_r - a_l)
        d_pt = a_l + inv_phi * (b_r - a_l)

        def _f_alpha(av: float) -> float:
            gv = av * math.log(av) - (av - 1.0)
            dm = gv + p_in - av * log1p_p
            cp = gv / np.maximum(gv + dm, 1e-15)
            return float(np.mean((cp - c_in) ** 2))

        fc = _f_alpha(c_pt)
        fd = _f_alpha(d_pt)
        for _ in range(50):
            if fc < fd:
                b_r, d_pt, fd = d_pt, c_pt, fc
                c_pt = b_r - inv_phi * (b_r - a_l)
                fc = _f_alpha(c_pt)
            else:
                a_l, c_pt, fc = c_pt, d_pt, fd
                d_pt = a_l + inv_phi * (b_r - a_l)
                fd = _f_alpha(d_pt)
        cand_alphas.append(0.5 * (a_l + b_r))

    for a_cand in cand_alphas:
        e_cand = 1.0
        e_id = False
        # If any miner hit p50 <= -0.999999 (MU_FLOOR), solve E analytically from those miners!
        if np.any(floor_mask):
            c_fl = c_obs[floor_mask]
            valid_fl = (c_fl > 1e-6) & (c_fl < 1.0 - 1e-6)
            if np.any(valid_fl):
                g_a = a_cand * math.log(a_cand) - (a_cand - 1.0)
                r_fl = (1.0 - c_fl[valid_fl]) / c_fl[valid_fl]
                ln_e = (r_fl * g_a + a_cand) / a_cand + math.log(MU_FLOOR / a_cand)
                e_init = float(np.clip(math.exp(float(np.clip(np.median(ln_e), -20.0, 5.0))), 1e-5, 3.0))
                p_fl = p[floor_mask]
                v2_fl = v2[floor_mask]
                pub_fl = pub[floor_mask]
                # Refine E around e_init via log-grid + golden-section minimizing floor-miner SSE
                lo_e = max(1e-6, e_init * 0.4)
                hi_e = min(3.0, e_init * 2.5)
                e_grid = np.geomspace(lo_e, hi_e, 45)
                best_fl_sse = float("inf")
                best_idx_e = 0
                for ei_g, ev in enumerate(e_grid):
                    ch = count_component_batch_numpy(p_fl, np.full(len(p_fl), ev), np.full(len(p_fl), a_cand * ev))
                    bh = (1.0 - COUNT_SHARE) * v2_fl + COUNT_SHARE * ch
                    sse = float(np.mean((bh - pub_fl) ** 2))
                    if sse < best_fl_sse:
                        best_fl_sse = sse
                        best_idx_e = ei_g
                el = float(e_grid[max(0, best_idx_e - 2)])
                er = float(e_grid[min(len(e_grid) - 1, best_idx_e + 2)])
                inv_phi_e = (math.sqrt(5.0) - 1.0) / 2.0
                ec = er - inv_phi_e * (er - el)
                ed = el + inv_phi_e * (er - el)

                def _f_e(ev: float) -> float:
                    ch = count_component_batch_numpy(p_fl, np.full(len(p_fl), ev), np.full(len(p_fl), a_cand * ev))
                    bh = (1.0 - COUNT_SHARE) * v2_fl + COUNT_SHARE * ch
                    return float(np.mean((bh - pub_fl) ** 2))

                fec, fed = _f_e(ec), _f_e(ed)
                for _ in range(45):
                    if fec < fed:
                        er, ed, fed = ed, ec, fec
                        ec = er - inv_phi_e * (er - el)
                        fec = _f_e(ec)
                    else:
                        el, ec, fec = ec, ed, fed
                        ed = el + inv_phi_e * (er - el)
                        fed = _f_e(ed)
                e_cand = 0.5 * (el + er)
                e_id = True
        err_cand = _eval_ey(e_cand, a_cand * e_cand)
        if err_cand < best_err:
            best_err = err_cand
            best_e = e_cand
            best_y = a_cand * e_cand
            best_alpha = a_cand
            e_identifiable = e_id

    return {
        "is_count_blended": True,
        "n_miners": int(n),
        "alpha": float(best_alpha),
        "E_hat": float(best_e),
        "y_hat": float(best_y),
        "E_identifiable": bool(e_identifiable),
        "is_zero_y": bool(best_y == 0.0),
        "max_abs_diff": float(best_err),
    }


def horizon_entry_weight(horizon_days: int, resolution: str = "high") -> float:
    res = str(resolution or "high").lower()
    table = DAILY_STREAM_HORIZON_WEIGHTS.get(res, DAILY_STREAM_HORIZON_WEIGHTS["high"])
    key = str(int(horizon_days))
    if key not in table:
        raise ValueError(f"Unknown horizon_days: {horizon_days}")
    return table[key]


def entry_weight(horizon_days: int, resolution: str = "high") -> float:
    res = str(resolution or "high").lower()
    ep_w = RESOLUTION_EPISODE_WEIGHT.get(res, 1.0)
    return horizon_entry_weight(horizon_days, res) * ep_w


def curve_weights(
    standings: Mapping[str, float],
    params: CurveParams = LIVE_CURVE_PARAMS,
    precedence: Mapping[str, int] | None = None,
) -> dict[str, float]:
    """Rank-based emission weight curve (`50 / 25 / 10 / tail_decay^k`, top-20 cap)."""
    prec = precedence or {}
    eligible = sorted(
        ((m, s) for m, s in standings.items() if s is not None and s >= params.score_threshold),
        key=lambda kv: (-kv[1], prec.get(kv[0], float("inf")), kv[0]),
    )[: params.max_earners]

    if not eligible:
        return {m: 0.0 for m in standings}

    raw_shares: list[float] = []
    for rank in range(len(eligible)):
        if rank == 0:
            raw_shares.append(params.top_share)
        elif rank == 1:
            raw_shares.append(params.second_share)
        elif rank == 2:
            raw_shares.append(params.third_share)
        else:
            raw_shares.append(raw_shares[-1] * params.tail_decay)

    total = sum(raw_shares)
    weights = {m: 0.0 for m in standings}
    for (miner, _), share in zip(eligible, raw_shares):
        weights[miner] = share / total
    return weights


def score_batch_v2_numpy(
    preds: np.ndarray,
    actuals: np.ndarray,
    valid_mask: np.ndarray,
    entry_weights: np.ndarray | None = None,
    expected_conversions: np.ndarray | None = None,
    actual_conversions: np.ndarray | None = None,
) -> dict[str, float | np.ndarray]:
    """Vectorized exact `score_entry_v2` (+ optional Rule-4 `count_score`) evaluation over N `(episode, horizon)` cells.

    Args:
        preds: float64/float32 array of shape `(N, 3, 3)` where axis 1 is
               `[cost, conversions, efficiency]` and axis 2 is `[p10, p50, p90]`.
        actuals: float64 array of shape `(N, 3)` with 0.0 where missing.
        valid_mask: bool array of shape `(N, 3)` True where `actual[m] is not None`.
        entry_weights: optional float64 array of shape `(N,)` (`entry_weight(h, res)`).
        expected_conversions: optional float64 array of shape `(N,)` (`E = b_conv * h`).
            When BOTH `expected_conversions` and `actual_conversions` are provided, any cell
            with `valid_mask[:, 1] == False` and `expected_conversions > 0` is blended with
            exact upstream `count_score` (`0.5 * v2 + 0.5 * count_component`).
            When omitted, behavior is 100% backward-compatible with pure `score_entry_v2`.
        actual_conversions: optional float64 array of shape `(N,)` (`y = o_conv * h`).

    Returns:
        Dict with exact per-row `scores` (`round(..., 6)` parity with upstream `score_settled`),
        `v2_scores`, `count_scores`, component arrays, unweighted mean, and standing-weighted mean.
    """
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(actuals, dtype=np.float64)
    m = np.asarray(valid_mask, dtype=bool)
    n = y.shape[0]

    # Metric trio present in prediction (all 3 quantiles finite); matches upstream `if trio:` semantics
    trio_ok = np.all(np.isfinite(p), axis=2)  # (N, 3)
    p_safe = np.where(trio_ok[:, :, None], p, 0.0)
    m_pred = m & trio_ok  # (N, 3): actual present AND prediction trio present

    q_levels = np.array([0.1, 0.5, 0.9], dtype=np.float64).reshape(1, 1, 3)
    diff = y[:, :, None] - p_safe  # (N, 3, 3)
    pb = np.maximum(q_levels * diff, (q_levels - 1.0) * diff)  # (N, 3, 3)
    pb_masked = np.where(m_pred[:, :, None], pb, 0.0)

    n_present = m.sum(axis=1).astype(np.float64)  # (N,)
    n_pred_present = m_pred.sum(axis=1).astype(np.float64)  # (N,)
    has_any = n_present > 0
    has_pred = n_pred_present > 0
    safe_n = np.maximum(n_present, 1.0)
    safe_np = np.maximum(n_pred_present, 1.0)

    # Match exact left-to-right IEEE-754 float64 summation order of Python `sum(...)`
    # so `np.round(..., 6)` matches `round(..., 6)` to 0.0 (<1e-9) even on .xxxx50000000 ties!
    loss_sum = np.zeros(n, dtype=np.float64)
    scale_sum = np.zeros(n, dtype=np.float64)
    for mi in range(3):
        for qi in range(3):
            loss_sum = loss_sum + pb_masked[:, mi, qi]
        scale_sum = scale_sum + np.where(m_pred[:, mi], np.abs(y[:, mi]), 0.0)

    mean_loss = loss_sum / (3.0 * safe_np)
    mean_abs_y = scale_sum / safe_np
    scale = np.maximum(mean_abs_y, MIN_ENTRY_SCALE)
    quantile = np.where(has_pred, _py_round6_array(np.maximum(0.0, 1.0 - mean_loss / scale)), 0.0)

    p10 = p_safe[:, :, 0]
    p50 = p_safe[:, :, 1]
    p90 = p_safe[:, :, 2]
    covered = ((p10 <= y) & (y <= p90)).astype(np.float64)
    width_pen = np.minimum(1.0, np.maximum(0.0, p90 - p10) / INTERVAL_WIDTH_SCALE)
    cov_each = np.where(trio_ok, np.maximum(0.0, covered - 0.5 * width_pen), 0.0)
    cov_sum = np.zeros(n, dtype=np.float64)
    for mi in range(3):
        cov_sum = cov_sum + np.where(m[:, mi], cov_each[:, mi], 0.0)
    coverage = np.where(
        has_any,
        _py_round6_array(cov_sum / safe_n),
        0.0,
    )

    eff_valid = m[:, 2]
    eff_trio_ok = trio_ok[:, 2]
    eff_p50 = p50[:, 2]
    eff_y = y[:, 2]

    sp = np.where(np.abs(eff_p50) < DIRECTION_FLAT_BAND, 0, np.where(eff_p50 > 0, 1, -1))
    st = np.where(np.abs(eff_y) < DIRECTION_FLAT_BAND, 0, np.where(eff_y > 0, 1, -1))
    dir_raw = np.where(eff_trio_ok, np.where(sp != st, 0.0, np.where(sp == 0, 0.5, 1.0)), 0.0)
    direction = _py_round6_array(dir_raw)

    goal_raw = np.where(eff_trio_ok, np.maximum(0.0, 1.0 - np.abs(eff_p50 - eff_y) / P50_GOAL_SCALE), 0.0)
    goal = _py_round6_array(goal_raw)

    blended_full = (
        W_QUANTILE * quantile + W_COVERAGE * coverage + W_DIRECTION * direction + W_GOAL * goal
    ) / W_TOTAL
    blended_no_eff = (W_QUANTILE * quantile + W_COVERAGE * coverage) / (W_QUANTILE + W_COVERAGE)
    blended = np.where(eff_valid, blended_full, blended_no_eff)
    v2_scores = np.where(has_any, _py_round6_array(np.clip(blended, 0.0, 1.0)), 0.0)

    count_scores = np.full(n, np.nan, dtype=np.float64)
    scores = v2_scores
    n_count_cells = 0
    if expected_conversions is not None and actual_conversions is not None:
        exp_arr = np.asarray(expected_conversions, dtype=np.float64)
        act_arr = np.asarray(actual_conversions, dtype=np.float64)
        conv_p50 = p[:, 1, 1]
        is_count = (~m[:, 1]) & np.isfinite(exp_arr) & (exp_arr > 0.0) & np.isfinite(act_arr) & np.isfinite(conv_p50)
        if np.any(is_count):
            n_count_cells = int(is_count.sum())
            c_sub = count_component_batch_numpy(conv_p50[is_count], exp_arr[is_count], act_arr[is_count])
            count_scores[is_count] = c_sub
            scores = v2_scores.copy()
            scores[is_count] = _py_round6_array(
                (1.0 - COUNT_SHARE) * v2_scores[is_count] + COUNT_SHARE * c_sub
            )

    w = np.ones(n, dtype=np.float64) if entry_weights is None else np.asarray(entry_weights, dtype=np.float64)
    w_sum = float(w.sum()) if n > 0 else 1.0
    eff_w = w[eff_valid]
    eff_w_sum = float(eff_w.sum()) if eff_valid.any() else 1.0
    cnt_valid = np.isfinite(count_scores)
    cnt_w = w[cnt_valid]
    cnt_w_sum = float(cnt_w.sum()) if cnt_valid.any() else 1.0

    return {
        "scores": scores,
        "v2_scores": v2_scores,
        "count_scores": count_scores,
        "quantile_arr": quantile,
        "coverage_arr": coverage,
        "direction_arr": np.where(eff_valid, direction, np.nan),
        "goal_arr": np.where(eff_valid, goal, np.nan),
        "mean_score": float(scores.mean()) if n > 0 else 0.0,
        "weighted_score": float((scores * w).sum() / w_sum) if w_sum > 0 else 0.0,
        "mean_v2_score": float(v2_scores.mean()) if n > 0 else 0.0,
        "weighted_v2_score": float((v2_scores * w).sum() / w_sum) if w_sum > 0 else 0.0,
        "mean_count_score": float(count_scores[cnt_valid].mean()) if cnt_valid.any() else float("nan"),
        "weighted_count_score": float((count_scores[cnt_valid] * cnt_w).sum() / cnt_w_sum) if cnt_valid.any() else float("nan"),
        "mean_quantile": float(quantile.mean()) if n > 0 else 0.0,
        "weighted_quantile": float((quantile * w).sum() / w_sum) if w_sum > 0 else 0.0,
        "mean_coverage": float(coverage.mean()) if n > 0 else 0.0,
        "weighted_coverage": float((coverage * w).sum() / w_sum) if w_sum > 0 else 0.0,
        "mean_direction": float(direction[eff_valid].mean()) if eff_valid.any() else 0.0,
        "weighted_direction": float((direction[eff_valid] * eff_w).sum() / eff_w_sum) if eff_valid.any() else 0.0,
        "mean_goal": float(goal[eff_valid].mean()) if eff_valid.any() else 0.0,
        "weighted_goal": float((goal[eff_valid] * eff_w).sum() / eff_w_sum) if eff_valid.any() else 0.0,
        "n_cells": int(n),
        "n_eff_cells": int(eff_valid.sum()),
        "n_count_cells": int(n_count_cells),
    }
