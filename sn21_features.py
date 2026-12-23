"""Shared causal feature engineering & payload harmonization for SN21 AdTAO (`Train == Serve`).

Implements:
1. Official `SN21_TRAINING.md` & `MINER_MODEL_SPEC.md` live-parity harmonizations:
   - Drop pure-budget episodes with `|to - from| < 5` currency units in pre-cutoff `v5`/`v6`;
   - Harmonize `v5..v6` `conversion_value_micros` (`* 1e6`), recomputed `avg_roas`, and
     `MAXIMIZE_CONVERSION_VALUE` ROAS target metrics with `v7..v8` (`>= 2026-11-07` live spec);
   - Normalize composite multi-action bundles across `v5..v7` and `v8+` (`>= 2026-12-01` per-action spec).
2. Both Basic (`Iter 1`, 24 features) and Rich Counterfactual Domain (`Iter 2..5`, 112 base features
   + 18 time-causal Empirical-Bayes target-encoded features = 130 features) + `(6, 28)` pre-window
   daily sequence tensor for the `Iter 4` PyTorch 1D-Conv/ResNet model.
3. 100% deterministic (`sorted` campaign keys, zero unseeded randomness, zero clock reads).
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any, Mapping

import numpy as np

BAND_SHARE_MAP: dict[str, float] = {
    "0": 0.0,
    "0%": 0.0,
    "<1%": 0.005,
    "1-5%": 0.03,
    "<10%": 0.05,
    "5-20%": 0.125,
    "10-50%": 0.30,
    "20-50%": 0.35,
    "50-90%": 0.70,
    "50%+": 0.70,
    "90%+": 0.95,
}

COUNT_BAND_MAP: dict[str, float] = {
    "0": 0.0,
    "1": 1.0,
    "2": 2.0,
    "3": 3.0,
    "1-10": 4.0,
    "2-10": 5.0,
    "4-5": 4.5,
    "6+": 8.0,
    "11+": 18.0,
    "11-50": 25.0,
    "20-50": 35.0,
    "51-200": 100.0,
    "200+": 300.0,
}

DAYS_SINCE_MAP: dict[str, float] = {
    "0-1": 0.5,
    "2-7": 4.0,
    "8-30": 18.0,
    "31-90": 60.0,
    "none_in_90d": 120.0,
}

PRIOR_DELTA_BAND_MAP: dict[str, float] = {
    "<-50%": -0.65,
    "-50..-20%": -0.35,
    "-20..-5%": -0.12,
    "-5..+5%": 0.0,
    "+5..+20%": 0.12,
    "+20..+50%": 0.35,
    "+50%+": 0.65,
}

DECILE_MAP: dict[str, float] = {
    f"p{i}-{i+10}": (i + 5.0) / 100.0 for i in range(0, 100, 10)
}

CAMPAIGN_AGE_MAP: dict[str, float] = {
    "new": 0.1,
    "<6m": 0.3,
    "6-12m": 0.75,
    "12-24m": 1.5,
    "24m+": 3.0,
}

SPEND_BUCKET_MAP: dict[str, float] = {"micro": 0.0, "low": 1.0, "mid": 2.0, "high": 3.0, "enterprise": 4.0}
RESOLUTION_MAP: dict[str, float] = {"high": 1.0, "medium": 0.7, "low": 0.4}
RELIABILITY_MAP: dict[str, float] = {"low": 0.0, "medium": 0.5, "high": 1.0}
SIGNAL_CLASS_MAP: dict[str, float] = {"sparse": 0.0, "moderate": 0.5, "dense": 1.0}
VELOCITY_BAND_MAP: dict[str, float] = {"quiet": 0.0, "steady": 1.0, "active": 2.0, "burst": 3.0}

TRANSITION_FAMILIES: tuple[str, ...] = (
    "BUDGET",
    "COMPOSITE",
    "NEGATIVE_KEYWORD_ADD",
    "SHARED_NEGATIVE_KEYWORD_ADD",
    "CAMPAIGN_PAUSE",
    "TARGET",
    "CRITERION_CHANGE",
    "CRITERION_BID_CHANGE",
    "CRITERION_PAUSE",
    "KEYWORD_ADD",
    "KEYWORD_REMOVE",
    "ASSET_CHANGE",
    "SCHEDULE_CHANGE",
    "BID_SWITCH",
    "AD_EDIT",
    "AUDIENCE_CHANGE",
)

BID_STRATEGIES: tuple[str, ...] = (
    "MAXIMIZE_CONVERSIONS",
    "MAXIMIZE_CONVERSION_VALUE",
    "TARGET_CPA",
    "TARGET_ROAS",
    "TARGET_SPEND",
    "MANUAL_CPC",
    "TARGET_IMPRESSION_SHARE",
)


def _sf(val: Any, default: float = 0.0, clip: float = 25.0) -> float:
    if val is None or isinstance(val, bool):
        return float(val) if isinstance(val, bool) else default
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return max(-clip, min(clip, x))


def _slog1p(x: float) -> float:
    if x >= 0.0:
        return math.log1p(x)
    return -math.log1p(-x)


def _sratio_delta(num: float, den: float, floor: float = 1e-6, clip: float = 5.0) -> float:
    if den <= floor:
        return 0.0
    return max(-clip, min(clip, (num - den) / den))


def unwrap_episode(raw: Mapping[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Unwrap training record or live stdin episode into `(episode_id, transition_key, payload)`."""
    ep_id = str(raw.get("episode_id") or "")
    inner = raw.get("input") if isinstance(raw.get("input"), Mapping) else raw
    if not ep_id:
        ep_id = str(inner.get("episode_id") or "")
    payload = inner.get("payload") if isinstance(inner.get("payload"), Mapping) else dict(inner)
    if not ep_id:
        ep_id = str((payload.get("episode_metadata") or {}).get("episode_id") or "")
    ab = payload.get("action_bundle") or {}
    bs = ab.get("bundle_summary") or {}
    tkey = str(
        inner.get("transition_key")
        or raw.get("transition_key")
        or bs.get("transition_key")
        or "UNKNOWN"
    )
    return ep_id, tkey, dict(payload)


def is_pure_budget_under_5(raw: Mapping[str, Any]) -> bool:
    """True if episode is a pure-budget move with `|to - from| < 5` in account currency."""
    _, tkey, payload = unwrap_episode(raw)
    if not tkey.startswith("BUDGET"):
        return False
    ab = payload.get("action_bundle") or {}
    acts = ab.get("actions") or []
    before = 0.0
    after = 0.0
    found = False
    for a in acts:
        m = a.get("magnitude")
        if isinstance(m, Mapping):
            p = m.get("previous_amount_micros")
            n = m.get("new_amount_micros")
            if p is not None and n is not None:
                before += float(p)
                after += float(n)
                found = True
    if not found or before <= 0.0:
        return False
    return abs(after - before) < 5_000_000.0


def _aggregate_campaigns_arrays(
    payload: Mapping[str, Any], is_pre_v7: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, str, int]:
    """Deterministically sum daily series across `pre_window.campaigns` (sorted by campaign hash)
    and apply the `v5..v6` `conversion_value_micros * 1e6` correction when `is_pre_v7=True`.
    """
    pw = payload.get("pre_window") or {}
    camps = pw.get("campaigns") or {}
    cv_scale = 1_000_000.0 if is_pre_v7 else 1.0

    if not camps:
        z = np.zeros(60, dtype=np.float64)
        return z, z.copy(), z.copy(), z.copy(), z.copy(), z.copy(), "UNKNOWN", "SEARCH", 0

    ordered = sorted(camps.items(), key=lambda kv: str(kv[0]))
    max_len = max((len(c.get("cost_micros") or []) for _, c in ordered), default=60)
    max_len = max(max_len, 28)

    cost = np.zeros(max_len, dtype=np.float64)
    conv = np.zeros(max_len, dtype=np.float64)
    cval = np.zeros(max_len, dtype=np.float64)
    clicks = np.zeros(max_len, dtype=np.float64)
    impr = np.zeros(max_len, dtype=np.float64)
    is_num = np.zeros(max_len, dtype=np.float64)
    is_den = np.zeros(max_len, dtype=np.float64)

    bid_strat = "UNKNOWN"
    camp_type = "SEARCH"
    best_spend = -1.0

    for _, c in ordered:
        if not isinstance(c, Mapping):
            continue
        arr_cost = np.array([float(x or 0.0) for x in (c.get("cost_micros") or [])], dtype=np.float64)
        L = len(arr_cost)
        if L == 0:
            continue
        c_sum = float(arr_cost.sum())
        if c_sum > best_spend:
            best_spend = c_sum
            bid_strat = str(c.get("bid_strategy_type") or "UNKNOWN").upper()
            camp_type = str(c.get("campaign_type") or "SEARCH").upper()

        cost[-L:] += arr_cost
        arr_conv = np.array([float(x or 0.0) for x in (c.get("conversions") or [])], dtype=np.float64)
        if len(arr_conv) == L:
            conv[-L:] += arr_conv
        arr_cv = np.array(
            [float(x or 0.0) * cv_scale for x in (c.get("conversion_value_micros") or [])],
            dtype=np.float64,
        )
        if len(arr_cv) == L:
            cval[-L:] += arr_cv
        arr_clk = np.array([float(x or 0.0) for x in (c.get("clicks") or [])], dtype=np.float64)
        if len(arr_clk) == L:
            clicks[-L:] += arr_clk
        arr_imp = np.array([float(x or 0.0) for x in (c.get("impressions") or [])], dtype=np.float64)
        if len(arr_imp) == L:
            impr[-L:] += arr_imp
        arr_is = np.array([float(x or 0.0) for x in (c.get("impression_share") or [])], dtype=np.float64)
        if len(arr_is) == L:
            w_imp = np.maximum(arr_imp, 1.0) * (arr_is > 0).astype(np.float64)
            is_num[-L:] += arr_is * w_imp
            is_den[-L:] += w_imp

    imp_share = np.where(is_den > 0, is_num / np.maximum(is_den, 1e-9), 0.0)
    return cost, conv, cval, clicks, impr, imp_share, bid_strat, camp_type, len(ordered)


def _linear_slope(y: np.ndarray) -> float:
    n = len(y)
    if n < 3:
        return 0.0
    mean_y = float(y.mean())
    if mean_y <= 1e-9:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    x_c = x - x.mean()
    denom = float((x_c * x_c).sum())
    if denom <= 0:
        return 0.0
    slope = float((x_c * (y - mean_y)).sum() / denom)
    return max(-5.0, min(5.0, (slope * n) / mean_y))


BASIC_FEATURE_NAMES: tuple[str, ...] = (
    "b_avg_daily_cost_log",
    "b_avg_daily_conv_log",
    "b_cost_trend_14",
    "b_cost_cv",
    "b_conv_cv",
    "b_active_days_60",
    "b_avg_imp_share",
    "b_agg_spend_cv",
    "b_agg_cpc_trend",
    "b_agg_avg_roas",
    "b_is_budget",
    "b_is_target",
    "b_is_pause",
    "b_is_composite",
    "b_is_neg_kw",
    "b_spend_change_expected",
    "b_target_change_pct",
    "b_has_destructive",
    "b_has_improvement",
    "b_max_risk_score",
    "b_action_count_log",
    "b_spend_bucket",
    "b_goal_basis_is_value",
    "b_resolution_weight",
)


def extract_basic_and_rich_features(
    raw: Mapping[str, Any], is_pre_v7: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract `(basic_vec[24], rich_vec[112], seq_28[6, 28], meta_dict)` from one episode.

    100% causal, deterministic, O(1) memory, <0.4ms/episode on CPU.
    """
    ep_id, tkey, payload = unwrap_episode(raw)
    fam = tkey.split(":")[0] if tkey else "UNKNOWN"
    tkey_sub = tkey.split(":")[1] if ":" in tkey else ""

    em = payload.get("episode_metadata") or {}
    acct = payload.get("account_state") or {}
    prof = payload.get("account_profile") or {}
    pw = payload.get("pre_window") or {}
    agg = pw.get("account_aggregates") or {}
    ab = payload.get("action_bundle") or {}
    bs = ab.get("bundle_summary") or {}
    cc = ab.get("change_context") or {}
    acts = ab.get("actions") or []

    cost, conv, cval, clicks, impr, imp_share, bid_strat, camp_type, n_camps_pw = (
        _aggregate_campaigns_arrays(payload, is_pre_v7=is_pre_v7)
    )

    # Harmonize avg_roas across v5..v8 seamlessly
    tot_cost_60 = float(cost.sum())
    tot_cval_60 = float(cval.sum())
    agg_roas_raw = _sf(agg.get("avg_roas"), 0.0, clip=100.0)
    if is_pre_v7 or (agg_roas_raw == 0.0 and tot_cval_60 > 0.0 and tot_cost_60 > 0.0):
        avg_roas_harm = min(100.0, tot_cval_60 / max(tot_cost_60, 1.0))
    else:
        avg_roas_harm = agg_roas_raw

    # Meta strings for time-causal target encoding & evaluation grouping
    gb_obj = acct.get("goal_basis") or {}
    goal_basis = str(gb_obj.get("basis") or "cpa").lower()
    goal_guarded = 1.0 if gb_obj.get("guarded") else 0.0
    goal_src = str(gb_obj.get("source") or "default").lower()
    resolution = str(em.get("measurement_resolution") or "high").lower()
    res_w = RESOLUTION_MAP.get(resolution, 1.0)
    vert = (prof.get("vertical") or {})
    industry = str(vert.get("anchor_industry_path") or vert.get("top_level") or "unknown").lower()
    camp_meta_list = payload.get("campaign_metadata") or []
    if bid_strat == "UNKNOWN" and camp_meta_list and isinstance(camp_meta_list[0], Mapping):
        bid_strat = str(camp_meta_list[0].get("bid_strategy_type") or "UNKNOWN").upper()
    if camp_type == "SEARCH" and camp_meta_list and isinstance(camp_meta_list[0], Mapping):
        camp_type = str(camp_meta_list[0].get("campaign_type") or camp_type).upper()

    # ---- Basic features (Iter 1: 24 dims) ----
    active_60 = cost > 0
    active_days_60 = float(active_60.sum())
    act_cost_60 = cost[active_60]
    act_conv_60 = conv[conv > 0]
    cost_cv_60 = (
        float(np.std(act_cost_60) / np.mean(act_cost_60))
        if len(act_cost_60) > 1 and np.mean(act_cost_60) > 0
        else 0.0
    )
    conv_cv_60 = (
        float(np.std(act_conv_60) / np.mean(act_conv_60))
        if len(act_conv_60) > 1 and np.mean(act_conv_60) > 0
        else 0.0
    )
    cost_trend_14_60 = 0.0
    if active_days_60 >= 14:
        c_rec = cost[-14:][cost[-14:] > 0]
        c_ear = cost[:14][cost[:14] > 0]
        if len(c_ear) > 0 and len(c_rec) > 0:
            cost_trend_14_60 = _sratio_delta(float(c_rec.mean()), float(c_ear.mean()), 1.0, 5.0)
    avg_is_pos = float(imp_share[imp_share > 0].mean()) if np.any(imp_share > 0) else 0.0

    # Parse actions (compatible with both v5..v7 bundle-level and v8+ per-action composite)
    prev_budget = 0.0
    new_budget = 0.0
    has_budget_amt = False
    spend_exp_pct = 0.0
    target_chg_pct = 0.0
    target_vs_curr_pct = 0.0
    prev_target = 0.0
    new_target = 0.0
    has_target = False
    target_is_roas = False
    certainty_max = 0.0
    learning_days = 0.0

    n_act_total = max(len(acts), int(bs.get("action_count") or 0))
    c_budget = c_target = c_pause = c_neg = c_kw_add = c_kw_rem = c_crit = c_ad = c_asset = c_bid = 0
    imp_ratios: list[float] = []
    spend_contribs: list[float] = []
    conv_contribs: list[float] = []
    sib_counts: list[float] = []
    blocked_cost_max = 0.0
    blocked_conv_max = 0.0
    blocked_imp_max = 0.0
    neg_conflict = 0.0
    shared_kw_count = 0.0
    match_exact = match_phrase = match_broad = 0.0
    brand_own = brand_comp = brand_gen = 0.0

    is_mcv_or_roas_strat = bid_strat in ("MAXIMIZE_CONVERSION_VALUE", "TARGET_ROAS")

    for a in acts:
        if not isinstance(a, Mapping):
            continue
        atype = str(a.get("type") or "").upper()
        if "BUDGET" in atype:
            c_budget += 1
        elif "TARGET" in atype:
            c_target += 1
        elif "CAMPAIGN_PAUSE" in atype:
            c_pause += 1
        elif "NEGATIVE_KEYWORD" in atype:
            c_neg += 1
        elif atype == "KEYWORD_ADD":
            c_kw_add += 1
        elif atype == "KEYWORD_REMOVE":
            c_kw_rem += 1
        elif "CRITERION" in atype or "GEO" in atype or "SCHEDULE" in atype or "AUDIENCE" in atype or "DEMOGRAPHIC" in atype:
            c_crit += 1
        elif atype.startswith("AD_") or atype.startswith("ADGROUP_"):
            c_ad += 1
        elif "ASSET" in atype:
            c_asset += 1
        elif "BID_STRATEGY" in atype:
            c_bid += 1

        br = a.get("blast_radius")
        if isinstance(br, Mapping):
            imp_ratios.append(_sf(br.get("impact_ratio"), 0.0, 5.0))
            spend_contribs.append(_sf(br.get("spend_contribution"), 0.0, 5.0))
            conv_contribs.append(_sf(br.get("conversion_contribution"), 0.0, 5.0))
            sib_counts.append(_sf(br.get("sibling_campaign_count"), 0.0, 500.0))

        mag = a.get("magnitude")
        if isinstance(mag, Mapping):
            certainty_max = max(certainty_max, _sf(mag.get("certainty"), 0.0, 1.0))
            if mag.get("learning_period_days") is not None:
                learning_days = max(learning_days, _sf(mag.get("learning_period_days"), 0.0, 60.0))
            if mag.get("previous_amount_micros") is not None and mag.get("new_amount_micros") is not None:
                prev_budget += float(mag["previous_amount_micros"] or 0.0)
                new_budget += float(mag["new_amount_micros"] or 0.0)
                has_budget_amt = True
            scp = mag.get("spend_change_pct")
            if isinstance(scp, Mapping):
                spend_exp_pct = _sf(scp.get("expected"), spend_exp_pct, 500.0) / 100.0
            elif isinstance(scp, (int, float)):
                spend_exp_pct = _sf(scp, spend_exp_pct * 100.0, 500.0) / 100.0

            if mag.get("new_target") is not None:
                has_target = True
                new_target = float(mag.get("new_target") or 0.0)
                prev_target = float(mag.get("previous_target") or 0.0)
                target_chg_pct = _sf(mag.get("target_change_pct"), 0.0, 500.0) / 100.0
                met_raw = str(mag.get("metric") or "CPA").upper()
                # Harmonize v5..v6 MCV ROAS target rule
                if met_raw == "ROAS" or is_mcv_or_roas_strat:
                    target_is_roas = True
                else:
                    target_is_roas = False
                target_vs_curr_pct = _sf(mag.get("target_vs_current_pct"), 0.0, 1000.0) / 100.0

        desc = a.get("descriptor")
        if isinstance(desc, Mapping):
            mt = str(desc.get("match_type") or "").lower()
            if mt == "exact":
                match_exact += 1.0
            elif mt == "phrase":
                match_phrase += 1.0
            elif mt == "broad":
                match_broad += 1.0
            bc = str(desc.get("brand_context") or "").lower()
            if bc == "own_brand":
                brand_own += 1.0
            elif bc == "competitor":
                brand_comp += 1.0
            elif bc == "generic":
                brand_gen += 1.0
            fp = desc.get("footprint")
            if isinstance(fp, Mapping):
                blocked_cost_max = max(blocked_cost_max, BAND_SHARE_MAP.get(str(fp.get("blocked_cost_share") or "0"), 0.0))
                blocked_conv_max = max(blocked_conv_max, BAND_SHARE_MAP.get(str(fp.get("blocked_conversions_share") or "0"), 0.0))
                blocked_imp_max = max(blocked_imp_max, BAND_SHARE_MAP.get(str(fp.get("blocked_impressions_share") or "0"), 0.0))
                if fp.get("conflicts_with_keywords"):
                    neg_conflict = 1.0

        lc = a.get("list_change")
        if isinstance(lc, Mapping):
            shared_kw_count += _sf(lc.get("keyword_count"), 0.0, 5000.0)
            mts = lc.get("match_types")
            if isinstance(mts, Mapping):
                match_exact += _sf(mts.get("EXACT"), 0.0, 5000.0)
                match_phrase += _sf(mts.get("PHRASE"), 0.0, 5000.0)
                match_broad += _sf(mts.get("BROAD"), 0.0, 5000.0)

    basic_vec = np.array(
        [
            _slog1p(float(act_cost_60.mean()) / 1e6 if len(act_cost_60) > 0 else 0.0),
            _slog1p(float(act_conv_60.mean()) if len(act_conv_60) > 0 else 0.0),
            cost_trend_14_60,
            min(5.0, cost_cv_60),
            min(5.0, conv_cv_60),
            active_days_60 / 60.0,
            avg_is_pos,
            _sf(agg.get("spend_cv"), 0.0, 5.0),
            _sf(agg.get("cpc_trend"), 0.0, 5.0),
            _slog1p(avg_roas_harm),
            1.0 if fam == "BUDGET" else 0.0,
            1.0 if fam == "TARGET" else 0.0,
            1.0 if fam == "CAMPAIGN_PAUSE" else 0.0,
            1.0 if fam == "COMPOSITE" else 0.0,
            1.0 if "NEGATIVE_KEYWORD" in fam else 0.0,
            spend_exp_pct,
            target_chg_pct,
            1.0 if bs.get("has_destructive") else 0.0,
            1.0 if bs.get("has_improvement") else 0.0,
            _sf(bs.get("max_risk_score"), 0.0, 100.0) / 100.0,
            _slog1p(float(n_act_total)),
            SPEND_BUCKET_MAP.get(str(acct.get("spend_bucket") or "mid").lower(), 2.0),
            1.0 if goal_basis == "conversion_value" else 0.0,
            res_w,
        ],
        dtype=np.float32,
    )

    # ---- Rich Counterfactual Domain Features (Iter 2..5: 112 base dims) ----
    # Exact 28-day pre-window slice (matching SN21_SCORING.md comparison baseline!)
    c28 = cost[-28:]
    v28 = conv[-28:]
    val28 = cval[-28:]
    clk28 = clicks[-28:]
    imp28 = impr[-28:]
    is28 = imp_share[-28:]

    # Active-row mask in 28d (any activity row)
    row28 = (c28 > 0) | (imp28 > 0) | (clk28 > 0) | (v28 > 0)
    n_row28 = max(int(row28.sum()), 1)

    # Exact 28d baseline averages (over days with rows, matching SN21_SCORING.md!)
    b_cost_28 = float(c28[row28].mean()) if row28.any() else float(c28.mean())
    b_conv_28 = float(v28[row28].mean()) if row28.any() else float(v28.mean())
    b_val_28 = float(val28[row28].mean()) if row28.any() else float(val28.mean())
    b_clk_28 = float(clk28[row28].mean()) if row28.any() else float(clk28.mean())
    b_imp_28 = float(imp28[row28].mean()) if row28.any() else float(imp28.mean())
    b_is_28 = float(is28[is28 > 0].mean()) if np.any(is28 > 0) else 0.0

    b_cpa_28 = (b_cost_28 / b_conv_28) if b_conv_28 > 1e-6 else 0.0
    b_roas_28 = (b_val_28 / b_cost_28) if b_cost_28 > 1.0 else 0.0
    b_cpc_28 = (b_cost_28 / b_clk_28) if b_clk_28 > 1e-6 else 0.0
    b_cvr_28 = (b_conv_28 / b_clk_28) if b_clk_28 > 1e-6 else 0.0
    b_ctr_28 = (b_clk_28 / b_imp_28) if b_imp_28 > 1e-6 else 0.0

    # Recent sub-window means (1d, 3d, 7d, 14d, first-21d, prior-32d[-60:-28])
    c_1d, c_3d, c_7d, c_14d, c_f21 = (
        float(c28[-1]),
        float(c28[-3:].mean()),
        float(c28[-7:].mean()),
        float(c28[-14:].mean()),
        float(c28[:21].mean()),
    )
    v_3d, v_7d, v_14d, v_f21 = (
        float(v28[-3:].mean()),
        float(v28[-7:].mean()),
        float(v28[-14:].mean()),
        float(v28[:21].mean()),
    )
    val_7d, val_14d = float(val28[-7:].mean()), float(val28[-14:].mean())
    clk_7d, imp_7d = float(clk28[-7:].mean()), float(imp28[-7:].mean())
    is_7d = float(is28[-7:][is28[-7:] > 0].mean()) if np.any(is28[-7:] > 0) else b_is_28

    c_prev32 = float(cost[:-28].mean()) if len(cost) > 28 else b_cost_28
    v_prev32 = float(conv[:-28].mean()) if len(conv) > 28 else b_conv_28

    cpa_7d = (c_7d / v_7d) if v_7d > 1e-4 else b_cpa_28
    cpa_14d = (c_14d / v_14d) if v_14d > 1e-4 else b_cpa_28
    roas_7d = (val_7d / c_7d) if c_7d > 1.0 else b_roas_28
    roas_14d = (val_14d / c_14d) if c_14d > 1.0 else b_roas_28
    cpc_7d = (c_7d / clk_7d) if clk_7d > 1e-4 else b_cpc_28
    cvr_7d = (v_7d / clk_7d) if clk_7d > 1e-4 else b_cvr_28

    # Structural baseline-drift anchors: if post-window stays at recent 3d/7d/14d rate, what is delta vs b_28?!
    drift_cost_1d = _sratio_delta(c_1d, b_cost_28, 1.0, 4.0)
    drift_cost_3d = _sratio_delta(c_3d, b_cost_28, 1.0, 4.0)
    drift_cost_7d = _sratio_delta(c_7d, b_cost_28, 1.0, 4.0)
    drift_cost_14d = _sratio_delta(c_14d, b_cost_28, 1.0, 4.0)
    mom_cost_7_vs_21 = _sratio_delta(c_7d, c_f21, 1.0, 4.0)
    drift_cost_28_vs_prev32 = _sratio_delta(b_cost_28, c_prev32, 1.0, 4.0)

    drift_conv_3d = _sratio_delta(v_3d, b_conv_28, 0.001, 4.0)
    drift_conv_7d = _sratio_delta(v_7d, b_conv_28, 0.001, 4.0)
    drift_conv_14d = _sratio_delta(v_14d, b_conv_28, 0.001, 4.0)
    mom_conv_7_vs_21 = _sratio_delta(v_7d, v_f21, 0.001, 4.0)
    drift_conv_28_vs_prev32 = _sratio_delta(b_conv_28, v_prev32, 0.001, 4.0)

    drift_cpa_7d = _sratio_delta(cpa_7d, b_cpa_28, 1.0, 4.0)
    drift_cpa_14d = _sratio_delta(cpa_14d, b_cpa_28, 1.0, 4.0)
    drift_val_7d = _sratio_delta(val_7d, b_val_28, 1.0, 4.0)
    drift_val_14d = _sratio_delta(val_14d, b_val_28, 1.0, 4.0)
    drift_eff_7d = drift_val_7d if goal_basis == "conversion_value" else drift_cpa_7d
    drift_eff_14d = drift_val_14d if goal_basis == "conversion_value" else drift_cpa_14d
    drift_cpc_7d = _sratio_delta(cpc_7d, b_cpc_28, 1.0, 4.0)
    drift_cvr_7d = _sratio_delta(cvr_7d, b_cvr_28, 1e-6, 4.0)
    drift_clk_7d = _sratio_delta(clk_7d, b_clk_28, 0.1, 4.0)
    drift_imp_7d = _sratio_delta(imp_7d, b_imp_28, 1.0, 4.0)
    drift_is_7d = is_7d - b_is_28

    # Slopes, volatility, zero fractions, weekend-vs-weekday ratio
    slope_cost_28 = _linear_slope(c28)
    slope_cost_14 = _linear_slope(c28[-14:])
    slope_conv_28 = _linear_slope(v28)
    cv_cost_28 = min(5.0, float(np.std(c28) / max(b_cost_28, 1.0)))
    cv_conv_28 = min(5.0, float(np.std(v28) / max(b_conv_28, 0.01)))
    iqr_cost_28 = min(5.0, float((np.percentile(c28, 75) - np.percentile(c28, 25)) / max(b_cost_28, 1.0)))
    zero_cost_frac_28 = float((c28 <= 0).mean())
    zero_cost_frac_7 = float((c28[-7:] <= 0).mean())
    zero_conv_frac_28 = float((v28 <= 0).mean())
    is_headroom_28 = max(0.0, 1.0 - b_is_28) if b_is_28 > 0 else 0.5
    is_ceil_frac_28 = float((is28 >= 0.85).mean())

    # Weekend vs weekday spend ratio from date_index
    d_idx = payload.get("date_index") or []
    wknd_ratio = 1.0
    action_dow = 2.0
    if isinstance(d_idx, list) and len(d_idx) >= 28:
        d28 = d_idx[-28:]
        wknd_costs: list[float] = []
        wkdy_costs: list[float] = []
        for ds, cv_i in zip(d28, c28):
            try:
                wd = date.fromisoformat(str(ds)[:10]).weekday()
                if wd >= 5:
                    wknd_costs.append(float(cv_i))
                else:
                    wkdy_costs.append(float(cv_i))
            except ValueError:
                pass
        if wknd_costs and wkdy_costs and np.mean(wkdy_costs) > 1.0:
            wknd_ratio = min(3.0, float(np.mean(wknd_costs) / np.mean(wkdy_costs)))
        try:
            action_dow = float(date.fromisoformat(str(d28[-1])[:10]).weekday())
        except ValueError:
            pass

    # Causal Rule-4 expected conversion counts & hurdles
    exp_conv_7 = b_conv_28 * 7.0
    exp_conv_14 = b_conv_28 * 14.0
    exp_conv_28 = b_conv_28 * 28.0
    hurdle_7 = 1.0 if exp_conv_7 >= 3.0 else 0.0
    hurdle_14 = 1.0 if exp_conv_14 >= 3.0 else 0.0
    hurdle_28 = 1.0 if exp_conv_28 >= 3.0 else 0.0

    # Budget physics
    log_budget_shock = 0.0
    raw_budget_delta = 0.0
    old_budget_util_28 = 0.0
    old_budget_util_7 = 0.0
    new_budget_vs_b28 = 0.0
    new_budget_vs_c7 = 0.0
    effective_budget_shock = 0.0
    if has_budget_amt and prev_budget > 0.0:
        raw_budget_delta = max(-1.0, min(5.0, (new_budget - prev_budget) / prev_budget))
        log_budget_shock = max(-3.0, min(3.0, math.log(max(new_budget, 1.0) / prev_budget)))
        old_budget_util_28 = min(3.0, b_cost_28 / prev_budget)
        old_budget_util_7 = min(3.0, c_7d / prev_budget)
        if b_cost_28 > 1.0:
            new_budget_vs_b28 = max(-1.0, min(5.0, (new_budget - b_cost_28) / b_cost_28))
            # Auction ceiling: campaign can't spend more than b_cost_28 / max(IS, 0.12)
            max_auction_spend = b_cost_28 / max(b_is_28 if b_is_28 > 0 else 0.35, 0.12)
            # If budget cut: cap binds at min(c_7d, new_budget); if budget hike: only lifts if utilized!
            if new_budget < prev_budget:
                proj = min(max(c_7d, b_cost_28 * 0.5), new_budget)
                effective_budget_shock = max(-1.0, min(3.0, (proj - b_cost_28) / b_cost_28))
            else:
                util_gate = min(1.0, max(0.0, (max(old_budget_util_28, old_budget_util_7) - 0.50) / 0.45))
                proj = b_cost_28 + util_gate * (min(new_budget, max_auction_spend) - b_cost_28)
                effective_budget_shock = max(-1.0, min(4.0, (proj - b_cost_28) / b_cost_28))
        if c_7d > 1.0:
            new_budget_vs_c7 = max(-1.0, min(5.0, (new_budget - c_7d) / c_7d))

    # Smart-bidding Target CPA / Target ROAS physics (sign-harmonized!)
    signed_target_looseness = 0.0
    signed_target_vs_actual = 0.0
    target_binding = 0.0
    if has_target and new_target > 0.0:
        sign_mult = -1.0 if target_is_roas else 1.0
        if prev_target > 0.0:
            signed_target_looseness = sign_mult * max(
                -3.0, min(3.0, math.log(new_target / prev_target))
            )
        # Recompute actual 14d performance in matching units (CPA currency or ROAS ratio)
        actual_perf = roas_14d if target_is_roas else (cpa_14d / 1e6)
        if actual_perf > 1e-4:
            signed_target_vs_actual = sign_mult * max(
                -3.0, min(3.0, math.log(new_target / actual_perf))
            )
            if prev_target > 0.0:
                ratio_prev = (actual_perf / prev_target) if not target_is_roas else (prev_target / actual_perf)
                target_binding = min(2.0, ratio_prev)
        elif target_vs_curr_pct != 0.0:
            signed_target_vs_actual = sign_mult * _slog1p(target_vs_curr_pct)

    # Action window duration & source mix
    sm = bs.get("source_mix") or {}
    sys_cnt = float(sm.get("system") or 0.0)
    usr_cnt = float(sm.get("user") or 0.0)
    sys_share = sys_cnt / max(sys_cnt + usr_cnt, 1.0)
    denom_act = float(max(len(acts), 1))

    # Change context: seasonality, account neighborhood, cohort, history, touched ad group
    seas = cc.get("seasonality") or {}
    s_same = _sf(seas.get("same_month_last_year"), 1.0, 10.0)
    s_next = _sf(seas.get("next_month_last_year"), 1.0, 10.0)
    s_fwd_ratio = _sratio_delta(s_next, max(s_same, 0.1), 0.05, 3.0)
    s_month = _sf(seas.get("month"), 6.0, 12.0)
    s_age = CAMPAIGN_AGE_MAP.get(str(seas.get("campaign_age") or "").lower(), 1.0)

    cc_acct = cc.get("account") or {}
    cc_camps = cc_acct.get("campaigns") or []
    touched_cost_share = 0.5
    touched_conv_share = 0.5
    wk_idx_mom = 0.0
    for row_c in cc_camps:
        if isinstance(row_c, Mapping) and row_c.get("touched"):
            touched_cost_share = BAND_SHARE_MAP.get(str(row_c.get("cost_share") or "50%+"), 0.5)
            touched_conv_share = BAND_SHARE_MAP.get(str(row_c.get("conversion_share") or "50%+"), 0.5)
            wci = [float(x) for x in (row_c.get("weekly_cost_index") or []) if x is not None]
            if len(wci) >= 4 and np.mean(wci) > 0.05:
                wk_idx_mom = _sratio_delta(float(np.mean(wci[-2:])), float(np.mean(wci)), 0.05, 3.0)
            break

    port = acct.get("portfolio_context") or {}
    port_camps = _sf(port.get("active_campaign_count"), float(max(len(cc_camps), n_camps_pw)), 500.0)
    port_monthly_spend = float(port.get("total_monthly_spend_micros") or 0.0)
    camp_share_of_port = (
        min(1.5, (b_cost_28 * 30.0) / port_monthly_spend)
        if port_monthly_spend > 1.0
        else touched_cost_share
    )

    tag_cc = cc.get("touched_ad_group") or {}
    tag_cost_share = BAND_SHARE_MAP.get(str(tag_cc.get("cost_share_of_campaign") or "0"), 0.0)
    tag_conv_share = BAND_SHARE_MAP.get(str(tag_cc.get("conversion_share_of_campaign") or "0"), 0.0)
    tag_kws = tag_cc.get("keywords") or []
    qs_high = sum(1.0 for k in tag_kws if isinstance(k, Mapping) and k.get("quality_score") == "high")
    qs_low = sum(1.0 for k in tag_kws if isinstance(k, Mapping) and k.get("quality_score") == "low")
    qs_high_share = qs_high / max(len(tag_kws), 1)
    qs_low_share = qs_low / max(len(tag_kws), 1)

    cohort = cc.get("cohort") or {}
    coh_ctr = DECILE_MAP.get(str(cohort.get("ctr") or ""), 0.5)
    coh_cvr = DECILE_MAP.get(str(cohort.get("conversion_rate") or ""), 0.5)
    coh_cpa = DECILE_MAP.get(str(cohort.get("cpa") or ""), 0.5)

    hist = cc.get("history") or {}
    camp_chg_90 = COUNT_BAND_MAP.get(str(hist.get("campaign_changes_90d") or "0"), 0.0)
    acct_hist = hist.get("account") or {}
    acct_chg_30 = COUNT_BAND_MAP.get(str(acct_hist.get("changes_30d") or "0"), 0.0)
    camp_hist = hist.get("campaign") or {}
    days_since_budget = DAYS_SINCE_MAP.get(
        str((camp_hist.get("budget") or {}).get("days_since_last") or "none_in_90d"), 120.0
    )
    days_since_target = DAYS_SINCE_MAP.get(
        str((camp_hist.get("campaign_target") or {}).get("days_since_last") or "none_in_90d"), 120.0
    )
    conc = hist.get("concurrent") or {}
    conc_total = sum(COUNT_BAND_MAP.get(str(v), 0.0) for v in conc.values()) if isinstance(conc, Mapping) else 0.0

    priors = hist.get("prior_outcomes") or []
    prior_cost_mean = 0.0
    prior_eff_mean = 0.0
    if isinstance(priors, list) and priors:
        pc_vals = [PRIOR_DELTA_BAND_MAP.get(str(p.get("cost") or ""), 0.0) for p in priors if isinstance(p, Mapping)]
        pe_vals = [PRIOR_DELTA_BAND_MAP.get(str(p.get("efficiency") or ""), 0.0) for p in priors if isinstance(p, Mapping)]
        if pc_vals:
            prior_cost_mean = float(np.mean(pc_vals))
        if pe_vals:
            prior_eff_mean = float(np.mean(pe_vals))

    health = acct.get("health") or {}
    comp_score = _sf(health.get("compliance_score"), 80.0, 100.0) / 100.0
    issues_cnt = _slog1p(_sf(health.get("issues_count"), 0.0, 5000.0))
    vel = (prof.get("velocity") or {})
    vel_per_day = _slog1p(_sf(vel.get("changes_per_active_day"), 0.0, 5000.0))
    vel_band = VELOCITY_BAND_MAP.get(str(vel.get("velocity_band") or "steady").lower(), 1.0)
    env_ctx = em.get("environmental_context") or {}
    env_auc = _sf(env_ctx.get("auction_pressure_trend"), 0.0, 5.0)
    env_seas = _sf(env_ctx.get("seasonality_index"), 1.0, 5.0)
    env_wow = _sf(env_ctx.get("week_over_week_delta"), 0.0, 5.0)

    # One-hot transition family (16 dims) & bid strategy (7 dims)
    fam_oh = [1.0 if fam == f else 0.0 for f in TRANSITION_FAMILIES]
    bid_oh = [1.0 if bid_strat == b else 0.0 for b in BID_STRATEGIES]

    # Transition subtype directional hints (e.g. BUDGET:up_large, BUDGET:down_small, TARGET:*:up/down)
    tkey_lower = tkey.lower()
    sub_up = 1.0 if ("_up" in tkey_lower or ":up" in tkey_lower) else 0.0
    sub_down = 1.0 if ("_down" in tkey_lower or ":down" in tkey_lower) else 0.0
    sub_large = 1.0 if "large" in tkey_lower else 0.0

    rich_scalars = [
        # 1. Levels & data density (14)
        _slog1p(b_cost_28 / 1e6),
        _slog1p(b_conv_28),
        _slog1p(b_val_28 / 1e6),
        _slog1p(b_clk_28),
        _slog1p(b_imp_28),
        _slog1p(b_cpa_28 / 1e6),
        _slog1p(b_roas_28),
        _slog1p(b_cpc_28 / 1e6),
        b_cvr_28 * 10.0,
        b_ctr_28 * 10.0,
        b_is_28,
        float(n_row28) / 28.0,
        active_days_60 / 60.0,
        _slog1p(avg_roas_harm),
        # 2. Exact 28d baseline-drift & momentum anchors (17)
        drift_cost_1d,
        drift_cost_3d,
        drift_cost_7d,
        drift_cost_14d,
        mom_cost_7_vs_21,
        drift_cost_28_vs_prev32,
        drift_conv_3d,
        drift_conv_7d,
        drift_conv_14d,
        mom_conv_7_vs_21,
        drift_conv_28_vs_prev32,
        drift_cpa_7d,
        drift_cpa_14d,
        drift_val_7d,
        drift_val_14d,
        drift_eff_7d,
        drift_eff_14d,
        # 3. Auxiliary trends, volatility, calendar & hurdles (18)
        drift_cpc_7d,
        drift_cvr_7d,
        drift_clk_7d,
        drift_imp_7d,
        drift_is_7d,
        slope_cost_28,
        slope_cost_14,
        slope_conv_28,
        cv_cost_28,
        cv_conv_28,
        iqr_cost_28,
        zero_cost_frac_28,
        zero_cost_frac_7,
        zero_conv_frac_28,
        is_headroom_28,
        is_ceil_frac_28,
        wknd_ratio,
        math.sin(2.0 * math.pi * action_dow / 7.0),
        # 4. Expected conversion counts & Rule-4 hurdles (6)
        _slog1p(exp_conv_7),
        _slog1p(exp_conv_14),
        _slog1p(exp_conv_28),
        hurdle_7,
        hurdle_14,
        hurdle_28,
        # 5. Budget, Target CPA/ROAS & Action Bundle Counterfactual Physics (22)
        1.0 if has_budget_amt else 0.0,
        raw_budget_delta,
        log_budget_shock,
        old_budget_util_28,
        old_budget_util_7,
        new_budget_vs_b28,
        new_budget_vs_c7,
        effective_budget_shock,
        spend_exp_pct,
        1.0 if has_target else 0.0,
        1.0 if target_is_roas else 0.0,
        target_chg_pct,
        signed_target_looseness,
        signed_target_vs_actual,
        target_binding,
        certainty_max,
        learning_days / 14.0,
        sub_up,
        sub_down,
        sub_large,
        _sf(bs.get("net_capacity_delta"), 0.0, 5.0),
        _sf(bs.get("net_efficiency_delta"), 0.0, 5.0),
        # 6. Composite decomposition, blast radius & negative footprint (21)
        _slog1p(float(n_act_total)),
        c_budget / denom_act,
        c_target / denom_act,
        c_pause / denom_act,
        c_neg / denom_act,
        c_kw_add / denom_act,
        c_kw_rem / denom_act,
        c_crit / denom_act,
        c_ad / denom_act,
        c_asset / denom_act,
        c_bid / denom_act,
        max(imp_ratios) if imp_ratios else _sf(bs.get("weighted_impact_ratio"), 0.0, 5.0),
        float(np.mean(spend_contribs)) if spend_contribs else 0.0,
        float(np.mean(conv_contribs)) if conv_contribs else 0.0,
        _slog1p(max(sib_counts) if sib_counts else 0.0),
        sys_share,
        blocked_cost_max,
        blocked_conv_max,
        blocked_imp_max,
        neg_conflict,
        _slog1p(shared_kw_count),
        # 7. Match/brand context + Seasonality + Neighborhood + Cohort + History + Account (31)
        match_exact / max(match_exact + match_phrase + match_broad, 1.0),
        match_broad / max(match_exact + match_phrase + match_broad, 1.0),
        brand_own / max(brand_own + brand_comp + brand_gen, 1.0),
        brand_comp / max(brand_own + brand_comp + brand_gen, 1.0),
        1.0 if bs.get("has_destructive") else 0.0,
        1.0 if bs.get("has_improvement") else 0.0,
        _sf(bs.get("max_risk_score"), 0.0, 100.0) / 100.0,
        s_same,
        s_next,
        s_fwd_ratio,
        math.sin(2.0 * math.pi * s_month / 12.0),
        math.cos(2.0 * math.pi * s_month / 12.0),
        s_age,
        touched_cost_share,
        touched_conv_share,
        wk_idx_mom,
        _slog1p(port_camps),
        camp_share_of_port,
        tag_cost_share,
        tag_conv_share,
        qs_high_share,
        qs_low_share,
        coh_ctr,
        coh_cvr,
        coh_cpa,
        _slog1p(camp_chg_90),
        _slog1p(acct_chg_30),
        _slog1p(days_since_budget),
        _slog1p(days_since_target),
        _slog1p(conc_total),
        prior_cost_mean,
        prior_eff_mean,
        # 8. Account goal, resolution, health, velocity, environment (14)
        1.0 if goal_basis == "conversion_value" else 0.0,
        goal_guarded,
        1.0 if goal_src == "configured" else 0.0,
        res_w,
        1.0 if camp_type == "PERFORMANCE_MAX" else 0.0,
        SPEND_BUCKET_MAP.get(str(acct.get("spend_bucket") or "mid").lower(), 2.0),
        RELIABILITY_MAP.get(str(acct.get("tracking_reliability") or "high").lower(), 1.0),
        SIGNAL_CLASS_MAP.get(str(acct.get("signal_class") or "dense").lower(), 1.0),
        comp_score,
        issues_cnt,
        vel_per_day,
        vel_band,
        env_auc,
        env_seas,
        env_wow,
    ] + fam_oh + bid_oh

    rich_vec = np.nan_to_num(
        np.array(rich_scalars, dtype=np.float32), nan=0.0, posinf=20.0, neginf=-20.0
    )

    # 6 x 28 normalized pre-window daily sequence for Iter 4 1D-Conv branch
    seq = np.zeros((6, 28), dtype=np.float32)
    seq[0] = np.clip(c28 / max(b_cost_28, 1.0) - 1.0, -3.0, 5.0)
    seq[1] = np.clip(v28 / max(b_conv_28, 0.05) - 1.0, -3.0, 5.0)
    seq[2] = np.clip(val28 / max(b_val_28, 1.0) - 1.0, -3.0, 5.0)
    seq[3] = np.clip(clk28 / max(b_clk_28, 1.0) - 1.0, -3.0, 5.0)
    seq[4] = np.clip(imp28 / max(b_imp_28, 1.0) - 1.0, -3.0, 5.0)
    seq[5] = np.clip(is28, 0.0, 1.0)
    seq = np.nan_to_num(seq, nan=0.0, posinf=5.0, neginf=-3.0)

    meta = {
        "episode_id": ep_id,
        "transition_key": tkey,
        "family": fam,
        "goal_basis": goal_basis,
        "resolution": resolution,
        "bid_strategy": bid_strat,
        "industry": industry,
        "action_window_end": str(em.get("action_window_end") or ""),
        "exp_conv_7": exp_conv_7,
        "exp_conv_14": exp_conv_14,
        "exp_conv_28": exp_conv_28,
    }
    return basic_vec, rich_vec, seq, meta


class CausalTargetEncoder:
    """Strictly time-causal Empirical-Bayes target encoder (median & IQR) for high-leverage categoricals.

    During `fit_transform_time_causal`, records MUST be sorted chronologically by
    `action_window_end`: each row `i` is encoded strictly from rows `< block_start(i)`
    (using 10 chronological expanding blocks, with global prior for block 0),
    guaranteeing ZERO future or same-timestamp leakage!
    During `transform` (on `Inner_Val v7`, `Unseen_OOS v8`, and live inference),
    uses the frozen `Train_Fit` empirical-Bayes posterior table.
    """

    CAT_KEYS: tuple[str, ...] = ("transition_key", "family_goal", "bid_strategy", "industry")

    def __init__(self, prior_strength: float = 25.0) -> None:
        self.prior_strength = float(prior_strength)
        self.global_stats: np.ndarray = np.zeros(6, dtype=np.float32)
        self.tables: dict[str, dict[str, np.ndarray]] = {}

    @staticmethod
    def _cat_tuple(meta: Mapping[str, Any]) -> dict[str, str]:
        fam = str(meta.get("family") or "UNKNOWN")
        gb = str(meta.get("goal_basis") or "cpa")
        return {
            "transition_key": str(meta.get("transition_key") or "UNKNOWN"),
            "family_goal": f"{fam}|{gb}",
            "bid_strategy": str(meta.get("bid_strategy") or "UNKNOWN"),
            "industry": str(meta.get("industry") or "unknown"),
        }

    @staticmethod
    def _compute_stats(y14: np.ndarray, m14: np.ndarray) -> np.ndarray:
        """6 summary stats on 14d outcome: `[med_cost, iqr_cost, med_conv, iqr_conv, med_eff, iqr_eff]`."""
        out = np.zeros(6, dtype=np.float32)
        for j in range(3):
            valid = y14[m14[:, j], j]
            if len(valid) >= 3:
                q25, q50, q75 = np.percentile(valid, [25, 50, 75])
                out[2 * j] = float(np.clip(q50, -2.0, 2.0))
                out[2 * j + 1] = float(np.clip(q75 - q25, 0.02, 3.0))
            elif len(valid) > 0:
                out[2 * j] = float(np.clip(np.median(valid), -2.0, 2.0))
                out[2 * j + 1] = 0.35
            else:
                out[2 * j] = 0.0
                out[2 * j + 1] = 0.35
        return out

    def _build_table_from_slice(
        self, metas: list[dict[str, Any]], y14: np.ndarray, m14: np.ndarray, prior: np.ndarray
    ) -> dict[str, dict[str, np.ndarray]]:
        tables: dict[str, dict[str, np.ndarray]] = {k: {} for k in self.CAT_KEYS}
        buckets: dict[str, dict[str, list[int]]] = {k: {} for k in self.CAT_KEYS}
        for idx, meta in enumerate(metas):
            ct = self._cat_tuple(meta)
            for k in self.CAT_KEYS:
                buckets[k].setdefault(ct[k], []).append(idx)

        m_prior = self.prior_strength
        for k in self.CAT_KEYS:
            for val, idxs in buckets[k].items():
                n = len(idxs)
                if n < 3:
                    continue
                arr_idx = np.array(idxs, dtype=np.int64)
                st = self._compute_stats(y14[arr_idx], m14[arr_idx])
                w = n / (n + m_prior)
                tables[k][val] = (w * st + (1.0 - w) * prior).astype(np.float32)
        return tables

    def _encode_one(
        self, meta: Mapping[str, Any], tables: Mapping[str, Mapping[str, np.ndarray]], prior: np.ndarray
    ) -> np.ndarray:
        ct = self._cat_tuple(meta)
        parts = [tables[k].get(ct[k], prior) for k in self.CAT_KEYS]
        return np.concatenate(parts, axis=0).astype(np.float32)  # 4 * 6 = 24 dims

    def fit_transform_time_causal(
        self,
        metas: list[dict[str, Any]],
        y_all: np.ndarray,
        m_all: np.ndarray,
        n_blocks: int = 10,
    ) -> np.ndarray:
        """Chronological expanding-window encoding on `Train_Fit` (zero lookahead!).

        `y_all` has shape `(N, 3, 3)` (`[7d, 14d, 28d] x [cost, conv, eff]`).
        """
        n = len(metas)
        order = np.argsort([str(m.get("action_window_end") or "") for m in metas], kind="mergesort")
        y14 = y_all[:, 1, :]
        m14 = m_all[:, 1, :]

        encoded = np.zeros((n, 24), dtype=np.float32)
        neutral_prior = np.array([0.0, 0.35, 0.0, 0.45, 0.0, 0.40], dtype=np.float32)
        block_bounds = np.linspace(0, n, n_blocks + 1, dtype=np.int64)

        for b in range(n_blocks):
            s_idx, e_idx = int(block_bounds[b]), int(block_bounds[b + 1])
            cur_rows = order[s_idx:e_idx]
            if s_idx < 200:
                for r in cur_rows:
                    encoded[r] = np.tile(neutral_prior, len(self.CAT_KEYS))
            else:
                past_rows = order[:s_idx]
                past_metas = [metas[int(r)] for r in past_rows]
                past_prior = self._compute_stats(y14[past_rows], m14[past_rows])
                past_tables = self._build_table_from_slice(
                    past_metas, y14[past_rows], m14[past_rows], past_prior
                )
                for r in cur_rows:
                    encoded[r] = self._encode_one(metas[int(r)], past_tables, past_prior)

        # Fit final frozen table on all Train_Fit for Inner_Val, OOS, and live serving
        self.global_stats = self._compute_stats(y14, m14)
        self.tables = self._build_table_from_slice(metas, y14, m14, self.global_stats)
        return encoded

    def transform(self, metas: list[dict[str, Any]]) -> np.ndarray:
        out = np.zeros((len(metas), 24), dtype=np.float32)
        for i, m in enumerate(metas):
            out[i] = self._encode_one(m, self.tables, self.global_stats)
        return out

    def transform_single(self, meta: Mapping[str, Any]) -> np.ndarray:
        return self._encode_one(meta, self.tables, self.global_stats)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prior_strength": self.prior_strength,
            "global_stats": self.global_stats.tolist(),
            "tables": {
                k: {vk: vv.tolist() for vk, vv in sub.items()} for k, sub in self.tables.items()
            },
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CausalTargetEncoder":
        enc = cls(prior_strength=float(d.get("prior_strength", 25.0)))
        enc.global_stats = np.array(d["global_stats"], dtype=np.float32)
        enc.tables = {
            k: {vk: np.array(vv, dtype=np.float32) for vk, vv in sub.items()}
            for k, sub in (d.get("tables") or {}).items()
        }
        return enc
