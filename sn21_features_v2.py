"""SN21 AdTAO v2 Causal Feature Engineering (`Train == Serve`).

Builds strictly on top of `sn21_features.py` (all 169 v1 base rich features) and adds:
1. Previously unused live `v8` / `v5..v8` subtrees:
   - `diagnostic_position` (`q0..q4` health pillars, active/blocking/modulator counts, severities, entity-match share)
   - `account_state.archetypes`, `guardrails`, and `health.status_counts` / `compliance_trend`
   - Full 12-month `change_context.seasonality` (`cost_index_12m`, `conversions_index_12m`, seasonal efficiency shift, amplitude)
   - `change_context.touched_ad_group` 8-week dynamics (`weekly_cost_index`, `weekly_conversions_index`, `weekly_clicks_index`, keyword clickability & match mix)
   - `change_context.account` multi-campaign sibling momentum & cannibalization headroom
   - `change_context.history` `prior_outcomes.conversions`, same-family prior match, source shares (`api`/`people_web`), granular `days_since_last`
   - `action_bundle` risk tiers, reversibility, blast-radius spend/conv max+sum, status transitions, `change_descriptor`, and explicit family indicators for minor/underperforming live families (`SHARED_NEGATIVE_KEYWORD_ADD`, `ADGROUP_PAUSE`, `AD_EDIT`, `KEYWORD_ADD`, `CRITERION_CHANGE`)
   - 60-day pre-window kinematics (acceleration, 7d weekly autocorrelation, dying-campaign last-3d zero fraction, CPA CV, CPC/CVR 14d slopes, spike ratio, 60d trend, day-of-month pacing cycle)
2. 60-day normalized sequence tensor `(6, 60)` for Multi-Scale 1D-Conv `SN21ScoreNetV2`.
3. `CausalTargetEncoderV2`: strictly time-causal expanding-block Empirical-Bayes target encoder
   across ALL 3 horizons (`7d, 14d, 28d`) for `transition_key`, `family_goal`, `bid_strategy`,
   `industry`, and `family_spend_bucket` (0.0 future leakage verified in unit tests).
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any, Mapping

import numpy as np

from sn21_features import (
    BAND_SHARE_MAP,
    COUNT_BAND_MAP,
    DAYS_SINCE_MAP,
    PRIOR_DELTA_BAND_MAP,
    _aggregate_campaigns_arrays,
    _linear_slope,
    _sf,
    _slog1p,
    _sratio_delta,
    extract_basic_and_rich_features,
    unwrap_episode,
)

BLAST_TIER_MAP: dict[str, float] = {
    "none": 0.0,
    "single": 1.0,
    "low": 1.0,
    "ad_group": 1.5,
    "batch": 2.0,
    "medium": 2.0,
    "campaign": 3.0,
    "high": 3.0,
    "account": 4.0,
    "critical": 4.0,
}

COMPLIANCE_TREND_MAP: dict[str, float] = {
    "declining": -1.0,
    "worsening": -1.0,
    "down": -1.0,
    "stable": 0.0,
    "improving": 1.0,
    "up": 1.0,
}

CLUSTER_MAP: dict[str, float] = {
    "clean": 0.0,
    "healthy": 0.0,
    "low": 0.25,
    "mixed": 0.5,
    "moderate": 0.5,
    "elevated": 0.75,
    "critical": 1.0,
    "blocked": 1.0,
}


def _safe_weekly_stats(arr_raw: Any) -> tuple[float, float, float]:
    """Return `(last2_vs_all_momentum, last_value, cv)` for an 8-week index array."""
    vals = [float(x) for x in (arr_raw or []) if x is not None and math.isfinite(float(x))]
    if not vals:
        return 0.0, 1.0, 0.0
    a = np.asarray(vals, dtype=np.float64)
    mu = float(a.mean())
    last_v = float(np.clip(a[-1], 0.0, 5.0))
    if len(a) >= 4 and mu > 0.05:
        mom = _sratio_delta(float(a[-2:].mean()), mu, 0.05, 3.0)
        cv = min(4.0, float(a.std() / max(mu, 0.05)))
    else:
        mom = 0.0
        cv = 0.0
    return mom, last_v, cv


def _autocorr_lag(arr: np.ndarray, lag: int = 7) -> float:
    if len(arr) <= lag + 4:
        return 0.0
    x = arr[:-lag]
    y = arr[lag:]
    sx = float(x.std())
    sy = float(y.std())
    if sx < 1e-6 or sy < 1e-6:
        return 0.0
    c = float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))
    return max(-1.0, min(1.0, c)) if math.isfinite(c) else 0.0


def extract_v2_features(
    raw: Mapping[str, Any], is_pre_v7: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract `(rich_v2_base[v1_dim + 74], seq_28[6, 28], seq_60[6, 60], meta)` deterministically."""
    _, rich_v1, seq_28, meta = extract_basic_and_rich_features(raw, is_pre_v7=is_pre_v7)
    _, tkey, payload = unwrap_episode(raw)
    fam = meta["family"]

    em = payload.get("episode_metadata") or {}
    acct = payload.get("account_state") or {}
    ab = payload.get("action_bundle") or {}
    bs = ab.get("bundle_summary") or {}
    cc = ab.get("change_context") or {}
    acts = ab.get("actions") or []
    diag = payload.get("diagnostic_position") or {}

    # 1. `diagnostic_position` (14 features)
    rollup = diag.get("rollup") or {}
    qh = rollup.get("q_health") or {}
    q_vals = [_sf(qh.get(f"q{i}"), 1.0, 2.0) for i in range(5)]
    diag_q_min = min(q_vals)
    diag_q_mean = float(sum(q_vals) / 5.0)
    diag_active_cnt = _sf(rollup.get("active_count"), 0.0, 500.0)
    diag_blocking_cnt = _sf(rollup.get("blocking_count"), 0.0, 500.0)
    diag_mod_cnt = _sf(rollup.get("modulator_count"), 0.0, 500.0)
    diag_cluster = CLUSTER_MAP.get(str(rollup.get("cluster") or "").lower(), 0.5)
    diag_scanned = 1.0 if str(diag.get("scan_status") or "").lower() == "scanned" else 0.0

    diag_items = [x for x in (diag.get("active") or []) if isinstance(x, Mapping)] + [
        x for x in (diag.get("modulators") or []) if isinstance(x, Mapping)
    ]
    diag_max_sev = 0.0
    diag_sum_sev = 0.0
    diag_ent_match = 0.0
    for item in diag_items:
        sev = _sf(item.get("severity_score"), 0.0, 200.0) / 100.0
        diag_max_sev = max(diag_max_sev, sev)
        diag_sum_sev += sev
        if str(item.get("inclusion_reason") or "").lower() == "entity_match":
            diag_ent_match += 1.0
    diag_ent_match_share = diag_ent_match / max(len(diag_items), 1)

    # 2. `account_state.archetypes`, `guardrails`, `health` (8 features)
    archs = [x for x in (acct.get("archetypes") or []) if isinstance(x, Mapping)]
    arch_cnt = float(len(archs))
    arch_max_sev = max((_sf(x.get("severity_score"), 0.0, 200.0) / 100.0 for x in archs), default=0.0)
    arch_high_risk = sum(1.0 for x in archs if _sf(x.get("base_risk"), 0.0, 10.0) >= 3.0)

    guards = [x for x in (acct.get("guardrails") or []) if isinstance(x, Mapping)]
    guard_active = [x for x in guards if x.get("active")]
    guard_active_cnt = float(len(guard_active))
    guard_max_sev = max((_sf(x.get("severity"), 0.0, 200.0) / 100.0 for x in guard_active), default=0.0)

    health = acct.get("health") or {}
    h_sc = health.get("status_counts") or {}
    h_checks = max(_sf(health.get("checks_run"), 0.0, 500.0), 1.0)
    h_passed_share = _sf(h_sc.get("evaluated_passed"), 0.0, 500.0) / h_checks
    h_trig_share = _sf(h_sc.get("triggered"), 0.0, 500.0) / h_checks
    h_trend = COMPLIANCE_TREND_MAP.get(str(health.get("compliance_trend") or "stable").lower(), 0.0)

    # 3. Full 12-month `change_context.seasonality` (10 features)
    seas = cc.get("seasonality") or {}
    m_idx_1based = int(max(1, min(12, round(_sf(seas.get("month"), 6.0, 12.0)))))
    m0 = m_idx_1based - 1
    m_next = (m0 + 1) % 12

    cost_12 = [float(x) for x in (seas.get("cost_index_12m") or []) if x is not None and math.isfinite(float(x))]
    conv_12 = [float(x) for x in (seas.get("conversions_index_12m") or []) if x is not None and math.isfinite(float(x))]
    if len(cost_12) == 12:
        c12_arr = np.clip(np.asarray(cost_12, dtype=np.float64), 0.05, 6.0)
        sc_same = float(c12_arr[m0])
        sc_next = float(c12_arr[m_next])
        sc_mu = float(c12_arr.mean())
        seas_cost_fwd = _sratio_delta(sc_next, sc_same, 0.05, 3.0)
        seas_cost_amp = min(4.0, float(c12_arr.max() - c12_arr.min()))
        seas_cost_curr_vs_mu = _sratio_delta(sc_same, sc_mu, 0.05, 3.0)
        seas_cost_next_vs_mu = _sratio_delta(sc_next, sc_mu, 0.05, 3.0)
    else:
        sc_same = _sf(seas.get("same_month_last_year"), 1.0, 6.0)
        sc_next = _sf(seas.get("next_month_last_year"), 1.0, 6.0)
        seas_cost_fwd = _sratio_delta(sc_next, max(sc_same, 0.1), 0.05, 3.0)
        seas_cost_amp = 0.0
        seas_cost_curr_vs_mu = sc_same - 1.0
        seas_cost_next_vs_mu = sc_next - 1.0

    if len(conv_12) == 12:
        v12_arr = np.clip(np.asarray(conv_12, dtype=np.float64), 0.05, 6.0)
        sv_same = float(v12_arr[m0])
        sv_next = float(v12_arr[m_next])
        sv_mu = float(v12_arr.mean())
        seas_conv_fwd = _sratio_delta(sv_next, sv_same, 0.05, 3.0)
        seas_conv_amp = min(4.0, float(v12_arr.max() - v12_arr.min()))
        seas_conv_curr_vs_mu = _sratio_delta(sv_same, sv_mu, 0.05, 3.0)
        seas_conv_next_vs_mu = _sratio_delta(sv_next, sv_mu, 0.05, 3.0)
    else:
        sv_same, sv_next = 1.0, 1.0
        seas_conv_fwd = seas_cost_fwd
        seas_conv_amp = 0.0
        seas_conv_curr_vs_mu = 0.0
        seas_conv_next_vs_mu = 0.0
    seas_eff_fwd = max(-3.0, min(3.0, seas_conv_fwd - seas_cost_fwd))

    # 4. `change_context.touched_ad_group` 8-week dynamics & keywords (10 features)
    tag_cc = cc.get("touched_ad_group") or {}
    tag_wk_cost_mom, tag_wk_cost_last, tag_wk_cost_cv = _safe_weekly_stats(tag_cc.get("weekly_cost_index"))
    tag_wk_conv_mom, tag_wk_conv_last, _ = _safe_weekly_stats(tag_cc.get("weekly_conversions_index"))
    tag_wk_clk_mom, _, _ = _safe_weekly_stats(tag_cc.get("weekly_clicks_index"))
    tag_kws = [k for k in (tag_cc.get("keywords") or []) if isinstance(k, Mapping)]
    tag_kw_cnt = COUNT_BAND_MAP.get(str(tag_cc.get("keywords_band") or "0"), float(len(tag_kws)))
    tag_no_clicks_share = (
        sum(1.0 for k in tag_kws if str(k.get("conversion_rate_vs_ad_group") or "").lower() == "no_clicks")
        / max(len(tag_kws), 1)
    )
    tag_status_paused = 1.0 if str(tag_cc.get("status") or "").lower() == "paused" else 0.0
    tag_mt_mix = tag_cc.get("match_type_mix") or {}
    tag_mt_exact = BAND_SHARE_MAP.get(str(tag_mt_mix.get("exact") or "0"), 0.0)
    tag_mt_broad = BAND_SHARE_MAP.get(str(tag_mt_mix.get("broad") or "0"), 0.0)

    # 5. `change_context.account` siblings, themes & cohort depth (8 features)
    cc_acct = cc.get("account") or {}
    cc_camps = [c for c in (cc_acct.get("campaigns") or []) if isinstance(c, Mapping)]
    sib_cost_share = 0.0
    sib_conv_share = 0.0
    sib_moms: list[float] = []
    touched_mom = 0.0
    n_sib = 0
    for c_row in cc_camps:
        w_mom, _, _ = _safe_weekly_stats(c_row.get("weekly_cost_index"))
        if c_row.get("touched"):
            touched_mom = w_mom
        else:
            n_sib += 1
            sib_cost_share += BAND_SHARE_MAP.get(str(c_row.get("cost_share") or "0"), 0.0)
            sib_conv_share += BAND_SHARE_MAP.get(str(c_row.get("conversion_share") or "0"), 0.0)
            sib_moms.append(w_mom)
    sib_cost_share = min(1.5, sib_cost_share)
    sib_conv_share = min(1.5, sib_conv_share)
    sib_wk_mom = float(np.mean(sib_moms)) if sib_moms else 0.0
    touched_vs_sib_mom = max(-3.0, min(3.0, touched_mom - sib_wk_mom))
    theme_mix = cc_acct.get("theme_mix") or {}
    theme_conc = max((BAND_SHARE_MAP.get(str(v), 0.0) for v in theme_mix.values()), default=0.5) if isinstance(theme_mix, Mapping) else 0.5
    cc_cov_full = 1.0 if str(cc.get("coverage") or "").lower() == "full" else 0.0
    cohort = cc.get("cohort") or {}
    coh_depth = _sf(cohort.get("cohort_depth"), 0.0, 10.0)
    coh_size = COUNT_BAND_MAP.get(str(cohort.get("cohort_size") or "0"), 0.0)

    # 6. `change_context.history` deeper signals (10 features)
    hist = cc.get("history") or {}
    priors = [p for p in (hist.get("prior_outcomes") or []) if isinstance(p, Mapping)]
    prior_conv_vals = [PRIOR_DELTA_BAND_MAP.get(str(p.get("conversions") or ""), 0.0) for p in priors]
    prior_conv_mean = float(np.mean(prior_conv_vals)) if prior_conv_vals else 0.0
    same_c, same_v, same_e = [], [], []
    for p in priors:
        p_chg = str(p.get("change") or "").upper()
        if p_chg and (p_chg == fam or fam in p_chg or p_chg in fam):
            same_c.append(PRIOR_DELTA_BAND_MAP.get(str(p.get("cost") or ""), 0.0))
            same_v.append(PRIOR_DELTA_BAND_MAP.get(str(p.get("conversions") or ""), 0.0))
            same_e.append(PRIOR_DELTA_BAND_MAP.get(str(p.get("efficiency") or ""), 0.0))
    prior_same_cost = float(np.mean(same_c)) if same_c else 0.0
    prior_same_conv = float(np.mean(same_v)) if same_v else 0.0
    prior_same_eff = float(np.mean(same_e)) if same_e else 0.0

    acct_hist = hist.get("account") or {}
    acct_chg_90 = COUNT_BAND_MAP.get(str(acct_hist.get("changes_90d") or "0"), 0.0)
    by_src = acct_hist.get("by_source") or {}
    acct_api_share = BAND_SHARE_MAP.get(str(by_src.get("api") or "0"), 0.0)
    acct_people_share = BAND_SHARE_MAP.get(str(by_src.get("people_web") or "0"), 0.0)
    camp_hist = hist.get("campaign") or {}
    days_since_ad = DAYS_SINCE_MAP.get(str((camp_hist.get("ad") or {}).get("days_since_last") or "none_in_90d"), 120.0)
    days_since_asset = DAYS_SINCE_MAP.get(str((camp_hist.get("asset") or {}).get("days_since_last") or "none_in_90d"), 120.0)
    days_since_kw = DAYS_SINCE_MAP.get(
        str((camp_hist.get("keyword_or_ad_group_target") or {}).get("days_since_last") or "none_in_90d"), 120.0
    )

    # 7. `action_bundle` granular risk, blast & explicit minor-family flags (12 features)
    cd = bs.get("change_descriptor") or {}
    bs_desc_share = _sf(cd.get("described_share"), 0.0, 1.0)
    bs_max_blast_tier = BLAST_TIER_MAP.get(str(bs.get("max_blast_radius_tier") or "none").lower(), 1.0)

    n_a = max(len(acts), 1)
    r_high = r_med = rev_low = 0.0
    spend_cs: list[float] = []
    conv_cs: list[float] = []
    st_p2e = st_e2p = 0.0
    distinct_types: set[str] = set()
    for a in acts:
        if not isinstance(a, Mapping):
            continue
        distinct_types.add(str(a.get("type") or "").upper())
        rt = str(a.get("risk_tier") or "").lower()
        if rt in ("high", "critical"):
            r_high += 1.0
        elif rt == "medium":
            r_med += 1.0
        rv = str(a.get("reversibility") or "").lower()
        if rv in ("low", "irreversible", "hard"):
            rev_low += 1.0
        br = a.get("blast_radius")
        if isinstance(br, Mapping):
            spend_cs.append(_sf(br.get("spend_contribution"), 0.0, 5.0))
            conv_cs.append(_sf(br.get("conversion_contribution"), 0.0, 5.0))
        desc = a.get("descriptor")
        if isinstance(desc, Mapping):
            sf_s = str(desc.get("status_from") or "").lower()
            st_s = str(desc.get("status_to") or "").lower()
            if sf_s == "paused" and st_s == "enabled":
                st_p2e = 1.0
            elif sf_s == "enabled" and st_s == "paused":
                st_e2p = 1.0

    # 8. 60-day pre-window kinematics & 60-day sequence tensor (12 features + seq_60[6, 60])
    cost, conv, cval, clicks, impr, imp_share, _, _, _ = _aggregate_campaigns_arrays(payload, is_pre_v7=is_pre_v7)
    # Pad/trim to exact 60 days
    def _tail60(arr: np.ndarray) -> np.ndarray:
        if len(arr) >= 60:
            return arr[-60:].astype(np.float64)
        out = np.zeros(60, dtype=np.float64)
        out[-len(arr):] = arr
        return out

    c60 = _tail60(cost)
    v60 = _tail60(conv)
    val60 = _tail60(cval)
    clk60 = _tail60(clicks)
    imp60 = _tail60(impr)
    is60 = _tail60(imp_share)

    c28, v28, clk28 = c60[-28:], v60[-28:], clk60[-28:]
    row28 = (c28 > 0) | (imp60[-28:] > 0) | (clk28 > 0) | (v28 > 0)
    b_cost_28 = float(c28[row28].mean()) if row28.any() else float(c28.mean())
    b_conv_28 = float(v28[row28].mean()) if row28.any() else float(v28.mean())
    b_val_28 = float(val60[-28:][row28].mean()) if row28.any() else float(val60[-28:].mean())
    b_clk_28 = float(clk28[row28].mean()) if row28.any() else float(clk28.mean())
    b_imp_28 = float(imp60[-28:][row28].mean()) if row28.any() else float(imp60[-28:].mean())

    drift_c_3_vs_14 = _sratio_delta(float(c28[-3:].mean()), float(c28[-14:].mean()), 1.0, 4.0)
    drift_v_3_vs_14 = _sratio_delta(float(v28[-3:].mean()), float(v28[-14:].mean()), 0.001, 4.0)
    cost_ac7 = _autocorr_lag(c60, 7)
    cost_last3_zero = float((c28[-3:] <= 0).mean())
    conv_last7_zero = float((v28[-7:] <= 0).mean())

    daily_cpa_28 = np.where(v28 > 0.05, c28 / np.maximum(v28, 0.05), 0.0)
    pos_cpa = daily_cpa_28[daily_cpa_28 > 0]
    cpa_cv_28 = min(5.0, float(pos_cpa.std() / pos_cpa.mean())) if len(pos_cpa) >= 3 and pos_cpa.mean() > 0 else 0.0
    daily_cpc_14 = np.where(clk28[-14:] > 0.5, c28[-14:] / np.maximum(clk28[-14:], 0.5), 0.0)
    daily_cvr_14 = np.where(clk28[-14:] > 0.5, v28[-14:] / np.maximum(clk28[-14:], 0.5), 0.0)
    cpc_slope_14 = _linear_slope(daily_cpc_14)
    cvr_slope_14 = _linear_slope(daily_cvr_14)
    med_c28 = float(np.median(c28))
    p90_c28 = float(np.percentile(c28, 90))
    cost_p90_med = min(5.0, p90_c28 / max(med_c28, 1.0)) if med_c28 > 1.0 else 1.0
    cost_slope_60 = _linear_slope(c60)
    conv_slope_60 = _linear_slope(v60)

    # Day-of-month pacing cycle (month-end budget resets in Google Ads!)
    d_idx = payload.get("date_index") or []
    dom = 15.0
    if isinstance(d_idx, list) and d_idx:
        try:
            dom = float(date.fromisoformat(str(d_idx[-1])[:10]).day)
        except ValueError:
            pass

    v2_extra = np.array(
        [
            # 1. diagnostic_position (14)
            q_vals[0], q_vals[1], q_vals[2], q_vals[3], q_vals[4],
            diag_q_min, diag_q_mean,
            _slog1p(diag_active_cnt), _slog1p(diag_blocking_cnt), _slog1p(diag_mod_cnt),
            1.0 if diag_blocking_cnt > 0 else 0.0,
            diag_cluster, diag_scanned,
            diag_max_sev, _slog1p(diag_sum_sev), diag_ent_match_share,
            # 2. archetypes, guardrails, health (8)
            _slog1p(arch_cnt), arch_max_sev, _slog1p(arch_high_risk),
            _slog1p(guard_active_cnt), guard_max_sev,
            h_passed_share, h_trig_share, h_trend,
            # 3. seasonality 12m (10)
            sv_same, sv_next, seas_conv_fwd, seas_eff_fwd,
            seas_cost_amp, seas_conv_amp,
            seas_cost_curr_vs_mu, seas_cost_next_vs_mu,
            seas_conv_curr_vs_mu, seas_conv_next_vs_mu,
            # 4. touched_ad_group (11)
            tag_wk_cost_mom, tag_wk_cost_last, tag_wk_cost_cv,
            tag_wk_conv_mom, tag_wk_conv_last, tag_wk_clk_mom,
            _slog1p(tag_kw_cnt), tag_no_clicks_share, tag_status_paused,
            tag_mt_exact, tag_mt_broad,
            # 5. siblings & cohort (8)
            sib_cost_share, sib_conv_share, sib_wk_mom, touched_vs_sib_mom,
            _slog1p(float(n_sib)), theme_conc, cc_cov_full, coh_depth, _slog1p(coh_size),
            # 6. history (11)
            prior_conv_mean, prior_same_cost, prior_same_conv, prior_same_eff,
            _slog1p(float(len(priors))), _slog1p(acct_chg_90),
            acct_api_share, acct_people_share,
            _slog1p(days_since_ad), _slog1p(days_since_asset), _slog1p(days_since_kw),
            # 7. action bundle risk & minor family indicators (15)
            bs_desc_share, bs_max_blast_tier,
            r_high / n_a, r_med / n_a, rev_low / n_a,
            max(spend_cs) if spend_cs else 0.0, min(5.0, float(sum(spend_cs))),
            max(conv_cs) if conv_cs else 0.0, min(5.0, float(sum(conv_cs))),
            st_p2e, st_e2p, _slog1p(float(len(distinct_types))),
            1.0 if fam == "ADGROUP_PAUSE" else 0.0,
            1.0 if fam == "SHARED_NEGATIVE_KEYWORD_ADD" else 0.0,
            1.0 if (fam == "KEYWORD_ADD" or fam == "AD_EDIT") else 0.0,
            # 8. 60d pre-window kinematics & pacing cycle (13)
            drift_c_3_vs_14, drift_v_3_vs_14, cost_ac7,
            cost_last3_zero, conv_last7_zero,
            cpa_cv_28, cpc_slope_14, cvr_slope_14,
            cost_p90_med, cost_slope_60, conv_slope_60,
            math.sin(2.0 * math.pi * dom / 31.0),
            math.cos(2.0 * math.pi * dom / 31.0),
        ],
        dtype=np.float32,
    )
    v2_extra = np.nan_to_num(v2_extra, nan=0.0, posinf=20.0, neginf=-20.0)
    rich_v2 = np.concatenate([rich_v1, v2_extra], axis=0).astype(np.float32)

    # 6 x 60 normalized pre-window daily sequence for SN21ScoreNetV2
    seq_60 = np.zeros((6, 60), dtype=np.float32)
    seq_60[0] = np.clip(c60 / max(b_cost_28, 1.0) - 1.0, -3.0, 5.0)
    seq_60[1] = np.clip(v60 / max(b_conv_28, 0.05) - 1.0, -3.0, 5.0)
    seq_60[2] = np.clip(val60 / max(b_val_28, 1.0) - 1.0, -3.0, 5.0)
    seq_60[3] = np.clip(clk60 / max(b_clk_28, 1.0) - 1.0, -3.0, 5.0)
    seq_60[4] = np.clip(imp60 / max(b_imp_28, 1.0) - 1.0, -3.0, 5.0)
    seq_60[5] = np.clip(is60, 0.0, 1.0)
    seq_60 = np.nan_to_num(seq_60, nan=0.0, posinf=5.0, neginf=-3.0)

    # Enrich meta with spend_bucket for v2 target encoding & regime context
    meta = dict(meta)
    meta["spend_bucket"] = str(acct.get("spend_bucket") or "mid").lower()
    meta["diag_q_min"] = float(diag_q_min)
    meta["seas_eff_fwd"] = float(seas_eff_fwd)
    meta["tkey_sub"] = tkey.split(":")[1] if ":" in tkey else ""
    return rich_v2, seq_28, seq_60, meta


class CausalTargetEncoderV2:
    """Strictly time-causal expanding-block Empirical-Bayes target encoder across ALL 3 horizons
    (`7d, 14d, 28d` medians + IQRs = 18 stats per key x 5 keys = 90 dims? Compact: 12 stats/key ->
    `[med_7d, med_14d, med_28d, iqr_14d]` x 3 metrics = 12 dims x 5 keys = 60 dims).

    ZERO future leakage: row `i` in block `b` is strictly encoded from blocks `< b` ordered by
    `action_window_end`.
    """

    CAT_KEYS: tuple[str, ...] = (
        "transition_key",
        "family_goal",
        "family_spend",
        "bid_strategy",
        "industry",
    )
    STAT_DIM: int = 12  # per metric (3): [med_7d, med_14d, med_28d, iqr_14d]
    OUT_DIM: int = len(CAT_KEYS) * STAT_DIM  # 60 dims

    def __init__(self, prior_strength: float = 25.0) -> None:
        self.prior_strength = float(prior_strength)
        self.global_stats: np.ndarray = np.zeros(self.STAT_DIM, dtype=np.float32)
        self.tables: dict[str, dict[str, np.ndarray]] = {}

    @staticmethod
    def _cat_tuple(meta: Mapping[str, Any]) -> dict[str, str]:
        fam = str(meta.get("family") or "UNKNOWN")
        gb = str(meta.get("goal_basis") or "cpa")
        sb = str(meta.get("spend_bucket") or "mid")
        return {
            "transition_key": str(meta.get("transition_key") or "UNKNOWN"),
            "family_goal": f"{fam}|{gb}",
            "family_spend": f"{fam}|{sb}",
            "bid_strategy": str(meta.get("bid_strategy") or "UNKNOWN"),
            "industry": str(meta.get("industry") or "unknown"),
        }

    @classmethod
    def _compute_stats(cls, y_all: np.ndarray, m_all: np.ndarray) -> np.ndarray:
        out = np.zeros(cls.STAT_DIM, dtype=np.float32)
        for mi in range(3):
            for hi in range(3):
                v = y_all[m_all[:, hi, mi], hi, mi]
                out[mi * 4 + hi] = float(np.clip(np.median(v), -2.0, 2.0)) if len(v) > 0 else 0.0
            v14 = y_all[m_all[:, 1, mi], 1, mi]
            if len(v14) >= 4:
                q25, q75 = np.percentile(v14, [25, 75])
                out[mi * 4 + 3] = float(np.clip(q75 - q25, 0.02, 3.0))
            else:
                out[mi * 4 + 3] = 0.35
        return out

    def _build_table_from_slice(
        self, metas: list[dict[str, Any]], y_all: np.ndarray, m_all: np.ndarray, prior: np.ndarray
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
                arr_idx = np.asarray(idxs, dtype=np.int64)
                st = self._compute_stats(y_all[arr_idx], m_all[arr_idx])
                w = n / (n + m_prior)
                tables[k][val] = (w * st + (1.0 - w) * prior).astype(np.float32)
        return tables

    def _encode_one(
        self, meta: Mapping[str, Any], tables: Mapping[str, Mapping[str, np.ndarray]], prior: np.ndarray
    ) -> np.ndarray:
        ct = self._cat_tuple(meta)
        return np.concatenate([tables[k].get(ct[k], prior) for k in self.CAT_KEYS], axis=0).astype(np.float32)

    def fit_transform_time_causal(
        self,
        metas: list[dict[str, Any]],
        y_all: np.ndarray,
        m_all: np.ndarray,
        n_blocks: int = 12,
    ) -> np.ndarray:
        n = len(metas)
        order = np.argsort([str(m.get("action_window_end") or "") for m in metas], kind="mergesort")
        encoded = np.zeros((n, self.OUT_DIM), dtype=np.float32)
        neutral = np.array([0.0, 0.0, 0.0, 0.35, 0.0, 0.0, 0.0, 0.45, 0.0, 0.0, 0.0, 0.40], dtype=np.float32)
        block_bounds = np.linspace(0, n, n_blocks + 1, dtype=np.int64)

        for b in range(n_blocks):
            s_idx, e_idx = int(block_bounds[b]), int(block_bounds[b + 1])
            cur_rows = order[s_idx:e_idx]
            if s_idx < 200:
                for r in cur_rows:
                    encoded[r] = np.tile(neutral, len(self.CAT_KEYS))
            else:
                past_rows = order[:s_idx]
                past_metas = [metas[int(r)] for r in past_rows]
                past_prior = self._compute_stats(y_all[past_rows], m_all[past_rows])
                past_tables = self._build_table_from_slice(
                    past_metas, y_all[past_rows], m_all[past_rows], past_prior
                )
                for r in cur_rows:
                    encoded[r] = self._encode_one(metas[int(r)], past_tables, past_prior)

        self.global_stats = self._compute_stats(y_all, m_all)
        self.tables = self._build_table_from_slice(metas, y_all, m_all, self.global_stats)
        return encoded

    def transform(self, metas: list[dict[str, Any]]) -> np.ndarray:
        out = np.zeros((len(metas), self.OUT_DIM), dtype=np.float32)
        for i, m in enumerate(metas):
            out[i] = self._encode_one(m, self.tables, self.global_stats)
        return out

    def transform_single(self, meta: Mapping[str, Any]) -> np.ndarray:
        return self._encode_one(meta, self.tables, self.global_stats)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 2,
            "prior_strength": self.prior_strength,
            "global_stats": self.global_stats.tolist(),
            "tables": {
                k: {vk: vv.tolist() for vk, vv in sub.items()} for k, sub in self.tables.items()
            },
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CausalTargetEncoderV2":
        enc = cls(prior_strength=float(d.get("prior_strength", 25.0)))
        enc.global_stats = np.asarray(d["global_stats"], dtype=np.float32)
        enc.tables = {
            k: {vk: np.asarray(vv, dtype=np.float32) for vk, vv in sub.items()}
            for k, sub in (d.get("tables") or {}).items()
        }
        return enc
