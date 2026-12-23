#!/usr/bin/env python3
"""SN21 AdTAO Production Container Entrypoint (`MINER_MODEL_SPEC.md` v1.1 compliant).

Execution Contract:
- Reads one episode payload JSON per line from `stdin`;
- Writes one prediction JSON per line to `stdout` (`{"episode_id": ..., "horizons": {"7": ..., "14": ..., "28": ...}}`);
- Offline (`--network=none`), read-only filesystem compatible, single-threaded (`RLIMIT_AS <= 3,072 MB`),
  100% deterministic byte-for-byte across repeated invocations, `<30 ms/episode` on CPU.
"""

from __future__ import annotations

import os

# Enforce single-thread arena caps BEFORE importing numpy / lightgbm / xgboost / catboost
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
os.environ.setdefault("PYTHONHASHSEED", "0")

import json
import sys
from typing import Any, Mapping

import joblib
import numpy as np
import xgboost as xgb

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from sn21_features import CausalTargetEncoder, extract_basic_and_rich_features, unwrap_episode
from sn21_features_v2 import CausalTargetEncoderV2, extract_v2_features
from sn21_neural_numpy import (
    apply_decision_calibration,
    build_meta_stack_features,
    combine_gm_stack_numpy,
    forward_meta_stacker_numpy,
    forward_score_net_numpy,
    forward_score_net_v2_numpy,
    forward_tabm_plr_numpy,
)
from sn21_scorer import METRICS

DEFAULT_BUNDLE_PATH = os.path.join(BASE_DIR, "models", "sn21_champion_bundle.pkl")

# Safe fallback constants if an unexpected malformed payload lacks fields
_FALLBACK_SPREAD = {"cost_delta_pct": 0.28, "conversions_delta_pct": 0.36, "efficiency_delta_pct": 0.31}


def extract_regime_context_from_meta(meta: Mapping[str, Any]) -> np.ndarray:
    """Compact 8-dim regime context shared identically between `train_sn21_v2.py` and `miner_entrypoint.py`."""
    fam = str(meta.get("family") or "UNKNOWN")
    gb = str(meta.get("goal_basis") or "cpa").lower()
    res = str(meta.get("resolution") or "high").lower()
    res_w = 1.0 if res == "high" else (0.7 if res == "medium" else 0.4)
    return np.array(
        [
            1.0 if gb == "conversion_value" else 0.0,
            res_w,
            float(meta.get("diag_q_min", 1.0)),
            float(meta.get("seas_eff_fwd", 0.0)),
            1.0 if fam == "BUDGET" else 0.0,
            1.0 if fam == "CAMPAIGN_PAUSE" else 0.0,
            1.0 if fam == "COMPOSITE" else 0.0,
            1.0 if fam == "TARGET" else 0.0,
        ],
        dtype=np.float32,
    )


class SN21ChampionPredictor:
    """Self-contained deterministic CPU predictor supporting both `sn21_champion_v1` and `sn21_champion_v2`."""

    def __init__(self, bundle_path: str | None = None) -> None:
        path = bundle_path or os.environ.get("SN21_MODEL_BUNDLE", DEFAULT_BUNDLE_PATH)
        bundle = joblib.load(path)
        fmt = bundle.get("format_version") if isinstance(bundle, dict) else None
        if fmt not in ("sn21_champion_v1", "sn21_champion_v2"):
            raise ValueError(f"Unsupported SN21 model bundle at {path}: format_version={fmt}")

        self.format_version: str = fmt
        if fmt == "sn21_champion_v2":
            self.te: Any = CausalTargetEncoderV2.from_dict(bundle["target_encoder"])
        else:
            self.te = CausalTargetEncoder.from_dict(bundle["target_encoder"])
        self.gbdt_w: tuple[float, float, float] = tuple(float(x) for x in bundle["gbdt_weights"])
        self.w_nn: float = float(bundle["w_nn"])
        self.lgb_models: dict[str, Any] = bundle["lgb_models"]
        self.xgb_models: dict[str, Any] = bundle["xgb_models"]
        self.cb_models: dict[str, Any] = bundle["cb_models"]
        self.nn_states: list[dict[str, np.ndarray]] = bundle["nn_states"]
        self.meta_states: list[dict[str, np.ndarray]] = list(bundle.get("meta_states") or [])
        self.w_meta: float = float(bundle.get("w_meta", 0.0))
        # Optional v3.2 Kaggle GM components (pure-NumPy TabM-PLR + Recency LGB + Hill-Climb stack)
        self.tabm_states: list[dict[str, np.ndarray]] = list(bundle.get("tabm_states") or [])
        self.tabm_rec_states: list[dict[str, np.ndarray]] = list(bundle.get("tabm_rec_states") or [])
        self.lgb_rec_models: dict[str, Any] = dict(bundle.get("lgb_rec_models") or {})
        self.gm_stack_cfg: dict[str, Any] | None = bundle.get("gm_stack_cfg")
        self.w_dir_tabm: float = float(bundle.get("w_dir_tabm", 0.0))
        self.preserve_v31_qw1_conv_anchor: bool = bool(bundle.get("preserve_v31_qw1_conv_anchor", False))
        self.dir_models: dict[int, Any] = bundle["dir_models"]
        self.dir_iso: dict[int, Any] = bundle["dir_iso"]
        # QW2: 6 unscored `goal_miss` / `instability` heads are NOT scored by upstream
        # (`MINER_MODEL_SPEC.md`: accepted but not scored). Short-circuit to deterministic
        # calibrated constants by default to cut latency & RAM!
        self.skip_unscored_aux_heads: bool = bool(bundle.get("skip_unscored_aux_heads", True))
        aux_consts = bundle.get("unscored_aux_constants") or {}
        self.gm_constants: tuple[float, float, float] = tuple(
            round(float(np.clip(x, 0.0, 1.0)), 6)
            for x in (aux_consts.get("goal_miss_probability") or (0.28, 0.28, 0.28))
        )
        self.in_constants: tuple[float, float, float] = tuple(
            round(float(np.clip(x, 0.0, 1.0)), 6)
            for x in (aux_consts.get("instability_risk") or (0.20, 0.20, 0.20))
        )
        self.gm_models: dict[int, Any] = {} if self.skip_unscored_aux_heads else (bundle.get("goal_miss_models") or {})
        self.gm_iso: dict[int, Any] = {} if self.skip_unscored_aux_heads else (bundle.get("goal_miss_iso") or {})
        self.in_models: dict[int, Any] = {} if self.skip_unscored_aux_heads else (bundle.get("instab_models") or {})
        self.in_iso: dict[int, Any] = {} if self.skip_unscored_aux_heads else (bundle.get("instab_iso") or {})
        self.cal_params: dict[str, Any] = bundle["cal_params"]

        # Pin single-thread CPU parameters defensively & cache zero-overhead public booster handles
        self._lgb_boosters: dict[str, Any] = {}
        for k, m in self.lgb_models.items():
            m.set_params(n_jobs=1)
            self._lgb_boosters[k] = getattr(m, "_Booster", None)
        self._lgb_rec_boosters: dict[str, Any] = {}
        for k, m in self.lgb_rec_models.items():
            m.set_params(n_jobs=1)
            self._lgb_rec_boosters[k] = getattr(m, "_Booster", None)
        self._xgb_boosters: dict[str, Any] = {}
        for k, m in self.xgb_models.items():
            m.set_params(device="cpu", n_jobs=1)
            b = m.get_booster()
            b.set_param({"device": "cpu", "nthread": 1})
            self._xgb_boosters[k] = b
        self._dir_boosters: dict[int, Any] = {}
        for k, m in self.dir_models.items():
            m.set_params(n_jobs=1)
            self._dir_boosters[k] = getattr(m, "_Booster", None)
        for d in (self.gm_models, self.in_models):
            for m in d.values():
                m.set_params(n_jobs=1)

    def predict_episode(self, raw_episode: Mapping[str, Any]) -> dict[str, Any]:
        ep_id, _, _ = unwrap_episode(raw_episode)
        if self.format_version == "sn21_champion_v2":
            rich_base, _, seq_60, meta = extract_v2_features(raw_episode, is_pre_v7=False)
            te_vec = self.te.transform_single(meta)
            x_rich = np.ascontiguousarray(
                np.concatenate([rich_base, te_vec], axis=0).reshape(1, -1), dtype=np.float32
            )
            x_seq = seq_60.reshape(1, 6, 60).astype(np.float32)
        else:
            _, rich_base, seq, meta = extract_basic_and_rich_features(raw_episode, is_pre_v7=False)
            te_vec = self.te.transform_single(meta)
            x_rich = np.ascontiguousarray(
                np.concatenate([rich_base, te_vec], axis=0).reshape(1, -1), dtype=np.float32
            )
            x_seq = seq.reshape(1, 6, 28).astype(np.float32)

        p_lgb = np.zeros((1, 3, 3, 3), dtype=np.float32)
        p_xgb = np.zeros((1, 3, 3, 3), dtype=np.float32)
        p_cb = np.zeros((1, 3, 3, 3), dtype=np.float32)

        # Zero-copy / single-allocation inputs shared across all GBDT heads (0.00e+00 bit-identical)
        x_rich_f64 = np.ascontiguousarray(x_rich, dtype=np.float64)
        x_rich_list = x_rich[0].tolist()
        xgb_dm = xgb.DMatrix(x_rich, nthread=1)

        for hi in range(3):
            for mi in range(3):
                key_hm = f"{hi}_{mi}"
                for qi in range(3):
                    key_hmq = f"{hi}_{mi}_{qi}"
                    lb = self._lgb_boosters.get(key_hmq)
                    if lb is not None:
                        p_lgb[0, hi, mi, qi] = float(lb.predict(x_rich_f64, num_threads=1, validate_features=False)[0])
                    else:
                        p_lgb[0, hi, mi, qi] = float(self.lgb_models[key_hmq].predict(x_rich_f64)[0])
                    if key_hmq in self.cb_models:
                        p_cb[0, hi, mi, qi] = float(
                            np.asarray(self.cb_models[key_hmq].predict(x_rich_list, thread_count=1)).reshape(-1)[0]
                        )
                p_xgb[0, hi, mi, :] = np.asarray(
                    self._xgb_boosters[key_hm].predict(xgb_dm), dtype=np.float32
                ).reshape(3)
                if key_hm in self.cb_models:
                    p_cb[0, hi, mi, :] = np.asarray(
                        self.cb_models[key_hm].predict(x_rich_list, thread_count=1), dtype=np.float32
                    ).reshape(3)

        wl, wx, wc = self.gbdt_w
        p_gbdt = wl * p_lgb + wx * p_xgb + wc * p_cb

        if self.format_version == "sn21_champion_v2":
            nn_outs = [forward_score_net_v2_numpy(x_rich, x_seq, st) for st in self.nn_states]
        else:
            nn_outs = [forward_score_net_numpy(x_rich, x_seq, st) for st in self.nn_states]
        p_nn = np.mean(nn_outs, axis=0)

        p_blend = (1.0 - self.w_nn) * p_gbdt + self.w_nn * p_nn

        dir_p = np.zeros((1, 3), dtype=np.float32)
        gm_probs: list[float] = []
        in_probs: list[float] = []

        for hi in range(3):
            db = self._dir_boosters.get(hi)
            if db is not None:
                d_raw = np.asarray(
                    db.predict(x_rich_f64, num_threads=1, validate_features=False), dtype=np.float64
                ).reshape(-1)
            else:
                d_raw = self.dir_models[hi].predict_proba(x_rich_f64)[:, 1]
            dir_p[0, hi] = float(self.dir_iso[hi].transform(d_raw)[0])

            if self.skip_unscored_aux_heads or hi not in self.gm_models or hi not in self.in_models:
                gm_probs.append(self.gm_constants[hi])
                in_probs.append(self.in_constants[hi])
            else:
                gm_raw = self.gm_models[hi].predict_proba(x_rich)[:, 1]
                gm_probs.append(round(float(np.clip(self.gm_iso[hi].transform(gm_raw)[0], 0.0, 1.0)), 6))

                in_raw = self.in_models[hi].predict_proba(x_rich)[:, 1]
                in_probs.append(round(float(np.clip(self.in_iso[hi].transform(in_raw)[0], 0.0, 1.0)), 6))

        exp_conv = np.array(
            [[meta["exp_conv_7"], meta["exp_conv_14"], meta["exp_conv_28"]]], dtype=np.float32
        )
        is_pause = np.array(
            [1.0 if str(meta.get("family") or "").upper() == "CAMPAIGN_PAUSE" else 0.0], dtype=np.float32
        )

        # Optional v2 Layer-2 Joint Cross-Horizon / Cross-Metric Meta-Stacker
        p_pre_cal = p_blend
        p_meta = p_blend
        if self.meta_states and self.w_meta > 0.0:
            r_ctx = extract_regime_context_from_meta(meta).reshape(1, -1)
            mx = build_meta_stack_features(p_lgb, p_xgb, p_cb, p_nn, p_blend, dir_p, exp_conv, r_ctx)
            meta_outs = [forward_meta_stacker_numpy(mx, p_blend, mst) for mst in self.meta_states]
            p_meta = np.mean(meta_outs, axis=0)
            p_pre_cal = (1.0 - self.w_meta) * p_blend + self.w_meta * p_meta

        # Optional v3.2 Kaggle GM stack (TabM-PLR + Recency specialists + Hill-Climbing)
        dir_for_cal = dir_p
        qw1_conv_override = None
        if self.gm_stack_cfg:
            p_v31_anchor = p_pre_cal
            comp_map: dict[str, np.ndarray] = {
                "LGB_CTRL": p_lgb,
                "XGB_CTRL": p_xgb,
                "CB_CTRL": p_cb,
                "ScoreNetV2_CTRL": p_nn,
                "MetaStack_CTRL": p_meta,
                "V31_PRE_CAL": p_v31_anchor,
            }
            if self.tabm_states:
                t_qs, t_ds = [], []
                for st in self.tabm_states:
                    tq, td, _ = forward_tabm_plr_numpy(x_rich, x_seq, st)
                    t_qs.append(tq)
                    t_ds.append(td)
                comp_map["GM2_TabM_PLR"] = np.mean(t_qs, axis=0)
                if self.w_dir_tabm > 0.0:
                    d_tabm = np.mean(t_ds, axis=0)
                    dir_for_cal = np.clip(
                        (1.0 - self.w_dir_tabm) * dir_p + self.w_dir_tabm * d_tabm, 0.01, 0.99
                    ).astype(np.float32)
            if self.tabm_rec_states:
                tr_qs = [forward_tabm_plr_numpy(x_rich, x_seq, st)[0] for st in self.tabm_rec_states]
                comp_map["GM3_TabM_Rec"] = np.mean(tr_qs, axis=0)
            if self.lgb_rec_models:
                p_lgb_rec = np.zeros((1, 3, 3, 3), dtype=np.float32)
                for hi in range(3):
                    for mi in range(3):
                        for qi in range(3):
                            key_hmq = f"{hi}_{mi}_{qi}"
                            lbr = self._lgb_rec_boosters.get(key_hmq)
                            if lbr is not None:
                                p_lgb_rec[0, hi, mi, qi] = float(
                                    lbr.predict(x_rich_f64, num_threads=1, validate_features=False)[0]
                                )
                            else:
                                p_lgb_rec[0, hi, mi, qi] = float(self.lgb_rec_models[key_hmq].predict(x_rich_f64)[0])
                comp_map["GM3_LGB_Rec"] = p_lgb_rec

            p_pre_cal = combine_gm_stack_numpy(comp_map, self.gm_stack_cfg)
            if self.preserve_v31_qw1_conv_anchor:
                qw1_conv_override = p_v31_anchor[:, :, 1, 1]

        p_final = apply_decision_calibration(
            p_pre_cal,
            dir_for_cal,
            self.cal_params,
            exp_conv,
            is_pause=is_pause,
            qw1_raw_conv_p50_override=qw1_conv_override,
        )[0]

        horizons_out: dict[str, Any] = {}
        for hi, h_key in enumerate(("7", "14", "28")):
            h_block: dict[str, Any] = {}
            for mi, m_key in enumerate(METRICS):
                p10 = round(float(p_final[hi, mi, 0]), 6)
                p50 = round(float(p_final[hi, mi, 1]), 6)
                p90 = round(float(p_final[hi, mi, 2]), 6)
                # Hard monotonicity invariant guard
                if p50 < p10:
                    p50 = p10
                if p90 < p50 + 0.02:
                    p90 = round(max(p90, p10 + 0.02, p50), 6)
                h_block[m_key] = {"p10": p10, "p50": p50, "p90": p90}
            h_block["goal_miss_probability"] = gm_probs[hi]
            h_block["instability_risk"] = in_probs[hi]
            horizons_out[h_key] = h_block

        return {"episode_id": ep_id, "horizons": horizons_out}


def _fallback_prediction(ep_id: str) -> dict[str, Any]:
    horizons_out: dict[str, Any] = {}
    for h_key in ("7", "14", "28"):
        hb: dict[str, Any] = {
            m: {"p10": -sp, "p50": 0.006 if m != "efficiency_delta_pct" else -0.006, "p90": sp}
            for m, sp in _FALLBACK_SPREAD.items()
        }
        hb["goal_miss_probability"] = 0.28
        hb["instability_risk"] = 0.20
        horizons_out[h_key] = hb
    return {"episode_id": ep_id, "horizons": horizons_out}


def main() -> int:
    predictor = SN21ChampionPredictor()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            ep = json.loads(line)
            if not isinstance(ep, dict):
                continue
        except Exception:
            continue

        ep_id = str(
            ep.get("episode_id")
            or (ep.get("input") or {}).get("episode_id")
            or ((ep.get("episode_metadata") or {}).get("episode_id"))
            or ""
        )
        try:
            out = predictor.predict_episode(ep)
        except Exception:
            if not ep_id:
                continue
            out = _fallback_prediction(ep_id)

        sys.stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
