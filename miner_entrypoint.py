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

import ctypes
import json
import sys
from typing import Any, Mapping

from catboost import Pool as CatBoostPool
import joblib
import numpy as np
import xgboost as xgb
try:
    from lightgbm.basic import (
        _C_API_DTYPE_FLOAT64 as _LGB_F64,
        _C_API_PREDICT_NORMAL as _LGB_NORMAL,
        _LIB as _LGB_LIB,
        _safe_call as _lgb_safe_call,
    )
except Exception:
    _LGB_LIB = None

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
    extract_s60_summary_features,
    forward_meta_stacker_numpy,
    forward_realmlp_s60_swiglu_numpy,
    forward_s60_tcn_tabm_numpy,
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
        # Optional v3.2/v3.3 Kaggle GM components (pure-NumPy TabM-PLR + S60-TCN-TabM + RealMLP-SwiGLU)
        self.tabm_states: list[dict[str, np.ndarray]] = list(bundle.get("tabm_states") or [])
        self.s60_tcn_tabm_states: list[dict[str, np.ndarray]] = list(bundle.get("s60_tcn_tabm_states") or [])
        self.realmlp_states: list[dict[str, np.ndarray]] = list(bundle.get("realmlp_states") or [])
        self.tabm_rec_states: list[dict[str, np.ndarray]] = list(bundle.get("tabm_rec_states") or [])
        self.lgb_rec_models: dict[str, Any] = dict(bundle.get("lgb_rec_models") or {})
        self.gm_stack_cfg: dict[str, Any] | None = bundle.get("gm_stack_cfg")
        self.w_dir_tabm: float = float(bundle.get("w_dir_tabm", 0.0))
        self.w_dir_nn: float = float(bundle.get("w_dir_nn", 0.0))
        self.dir_nn_iso: dict[int, Any] = dict(bundle.get("dir_nn_iso") or {})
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

        # Pre-initialize zero-overhead LightGBM C-API single-row fast predictors (0.0 bit-identical diff!)
        self._lgb_fast: dict[str, ctypes.c_void_p] = {}
        self._dir_fast: dict[int, ctypes.c_void_p] = {}
        self._lgb_out_len = ctypes.c_int64()
        self._lgb_out_buf = (ctypes.c_double * 1)()
        if _LGB_LIB is not None:
            for k, b in self._lgb_boosters.items():
                if b is not None and getattr(b, "_handle", None) is not None:
                    try:
                        cfg = ctypes.c_void_p()
                        _lgb_safe_call(
                            _LGB_LIB.LGBM_BoosterPredictForMatSingleRowFastInit(
                                b._handle,
                                ctypes.c_int(_LGB_NORMAL),
                                ctypes.c_int(0),
                                ctypes.c_int(-1),
                                ctypes.c_int(_LGB_F64),
                                ctypes.c_int32(int(b.num_feature())),
                                ctypes.c_char_p(b"num_threads=1"),
                                ctypes.byref(cfg),
                            )
                        )
                        self._lgb_fast[k] = cfg
                    except Exception:
                        pass
            for k, b in self._dir_boosters.items():
                if b is not None and getattr(b, "_handle", None) is not None:
                    try:
                        cfg = ctypes.c_void_p()
                        _lgb_safe_call(
                            _LGB_LIB.LGBM_BoosterPredictForMatSingleRowFastInit(
                                b._handle,
                                ctypes.c_int(_LGB_NORMAL),
                                ctypes.c_int(0),
                                ctypes.c_int(-1),
                                ctypes.c_int(_LGB_F64),
                                ctypes.c_int32(int(b.num_feature())),
                                ctypes.c_char_p(b"num_threads=1"),
                                ctypes.byref(cfg),
                            )
                        )
                        self._dir_fast[k] = cfg
                    except Exception:
                        pass

        # Pre-extract 1D isotonic lookup arrays for O(1) np.interp (0.0 bit-identical vs sklearn.transform)
        self._dir_iso_xy: dict[int, tuple[np.ndarray, np.ndarray]] = {
            hi: (np.asarray(iso.X_thresholds_, dtype=np.float64), np.asarray(iso.y_thresholds_, dtype=np.float64))
            for hi, iso in self.dir_iso.items()
            if hasattr(iso, "X_thresholds_") and hasattr(iso, "y_thresholds_")
        }
        self._dir_nn_iso_xy: dict[int, tuple[np.ndarray, np.ndarray]] = {
            hi: (np.asarray(iso.X_thresholds_, dtype=np.float64), np.asarray(iso.y_thresholds_, dtype=np.float64))
            for hi, iso in self.dir_nn_iso.items()
            if hasattr(iso, "X_thresholds_") and hasattr(iso, "y_thresholds_")
        }

        # Pre-transpose neural weights into contiguous C-order ONCE at load (bit-identical, faster GEMM!)
        for st_list in (self.tabm_states, self.s60_tcn_tabm_states, self.tabm_rec_states):
            for st in st_list:
                for k in ("W1", "W2", "W3"):
                    if k in st:
                        st[f"{k}_T"] = np.ascontiguousarray(st[k].T)
        for st in self.realmlp_states:
            if "in_proj.weight" in st:
                st["in_proj_T"] = np.ascontiguousarray(st["in_proj.weight"].T)
            if "head.weight" in st:
                st["head_T"] = np.ascontiguousarray(st["head.weight"].T)
            for bi in (0, 1, 2):
                for nm in ("fc_gate", "fc_out"):
                    kw = f"blocks.{bi}.{nm}.weight"
                    if kw in st:
                        st[f"blocks.{bi}.{nm}_T"] = np.ascontiguousarray(st[kw].T)

    def __del__(self) -> None:
        if _LGB_LIB is not None:
            for d in (getattr(self, "_lgb_fast", None), getattr(self, "_dir_fast", None)):
                if isinstance(d, dict):
                    for cfg in d.values():
                        try:
                            _LGB_LIB.LGBM_FastConfigFree(cfg)
                        except Exception:
                            pass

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
        x_f64_ptr = x_rich_f64.ctypes.data_as(ctypes.c_void_p)
        cb_pool = CatBoostPool(x_rich)

        for hi in range(3):
            for mi in range(3):
                key_hm = f"{hi}_{mi}"
                for qi in range(3):
                    key_hmq = f"{hi}_{mi}_{qi}"
                    lfc = self._lgb_fast.get(key_hmq)
                    if lfc is not None:
                        _lgb_safe_call(
                            _LGB_LIB.LGBM_BoosterPredictForMatSingleRowFast(
                                lfc, x_f64_ptr, ctypes.byref(self._lgb_out_len), self._lgb_out_buf
                            )
                        )
                        p_lgb[0, hi, mi, qi] = float(self._lgb_out_buf[0])
                    else:
                        lb = self._lgb_boosters.get(key_hmq)
                        if lb is not None:
                            p_lgb[0, hi, mi, qi] = float(lb.predict(x_rich_f64, num_threads=1, validate_features=False)[0])
                        else:
                            p_lgb[0, hi, mi, qi] = float(self.lgb_models[key_hmq].predict(x_rich_f64)[0])
                    if key_hmq in self.cb_models:
                        p_cb[0, hi, mi, qi] = float(
                            np.asarray(self.cb_models[key_hmq].predict(cb_pool, thread_count=1)).reshape(-1)[0]
                        )
                p_xgb[0, hi, mi, :] = np.asarray(
                    self._xgb_boosters[key_hm].inplace_predict(x_rich), dtype=np.float32
                ).reshape(3)
                if key_hm in self.cb_models:
                    p_cb[0, hi, mi, :] = np.asarray(
                        self.cb_models[key_hm].predict(cb_pool, thread_count=1), dtype=np.float32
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
            dfc = self._dir_fast.get(hi)
            if dfc is not None:
                _lgb_safe_call(
                    _LGB_LIB.LGBM_BoosterPredictForMatSingleRowFast(
                        dfc, x_f64_ptr, ctypes.byref(self._lgb_out_len), self._lgb_out_buf
                    )
                )
                d_val = float(self._lgb_out_buf[0])
            else:
                db = self._dir_boosters.get(hi)
                if db is not None:
                    d_val = float(db.predict(x_rich_f64, num_threads=1, validate_features=False)[0])
                else:
                    d_val = float(self.dir_models[hi].predict_proba(x_rich_f64)[0, 1])
            xy = self._dir_iso_xy.get(hi)
            if xy is not None:
                dir_p[0, hi] = float(np.interp(d_val, xy[0], xy[1]))
            else:
                dir_p[0, hi] = float(self.dir_iso[hi].transform(np.array([d_val]))[0])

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
            nn_dir_means: list[np.ndarray] = []
            x_full_s60 = (
                np.concatenate([x_rich, extract_s60_summary_features(x_seq)], axis=1)
                if (self.tabm_states or self.s60_tcn_tabm_states or self.realmlp_states)
                else None
            )
            if self.tabm_states:
                t_qs, t_ds = [], []
                for st in self.tabm_states:
                    tq, td, _ = forward_tabm_plr_numpy(x_rich, x_seq, st, x_full_pre=x_full_s60)
                    t_qs.append(tq)
                    t_ds.append(td)
                comp_map["GM2_TabM_PLR"] = np.mean(t_qs, axis=0)
                d_tabm = np.mean(t_ds, axis=0)
                nn_dir_means.append(d_tabm)
            if self.s60_tcn_tabm_states:
                tc_qs, tc_ds = [], []
                for st in self.s60_tcn_tabm_states:
                    tq, td, _ = forward_s60_tcn_tabm_numpy(x_rich, x_seq, st, x_full_pre=x_full_s60)
                    tc_qs.append(tq)
                    tc_ds.append(td)
                comp_map["M1_S60TCN_TabM"] = np.mean(tc_qs, axis=0)
                nn_dir_means.append(np.mean(tc_ds, axis=0))
            if self.realmlp_states:
                rm_qs, rm_ds = [], []
                for st in self.realmlp_states:
                    rq, rd, _ = forward_realmlp_s60_swiglu_numpy(x_rich, x_seq, st, x_full_pre=x_full_s60)
                    rm_qs.append(rq)
                    rm_ds.append(rd)
                comp_map["M2_RealMLP_SwiGLU"] = np.mean(rm_qs, axis=0)
                nn_dir_means.append(np.mean(rm_ds, axis=0))

            if self.w_dir_nn > 0.0 and nn_dir_means and self.dir_nn_iso:
                d_nn_raw = np.mean(nn_dir_means, axis=0)
                d_nn_cal = np.zeros_like(d_nn_raw)
                for hi in range(3):
                    xy_n = self._dir_nn_iso_xy.get(hi)
                    if xy_n is not None:
                        d_nn_cal[0, hi] = float(np.interp(float(d_nn_raw[0, hi]), xy_n[0], xy_n[1]))
                    else:
                        d_nn_cal[0, hi] = float(self.dir_nn_iso[hi].transform(np.array([float(d_nn_raw[0, hi])]))[0])
                dir_for_cal = np.clip(
                    (1.0 - self.w_dir_nn) * dir_p + self.w_dir_nn * d_nn_cal, 0.01, 0.99
                ).astype(np.float32)
            elif self.w_dir_tabm > 0.0 and nn_dir_means:
                dir_for_cal = np.clip(
                    (1.0 - self.w_dir_tabm) * dir_p + self.w_dir_tabm * nn_dir_means[0], 0.01, 0.99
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
