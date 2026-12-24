FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir \
    "numpy==2.5.5" \
    "scipy==1.18.1" \
    "scikit-learn==1.9.1" \
    "joblib==1.6.0" \
    "lightgbm==4.7.0" \
    "xgboost==2.1.4" \
    "catboost==1.2.10"

COPY __init__.py sn21_scorer.py sn21_features.py sn21_features_v2.py sn21_neural_numpy.py miner_entrypoint.py /app/
COPY models/sn21_champion_bundle.pkl /app/models/sn21_champion_bundle.pkl

# Mechanical build-time provenance gate: refuse to package stale v1/v3.1/v3.2 or misconfigured bundles
RUN python -c "import joblib; b=joblib.load('/app/models/sn21_champion_bundle.pkl'); \
assert b.get('format_version')=='sn21_champion_v2', f'Stale format_version: {b.get(\"format_version\")}'; \
assert 'v9' in (b.get('trained_slices') or []), f'Missing v9 slice: {b.get(\"trained_slices\")}'; \
assert (b.get('cal_params') or {}).get('count_optimal_policy', {}).get('enabled') is True, 'QW1 count_optimal_policy disabled'; \
assert (b.get('cal_params') or {}).get('bayes_dir', {}).get('enabled') is True, 'v3.3 bayes_dir disabled'; \
assert b.get('skip_unscored_aux_heads') is True, 'QW2 unscored aux heads not disabled'; \
assert len(b.get('tabm_states') or []) >= 5 and len(b.get('s60_tcn_tabm_states') or []) >= 5 and len(b.get('realmlp_states') or []) >= 5 and isinstance(b.get('gm_stack_cfg'), dict), 'v3.3 neural stack missing'; \
print('SN21 provenance gate OK:', b.get('selected_champion'), 'n_train=', b.get('n_train_episodes'), 'tabm=', len(b.get('tabm_states')), 'tcn=', len(b.get('s60_tcn_tabm_states')), 'realmlp=', len(b.get('realmlp_states')))"

ENTRYPOINT ["python", "-u", "/app/miner_entrypoint.py"]
