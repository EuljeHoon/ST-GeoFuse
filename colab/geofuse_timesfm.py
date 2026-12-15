"""
Base (temporal-only) one-step-ahead forecasts for GeoFuse.

Convention used everywhere: base[:, t] is the forecast of Y[:, t] made using
only Y[:, :t] (data up to the previous month). Entries outside the requested
range are NaN.

Two forecasters:
- persistence_forecasts: next month = this month. Instant, CPU only.
  Use it to check the pipeline before running TimesFM.
- timesfm_forecasts: TimesFM 2.5, one origin per month. Results are cached
  one file per month, so an interrupted Colab session resumes where it
  stopped instead of starting over.
"""

import json
import os
import time

import numpy as np


def persistence_forecasts(Y, start_idx, end_idx=None):
    """base[:, t] = Y[:, t-1] for start_idx <= t < end_idx."""
    Y = np.asarray(Y, np.float32)
    n, t_total = Y.shape
    end = t_total if end_idx is None else end_idx
    start = max(1, start_idx)
    base = np.full((n, t_total), np.nan, np.float32)
    base[:, start:end] = Y[:, start - 1:end - 1]
    return base


def load_timesfm(max_context=1024, max_horizon=256):
    """Load TimesFM 2.5 (200M, PyTorch) with the settings used in the
    repo's reference/pdfm_timesfm_forecasting_final.ipynb."""
    import timesfm
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        'google/timesfm-2.5-200m-pytorch')
    model.compile(timesfm.ForecastConfig(
        max_context=max_context,
        max_horizon=max_horizon,
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=True,
        fix_quantile_crossing=True,
    ))
    return model


def timesfm_forecasts(Y, month_cols, county_ids, start_idx, end_idx=None,
                      cache_dir='timesfm_cache', model=None, batch_size=512,
                      max_context=1024, verbose=True):
    """One-step-ahead TimesFM forecasts with a per-month cache.

    For each target month t, TimesFM sees only Y[:, :t]. Forecasts are made
    for every county in `county_ids` (compute them once on the full county
    list; select rows later), and each month is saved to
    `cache_dir/onestep_YYYY-MM.npy`.

    Args:
        Y: (N, T) unemployment array, rows in `county_ids` order.
        start_idx, end_idx: target month index range [start_idx, end_idx).
        model: a loaded TimesFM model; loaded on demand if None and needed.

    Returns:
        (N, T) array of base forecasts, NaN outside the range.
    """
    Y = np.asarray(Y, np.float32)
    n, t_total = Y.shape
    end = t_total if end_idx is None else end_idx
    ids = [str(c) for c in county_ids]
    if len(ids) != n:
        raise ValueError('county_ids must match the rows of Y.')

    os.makedirs(cache_dir, exist_ok=True)
    meta_path = os.path.join(cache_dir, 'counties.json')
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            if json.load(f) != ids:
                raise ValueError(
                    f'{cache_dir} was built for a different county list. '
                    'Use a new cache_dir or delete the old one.')
    else:
        with open(meta_path, 'w') as f:
            json.dump(ids, f)

    base = np.full((n, t_total), np.nan, np.float32)
    todo = []
    for t in range(max(1, start_idx), end):
        path = os.path.join(cache_dir, f'onestep_{month_cols[t]}.npy')
        if os.path.exists(path):
            base[:, t] = np.load(path)
        else:
            todo.append(t)
    if verbose:
        print(f'TimesFM: {end - max(1, start_idx) - len(todo)} months cached, '
              f'{len(todo)} to compute.')
    if not todo:
        return base

    if model is None:
        model = load_timesfm(max_context=max_context)
    t0 = time.time()
    for n_done, t in enumerate(todo, start=1):
        context = Y[:, max(0, t - max_context):t]
        out = np.empty(n, np.float32)
        for b in range(0, n, batch_size):
            batch = [row for row in context[b:b + batch_size]]
            mean_forecast, _ = model.forecast(horizon=1, inputs=batch)
            out[b:b + batch_size] = np.asarray(mean_forecast)[:, 0]
        np.save(os.path.join(cache_dir, f'onestep_{month_cols[t]}.npy'), out)
        base[:, t] = out
        if verbose and (n_done % 12 == 0 or n_done == len(todo)):
            per_month = (time.time() - t0) / n_done
            eta_min = per_month * (len(todo) - n_done) / 60
            print(f'  {n_done}/{len(todo)} months '
                  f'(last {month_cols[t]}), ~{eta_min:.1f} min left')
    return base
