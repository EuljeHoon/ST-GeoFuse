"""
GeoFuse shared utilities.

Reusable helpers for the GeoFuse notebooks:
- Data loading for the U.S. county-level monthly unemployment data
- Stable vs. shock period labeling
- Evaluation metrics (MAE, MAPE, R2), NumPy only (no sklearn dependency)
- Embedding loading (any source: PDFM, Google Satellite Embedding, ...),
  dummy embeddings, and county alignment
- kNN graphs from embeddings or county centroids, fixed edge weights
- Time-based folds and a neighbor-correlation diagnostic

Embedding file contract: one row per county, a county ID column
('place', 'GEOID', 'fips', ...) and numeric feature columns. Any dimension
works. IDs are normalized to the unemployment data's 'geoId/XXXXX' format.

Usage (local):
    from geofuse_utils import load_unemployment, label_period, evaluate

Usage (Google Colab, if this file lives in a Drive folder):
    from google.colab import drive
    drive.mount('/content/drive')
    import sys
    sys.path.append('/content/drive/MyDrive/<your-folder>')  # folder containing this file
    from geofuse_utils import load_unemployment, label_period, evaluate
"""

import json
import re

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_unemployment(data_path):
    """Load the county-level monthly unemployment data.

    Each row is a county (indexed by `place`); each column is a month like
    '1990-01'. Columns are returned sorted chronologically.

    Args:
        data_path: Path to `county_unemployment.csv`.

    Returns:
        (df, month_cols) where df is the indexed DataFrame and month_cols is
        the sorted list of month-column names.
    """
    df = pd.read_csv(data_path)
    df = df.set_index('place')
    month_cols = sorted(df.columns)
    df = df[month_cols]
    return df, month_cols


# ---------------------------------------------------------------------------
# Stable vs. shock period labeling
# ---------------------------------------------------------------------------

# Default crisis windows (inclusive start, inclusive end). Tunable.
SHOCK_WINDOWS = [
    ('2008-09', '2010-06'),  # 2008 financial crisis
    ('2020-03', '2021-06'),  # 2020 COVID pandemic
]


def label_period(month, windows=SHOCK_WINDOWS):
    """Return 'shock' if the month falls in any crisis window, else 'stable'.

    Month strings like '2020-04' compare correctly with lexicographic <=.
    """
    for start, end in windows:
        if start <= month <= end:
            return 'shock'
    return 'stable'


def label_periods(month_cols, windows=SHOCK_WINDOWS):
    """Label a list of months, returning a {month: 'shock'|'stable'} dict."""
    return {m: label_period(m, windows) for m in month_cols}


# ---------------------------------------------------------------------------
# Evaluation metrics (NumPy only)
# ---------------------------------------------------------------------------

def mae(y_true, y_pred):
    """Mean Absolute Error."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true, y_pred, eps=1e-6):
    """Mean Absolute Percentage Error, guarded against division by zero.

    Unemployment can be near 0 in some counties, which would make an unguarded
    MAPE explode. We clamp the denominator with `eps`, so we deliberately do
    not use sklearn's mean_absolute_percentage_error here.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)))


def r2(y_true, y_pred):
    """Coefficient of determination (1 = perfect, 0 = predicting the mean)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float('nan')


def evaluate(y_true, y_pred, ndigits=3):
    """Return MAE, MAPE, and R2 as a dict, rounded to `ndigits`."""
    return {
        'MAE': round(mae(y_true, y_pred), ndigits),
        'MAPE': round(mape(y_true, y_pred), ndigits),
        'R2': round(r2(y_true, y_pred), ndigits),
    }


# ---------------------------------------------------------------------------
# Month helpers and time-based folds
# ---------------------------------------------------------------------------

def month_index(month_cols, month):
    """Return the column index of `month` ('YYYY-MM'), with a clear error."""
    try:
        return month_cols.index(month)
    except ValueError:
        raise ValueError(f"Month {month!r} is not in the data "
                         f"({month_cols[0]} to {month_cols[-1]}).") from None


def month_range_indices(month_cols, start, end):
    """Indices of months in [start, end] (inclusive, 'YYYY-MM' strings)."""
    return [i for i, m in enumerate(month_cols) if start <= m <= end]


# Expanding-window folds. Each model is trained on `train`, early-stopped on
# `val`, and evaluated once on `test`; the test period always lies after the
# training data, so the model never sees the shock it is evaluated on.
DEFAULT_FOLDS = [
    {'name': 'fold1_2008',
     'train': ('2000-01', '2005-12'),
     'val': ('2006-01', '2007-12'),
     'test': ('2008-01', '2019-12')},
    {'name': 'fold2_2020',
     'train': ('2000-01', '2017-12'),
     'val': ('2018-01', '2019-12'),
     'test': ('2020-01', '2024-04')},
]


def evaluate_months(y_true, y_pred, months, period_label, ndigits=6):
    """Per-month metrics across counties.

    Args:
        y_true, y_pred: arrays of shape (n_months, n_counties).
        months: month strings, one per row.
        period_label: {month: 'shock'|'stable'}.

    Returns:
        List of dicts with month, period, MAE, MAPE, R2.
    """
    rows = []
    for j, m in enumerate(months):
        r = evaluate(y_true[j], y_pred[j], ndigits=ndigits)
        r['month'] = m
        r['period'] = period_label[m]
        rows.append(r)
    return rows


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

_ID_COLUMNS = ('place', 'place_name', 'geoId', 'geoid', 'GEOID', 'geo_id',
               'fips', 'FIPS', 'county_fips', 'id')


def normalize_county_id(value):
    """Convert county IDs like 1001, '01001', '1001.0', 'geoId/01001'
    to the unemployment data's 'geoId/01001' format."""
    s = str(value).strip()
    if s.startswith('geoId/'):
        s = s[len('geoId/'):]
    if re.fullmatch(r'\d+(\.0+)?', s):
        s = s.split('.')[0].zfill(5)
    return 'geoId/' + s


def _pick_feature_columns(raw, id_col):
    cols = [c for c in raw.columns if re.fullmatch(r'feature\d+', str(c))]
    if cols:  # PDFM-style: feature0 ... featureN
        return sorted(cols, key=lambda c: int(str(c)[len('feature'):]))
    cols = [c for c in raw.columns if re.fullmatch(r'A\d{2}', str(c))]
    if cols:  # Google Satellite Embedding bands: A00 ... A63
        return sorted(cols)
    return [c for c in raw.columns
            if c != id_col and pd.api.types.is_numeric_dtype(raw[c])]


def load_embeddings(path, id_col=None, feature_cols=None):
    """Load county embeddings from a CSV or parquet file.

    Works for any embedding source and dimension. Feature columns are chosen
    as `feature0..N` (PDFM) if present, else `A00..A63` (Google Satellite
    Embedding), else every numeric column except the ID column. Pass
    `feature_cols` to override. Rows with missing values are dropped.

    Returns:
        DataFrame indexed by 'geoId/XXXXX' with float32 feature columns.
    """
    path = str(path)
    raw = pd.read_parquet(path) if path.endswith('.parquet') else pd.read_csv(path)
    if id_col is None:
        id_col = next((c for c in _ID_COLUMNS if c in raw.columns), None)
        if id_col is None:
            raise ValueError(f'No county ID column found. Expected one of '
                             f'{_ID_COLUMNS}; got {list(raw.columns)[:10]}...')
    if feature_cols is None:
        feature_cols = _pick_feature_columns(raw, id_col)
    if not feature_cols:
        raise ValueError('No numeric feature columns found.')

    ids = raw[id_col].map(normalize_county_id)
    emb = pd.DataFrame(raw[feature_cols].to_numpy(np.float32),
                       index=pd.Index(ids, name='place'),
                       columns=[str(c) for c in feature_cols])
    dup = emb.index.duplicated()
    if dup.any():
        raise ValueError(f'{int(dup.sum())} duplicated county IDs, e.g. '
                         f'{emb.index[dup][:3].tolist()}')
    has_nan = emb.isna().any(axis=1)
    if has_nan.any():
        print(f'Dropping {int(has_nan.sum())} counties with missing embedding values.')
        emb = emb[~has_nan]
    print(f'Loaded {len(emb)} county embeddings, dim={emb.shape[1]} '
          f'(ID column: {id_col!r}, features: {emb.columns[0]}..{emb.columns[-1]}).')
    return emb


def make_dummy_embeddings(county_ids, dim=64, seed=0):
    """Random embeddings with the same shape as real ones.

    Only for checking that the pipeline runs end to end; graphs built from
    these are meaningless, so any graph-related result is noise.
    """
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((len(county_ids), dim)).astype(np.float32)
    return pd.DataFrame(values, index=pd.Index(list(county_ids), name='place'),
                        columns=[f'feature{j}' for j in range(dim)])


def align_counties(df, emb):
    """Keep only counties present in both the unemployment data and the
    embeddings, in the unemployment data's order."""
    emb_ids = set(emb.index)
    common = [p for p in df.index if p in emb_ids]
    print(f'Counties: unemployment={len(df)}, embeddings={len(emb)}, '
          f'common={len(common)}')
    if not common:
        raise ValueError('No overlapping county IDs. Check the ID column format.')
    return df.loc[common], emb.loc[common]


def standardize_embeddings(emb):
    """Z-score each embedding dimension across counties.

    Embeddings are static (no time axis), so standardizing across counties
    uses no future information.
    """
    x = emb.to_numpy(np.float64)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    return ((x - x.mean(axis=0)) / sd).astype(np.float32)


# ---------------------------------------------------------------------------
# County geography (for a geographic-neighbor comparison graph)
# ---------------------------------------------------------------------------

def _iter_coords(geometry):
    if geometry['type'] == 'Polygon':
        polygons = [geometry['coordinates']]
    elif geometry['type'] == 'MultiPolygon':
        polygons = geometry['coordinates']
    else:
        polygons = []
    for polygon in polygons:
        for ring in polygon:
            for point in ring:
                yield point[0], point[1]


def load_county_centroids(geojson_path):
    """County bounding-box centers (lon, lat) from data/county.geojson."""
    with open(geojson_path, encoding='utf-8') as f:
        features = json.load(f)['features']
    rows = []
    for feat in features:
        pts = list(_iter_coords(feat['geometry']))
        if not pts:
            continue
        xs, ys = zip(*pts)
        rows.append((normalize_county_id(feat['properties']['place']),
                     (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2))
    out = pd.DataFrame(rows, columns=['place', 'lon', 'lat']).drop_duplicates('place')
    return out.set_index('place')


# ---------------------------------------------------------------------------
# Graphs
# ---------------------------------------------------------------------------

def knn_from_embeddings(x, k=10):
    """Top-k neighbors by cosine similarity (self excluded).

    Args:
        x: (N, D) array, usually standardized embeddings.

    Returns:
        (idx, sim): (N, k) neighbor indices and similarities, most similar first.
    """
    x = np.asarray(x, np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    xn = x / norms
    sim = xn @ xn.T
    np.fill_diagonal(sim, -np.inf)
    idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    s = np.take_along_axis(sim, idx, axis=1)
    order = np.argsort(-s, axis=1)
    return (np.take_along_axis(idx, order, axis=1).astype(np.int64),
            np.take_along_axis(s, order, axis=1).astype(np.float32))


def knn_from_coordinates(lon, lat, k=10):
    """Top-k nearest counties by great-circle distance (self excluded).

    Returns:
        (idx, dist_km): (N, k) neighbor indices and distances, nearest first.
    """
    lon, lat = np.radians(np.asarray(lon)), np.radians(np.asarray(lat))
    p = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                  np.sin(lat)], axis=1)
    chord2 = np.clip(2.0 - 2.0 * (p @ p.T), 0.0, None)
    np.fill_diagonal(chord2, np.inf)
    idx = np.argpartition(chord2, kth=k - 1, axis=1)[:, :k]
    d = np.take_along_axis(chord2, idx, axis=1)
    order = np.argsort(d, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    d = np.take_along_axis(d, order, axis=1)
    dist_km = 6371.0 * 2.0 * np.arcsin(np.sqrt(d) / 2.0)
    return idx.astype(np.int64), dist_km.astype(np.float32)


def fixed_edge_weights(sim, temperature=0.1):
    """Row-wise softmax(sim / temperature): fixed, time-invariant weights."""
    z = np.asarray(sim, np.float64) / temperature
    z = z - z.max(axis=1, keepdims=True)
    w = np.exp(z)
    return (w / w.sum(axis=1, keepdims=True)).astype(np.float32)


def make_graph(nbr_idx, nbr_sim, temperature=0.1):
    """Bundle a kNN graph for the models."""
    return {'idx': nbr_idx, 'sim': nbr_sim, 'temperature': temperature,
            'fixed_w': fixed_edge_weights(nbr_sim, temperature)}


def neighbor_correlation_diagnostic(df, month_cols, neighbor_sets, start, end,
                                    seed=0):
    """Do a graph's neighbors move together more than random county pairs?

    Uses month-over-month unemployment changes in [start, end] with the
    cross-county mean removed each month, so the shared national and
    seasonal movement does not dominate. Use a period before every test
    window to avoid looking at test data.

    Args:
        neighbor_sets: {name: (N, k) neighbor index array}, rows in df order.

    Returns:
        DataFrame with the mean and median neighbor correlation per graph,
        plus a random-pairs reference.
    """
    cols = [m for m in month_cols if start <= m <= end]
    dy = np.diff(df[cols].to_numpy(np.float64), axis=1)
    dy = dy - dy.mean(axis=0, keepdims=True)
    dy = dy - dy.mean(axis=1, keepdims=True)
    sd = dy.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    z = (dy / sd).astype(np.float32)
    corr = (z @ z.T) / z.shape[1]
    n = corr.shape[0]
    rows_idx = np.arange(n)[:, None]

    rows = []
    k = None
    for name, idx in neighbor_sets.items():
        vals = corr[rows_idx, idx]
        k = idx.shape[1]
        rows.append({'graph': name, 'mean_corr': float(vals.mean()),
                     'median_corr': float(np.median(vals))})
    rng = np.random.default_rng(seed)
    rand = (np.arange(n)[:, None] + rng.integers(1, n, size=(n, k or 10))) % n
    vals = corr[rows_idx, rand]
    rows.append({'graph': 'random pairs', 'mean_corr': float(vals.mean()),
                 'median_corr': float(np.median(vals))})
    return pd.DataFrame(rows)
