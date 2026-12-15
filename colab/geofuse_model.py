"""
GeoFuse models, training, and the experiment runner.

All learned models share one architecture and differ in a single component,
so each comparison isolates one idea (see the proposal's RQ1 and RQ2):

    mode              own state  own embedding  neighbor states  neighbor weights
    temporal_only        yes          no              no               -
    static_embedding     yes          yes             no               -
    static_graph         yes          yes             yes      fixed: softmax(sim/T)
    st_geofuse           yes          yes             yes      recomputed every month

    RQ1: static_embedding  vs  static_graph   (does a graph help?)
    RQ2: static_graph      vs  st_geofuse     (does temporal reweighting help?)
    temporal_only is an extra control: it shows how much of any gain comes
    from correcting the base forecast with a county's own recent errors.

Every model outputs  base forecast + learned correction  (Algorithm 1, line 8).
The correction head starts at zero, so an untrained model equals the base
forecast.

Leakage rule: features for target month t use only months < t, plus the base
forecast for t (which itself uses only months < t). This assumes all counties'
data for month t-1 is available when forecasting month t.
"""

import copy
import math
import random

import numpy as np
import pandas as pd
import torch
from torch import nn

from geofuse_utils import evaluate_months, label_periods, month_range_indices

MODES = ('temporal_only', 'static_embedding', 'static_graph', 'st_geofuse')
MODEL_NAMES = {
    'temporal_only': 'Temporal-only correction',
    'static_embedding': 'Static Embedding',
    'static_graph': 'Static Graph',
    'st_geofuse': 'ST-GeoFuse',
}
LGBM_NAME = 'Static Embedding (LightGBM)'


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def build_features(Y, base, window=12, resid_window=6):
    """Per-month, per-county input features (Algorithm 1, line 3 inputs).

    For target month t and county i (all from months < t):
        Y[i, t-window:t] - Y[i, t-1]       recent trajectory shape (window values)
        Y[i, t-1] / 10                     current level
        Y[i, s] - base[i, s], s in [t-resid_window, t)
                                           recent base-forecast errors
        base[i, t] - Y[i, t-1]             predicted change for month t

    Args:
        Y, base: (N, T) arrays in the same county order.

    Returns:
        dict with X (T, N, F), Y and base as (T, N), and `valid` (T,) marking
        months whose features are complete.
    """
    Y = np.asarray(Y, np.float32)
    base = np.asarray(base, np.float32)
    n, t_total = Y.shape
    n_feat = window + resid_window + 2
    X = np.full((t_total, n, n_feat), np.nan, np.float32)
    valid = np.zeros(t_total, bool)
    resid = Y - base
    for t in range(max(window, resid_window + 1), t_total):
        r = resid[:, t - resid_window:t]
        if not (np.isfinite(base[:, t]).all() and np.isfinite(r).all()):
            continue
        last = Y[:, t - 1]
        X[t, :, :window] = Y[:, t - window:t] - last[:, None]
        X[t, :, window] = last / 10.0
        X[t, :, window + 1:window + 1 + resid_window] = r
        X[t, :, -1] = base[:, t] - last
        valid[t] = True
    return {'X': X, 'Y': Y.T.copy(), 'base': base.T.copy(), 'valid': valid,
            'window': window, 'resid_window': resid_window}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class GeoFuseNet(nn.Module):
    """Temporal encoder + optional embedding + optional neighbor message.

    st_geofuse attention score for county i and candidate neighbor j at t:
        q(e_i, h_i,t) . k(e_j, h_j,t) / sqrt(d) + s * sim(e_i, e_j)
    with s learnable and initialized to 1/T, so the fixed static-graph
    weights softmax(sim/T) are the starting point and the time-varying term
    is what training adds.
    """

    def __init__(self, mode, n_features, emb_dim, hidden=32, emb_hidden=16,
                 attn_dim=16, temperature=0.1):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}')
        self.mode = mode
        self.use_emb = mode != 'temporal_only'
        self.use_graph = mode in ('static_graph', 'st_geofuse')

        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU())
        head_in = hidden
        if self.use_emb:
            self.emb_proj = nn.Linear(emb_dim, emb_hidden)
            head_in += emb_hidden
        if self.use_graph:
            head_in += hidden
        if mode == 'st_geofuse':
            self.query = nn.Linear(emb_hidden + hidden, attn_dim)
            self.key = nn.Linear(emb_hidden + hidden, attn_dim)
            self.sim_scale = nn.Parameter(torch.tensor(1.0 / temperature))
        self.head = nn.Sequential(nn.Linear(head_in, hidden), nn.GELU(),
                                  nn.Linear(hidden, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, base, emb, nbr_idx, nbr_sim, fixed_w,
                return_attention=False):
        """
        Args:
            x: (B, N, F) features for B months.  base: (B, N).
            emb: (N, D).  nbr_idx: (N, k) long.  nbr_sim, fixed_w: (N, k).
        """
        h = self.encoder(x)                                   # line 3
        parts = [h]
        z = None
        if self.use_emb:
            z = self.emb_proj(emb).unsqueeze(0).expand(h.shape[0], -1, -1)
            parts.append(z)
        alpha = None
        if self.use_graph:
            h_nbr = h[:, nbr_idx]                             # (B, N, k, H)
            if self.mode == 'static_graph':
                alpha = fixed_w.unsqueeze(0).expand(h.shape[0], -1, -1)
            else:                                             # lines 4-6
                u = torch.cat([z, h], dim=-1)
                q = self.query(u)
                k = self.key(u)[:, nbr_idx]
                score = (q.unsqueeze(2) * k).sum(-1) / math.sqrt(q.shape[-1])
                score = score + self.sim_scale * nbr_sim.unsqueeze(0)
                alpha = torch.softmax(score, dim=-1)
            m = (alpha.unsqueeze(-1) * h_nbr).sum(dim=2)      # line 7
            parts.append(m)
        delta = self.head(torch.cat(parts, dim=-1)).squeeze(-1)
        pred = base + delta                                   # line 8
        return (pred, alpha) if return_attention else pred


# ---------------------------------------------------------------------------
# Training and prediction
# ---------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def default_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _static_tensors(emb, graph, device):
    return (torch.as_tensor(emb, dtype=torch.float32, device=device),
            torch.as_tensor(graph['idx'], dtype=torch.long, device=device),
            torch.as_tensor(graph['sim'], dtype=torch.float32, device=device),
            torch.as_tensor(graph['fixed_w'], dtype=torch.float32, device=device))


def _batch(feats, t_idx, device):
    t_idx = np.asarray(t_idx)
    return (torch.from_numpy(feats['X'][t_idx]).to(device),
            torch.from_numpy(feats['base'][t_idx]).to(device),
            torch.from_numpy(feats['Y'][t_idx]).to(device))


def _check_valid(feats, t_idx, what):
    t_idx = np.asarray(t_idx)
    if len(t_idx) == 0:
        raise ValueError(f'No {what} months.')
    bad = t_idx[~feats['valid'][t_idx]]
    if len(bad):
        raise ValueError(f'{len(bad)} {what} months lack complete features '
                         f'(base forecasts missing?). First index: {bad[0]}.')


@torch.no_grad()
def predict(model, feats, emb, graph, t_idx, device=None, batch_months=16):
    """Forecasts for months `t_idx`, shape (len(t_idx), N)."""
    device = device or default_device()
    model.eval()
    statics = _static_tensors(emb, graph, device)
    t_idx = np.asarray(t_idx)
    out = []
    for b in range(0, len(t_idx), batch_months):
        x, base, _ = _batch(feats, t_idx[b:b + batch_months], device)
        out.append(model(x, base, *statics).cpu().numpy())
    return np.concatenate(out, axis=0)


def _mse(model, feats, emb, graph, t_idx, device):
    pred = predict(model, feats, emb, graph, t_idx, device)
    return float(np.mean((pred - feats['Y'][np.asarray(t_idx)]) ** 2))


def train_model(mode, feats, emb, graph, train_idx, val_idx, seed=0,
                epochs=40, batch_months=8, lr=1e-3, weight_decay=1e-4,
                patience=5, hidden=32, device=None, verbose=False):
    """Train one model with MSE loss and early stopping on validation MSE.

    Returns:
        (model with the best validation weights, history DataFrame).
        Epoch 0 in the history is the untrained model, which equals the
        base forecast.
    """
    _check_valid(feats, train_idx, 'train')
    _check_valid(feats, val_idx, 'validation')
    device = device or default_device()
    set_seed(seed)
    model = GeoFuseNet(mode, n_features=feats['X'].shape[-1],
                       emb_dim=emb.shape[1], hidden=hidden,
                       temperature=graph['temperature']).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    statics = _static_tensors(emb, graph, device)
    rng = np.random.default_rng(seed)
    train_idx = np.asarray(train_idx)

    best = _mse(model, feats, emb, graph, val_idx, device)
    best_state = copy.deepcopy(model.state_dict())
    history = [{'epoch': 0, 'train_mse': float('nan'), 'val_mse': best}]
    bad_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        perm = rng.permutation(train_idx)
        for start in range(0, len(perm), batch_months):
            x, base, y = _batch(feats, perm[start:start + batch_months], device)
            loss = torch.mean((model(x, base, *statics) - y) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val = _mse(model, feats, emb, graph, val_idx, device)
        history.append({'epoch': epoch, 'train_mse': float(np.mean(losses)),
                        'val_mse': val})
        if verbose:
            print(f'    epoch {epoch:2d}  train {np.mean(losses):.4f}  val {val:.4f}')
        if val < best - 1e-6:
            best, best_state, bad_epochs = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


@torch.no_grad()
def attention_weights(model, feats, emb, graph, t, device=None):
    """Neighbor weights alpha[i, j] used for target month index t, shape (N, k)."""
    if not model.use_graph:
        raise ValueError('This model has no neighbor weights.')
    device = device or default_device()
    model.eval()
    x, base, _ = _batch(feats, [t], device)
    _, alpha = model(x, base, *_static_tensors(emb, graph, device),
                     return_attention=True)
    return alpha[0].cpu().numpy()


# ---------------------------------------------------------------------------
# LightGBM reference: the Google demo's approach (embedding + base -> label)
# ---------------------------------------------------------------------------

def lgbm_static_embedding(feats, emb, train_idx, test_idx, seed=0,
                          params=None, max_train_rows=300_000):
    """Predict y from [county embedding, base forecast] with LightGBM.

    Mirrors the error-correction model in reference/pdfm_timesfm_forecasting_final.ipynb
    (same hyperparameters, written with LightGBM's own parameter names),
    trained on all (county, month) pairs in `train_idx`, subsampled to at
    most `max_train_rows` rows to bound memory for wide embeddings.
    """
    import lightgbm as lgb
    p = dict(num_leaves=19, min_child_samples=5, learning_rate=0.05,
             n_estimators=400, colsample_bytree=0.8, verbose=-1,
             random_state=seed)
    p.update(params or {})

    def rows(t_idx):
        t_idx = np.asarray(t_idx)
        e = np.broadcast_to(emb[None], (len(t_idx),) + emb.shape)
        x = np.concatenate([e.reshape(-1, emb.shape[1]),
                            feats['base'][t_idx].reshape(-1, 1)], axis=1)
        return x, feats['Y'][t_idx].reshape(-1)

    _check_valid(feats, train_idx, 'train')
    x_tr, y_tr = rows(train_idx)
    if len(y_tr) > max_train_rows:
        keep = np.random.default_rng(seed).choice(len(y_tr), max_train_rows,
                                                  replace=False)
        x_tr, y_tr = x_tr[keep], y_tr[keep]
    model = lgb.LGBMRegressor(**p).fit(x_tr, y_tr)
    x_te, _ = rows(test_idx)
    return model.predict(x_te).reshape(len(test_idx), -1).astype(np.float32)


# ---------------------------------------------------------------------------
# Experiment runner and summaries
# ---------------------------------------------------------------------------

def _fold_indices(feats, month_cols, fold):
    out = {}
    for split in ('train', 'val', 'test'):
        idx = np.asarray(month_range_indices(month_cols, *fold[split]))
        _check_valid(feats, idx, f"{fold['name']} {split}")
        out[split] = idx
    return out


def run_experiments(month_cols, feats, emb, graph, folds, modes=MODES,
                    seeds=(0, 1, 2), base_name='TimesFM', include_lgbm=True,
                    lgbm_params=None, train_kwargs=None, device=None,
                    verbose=True):
    """Train and evaluate every model on every fold and seed.

    Returns:
        (results, models): results is a long DataFrame with one row per
        fold, model, seed, and test month (metrics computed across counties);
        models maps (fold name, mode, seed) to the trained network.
    """
    device = device or default_device()
    train_kwargs = dict(train_kwargs or {})
    period_label = label_periods(month_cols)
    records, models = [], {}

    def add(fold_name, model_name, seed, y_true, y_pred, months):
        for r in evaluate_months(y_true, y_pred, months, period_label):
            r.update(fold=fold_name, model=model_name, seed=seed)
            records.append(r)

    for fold in folds:
        idx = _fold_indices(feats, month_cols, fold)
        test_months = [month_cols[t] for t in idx['test']]
        y_true = feats['Y'][idx['test']]
        if verbose:
            print(f"\n== {fold['name']}: train {fold['train']}, val {fold['val']}, "
                  f"test {fold['test']} ==")
        add(fold['name'], f'{base_name} (base)', 0, y_true,
            feats['base'][idx['test']], test_months)

        if include_lgbm:
            fit_idx = np.concatenate([idx['train'], idx['val']])
            for seed in seeds:
                pred = lgbm_static_embedding(feats, emb, fit_idx, idx['test'],
                                             seed=seed, params=lgbm_params)
                add(fold['name'], LGBM_NAME, seed, y_true, pred, test_months)
            if verbose:
                print(f'  {LGBM_NAME}: done')

        for mode in modes:
            for seed in seeds:
                model, hist = train_model(mode, feats, emb, graph, idx['train'],
                                          idx['val'], seed=seed, device=device,
                                          **train_kwargs)
                pred = predict(model, feats, emb, graph, idx['test'], device)
                add(fold['name'], MODEL_NAMES[mode], seed, y_true, pred, test_months)
                models[(fold['name'], mode, seed)] = model
                if verbose:
                    print(f'  {MODEL_NAMES[mode]:<26} seed {seed}: '
                          f'{len(hist) - 1} epochs, best val MSE '
                          f'{hist.val_mse.min():.4f} (base {hist.val_mse.iloc[0]:.4f})')
    return pd.DataFrame(records), models


def _model_order(names):
    order = [n for n in names if n.endswith('(base)')]
    order += [n for n in [LGBM_NAME] + [MODEL_NAMES[m] for m in MODES] if n in names]
    return order + [n for n in names if n not in order]


def summarize_results(results, metric='MAE'):
    """Mean +- std across seeds of the per-month metric, by fold and period.

    Within a seed, the metric is averaged over the test months of each period.
    """
    per_seed = (results.groupby(['fold', 'model', 'seed', 'period'])[metric]
                .mean().reset_index())
    stats = (per_seed.groupby(['fold', 'model', 'period'])[metric]
             .agg(['mean', 'std']).reset_index())
    stats['std'] = stats['std'].fillna(0.0)
    stats['value'] = [f'{m:.4f} ± {s:.4f}' for m, s in zip(stats['mean'], stats['std'])]
    table = stats.pivot(index='model', columns=['fold', 'period'], values='value')
    table = table.reindex(_model_order(list(table.index)))
    return table.sort_index(axis=1)


def rq_comparison(results, metrics=('MAE', 'R2')):
    """Paired differences for RQ1 and RQ2, mean +- std across seeds.

    RQ1 = Static Graph - Static Embedding; RQ2 = ST-GeoFuse - Static Graph.
    Negative MAE / positive R2 differences favor the second model of each pair.
    """
    pairs = {'RQ1 (graph)': ('Static Embedding', 'Static Graph'),
             'RQ2 (temporal reweighting)': ('Static Graph', 'ST-GeoFuse')}
    per_seed = (results.groupby(['fold', 'model', 'seed', 'period'])[list(metrics)]
                .mean())
    rows = []
    for rq, (a, b) in pairs.items():
        for (fold, period), grp in per_seed.groupby(level=['fold', 'period']):
            grp = grp.reset_index()
            ga = grp[grp.model == a].set_index('seed')
            gb = grp[grp.model == b].set_index('seed')
            seeds = ga.index.intersection(gb.index)
            if not len(seeds):
                continue
            row = {'comparison': rq, 'fold': fold, 'period': period,
                   'n_seeds': len(seeds)}
            for metric in metrics:
                d = gb.loc[seeds, metric] - ga.loc[seeds, metric]
                row[f'{metric} diff'] = (f'{d.mean():+.4f} ± '
                                         f'{(d.std() if len(d) > 1 else 0.0):.4f}')
            rows.append(row)
    return pd.DataFrame(rows)
