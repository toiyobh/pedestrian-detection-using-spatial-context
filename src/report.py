"""Step 5: aggregate results -> tables (markdown + csv) for the final report.

Two views:
  (a) per-run test metrics (window AUC / BAcc / F1), mean +- std over folds x seeds (JAAD) or seeds (PIE);
  (b) pooled out-of-fold pedestrian-level metrics, incl. 1/2/3 s before the event. For JAAD every
      pedestrian is tested in exactly one fold, so predictions of the 5 folds are pooled per seed
      (scores rank-normalised within each fold) -> mean +- std over the 3 seeds. This avoids
      per-fold AUCs computed on 0-5 Stay pedestrians.
Paired deltas (feature set - B) use the same split/seed, so fold difficulty cancels.

Usage: python report.py --ds jaad pie
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import config as C

ORDER = ['B', 'BS', 'BS_road', 'BS_depth']
NAMES = {'B': 'Box (baseline)', 'BS': 'Box + spatial (all 5)', 'BS_road': 'Box + road/sidewalk + dist',
         'BS_depth': 'Box + depth'}


def _auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def _bacc(y, p):
    return balanced_accuracy_score(y, p) if len(np.unique(y)) == 2 else np.nan


def pooled(pred_dir):
    """Pool out-of-fold test predictions over all splits, per (setting, feats, seed)."""
    rows, meta = [], []
    for f in glob.glob(os.path.join(pred_dir, '*.parquet')):
        key, seed = os.path.basename(f)[:-8].rsplit('_', 1)
        split, rest = key.split('_', 1)
        setting = 'before_dp' if rest.startswith('before_dp') else 'all'
        meta.append((split, setting, rest[len(setting) + 1:], int(seed), f))
    meta = pd.DataFrame(meta, columns=['split', 'setting', 'feats', 'seed', 'f'])
    for (setting, feats, seed), g in meta.groupby(['setting', 'feats', 'seed']):
        p = pd.concat([pd.read_parquet(f).assign(split=sp) for f, sp in zip(g.f, g.split)], ignore_index=True)
        # rank-normalise within each test split so folds are comparable (threshold-centring was shown in
        # analysis.py to penalise poorly calibrated folds); BAcc still uses each fold's own val threshold
        p['sc'] = p.groupby('split').score.rank(pct=True)
        p['hit'] = (p.score > p.thr).astype(float)
        ped = p.groupby('pid').agg(y=('y', 'first'), s=('sc', 'mean'), h=('hit', 'mean'))
        r = dict(setting=setting, feats=feats, seed=int(seed), n_folds=len(g),
                 ped_auc=_auc(ped.y, ped.s), ped_bacc=_bacc(ped.y, (ped.h > 0.5).astype(int)),
                 n_stay=int((ped.y == 0).sum()), n_cross=int((ped.y == 1).sum()))
        for h in C.TTE_SEC:
            m = (p.event >= 0) & (p.frame == (p.event - h * C.FPS) // C.STEP * C.STEP)
            q = p[m]
            r[f'tte{h}_auc'], r[f'tte{h}_bacc'] = _auc(q.y, q.sc), _bacc(q.y, q.hit.astype(int))
            r[f'tte{h}_n'] = f'{int((q.y == 0).sum())}/{int((q.y == 1).sum())}'
        rows.append(r)
    return pd.DataFrame(rows)


def ms(x):
    x = pd.Series(x).dropna()
    return '–' if len(x) == 0 else (f'{x.mean():.3f}' if len(x) == 1 else f'{x.mean():.3f} ± {x.std(ddof=1):.3f}')


def paired(df, metric, key):
    b = df[df.feats == 'B'].set_index(key)[metric]
    out = {}
    for fs in ORDER[1:]:
        o = df[df.feats == fs].set_index(key)[metric]
        d = (o - b).dropna()
        out[fs] = '–' if d.empty else f'{d.mean():+.3f} (wins {int((d > 0).sum())}/{len(d)})'
    return out


def report(ds):
    protocol = 'cv' if ds == 'jaad' else 'official'
    runs_p = os.path.join(C.RES_DIR, f'{ds}_{protocol}.csv')
    if not os.path.exists(runs_p):
        return f'## {ds.upper()}\n\n(no results yet)\n'
    runs = pd.read_csv(runs_p)
    pool = pooled(os.path.join(C.RES_DIR, 'preds', f'{ds}_{protocol}'))
    pool.to_csv(os.path.join(C.RES_DIR, f'{ds}_{protocol}_pooled.csv'), index=False)
    md = [f'## {ds.upper()} ({"5-fold CV by video" if ds == "jaad" else "official split"}, seeds={sorted(int(s) for s in runs.seed.unique())})\n']
    for setting in ['all', 'before_dp']:
        r, p = runs[runs.setting == setting], pool[pool.setting == setting]
        if r.empty:
            continue
        md.append(f'### Setting: {"All frames" if setting == "all" else "Before decision point"}\n')
        md.append('| Model | win AUC | win BAcc | win F1 | ped AUC (pooled) | ped BAcc | AUC @1s | AUC @2s | AUC @3s | KO AUC (cue off) |')
        md.append('|---|---|---|---|---|---|---|---|---|---|')
        for fs in ORDER:
            rr, pp = r[r.feats == fs], p[p.feats == fs]
            if rr.empty:
                continue
            md.append(f'| {NAMES[fs]} | {ms(rr.win_auc)} | {ms(rr.win_bacc)} | {ms(rr.win_f1)} | {ms(pp.ped_auc)} | '
                      f'{ms(pp.ped_bacc)} | {ms(pp.tte1_auc)} | {ms(pp.tte2_auc)} | {ms(pp.tte3_auc)} | '
                      f'{ms(rr.ko_win_auc) if "ko_win_auc" in rr else "–"} |')
        if not p.empty:
            n = p.iloc[0]
            md.append(f'\nTest pedestrians (Stay/Cross): all windows {n.n_stay}/{n.n_cross}; '
                      f'@1s {n.tte1_n}, @2s {n.tte2_n}, @3s {n.tte3_n}.')
        dw = paired(r, 'win_auc', ['split', 'seed'])
        dp = paired(p, 'ped_auc', ['seed']) if not p.empty else {}
        d1 = paired(p, 'tte1_auc', ['seed']) if not p.empty else {}
        md.append('\nPaired change vs. baseline (same split & seed): '
                  + '; '.join(f'**{fs}** win AUC {dw[fs]}, ped AUC {dp.get(fs, "–")}, AUC@1s {d1.get(fs, "–")}'
                              for fs in ORDER[1:] if fs in dw))
        md.append('')
    return '\n'.join(md) + '\n'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--ds', nargs='+', default=['jaad', 'pie'])
    a = ap.parse_args()
    text = '# Spatial context vs. box-only baseline\n\n' + '\n'.join(report(d) for d in a.ds)
    out = os.path.join(C.RES_DIR, 'results_spatial.md')
    open(out, 'w', encoding='utf-8').write(text)
    print(text); print('saved', out)
