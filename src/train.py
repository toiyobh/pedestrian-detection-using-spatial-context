"""Step 4: train / evaluate box-only baseline (B) vs box + spatial context (BS, plus sub-ablations).

Protocols
  jaad cv       : 5-fold GroupKFold by video over all labelled JAAD videos; 20% of the training videos
                  (seeded by fold) held out for early stopping + threshold. 3 seeds per fold.
  pie  official : train set01/02/04, val set05/06, test set03. 3 seeds.
Settings
  all       : every window of the track
  before_dp : only windows whose last frame <= event frame (JAAD decision_point, PIE crossing_point)
Metrics (test): window ROC-AUC, balanced accuracy and macro-F1 at the val threshold (max balanced acc),
  pedestrian-level AUC / BAcc (mean window score), and pedestrian-level AUC / BAcc at 1, 2, 3 s before
  the event (the window ending at the last sampled frame <= event - h*FPS). For multi-cue models also the
  test AUC with the extra cues switched off (knock-out).

Usage:
  python train.py --ds jaad --protocol cv
  python train.py --ds pie  --protocol official
  python train.py --ds jaad --protocol cv --smoke        # 2 epochs, fold 0, seed 0, writes *_smoke.csv
"""
import argparse
import os
import time
from itertools import product

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

import config as C
from features import FEATSETS, GROUPS, sample_table, subset, windows
from model import FusionTransformer


def auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def val_threshold(y, s):
    if len(np.unique(y)) < 2:
        return 0.0
    cand = np.quantile(s, np.linspace(0.01, 0.99, 99))
    return float(cand[np.argmax([balanced_accuracy_score(y, (s > t).astype(int)) for t in cand])])


class Data:
    """Standardised per-sample feature matrix kept on the device; windows index into it."""

    def __init__(self, tr, device):
        self.tr, self.device = tr, device
        self.cols = sorted({c for g in GROUPS.values() for c in g})
        self.raw = tr[self.cols].values.astype(np.float32)

    def fit_scaler(self, w_train):
        rows = np.unique(w_train['idx'])
        mu, sd = self.raw[rows].mean(0), self.raw[rows].std(0) + 1e-6
        self.X = torch.tensor((self.raw - mu) / sd, device=self.device)

    def batch(self, idx, groups):
        x = self.X[torch.as_tensor(idx, device=self.device)]
        return {g: x[..., [self.cols.index(c) for c in GROUPS[g]]] for g in groups}


def predict(model, data, w, groups, off=()):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(w['y']), 8192):
            out.append(model(data.batch(w['idx'][i:i + 8192], groups), off=off).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_one(data, wtr, wva, groups, seed, epochs, bs=256, lr=1e-3, wd=1e-4, patience=10):
    torch.manual_seed(seed); np.random.seed(seed)
    model = FusionTransformer({g: len(GROUPS[g]) for g in groups}, seq_len=C.SEQ_LEN).to(data.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    y = torch.tensor(wtr['y'], device=data.device)
    pos = float(wtr['y'].mean())
    wt = torch.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))   # class-balanced  N / (2 N_c)
    best, best_state, bad, ep_used = -1.0, None, 0, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(y), device=data.device)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            logit = model(data.batch(wtr['idx'][b.cpu().numpy()], groups))
            loss = F.binary_cross_entropy_with_logits(logit, y[b], weight=wt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        a = auc(wva['y'], predict(model, data, wva, groups))
        a = ep if np.isnan(a) else a
        ep_used = ep + 1
        if a > best:
            best, bad = a, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, ep_used


def evaluate(model, data, wva, wte, groups):
    sv, st = predict(model, data, wva, groups), predict(model, data, wte, groups)
    thr = val_threshold(wva['y'], sv)
    y = wte['y'].astype(int)
    p = (st > thr).astype(int)
    r = dict(win_auc=auc(y, st), win_bacc=balanced_accuracy_score(y, p) if len(np.unique(y)) == 2 else np.nan,
             win_f1=f1_score(y, p, average='macro'), n_win=len(y))
    ped = pd.DataFrame({'p': wte['pid'], 'y': y, 's': st}).groupby('p').agg(y=('y', 'first'), s=('s', 'mean'))
    r.update(ped_auc=auc(ped.y, ped.s), ped_bacc=balanced_accuracy_score(ped.y, (ped.s > thr).astype(int)),
             n_stay=int((ped.y == 0).sum()), n_cross=int((ped.y == 1).sum()))
    for h in C.TTE_SEC:   # one window per pedestrian, ending h seconds before the event
        tgt = (wte['event'] - h * C.FPS) // C.STEP * C.STEP
        m = (wte['event'] >= 0) & (wte['frame'] == tgt)
        yy, ss = y[m], st[m]
        r[f'tte{h}_auc'] = auc(yy, ss)
        r[f'tte{h}_bacc'] = balanced_accuracy_score(yy, (ss > thr).astype(int)) if len(np.unique(yy)) == 2 else np.nan
        r[f'tte{h}_n_stay'], r[f'tte{h}_n_cross'] = int((yy == 0).sum()), int((yy == 1).sum())
    extra = [g for g in groups if g != 'box']
    if extra:
        r['ko_win_auc'] = auc(y, predict(model, data, wte, groups, off=tuple(extra)))
    r['scene_cov_test'] = float(wte['scene_ok'].mean())
    pred = pd.DataFrame({'pid': wte['pid'], 'vid': wte['vid'], 'frame': wte['frame'], 'event': wte['event'],
                         'y': y, 'score': st, 'thr': thr})
    return r, pred


def splits(ds, protocol, w, n_folds=5):
    if protocol == 'official':
        s = w['set']
        yield 'official', *(np.isin(s, C.PIE_SPLIT[k]) for k in ('train', 'val', 'test'))
        return
    vids = np.unique(w['vid'])
    for k, (tri, tei) in enumerate(GroupKFold(n_folds).split(vids, groups=vids)):
        tv = vids[tri]
        vv = set(np.random.RandomState(k).choice(tv, len(tv) // 5, replace=False))
        tr_m = np.isin(w['vid'], tv) & ~np.isin(w['vid'], list(vv))
        yield f'fold{k}', tr_m, np.isin(w['vid'], list(vv)), np.isin(w['vid'], vids[tei])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True, choices=['jaad', 'pie'])
    ap.add_argument('--protocol', default=None, choices=['cv', 'official'])
    ap.add_argument('--settings', nargs='+', default=['all', 'before_dp'])
    ap.add_argument('--feats', nargs='+', default=list(FEATSETS))
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--scene_tag', default='', help='read scene features from features/scene/{ds}_{tag}')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()
    protocol = a.protocol or ('cv' if a.ds == 'jaad' else 'official')
    if a.smoke:
        a.epochs, a.seeds = 2, [0]
    device = torch.device('cpu' if a.cpu or not torch.cuda.is_available() else 'cuda')
    tag = '_smoke' if a.smoke else ''
    out = os.path.join(C.RES_DIR, f'{a.ds}_{protocol}{tag}.csv')
    pred_dir = os.path.join(C.RES_DIR, 'preds', f'{a.ds}_{protocol}{tag}'); os.makedirs(pred_dir, exist_ok=True)
    done = set()
    if os.path.exists(out) and not a.smoke:
        prev = pd.read_csv(out)
        done = set(zip(prev.split, prev.setting, prev.feats, prev.seed))
    rows = [] if (a.smoke or not os.path.exists(out)) else pd.read_csv(out).to_dict('records')

    tr = sample_table(a.ds, tag=a.scene_tag)
    print(f'[{a.ds}] samples={len(tr)} scene coverage={tr.scene_ok.mean():.3f} device={device}', flush=True)
    if tr.scene_ok.mean() < 0.95 and any(f != 'B' for f in a.feats):
        print('WARNING: scene features missing for >5% of samples (zero-filled). Did extract_scene finish?')
    data = Data(tr, device)
    W = windows(tr)
    for setting in a.settings:
        w = W if setting == 'all' else subset(W, (W['event'] >= 0) & (W['frame'] <= W['event']))
        for split, mtr, mva, mte in splits(a.ds, protocol, w):
            wtr, wva, wte = subset(w, mtr), subset(w, mva), subset(w, mte)
            data.fit_scaler(wtr)
            for fs, seed in product(a.feats, a.seeds):
                if (split, setting, fs, seed) in done:
                    continue
                t0 = time.time()
                model, vbest, ep = train_one(data, wtr, wva, FEATSETS[fs], seed, a.epochs)
                met, pred = evaluate(model, data, wva, wte, FEATSETS[fs])
                r = dict(ds=a.ds, protocol=protocol, split=split, setting=setting, feats=fs, seed=seed,
                         val_auc=vbest, epochs=ep, n_train=len(wtr['y']), **met, sec=time.time() - t0)
                pred.to_parquet(os.path.join(pred_dir, f'{split}_{setting}_{fs}_{seed}.parquet'), index=False)
                rows.append(r)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                       if k in ('split', 'setting', 'feats', 'seed', 'win_auc', 'win_bacc', 'ped_auc', 'tte1_auc',
                                'tte2_auc', 'tte3_auc', 'ko_win_auc', 'epochs', 'sec')}, flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
            if a.smoke:
                break
    print('saved', out)


if __name__ == '__main__':
    main()
