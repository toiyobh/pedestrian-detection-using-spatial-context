"""Step 3: per-sample features (box Eq. 2, scene Eq. 7) and 10-sample windows (Eq. 1).

Samples are frames with frame % STEP == 0. A sample's 'previous' sample is the same pedestrian at
frame - STEP; velocities / ratios are 0 / 1 when it is missing. Windows are 10 consecutive samples
(46 frames, ~1.5 s) inside one gap-free streak.

Box group (6):   cx/W, cy/H, d(cx)/W, d(cy)/H, area_t/area_{t-STEP}, w/h
Scene group (5): onehot(road), onehot(sidewalk), d/h, (d_t - d_{t-STEP})/h_t, log(z_box)
  sub-groups used in the ablation: 'road' = first 4 values, 'depth' = log(z_box)
"""
import glob
import os

import numpy as np
import pandas as pd

import config as C

BOX = ['cx', 'cy', 'vx', 'vy', 'scale', 'aspect']
ROAD = ['is_road', 'is_side', 'd_h', 'dd_h']
DEPTH = ['log_z']
SCENE = ROAD + DEPTH
GROUPS = {'box': BOX, 'scene': SCENE, 'road': ROAD, 'depth': DEPTH}
FEATSETS = {'B': ['box'], 'BS': ['box', 'scene'], 'BS_road': ['box', 'road'], 'BS_depth': ['box', 'depth']}


def load_scene(ds, tag=''):
    files = glob.glob(os.path.join(C.scene_dir(ds + (f'_{tag}' if tag else '')), '*.parquet'))
    if not files:
        return None
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def sample_table(ds, scene=None, tag=''):
    tr = pd.read_pickle(C.tracks_path(ds))
    tr = tr[tr.frame % C.STEP == 0].copy()
    if scene is None:
        scene = load_scene(ds, tag)
    if scene is not None:
        tr = tr.merge(scene[['vid', 'pid', 'frame', 'lab', 'd_px', 'h_px', 'd_over_h', 'z_box']],
                      on=['vid', 'pid', 'frame'], how='left')
    else:
        for c in ['lab', 'd_px', 'h_px', 'd_over_h', 'z_box']:
            tr[c] = np.nan
    tr = tr.sort_values(['vid', 'pid', 'frame']).reset_index(drop=True)
    tr['scene_ok'] = tr.d_over_h.notna().astype(np.float32)

    g = tr.groupby(['vid', 'pid'], sort=False)
    cont = (g.frame.diff() == C.STEP).values
    w, h = (tr.x2 - tr.x1).clip(lower=1), (tr.y2 - tr.y1).clip(lower=1)
    tr['cx'] = (tr.x1 + tr.x2) / 2 / tr.W
    tr['cy'] = (tr.y1 + tr.y2) / 2 / tr.H
    tr['vx'] = np.where(cont, tr.cx - g.cx.shift(), 0.0)
    tr['vy'] = np.where(cont, tr.cy - g.cy.shift(), 0.0)
    area = w * h
    tr['scale'] = np.where(cont, area / area.groupby([tr.vid, tr.pid]).shift(), 1.0)
    tr['aspect'] = w / h

    ok = tr.scene_ok.values > 0
    tr['is_road'] = (tr.lab == 'road').astype(np.float32)
    tr['is_side'] = (tr.lab == 'sidewalk').astype(np.float32)
    tr['d_h'] = np.clip(tr.d_over_h.fillna(0).values, -3, 3)
    prev_d = g.d_px.shift().values
    both = cont & ok & ~np.isnan(prev_d)
    tr['dd_h'] = np.where(both, np.clip((tr.d_px.values - prev_d) / tr.h_px.values, -1, 1), 0.0)
    tr['log_z'] = np.where(ok, np.log(np.clip(tr.z_box.fillna(1).values, 0.5, 80)), 0.0)
    tr['streak'] = (~cont).astype(int)
    tr['streak'] = tr.groupby(['vid', 'pid']).streak.cumsum()
    return tr


def windows(tr):
    """Return dict with index matrix (Nw, L) into tr rows + per-window metadata."""
    idx, end, L = [], [], C.SEQ_LEN
    for _, g in tr.groupby(['vid', 'pid', 'streak'], sort=False):
        r = g.index.values
        if len(r) < L:
            continue
        for i in range(len(r) - L + 1):
            idx.append(r[i:i + L])
    idx = np.asarray(idx, dtype=np.int64).reshape(-1, L)
    last = tr.loc[idx[:, -1]]
    return dict(idx=idx, vid=last.vid.values, pid=(last.vid + '|' + last.pid).values, set=last.set.values,
                frame=last.frame.values, event=last.event.values, y=last.label.values.astype(np.float32),
                scene_ok=tr.scene_ok.values[idx].mean(1))


def subset(w, mask):
    return {k: v[mask] for k, v in w.items()}


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--ds', default='jaad'); ap.add_argument('--tag', default='')
    a = ap.parse_args()
    tr = sample_table(a.ds, tag=a.tag)
    w = windows(tr)
    bdp = w['frame'] <= np.where(w['event'] >= 0, w['event'], -1)
    print(f'samples={len(tr)} scene coverage={tr.scene_ok.mean():.3f} windows={len(w["y"])} '
          f'(cross {int(w["y"].sum())}) before-DP windows={int(bdp.sum())}')
    for s in ('all', 'bdp'):
        m = np.ones(len(w['y']), bool) if s == 'all' else bdp
        ped = pd.DataFrame({'p': w['pid'][m], 'y': w['y'][m]}).groupby('p').y.first()
        print(f'  {s}: peds stay={int((ped == 0).sum())} cross={int((ped == 1).sum())}')
    print(tr[BOX + SCENE].describe().T[['mean', 'std', 'min', 'max']])
