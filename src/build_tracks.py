"""Step 1: parse JAAD / PIE annotations into one per-frame table of ground-truth pedestrian tracks.

Output (features/tracks_{ds}.pkl), one row per (pedestrian, annotated frame):
    ds, vid, set, pid, frame, x1, y1, x2, y2, W, H, occ, label (1=Cross, 0=Stay), event
'event' is the frame where the pedestrian starts acting:
    JAAD: annotated decision_point (-1 if missing -> excluded from before-DP evaluation)
    PIE : crossing_point (PIE has no decision_point; crossing_point is the standard event frame)
Only pedestrians with crossing in {0, 1} are kept (JAAD behaviour subset; PIE excludes 'irrelevant').

Usage: python build_tracks.py --ds jaad|pie|both
"""
import argparse
import contextlib
import io
import os
import sys

import pandas as pd

import config as C


def _quiet(fn):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn()


def jaad_tracks():
    sys.path.insert(0, C.JAAD_ANN)
    from jaad_data import JAAD
    db = _quiet(lambda: JAAD(data_path=C.JAAD_ANN).generate_database())
    rows = []
    for vid, vd in db.items():
        W, H = vd['width'], vd['height']
        for pid, pa in vd['ped_annotations'].items():
            at = pa.get('attributes', {})
            if at.get('crossing') not in (0, 1):
                continue
            for f, b, o in zip(pa['frames'], pa['bbox'], pa['occlusion']):
                rows.append((vid, '', pid, f, *b, W, H, o, at['crossing'], at['decision_point']))
    return rows


def pie_tracks():
    sys.path.insert(0, C.PIE_UTIL)
    from pie_data import PIE
    db = _quiet(lambda: PIE(data_path=C.PIE_ANN).generate_database())
    rows = []
    for s, sd in db.items():
        for v, vd in sd.items():
            W, H = vd['width'], vd['height']
            for pid, pa in vd['ped_annotations'].items():
                at = pa['attributes']
                if at['crossing'] not in (0, 1):
                    continue
                for f, b, o in zip(pa['frames'], pa['bbox'], pa['occlusion']):
                    rows.append((f'{s}/{v}', s, pid, f, *b, W, H, o, at['crossing'], at['crossing_point']))
    return rows


COLS = ['vid', 'set', 'pid', 'frame', 'x1', 'y1', 'x2', 'y2', 'W', 'H', 'occ', 'label', 'event']


def build(ds):
    rows = jaad_tracks() if ds == 'jaad' else pie_tracks()
    df = pd.DataFrame(rows, columns=COLS)
    df.insert(0, 'ds', ds)
    df = df.sort_values(['vid', 'pid', 'frame']).reset_index(drop=True)
    df.to_pickle(C.tracks_path(ds))
    ped = df.groupby('pid').agg(label=('label', 'first'), event=('event', 'first'))
    print(f'[{ds}] rows={len(df)} peds={len(ped)} cross={int((ped.label == 1).sum())} '
          f'stay={int((ped.label == 0).sum())} with_event={int((ped.event >= 0).sum())} '
          f'videos={df.vid.nunique()} frames%{C.STEP}={int((df.frame % C.STEP == 0).sum())} '
          f'unique frames%{C.STEP}={df[df.frame % C.STEP == 0][["vid", "frame"]].drop_duplicates().shape[0]}')
    print('  ->', C.tracks_path(ds))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', default='both', choices=['jaad', 'pie', 'both'])
    a = ap.parse_args()
    for ds in (['jaad', 'pie'] if a.ds == 'both' else [a.ds]):
        build(ds)
