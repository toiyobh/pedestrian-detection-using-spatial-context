"""Check every video opens and is long enough for its annotations. Usage: python verify_videos.py --ds jaad|pie"""
import argparse
import cv2
import pandas as pd
import config as C

ap = argparse.ArgumentParser(); ap.add_argument('--ds', required=True); a = ap.parse_args()
tr = pd.read_pickle(C.tracks_path(a.ds))
bad = 0
for vid, g in tr.groupby('vid'):
    p = C.video_path(a.ds, vid)
    cap = cv2.VideoCapture(p)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else -1
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    ok = n > g.frame.max() and (w, h) == (g.W.iat[0], g.H.iat[0])
    bad += not ok
    if not ok:
        print(f'PROBLEM {vid}: frames={n} (need >{g.frame.max()}) size={w}x{h} (ann {g.W.iat[0]}x{g.H.iat[0]}) {p}')
print(f'[{a.ds}] checked {tr.vid.nunique()} videos, problems={bad}')
