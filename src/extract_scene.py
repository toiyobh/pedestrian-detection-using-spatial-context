"""Step 2: spatial-context features per pedestrian per sampled frame (midterm Sec. 3.5, Eq. 7).

For every frame with frame % STEP == 0 that contains a labelled pedestrian:
  * SegFormer-B2 (Cityscapes) semantic map -> road / sidewalk label from a thin strip just below the box,
    and the signed distance d from the feet to the nearest road pixel (negative once on the road:
    then it is minus the distance to the nearest off-road pixel).
  * Depth Anything V2 Metric-Outdoor-Small -> median depth inside the box (z_box, metres)
    and median depth over the box's 'person' pixels (z_person) as a cleaner variant.
Geometry is computed on a 640x360 working map (1/3 of 1080p). Writes one parquet per video to
features/scene/{ds}/ (resumable: finished videos are skipped).

Usage:
  python extract_scene.py --ds jaad                                    # full run
  python extract_scene.py --ds pie --max_videos 1 --max_frames 600 --tag smoke --vis 20   # smoke test
"""
import argparse
import json
import logging
import os
import queue
import threading
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config as C

SEG_ID = 'nvidia/segformer-b2-finetuned-cityscapes-1024-1024'
DEPTH_ID = 'depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf'
# local copies downloaded by scripts\00_get_models.bat (avoids the huggingface_hub download path)
_SEG_LOCAL = os.path.join(C.PED_DATA, 'models', 'segformer-b2-cityscapes')
_DEPTH_LOCAL = os.path.join(C.PED_DATA, 'models', 'da2-metric-outdoor-small')
if os.path.exists(os.path.join(_SEG_LOCAL, 'config.json')):
    SEG_ID = _SEG_LOCAL
if os.path.exists(os.path.join(_DEPTH_LOCAL, 'config.json')):
    DEPTH_ID = _DEPTH_LOCAL
SEG_HW = (720, 1280)      # segmentation input
DEPTH_HW = (518, 924)     # depth input (multiples of 14, 16:9)
WORK_HW = (360, 640)      # geometry map
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
OFFROAD = np.array(C.CS_OFFROAD)


# ----------------------------------------------------------------- models
class SceneModels:
    def __init__(self, device, fp16=True):
        from transformers import AutoModelForDepthEstimation, SegformerForSemanticSegmentation
        self.device, self.dtype = device, (torch.float16 if fp16 and device.type == 'cuda' else torch.float32)
        self.seg = SegformerForSemanticSegmentation.from_pretrained(SEG_ID).to(device, self.dtype).eval()
        self.depth = AutoModelForDepthEstimation.from_pretrained(DEPTH_ID).to(device, self.dtype).eval()
        id2 = {int(k): v.lower() for k, v in self.seg.config.id2label.items()}
        assert id2[C.CS_ROAD] == 'road' and id2[C.CS_SIDEWALK] == 'sidewalk' and id2[C.CS_PERSON] == 'person', id2
        self.mean, self.std = MEAN.to(device, self.dtype), STD.to(device, self.dtype)

    @torch.no_grad()
    def __call__(self, frames_rgb):
        """frames_rgb: uint8 array (B, H, W, 3) at SEG_HW. Returns seg (B,360,640) uint8, depth (B,360,640) float32."""
        x = torch.from_numpy(frames_rgb).to(self.device).permute(0, 3, 1, 2).to(self.dtype) / 255.0
        x = (x - self.mean) / self.std
        logits = self.seg(pixel_values=x).logits                       # (B, 19, 180, 320)
        seg = F.interpolate(logits.float(), size=WORK_HW, mode='bilinear', align_corners=False).argmax(1)
        xd = F.interpolate(x, size=DEPTH_HW, mode='bilinear', align_corners=False)
        dep = self.depth(pixel_values=xd).predicted_depth                # (B, 518, 924) metres
        dep = F.interpolate(dep.float().unsqueeze(1), size=WORK_HW, mode='bilinear', align_corners=False)[:, 0]
        return seg.to(torch.uint8).cpu().numpy(), dep.cpu().numpy()


# ----------------------------------------------------------------- geometry
def ped_scene(seg, dep, box, W, H):
    """Spatial cues for one pedestrian. box = (x1,y1,x2,y2) in original pixels."""
    hh, ww = WORK_HW
    sx, sy = ww / W, hh / H
    x1, y1, x2, y2 = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
    h, w = max(y2 - y1, 1.0), max(x2 - x1, 1.0)
    cx = 0.5 * (x1 + x2)
    # --- strip just below the feet (central half of the box width)
    c0, c1 = int(np.clip(cx - 0.25 * w, 0, ww - 1)), int(np.clip(cx + 0.25 * w, 0, ww - 1)) + 1
    r0, r1 = int(round(y2)), int(round(y2 + max(2.0, 0.1 * h))) + 1
    r0, r1 = min(max(r0, 0), hh), min(max(r1, 0), hh)
    strip = seg[r0:r1, c0:c1]
    if strip.size == 0:   # box touches the bottom border: use the lowest 5% of the box instead
        strip = seg[max(int(y2 - max(2.0, 0.05 * h)), 0):hh, c0:c1]
    strip = strip[(strip != C.CS_PERSON) & (strip != C.CS_RIDER)]
    n_road, n_side = int((strip == C.CS_ROAD).sum()), int((strip == C.CS_SIDEWALK).sum())
    lab = 'road' if n_road > 0 and n_road >= n_side else ('sidewalk' if n_side > 0 else 'other')
    # --- signed distance from the feet to the road edge
    fy, fx = int(np.clip(round(y2) + 1, 0, hh - 1)), int(np.clip(round(cx), 0, ww - 1))
    r = int(max(20, 3 * h))
    ya, yb, xa, xb = max(fy - r, 0), min(fy + r + 1, hh), max(fx - r, 0), min(fx + r + 1, ww)
    crop = seg[ya:yb, xa:xb]
    on_road = lab == 'road'
    tgt = np.isin(crop, OFFROAD) if on_road else (crop == C.CS_ROAD)
    ys, xs = np.nonzero(tgt)
    if len(ys):
        d2 = (ys + ya - fy) ** 2 + (xs + xa - fx) ** 2
        k = int(np.argmin(d2))
        d, near = float(np.sqrt(d2[k])), (int(xs[k] + xa), int(ys[k] + ya))
    else:
        d, near = float(r), None
    d_signed = -d if on_road else d
    # --- depth inside the box
    bi0, bi1 = int(np.clip(y1, 0, hh - 1)), int(np.clip(y2, 0, hh - 1)) + 1
    bj0, bj1 = int(np.clip(x1, 0, ww - 1)), int(np.clip(x2, 0, ww - 1)) + 1
    dbox, sbox = dep[bi0:bi1, bj0:bj1], seg[bi0:bi1, bj0:bj1]
    z_box = float(np.median(dbox)) if dbox.size else np.nan
    pm = sbox == C.CS_PERSON
    z_person = float(np.median(dbox[pm])) if pm.sum() >= 10 else np.nan
    return dict(n_road=n_road, n_side=n_side, lab=lab, d_px=d_signed, h_px=h, d_over_h=d_signed / h,
                z_box=z_box, z_person=z_person, found=len(ys) > 0), (fx, fy, near, (c0, r0, c1, r1))


# ----------------------------------------------------------------- video reading
def reader(path, need, max_frames, q):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        q.put(('error', f'cannot open {path}'))
        return
    last = max(need) if need else -1
    if max_frames:
        last = min(last, max_frames - 1)
    idx = 0
    while idx <= last:
        if idx in need:
            ok, fr = cap.read()
            if not ok:
                q.put(('error', f'decode failed at frame {idx} of {path}'))
                break
            fr = cv2.resize(fr, (SEG_HW[1], SEG_HW[0]), interpolation=cv2.INTER_AREA)
            q.put((idx, fr[:, :, ::-1].copy()))
        else:
            if not cap.grab():
                q.put(('error', f'grab failed at frame {idx} of {path}'))
                break
        idx += 1
    cap.release()
    q.put(None)


PALETTE = {C.CS_ROAD: (128, 64, 128), C.CS_SIDEWALK: (232, 35, 244), C.CS_PERSON: (60, 20, 220)}


def save_vis(path, rgb, seg, dep, items):
    img = cv2.resize(rgb[:, :, ::-1], (WORK_HW[1], WORK_HW[0]), interpolation=cv2.INTER_AREA).copy()
    over = img.copy()
    for k, col in PALETTE.items():
        over[seg == k] = col
    img = cv2.addWeighted(img, 0.55, over, 0.45, 0)
    for (box, W, H, feat, (fx, fy, near, strip)) in items:
        s = WORK_HW[1] / W
        cv2.rectangle(img, (int(box[0] * s), int(box[1] * s)), (int(box[2] * s), int(box[3] * s)), (0, 255, 0), 1)
        cv2.rectangle(img, strip[:2], (strip[2], strip[3]), (0, 255, 255), 1)
        cv2.circle(img, (fx, fy), 2, (0, 0, 255), -1)
        if near:
            cv2.line(img, (fx, fy), near, (255, 255, 0), 1)
        cv2.putText(img, f"{feat['lab'][:4]} d/h={feat['d_over_h']:.2f} z={feat['z_box']:.1f}m",
                    (int(box[0] * s), max(int(box[1] * s) - 3, 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)
    dv = cv2.applyColorMap(np.clip(255 - dep * 255 / 80, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cv2.imwrite(path, np.concatenate([img, dv], 1))


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True, choices=['jaad', 'pie'])
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--max_videos', type=int, default=0)
    ap.add_argument('--max_frames', type=int, default=0, help='only first N frames of each video (smoke test)')
    ap.add_argument('--videos', nargs='*', default=None)
    ap.add_argument('--vis', type=int, default=0, help='save N QA overlays')
    ap.add_argument('--tag', default='', help='output sub-folder tag (e.g. smoke) so tests never mix with the full run')
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()

    out_dir = C.scene_dir(a.ds + (f'_{a.tag}' if a.tag else ''))
    vis_dir = os.path.join(out_dir, 'vis'); os.makedirs(vis_dir, exist_ok=True)
    log_path = os.path.join(C.LOG_DIR, f'extract_{a.ds}{"_" + a.tag if a.tag else ""}.log')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.FileHandler(log_path), logging.StreamHandler()])
    log = logging.getLogger()

    tr = pd.read_pickle(C.tracks_path(a.ds))
    tr = tr[tr.frame % C.STEP == 0]
    vids = sorted(tr.vid.unique()) if a.videos is None else a.videos
    if a.max_videos:
        vids = vids[:a.max_videos]
    device = torch.device('cpu' if a.cpu or not torch.cuda.is_available() else 'cuda')
    t0 = time.time()
    models = SceneModels(device)
    log.info(f'models {SEG_ID} | {DEPTH_ID} loaded on {device} in {time.time() - t0:.1f}s; {len(vids)} videos; out={out_dir}')
    tot_frames, n_vis, t_start = 0, 0, time.time()
    total_need = tr[tr.vid.isin(vids)][['vid', 'frame']].drop_duplicates().shape[0]

    for vi, vid in enumerate(vids):
        out = os.path.join(out_dir, vid.replace('/', '__') + '.parquet')
        if os.path.exists(out):
            log.info(f'skip {vid} (done)'); continue
        tv = tr[tr.vid == vid]
        if a.max_frames:
            tv = tv[tv.frame < a.max_frames]
        by_frame = {f: g for f, g in tv.groupby('frame')}
        need = set(by_frame)
        if not need:
            log.info(f'skip {vid} (no labelled pedestrians in the requested frames)'); continue
        path = C.video_path(a.ds, vid)
        if not os.path.exists(path):
            log.info(f'MISSING video {path}'); continue
        tvid = time.time()
        q = queue.Queue(maxsize=64)
        th = threading.Thread(target=reader, args=(path, need, a.max_frames, q), daemon=True); th.start()
        rows, buf, done = [], [], False
        while not done:
            item = q.get()
            if item is None:
                done = True
            elif item[0] == 'error':
                log.info('ERROR ' + item[1]); done = True
            else:
                buf.append(item)
            if buf and (len(buf) == a.batch or done):
                seg, dep = models(np.stack([b[1] for b in buf]))
                for k, (f, rgb) in enumerate(buf):
                    vis_items = []
                    for r in by_frame[f].itertuples():
                        feat, geo = ped_scene(seg[k], dep[k], (r.x1, r.y1, r.x2, r.y2), r.W, r.H)
                        rows.append(dict(vid=vid, pid=r.pid, frame=f, **feat))
                        vis_items.append(((r.x1, r.y1, r.x2, r.y2), r.W, r.H, feat, geo))
                    if n_vis < a.vis and f % (C.STEP * 6) == 0:
                        save_vis(os.path.join(vis_dir, f'{vid.replace("/", "__")}_{f:05d}.jpg'), rgb, seg[k], dep[k], vis_items)
                        n_vis += 1
                tot_frames += len(buf)
                buf = []
        th.join()
        df = pd.DataFrame(rows)
        got = df.frame.nunique() if len(df) else 0
        if got < 0.98 * len(need):
            log.info(f'WARNING {vid}: processed {got}/{len(need)} frames -> not saving (rerun to retry)')
            continue
        if got < len(need):
            log.info(f'note {vid}: {len(need) - got} annotated frames past the end of the video (kept {got})')
        df.to_parquet(out, index=False)
        el = time.time() - t_start
        log.info(f'[{vi + 1}/{len(vids)}] {vid}: {got} frames, {len(df)} ped-rows in {time.time() - tvid:.1f}s | '
                 f'total {tot_frames}/{total_need} frames, {tot_frames / max(el, 1e-6):.1f} fr/s, '
                 f'ETA {(total_need - tot_frames) / max(tot_frames / max(el, 1e-6), 1e-6) / 60:.1f} min'
                 + (f' | gpu peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB' if device.type == 'cuda' else ''))
    log.info(f'finished {tot_frames} frames in {(time.time() - t_start) / 60:.1f} min')
    json.dump({'frames': tot_frames, 'minutes': (time.time() - t_start) / 60}, open(os.path.join(out_dir, '_summary.json'), 'w'))


if __name__ == '__main__':
    main()
