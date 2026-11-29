"""Paths and protocol constants for the spatial-context experiments (midterm report, Sec. 3.5).

All data lives outside Box in PED_DATA (default: %USERPROFILE%\\ped_data):
    ann/JAAD-JAAD_2.0/            JAAD annotations + jaad_data.py   (github ykotseruba/JAAD)
    ann/PIE-master/annotations/   PIE annotations (+ utilities/pie_data.py)
    videos/JAAD_clips/video_XXXX.mp4
    videos/PIE_clips/setXX/video_XXXX.mp4
    features/  logs/  results/
"""
import os

PED_DATA = os.environ.get('PED_DATA', os.path.join(os.path.expanduser('~'), 'ped_data'))

JAAD_ANN = os.path.join(PED_DATA, 'ann', 'JAAD-JAAD_2.0')
PIE_ANN = os.path.join(PED_DATA, 'ann', 'PIE-master', 'annotations')
PIE_UTIL = os.path.join(PED_DATA, 'ann', 'PIE-master', 'utilities')
JAAD_VIDEOS = os.path.join(PED_DATA, 'videos', 'JAAD_clips')
PIE_VIDEOS = os.path.join(PED_DATA, 'videos', 'PIE_clips')

FEAT_DIR = os.path.join(PED_DATA, 'features')
LOG_DIR = os.path.join(PED_DATA, 'logs')
RES_DIR = os.path.join(PED_DATA, 'results')
for _d in (FEAT_DIR, LOG_DIR, RES_DIR):
    os.makedirs(_d, exist_ok=True)


def tracks_path(ds):
    return os.path.join(FEAT_DIR, f'tracks_{ds}.pkl')


def scene_dir(ds):
    d = os.path.join(FEAT_DIR, 'scene', ds)
    os.makedirs(d, exist_ok=True)
    return d


def video_path(ds, vid):
    """vid: 'video_0001' for JAAD, 'set01/video_0001' for PIE."""
    if ds == 'jaad':
        return os.path.join(JAAD_VIDEOS, f'{vid}.mp4')
    s, v = vid.split('/')
    return os.path.join(PIE_VIDEOS, s, f'{v}.mp4')


# ---- protocol (midterm Sec. 3.1) ----
FPS = 30
STEP = 5          # sample stride Delta (frames); scene features are extracted on frames with frame % STEP == 0
SEQ_LEN = 10      # L samples per window -> 46 frames ~ 1.5 s
TTE_SEC = (1, 2, 3)  # early-prediction horizons (s before the decision/crossing point)

# PIE official split
PIE_SPLIT = {'train': ['set01', 'set02', 'set04'], 'val': ['set05', 'set06'], 'test': ['set03']}

# Cityscapes trainIds (SegFormer cityscapes head)
CS_ROAD, CS_SIDEWALK = 0, 1
CS_PERSON, CS_RIDER = 11, 12
CS_OFFROAD = (1, 9)   # road-edge targets for a pedestrian on the road: sidewalk, terrain (ground classes only;
                      # buildings/poles/vegetation sit higher in the image and would give a false 'edge')
