"""Learn2Reg AbdomenCTCT: inter-patient abdominal CT, 2 mm, 192 x 160 x 256, 13 manual organ labels.
Paper split (as the pdd2.5 paper, MICCAI 2020): training on cases 1-20, test on all 90 ordered pairs of cases 21-30.
Landmarks: TotalSegmentator-derived (preprocessing/abdomenctct_landmarks.py), voxel coordinates per case."""
import json, os
import numpy as np
import nibabel as nib
from .. import paths

LABELS = {1: 'spleen', 2: 'kidney_r', 3: 'kidney_l', 4: 'gallbladder', 5: 'esophagus', 6: 'liver', 7: 'stomach',
          8: 'aorta', 9: 'ivc', 10: 'portal_splenic_v', 11: 'pancreas', 12: 'adrenal_l', 13: 'adrenal_r'}
SPACING = 2.0
TRAIN = list(range(1, 21))
TEST = list(range(21, 31))
TEST_PAIRS = [(f, m) for f in TEST for m in TEST if f != m]           # (fixed, moving)


def load_case(c, landmark_dir=paths.ABD_LANDMARKS):
    """-> dict(img = HU (X, Y, Z) float32, seg = labels uint8, case, [lm = {name: (x, y, z) voxel}])"""
    img = nib.load(f'{paths.ABDOMENCTCT}/imagesTr/AbdomenCTCT_{c:04d}_0000.nii.gz').get_fdata().astype(np.float32)
    seg = nib.load(f'{paths.ABDOMENCTCT}/labelsTr/AbdomenCTCT_{c:04d}_0000.nii.gz').get_fdata().astype(np.uint8)
    C = dict(img=img, seg=seg, case=c)
    f = os.path.join(landmark_dir, f'case{c:02d}.json')
    if os.path.exists(f):
        C['lm'] = json.load(open(f))
    return C
