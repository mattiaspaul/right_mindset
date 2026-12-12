#!/bin/bash
# Derived data: segmentations, AbdomenCTCT landmarks, pair caches of liverDIR, DIR-QA, COPD, NLST, EMPIRE10.
# usage: MINDSET_RESULTS=/path/new GPU=0 bash scripts/1_preprocess.sh
source "$(dirname "$0")/env.sh"
S=preprocessing
# AbdomenCTCT: TotalSegmentator structures -> inter-patient landmarks
bash $S/segmentation/totalsegmentator.sh abdomenctct $R/abd/landmarks $GPU
$PY $S/abdomenctct_landmarks.py
# liverDIR / DIR-QA: TotalSegmentator organ masks, AbdomenCTCT nnU-Net labels, 2 mm caches (+ FOV, nnU-Net copies)
for d in liverdir dirqa; do $PY $S/segmentation/organ_masks.py ts --dataset $d; done
$PY $S/segmentation/organ_masks.py nnunet
for d in liverdir dirqa; do $PY $S/external_abdomen.py --dataset $d; done
# COPD (test): NIfTI + landmarks, TotalSegmentator lung lobes, 1.2 mm caches with lung-box + MIND affine pre-alignment
$PY $S/copd.py convert
bash $S/segmentation/totalsegmentator.sh copd $R/external/copd $GPU
$PY $S/copd.py cache
# lung training data: NLST (Learn2Reg keypoints), EMPIRE10 (+ corrField correspondences)
$PY $S/nlst.py
$PY $S/empire10.py cache
$PY $S/empire10.py keypoints
