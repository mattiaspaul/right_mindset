#!/bin/bash
# Training of the released models (weak supervision, Gauss-Newton only, no discrete initialisation).
# usage: MINDSET_RESULTS=/path/out GPU=0 bash scripts/2_train.sh
source "$(dirname "$0")/env.sh"
T=training; O=$R/runs
# Ours, abdomen: AbdomenCTCT 1-20 (380 ordered pairs), soft Dice of 13 organ labels + folding penalty   (~4 h, 10 GB)
$PY $T/train_abdomen.py --init none --w_nll 0 --seed 0 --out $O/abdomen                       > $O/abdomen.log 2>&1
# Ours, lung: NLST 100-110 (Learn2Reg keypoints) + 8 EMPIRE10 pairs (corrField correspondences), no manual annotation
$PY $T/train_lung.py --init none --no_pdd --data nlst:100-110 empire10:1,7,8,14,18,20,21,28 --sup kp --swap 0.5 \
    --iters 200 --out $O/lung                                                                 > $O/lung.log 2>&1
# anatomix-dev features (frozen) + conv-LoRA rank 16, trained through the same solver (needs the anatomix package)
$PY $T/train_abdomen.py --net anatomix --lora 16 --init none --w_nll 0 --seed 0 --out $O/anatomix_lora16 > $O/anatomix_lora16.log 2>&1
# joint model: our heads over [SSC bank ; anatomix-dev + conv-LoRA features], trained end to end (~34 GB GPU memory)
$PY $T/train_abdomen.py --net fusion --lora 16 --init none --w_nll 0 --seed 0 --out $O/joint  > $O/joint.log 2>&1
