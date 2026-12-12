#!/bin/bash
# Evaluation: AbdomenCTCT validation pairs 21-30 (Dice, landmark TRE), liverDIR / DIR-QA (landmark TRE), DIR-Lab COPD.
# Models: the released weights by default; set W=$MINDSET_RESULTS/runs to evaluate your own training runs
# (W/abdomen, W/lung, W/anatomix_lora16, W/joint).
# usage: MINDSET_RESULTS=/path/out GPU=0 bash scripts/3_evaluate.sh
source "$(dirname "$0")/env.sh"
E=$R/eval
if [ -n "$W" ]; then A=$W/abdomen/model.pth; L=$W/lung/model.pth; X=$W/anatomix_lora16/model.pth; J=$W/joint/model.pth
else A=weights/abdomen_A_gnonly.pth; L=weights/lung_gnonly.pth; X=weights/abdomen_anatomix_lora16_slim.pth; J=weights/abdomen_fusion_e2e_slim.pth; fi
ev() { N=$1; shift; $PY evaluation/eval_abdomen.py "$@" --out $E/abdomen_$N.json > $E/abdomen_$N.log 2>&1
       for d in liverdir dirqa; do $PY evaluation/eval_cache.py --dataset $d "$@" --out $E/${d}_$N.json > $E/${d}_$N.log 2>&1; done; }
ev mind12 --model mind --lam 1 --no_pdd                 # reference: fixed MIND-SSC (12 channels) in the same solver
ev ours --model $A
ev anatomix_lora16 --model $X --lam_mult 3              # lambda x 3: matches our folding on scans 21-30
ev joint --model $J --lam_mult 3
# COPD (1.2 mm, lung fill, twice the trained GN steps + a 4 mm level)
c() { N=$1; shift; $PY evaluation/eval_cache.py --dataset copd "$@" --out $E/copd_$N.json > $E/copd_$N.log 2>&1; }
c mind12 --model mind --lam 1 --no_pdd --steps 6,6,6,4,4,4 --extra_levels 8:4 6:4 4:3
c ours --model $L --steps 6,6,6,4,4,4,4,4 --extra_levels 4:3
