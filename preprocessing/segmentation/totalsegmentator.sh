#!/bin/bash
# TotalSegmentator v2 (CLI, roi subsets) runs used by the preprocessing:
#   abdomenctct  structures for the inter-patient landmarks (-> ../abdomenctct_landmarks.py), cases 1-30
#   copd         lung lobes (+ trachea) for the COPD lung masks (-> ../copd.py), 20 scans
# Organ masks of liverDIR / DIR-QA come from the TotalSegmentator organ model called directly (organ_masks.py).
#
# Orientation pitfall (AbdomenCTCT): the voxels are stored mirrored in x with respect to their RAS header. TS
# reorients by the header and then sees a mirrored body (spleen / kidney Dice 0 against the ground truth; with x
# flipped 0.84-0.97). TS therefore runs on copies whose affine has its x column negated (same voxel grid, so the
# masks stay on the array grid).
#
# usage: bash totalsegmentator.sh abdomenctct OUTDIR [GPU]      (writes OUTDIR/ts/caseXX.nii.gz)
#        bash totalsegmentator.sh copd OUTDIR [GPU]             (writes OUTDIR/ts/copdN_{i,e}BH.nii.gz; needs
#                                                               the NIfTI files of copd.py convert in OUTDIR/nifti)
set -e
TASK=$1; OUT=$2; GPU=${3:-0}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$(cd $(dirname $0)/../.. && pwd):$PYTHONPATH
PY=${PY:-$HOME/pt25nnunet/bin/python}; TS=${TS:-$HOME/pt25nnunet/bin/TotalSegmentator}
ABD=$($PY -c "from mindset import paths; print(paths.ABDOMENCTCT)")
mkdir -p $OUT/ts
if [ "$TASK" = abdomenctct ]; then
  ROI="vertebrae_T9 vertebrae_T10 vertebrae_T11 vertebrae_T12 vertebrae_L1 vertebrae_L2 vertebrae_L3 vertebrae_L4 vertebrae_L5
       sacrum kidney_left kidney_right aorta inferior_vena_cava iliac_artery_left iliac_artery_right femur_left femur_right
       hip_left hip_right liver spleen urinary_bladder"
  mkdir -p $OUT/flipped
  $PY - "$ABD" "$OUT/flipped" <<'EOF'
import sys, nibabel as nib, numpy as np
for c in range(1, 31):
    im = nib.load(f'{sys.argv[1]}/imagesTr/AbdomenCTCT_{c:04d}_0000.nii.gz')
    A = im.affine.copy(); A[:, 0] *= -1                                # x column negated, voxels unchanged
    nib.save(nib.Nifti1Image(np.asarray(im.dataobj), A), f'{sys.argv[2]}/case{c:02d}.nii.gz')
EOF
  for c in $(seq -w 1 30); do
    [ -f $OUT/ts/case$c.nii.gz ] || $TS -i $OUT/flipped/case$c.nii.gz -o $OUT/ts/case$c.nii.gz --ml --roi_subset $ROI -d gpu
  done
elif [ "$TASK" = copd ]; then
  ROI="lung_upper_lobe_left lung_lower_lobe_left lung_upper_lobe_right lung_middle_lobe_right lung_lower_lobe_right trachea"
  for c in $(seq 1 10); do for ph in i e; do
    f=$OUT/ts/copd${c}_${ph}BH.nii.gz
    [ -f $f ] || $TS -i $OUT/nifti/copd${c}_${ph}BH.nii.gz -o $f --ml --roi_subset $ROI -d gpu
  done; done
else
  echo "unknown task $TASK"; exit 1
fi
