# common settings of the reproduction scripts (sourced). Derived data, models and results go to $MINDSET_RESULTS.
set -e
: "${MINDSET_RESULTS:?set MINDSET_RESULTS to an output directory}"
export MINDSET_RESULTS MINDSET_LIVERDIR_MASKS=${MINDSET_LIVERDIR_MASKS:-$MINDSET_RESULTS/liverdir/masks}
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=${GPU:-0}
PY=${PY:-python}
cd "$(dirname "${BASH_SOURCE[0]}")/.."
R=$MINDSET_RESULTS; mkdir -p $R/runs $R/eval
