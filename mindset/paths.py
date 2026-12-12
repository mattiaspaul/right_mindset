"""All data / result locations in one place (edit here, or override with environment variables).
Raw data are expected under $MINDSET_DATA (default ~/data); derived data, trained models and evaluation results go to
$MINDSET_RESULTS (default: ./derived in the repository)."""
import os

HOME = os.path.expanduser('~')
env = lambda k, d: os.environ.get(k, d)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = env('MINDSET_DATA', f'{HOME}/data')

# raw data
ABDOMENCTCT = env('MINDSET_ABDOMENCTCT', f'{DATA}/AbdomenCTCT')        # Learn2Reg AbdomenCTCT
LIVERDIR = env('MINDSET_LIVERDIR', f'{DATA}/liverDIR/Dataset')         # liverDIR (40 pairs)
DIRQA = env('MINDSET_DIRQA', f'{DATA}/abdominal_dir_qa')               # Abdominal-DIR-QA (30 pairs)
COPD = env('MINDSET_COPD', f'{DATA}/COPDgene')                         # DIR-Lab COPDgene raw .img
NLST = env('MINDSET_NLST', f'{DATA}/NLST')                             # Learn2Reg NLST subset
EMPIRE10 = env('MINDSET_EMPIRE10', f'{DATA}/EMPIRE10')                 # EMPIRE10 scans + lungMasks

# external code / models (used, not modified)
CORRFIELD = env('MINDSET_CORRFIELD', f'{DATA}/corrfield')              # corrField (EMPIRE10 training correspondences)
TS_ORGANS_MODEL = env('MINDSET_TS_ORGANS', f'{HOME}/.totalsegmentator/nnunet/results/'
                      'Dataset291_TotalSegmentator_part1_organs_1559subj/nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres')
ABD_NNUNET_MODEL = env('MINDSET_ABD_NNUNET', f'{DIRQA}/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres')

# derived data and results (produced by preprocessing/*)
WEIGHTS = env('MINDSET_WEIGHTS', f'{REPO}/weights')                    # released models
RESULTS = env('MINDSET_RESULTS', f'{REPO}/derived')
ABD_LANDMARKS = f'{RESULTS}/abd/landmarks'                    # TotalSegmentator landmarks of AbdomenCTCT (caseXX.json)
EXTERNAL = f'{RESULTS}/external'                              # 2 / 1.2 mm caches of the external data sets
ORGAN_MASKS = {                                               # TotalSegmentator organ / liver masks (organ_masks.py)
    'liverdir': env('MINDSET_LIVERDIR_MASKS', f'{RESULTS}/liverdir/masks'),
    'dirqa': f'{RESULTS}/dirqa/masks',
}
NNUNET_PRED = f'{EXTERNAL}/nnunet'                            # AbdomenCTCT nnU-Net labels of the external volumes
CACHES = {
    'liverdir': f'{EXTERNAL}/liverdir_2mm',                   # 2 mm, TotalSegmentator organ labels
    'liverdir_nnunet': f'{EXTERNAL}/liverdir_nnunet_2mm',     # same, AbdomenCTCT nnU-Net labels (organ Dice)
    'dirqa': f'{EXTERNAL}/dirqa_2mm',
    'dirqa_nnunet': f'{EXTERNAL}/dirqa_nnunet_2mm',
    'copd': f'{EXTERNAL}/copd/cache_affineb_1.2mm',           # 1.2 mm, lung-box scaling + MIND affine pre-alignment
    'nlst': f'{EXTERNAL}/nlst/cache_1.2mm',
    'empire10': f'{EXTERNAL}/empire/cache_1.2mm',
}
