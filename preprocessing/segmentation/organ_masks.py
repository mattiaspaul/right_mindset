"""Automatic organ labels of the external abdominal CT volumes (liverDIR, Abdominal-DIR-QA):

ts      TotalSegmentator v2 organ model (Dataset291, 1.5 mm) run directly on the GPU: RAS reorientation, torch
        resampling to 1.5 mm, CT normalisation from plans.json, sliding window, argmax, nearest-neighbour labels back
        on the original grid. Writes caseN_imgK_organs.nii.gz (24 organ labels) and caseN_imgK_liver.nii.gz (largest
        component of a smooth liver probability). Used for the label-based pre-alignment, the crop and the organ Dice.
nnunet  AbdomenCTCT nnU-Net (fold 0, trained on Learn2Reg 1-20; the same 13 labels as AbdomenCTCT) on HU copies of
        the volumes: second organ-Dice reference with the training label definition.

Both data sets are stored as HU + 1024. The DIR-QA headers claim RAS but the voxels are stored LAS (liver at low x,
as in the liverDIR copies of these scans); TotalSegmentator reorients by the header, so DIR-QA is segmented with the
x axis of the affine negated (the masks are saved with the original header, on the original voxel grid).

usage: python organ_masks.py ts --dataset liverdir     (-> mindset.paths.ORGAN_MASKS['liverdir'])
       python organ_masks.py ts --dataset dirqa
       python organ_masks.py nnunet                    (-> mindset.paths.NNUNET_PRED/pred_{liverdir,dirqa})
"""
import argparse, glob, json, os, re, sys, time
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from mindset import paths

LIVER = 5
TS_SPACING = 1.5
SOURCES = {'liverdir': (paths.LIVERDIR, 'case*_img*.nii'), 'dirqa': (paths.DIRQA, 'case*_img*.nii.gz')}


def volumes(ds):
    root, pattern = SOURCES[ds]
    return sorted(glob.glob(f'{root}/{pattern}'), key=lambda f: [int(x) for x in re.findall(r'\d+', os.path.basename(f))])


def largest_cc(m):
    lab, n = ndimage.label(m)
    if n <= 1:
        return m
    return lab == (np.argmax(ndimage.sum(m, lab, range(1, n + 1))) + 1)


def back_to_original(arr, can, im):
    ornt = nib.orientations.ornt_transform(nib.io_orientation(can.affine), nib.io_orientation(im.affine))
    out = nib.Nifti1Image(arr, can.affine).as_reoriented(ornt)
    assert np.allclose(out.affine, im.affine, atol=1e-3)
    return np.asarray(out.dataobj)


@torch.no_grad()
def ts_segment(pred, path, norm, dev, flip_x):
    im = nib.load(path)
    if flip_x:
        A = im.affine.copy()
        A[0] *= -1
        im = nib.Nifti1Image(np.asarray(im.dataobj), A, im.header)
    can = nib.as_closest_canonical(im)
    hu = np.asarray(can.dataobj, dtype=np.float32) - 1024
    hu = torch.from_numpy(np.maximum(hu, -1024) if flip_x else hu).to(dev)   # DIR-QA: padding below 0 -> air
    shape = hu.shape
    size = [int(round(n * z / TS_SPACING)) for n, z in zip(shape, can.header.get_zooms()[:3])]
    x = F.interpolate(hu[None, None], size=size, mode='trilinear', align_corners=False)[0]
    x = (x.clamp(norm['percentile_00_5'], norm['percentile_99_5']) - norm['mean']) / max(norm['std'], 1e-8)
    # nnU-Net's NibabelIO transposes RAS volumes to (z, y, x)
    logits = pred.predict_sliding_window_return_logits(x.permute(0, 3, 2, 1).contiguous())
    lab = torch.as_tensor(logits, device=dev).argmax(0).permute(2, 1, 0)
    labels = F.interpolate(lab[None, None].float(), size=shape, mode='nearest')[0, 0].byte().cpu().numpy()
    p_liver = F.interpolate((lab == LIVER)[None, None].float(), size=shape, mode='trilinear', align_corners=False)[0, 0]
    liver = largest_cc((p_liver > 0.5).cpu().numpy()).astype(np.uint8)
    return im, back_to_original(labels, can, im), back_to_original(liver, can, im)


def run_ts(ds, out):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    os.makedirs(out, exist_ok=True)
    dev = torch.device('cuda')
    pred = nnUNetPredictor(tile_step_size=0.5, use_mirroring=False, perform_everything_on_device=True, device=dev,
                           allow_tqdm=False)
    pred.initialize_from_trained_model_folder(paths.TS_ORGANS_MODEL, use_folds=(0,))
    norm = json.load(open(os.path.join(paths.TS_ORGANS_MODEL, 'plans.json')))['foreground_intensity_properties_per_channel']['0']
    for f in volumes(ds):
        n = re.sub(r'\.nii(\.gz)?$', '', os.path.basename(f))
        if os.path.exists(f'{out}/{n}_liver.nii.gz'):
            continue
        t0 = time.time()
        im, labels, liver = ts_segment(pred, f, norm, dev, flip_x=ds == 'dirqa')
        A = nib.load(f).affine                                         # original header
        nib.save(nib.Nifti1Image(labels, A), f'{out}/{n}_organs.nii.gz')
        nib.save(nib.Nifti1Image(liver, A), f'{out}/{n}_liver.nii.gz')
        print(f'{n}: liver {liver.sum() * np.prod(im.header.get_zooms()[:3]) / 1e3:6.0f} ml  ({time.time() - t0:.1f}s)', flush=True)


def run_nnunet(out):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    for ds in SOURCES:                                                 # int16 HU copies as nnU-Net input
        os.makedirs(f'{out}/in_{ds}', exist_ok=True)
        for f in volumes(ds):
            n = re.sub(r'\.nii(\.gz)?$', '', os.path.basename(f))
            dst = f'{out}/in_{ds}/{n}_0000.nii.gz'
            if not os.path.exists(dst):
                im = nib.load(f)
                a = np.asarray(im.dataobj, dtype=np.float32) - 1024
                nib.save(nib.Nifti1Image(np.clip(a, -1024, 3071).astype(np.int16), im.affine), dst)
    p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, device=torch.device('cuda'),
                        verbose=False, allow_tqdm=False)
    p.initialize_from_trained_model_folder(paths.ABD_NNUNET_MODEL, use_folds=(0,), checkpoint_name='checkpoint_final.pth')
    for ds in SOURCES:
        os.makedirs(f'{out}/pred_{ds}', exist_ok=True)
        p.predict_from_files(f'{out}/in_{ds}', f'{out}/pred_{ds}', save_probabilities=False, overwrite=False,
                             num_processes_preprocessing=2, num_processes_segmentation_export=2)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=['ts', 'nnunet'])
    ap.add_argument('--dataset', choices=list(SOURCES), default='liverdir', help='ts: data set to segment')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.model == 'ts':
        run_ts(a.dataset, a.out or paths.ORGAN_MASKS[a.dataset])
    else:
        run_nnunet(a.out or paths.NNUNET_PRED)
