"""
p2p_eval.py - metrics and post-processing shared by CV tuning, CV evaluation and the submission predictor.

REGIONS (as scored by the organisers): WT = {1,2,3}, TC = {1,3}, ET = {3}.

Case-level metrics (BraTS convention):
  Dice : 2|A∩B| / (|A|+|B|);   both empty -> 1,   exactly one empty -> 0
  HD95 : 95th percentile of the pooled symmetric surface distances (medpy/BraTS definition), in mm
         (1 mm isotropic voxels);  both empty -> 0,  exactly one empty -> 373.13 (image diagonal, BraTS)

Lesion-wise metrics (BraTS-2023 style, approximating "does the model find every lesion and avoid predicting
tumour where there is none"):
  * GT lesions = 26-connected components of the GT region after a 1-voxel dilation (merges fragments of one
    lesion), each lesion = original GT voxels inside its dilated component; lesions < 50 voxels are not
    counted (EDA: 53% of GT components are < 50 voxels and hold 0.01% of tumour voxels = annotation specks).
  * predicted components = 26-connected components of the prediction.
  * TP lesion: a GT lesion overlapped by >= 1 predicted component; its Dice/HD95 use the union of the
    overlapping predicted components. FN lesion: Dice 0, HD95 374. FP: a predicted component touching no
    (dilated) GT lesion: Dice 0, HD95 374.
  * lesion-wise Dice = sum(TP Dice) / (n_GT + n_FP);  lesion-wise HD95 = mean over the same set.
    Both empty -> Dice 1, HD95 0.

POST-PROCESSING (labels in, labels out; nesting ET ⊂ TC ⊂ WT is preserved by every step):
  0. brain mask: voxels where all four sequences are 0 become background (no tumour outside the brain)
  1. WT components < wt_min voxels       -> background
  2. TC components < tc_min voxels       -> edema (2)   (stay inside WT)
  3. ET components < et_min voxels       -> NCR (1)     (stay inside TC)
  4. total ET < et_total_min voxels      -> all ET becomes NCR (1)  (the ET-absent rule: 20/457 train cases
     have no ET, where a single false-positive voxel costs Dice 0 and HD95 373)
  Thresholds are tuned on cross-validation predictions only (tune_postprocessing in cv_analysis.py).

CPU-only (stated exception to GPU-first): distance transforms on cropped boxes, evaluation not training.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy import ndimage

S26 = np.ones((3, 3, 3), dtype=bool)
HD_EMPTY = 373.13
HD_LESION_MISS = 374.0
MIN_GT_LESION = 50
REGIONS = ("WT", "TC", "ET")


def regions_from_labels(lab):
    return {"WT": lab > 0, "TC": (lab == 1) | (lab == 3), "ET": lab == 3}


# ------------------------------------------------------------------------------------------ metrics
def dice(a, b):
    sa, sb = int(a.sum()), int(b.sum())
    if sa == 0 and sb == 0:
        return 1.0
    if sa == 0 or sb == 0:
        return 0.0
    return 2.0 * int(np.logical_and(a, b).sum()) / (sa + sb)


def _bbox(mask, pad=2):
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, mask.shape)
    return tuple(slice(l, h) for l, h in zip(lo, hi))


def hd95(a, b):
    sa, sb = a.any(), b.any()
    if not sa and not sb:
        return 0.0
    if not sa or not sb:
        return HD_EMPTY
    box = _bbox(a | b)
    a, b = a[box], b[box]
    surf_a = a & ~ndimage.binary_erosion(a, border_value=0)
    surf_b = b & ~ndimage.binary_erosion(b, border_value=0)
    dt_a = ndimage.distance_transform_edt(~surf_a)   # distance to the surface of a
    dt_b = ndimage.distance_transform_edt(~surf_b)
    d = np.concatenate([dt_b[surf_a], dt_a[surf_b]])
    return float(np.percentile(d, 95))


def lesion_wise(gt, pred):
    """Returns dict(lesion_dice, lesion_hd95, n_gt, n_tp, n_fn, n_fp)."""
    gt_lab, n_gt_raw = ndimage.label(ndimage.binary_dilation(gt, S26) if gt.any() else gt, S26)
    gt_lab = gt_lab * gt                                   # keep only original GT voxels
    lesions = [k for k in range(1, n_gt_raw + 1) if (gt_lab == k).sum() >= MIN_GT_LESION]
    pr_lab, n_pr = ndimage.label(pred, S26)
    dil_gt = ndimage.binary_dilation(gt, S26) if gt.any() else gt
    # FP = predicted components touching no (dilated) GT voxel at all
    fp = 0
    if n_pr:
        touched = np.unique(pr_lab[dil_gt & (pr_lab > 0)])
        fp = n_pr - len(touched)
    if not lesions and fp == 0:
        return {"lesion_dice": 1.0, "lesion_hd95": 0.0, "n_gt": 0, "n_tp": 0, "n_fn": 0, "n_fp": 0}
    dices, hds, tp = [], [], 0
    for k in lesions:
        les = gt_lab == k
        ids = np.unique(pr_lab[les & (pr_lab > 0)])
        if len(ids) == 0:
            dices.append(0.0); hds.append(HD_LESION_MISS)
        else:
            p = np.isin(pr_lab, ids)
            dices.append(dice(les, p)); hds.append(hd95(les, p)); tp += 1
    dices += [0.0] * fp
    hds += [HD_LESION_MISS] * fp
    return {"lesion_dice": float(np.sum(dices) / len(dices)), "lesion_hd95": float(np.mean(hds)),
            "n_gt": len(lesions), "n_tp": tp, "n_fn": len(lesions) - tp, "n_fp": fp}


def case_metrics(gt_lab, pred_lab, lesionwise=True, regions=REGIONS):
    # crop to the joint foreground box (+3 voxel margin): identical results, ~10x faster
    fg = (gt_lab > 0) | (pred_lab > 0)
    if fg.any():
        box = _bbox(fg, pad=3)
        gt_lab, pred_lab = gt_lab[box], pred_lab[box]
    g, p = regions_from_labels(gt_lab), regions_from_labels(pred_lab)
    out = {}
    for r in regions:
        out[f"Dice_{r}"] = dice(g[r], p[r])
        out[f"HD95_{r}"] = hd95(g[r], p[r])
        out[f"vol_gt_{r}"] = int(g[r].sum())
        out[f"vol_pred_{r}"] = int(p[r].sum())
        if lesionwise:
            for k, v in lesion_wise(g[r], p[r]).items():
                out[f"{k}_{r}"] = v
    return out


def region_score(df, r):
    """Objective used to tune post-processing for region r (higher is better): mean of case-level and
    lesion-wise Dice minus the mean of case-level and lesion-wise HD95 scaled by the image diagonal."""
    d = 0.5 * (df[f"Dice_{r}"].mean() + df[f"lesion_dice_{r}"].mean())
    h = 0.5 * (df[f"HD95_{r}"].mean() + df[f"lesion_hd95_{r}"].mean()) / HD_EMPTY
    return d - h


# ------------------------------------------------------------------------------------------ post-processing
@dataclass
class PostProc:
    wt_min: int = 0
    tc_min: int = 0
    et_min: int = 0
    et_total_min: int = 0
    use_brain_mask: bool = True

    def to_dict(self):
        return asdict(self)


def _small_components(mask, min_size):
    if min_size <= 0 or not mask.any():
        return np.zeros_like(mask)
    lab, n = ndimage.label(mask, S26)
    sizes = np.bincount(lab.ravel())
    small = np.where(sizes < min_size)[0]
    small = small[small > 0]
    return np.isin(lab, small)


def postprocess(lab, pp: PostProc, brain=None):
    lab = lab.astype(np.uint8, copy=True)
    if pp.use_brain_mask and brain is not None:
        lab[~brain] = 0
    lab[_small_components(lab > 0, pp.wt_min)] = 0
    lab[_small_components((lab == 1) | (lab == 3), pp.tc_min)] = 2
    lab[_small_components(lab == 3, pp.et_min)] = 1
    if pp.et_total_min > 0 and 0 < int((lab == 3).sum()) < pp.et_total_min:
        lab[lab == 3] = 1
    return lab
