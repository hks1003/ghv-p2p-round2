"""
predict.py - SUBMISSION INFERENCE: folder of cases (competition layout) -> one <case_id>.nii.gz per case.

    python predict.py --input  <dir with R2-xxxx/R2-xxxx_{t1n,t1c,t2w,t2f}.nii.gz>
                      --output <dir>
                      --model  <trainer output dir, e.g. .../nnUNetTrainer_P2P_E150__nnUNetPlans__3d_fullres>
                      [--folds all] [--checkpoint checkpoint_final.pth] [--pp postprocessing_p2p.json]
                      [--no-mirror] [--step 0.5] [--zip TeamName_predictions.zip]

Pipeline per case (nothing learned outside the network):
  1. nnU-Net preprocessing: crop to the brain, per-sequence z-score inside the brain mask (deterministic).
  2. sliding-window prediction (128x160x112 patches, 50% overlap, Gaussian weighting), with mirror test-time
     augmentation over the axes used in training unless --no-mirror; sigmoid region maps WT/TC/ET are
     converted to labels in the order WT->TC->ET (2, 1, 3), so ET ⊂ TC ⊂ WT by construction.
  3. post-processing tuned on cross-validation (p2p_eval.postprocess): brain mask, small-island removal,
     ET-absent rule.
  4. written as uint8 labels {0,1,2,3}, same 240x240x155 grid, affine and header as the input T1.
Timing (total and per stage) goes to <output>/inference_timing.json and the log file.
"""
import argparse, json, logging, os, sys, time, zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2p_eval import PostProc, postprocess

MODS = ["t1n", "t1c", "t2w", "t2f"]       # channel order 0..3 used in training (T1, T1c, T2, FLAIR)


def _to_label(p8, t):
    """p8: uint8 (3, ...) = round(255 * sigmoid) for WT, TC, ET -> label map (same rule as tune_thresholds.to_label)."""
    lab = np.zeros(p8.shape[1:], np.uint8)
    lab[p8[0] > 255 * t[0]] = 2
    lab[p8[1] > 255 * t[1]] = 1
    lab[p8[2] > 255 * t[2]] = 3
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--folds", nargs="+", default=["all"])
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--pp", default=None, help="postprocessing_p2p.json (default: <model>/postprocessing_p2p.json)")
    ap.add_argument("--no-mirror", action="store_true"); ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--zip", default=None); ap.add_argument("--nproc", type=int, default=2)
    ap.add_argument("--thr", default=None, help="JSON with per-region sigmoid thresholds t_wt/t_tc/t_et (CV-tuned by "
                    "tune_thresholds.py); default = nnU-Net's 0.5 for every region")
    a = ap.parse_args()
    inp, out, model = Path(a.input), Path(a.output), Path(a.model)
    out.mkdir(parents=True, exist_ok=True)
    raw_dir = out / "_nnunet_raw_output"; raw_dir.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "inference.log"), logging.StreamHandler(sys.stdout)])
    log = logging.getLogger()
    t0 = time.time()

    cases = sorted(p for p in inp.iterdir() if p.is_dir())
    lists, outs = [], []
    for c in cases:
        files = [c / f"{c.name}_{m}.nii.gz" for m in MODS]
        missing = [str(f) for f in files if not f.exists()]
        assert not missing, f"missing inputs: {missing}"
        lists.append([str(f) for f in files]); outs.append(str(raw_dir / c.name))
    log.info(f"{len(cases)} cases from {inp}")

    pp_path = Path(a.pp) if a.pp else model / "postprocessing_p2p.json"
    pp = PostProc(**json.loads(pp_path.read_text())) if pp_path.exists() else PostProc()
    thr = None
    if a.thr:
        tj = json.loads(Path(a.thr).read_text()); thr = (float(tj["t_wt"]), float(tj["t_tc"]), float(tj["t_et"]))
        log.info(f"region thresholds WT/TC/ET: {thr} (from {a.thr})")
    log.info(f"post-processing: {pp.to_dict()} ({'from ' + str(pp_path) if pp_path.exists() else 'DEFAULT: brain mask only'})")

    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"device: {torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU'}; mirror TTA: {not a.no_mirror}")
    folds = tuple(f if f == "all" else int(f) for f in a.folds)
    predictor = nnUNetPredictor(tile_step_size=a.step, use_gaussian=True, use_mirroring=not a.no_mirror,
                                perform_everything_on_device=device.type == "cuda", device=device, allow_tqdm=True)
    predictor.initialize_from_trained_model_folder(str(model), use_folds=folds, checkpoint_name=a.checkpoint)
    t1 = time.time()
    predictor.predict_from_files(lists, outs, save_probabilities=thr is not None, overwrite=True,
                                 num_processes_preprocessing=a.nproc, num_processes_segmentation_export=a.nproc)
    t2 = time.time()

    # post-process and write in the input's exact geometry
    for c in tqdm(cases, desc="post-process + write"):
        ref = nib.load(str(c / f"{c.name}_t1n.nii.gz"))
        lab = np.asarray(nib.load(str(raw_dir / f"{c.name}.nii.gz")).dataobj).astype(np.uint8)
        brain = np.zeros(ref.shape, bool)
        for m in MODS:
            brain |= np.asarray(nib.load(str(c / f"{c.name}_{m}.nii.gz")).dataobj) != 0
        assert lab.shape == ref.shape, f"{c.name}: prediction {lab.shape} vs input {ref.shape}"
        if thr is not None:   # rebuild the label map from the sigmoid probabilities with the CV-tuned thresholds
            pr = np.load(str(raw_dir / f"{c.name}.npz"))["probabilities"].astype(np.float32)
            if pr.shape[1:] != lab.shape:
                pr = pr.transpose(0, 3, 2, 1)                          # npz (z,y,x) -> NIfTI (x,y,z)
            p8 = np.round(pr * 255).astype(np.uint8)
            agree = float((_to_label(p8, (0.5, 0.5, 0.5)) == lab).mean())
            assert agree >= 0.999, f"{c.name}: probability/label mismatch ({agree:.5f}) - axis order wrong"
            lab = _to_label(p8, thr)
        lab = postprocess(lab, pp, brain)
        assert set(np.unique(lab).tolist()) <= {0, 1, 2, 3}
        hdr = ref.header.copy(); hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(lab, ref.affine, hdr), str(out / f"{c.name}.nii.gz"))
    t3 = time.time()

    timing = {"n_cases": len(cases), "load_model_s": t1 - t0, "network_s": t2 - t1, "postprocess_write_s": t3 - t2,
              "total_s": t3 - t0, "per_case_s": (t3 - t0) / max(1, len(cases)), "mirror_tta": not a.no_mirror,
              "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu", "folds": list(map(str, folds)),
              "checkpoint": a.checkpoint, "postprocessing": pp.to_dict(), "thresholds": thr}
    (out / "inference_timing.json").write_text(json.dumps(timing, indent=2))
    log.info(f"done: {len(cases)} cases in {timing['total_s'] / 60:.1f} min ({timing['per_case_s']:.1f} s/case)")
    if a.zip:
        with zipfile.ZipFile(a.zip, "w", zipfile.ZIP_DEFLATED) as z:
            for c in cases:
                z.write(out / f"{c.name}.nii.gz", f"{c.name}.nii.gz")
        log.info(f"zipped {len(cases)} predictions -> {a.zip}")


if __name__ == "__main__":
    main()
