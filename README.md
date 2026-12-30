# Team GHV: Round 2 private submission (Shaastra Biogen 2027, Pixels to Prognosis)

This repository holds the model behind our selected Round 2 submission, as the organisers asked before the finals.

The submission was **3D nnU-Net (v2.8.1), trainer `nnUNetTrainer_P2P_E120`, trained once on all 457 Round 2 training cases (fold "all"), with region thresholds of 0.3 and connected-component post-processing.**

| | |
|---|---|
| Kaggle notebook of the selected submission | `notebooks/inference_E120_thr.ipynb` (we ran it as "threshold_notebook", version 2) |
| Public leaderboard | 78.142 |
| Private leaderboard (Kaggle) | 76.651 |
| Full test set (organisers' ranking) | 77.25, 5th |
| Weights | `checkpoint_final.pth`, attached to this repository's **Release** `round2-private-submission` (246 MB, too large for a git file) |
| SHA-256 of the weights | `e3adbddfac505e37ee875e7cf69c524ef2f2c95c9f757af0a93240e09513e435` |

Training used only the Round 2 training data. We used no external data and no external pre-trained weights.

## What is in the repository

```
code/
  nnUNetTrainer_P2P.py      trainer file (the E120 class used here; the other classes are other experiments)
  install_trainer.py        copies the trainer into the installed nnunetv2 package so nnU-Net can find it
  predict.py                inference: folder of cases -> one <case_id>.nii.gz label map per case
  p2p_eval.py               post-processing (and the evaluation code we used for cross-validation)
  thresholds.json           region thresholds used in the submission
  postprocessing_p2p.json   post-processing settings used in the submission
  make_submission_csv.py    label maps -> submission.csv in the competition format
notebooks/
  train_E120_fold_all.ipynb training notebook (Kaggle, T4 GPU)
  inference_E120_thr.ipynb  the notebook that produced the selected submission
model/nnUNetTrainer_P2P_E120__nnUNetPlans__3d_fullres/
  plans.json, dataset.json, dataset_fingerprint.json   nnU-Net configuration of the trained model
  fold_all/                 training log, per-epoch log, progress plot (put checkpoint_final.pth from the Release here)
```

The files in `code/` are byte-identical to the copies embedded in the inference notebook, and to the copies saved in its Kaggle output. The notebooks carry their files base64-encoded, so each notebook runs on its own. The training notebook embeds an earlier copy of `nnUNetTrainer_P2P.py`. Its first 376 lines, which hold everything `nnUNetTrainer_P2P_E120` uses, are identical to the file here. The file here only adds unrelated experiment classes at the end.

## Model

- **Network:** nnU-Net v2 `3d_fullres` PlainConvUNet with 6 resolution levels and 32/64/128/256/320/320 channels.
  - Each level has two 3×3×3 convolutions with instance norm and LeakyReLU.
  - Downsampling uses strided convolutions (the last one is 2×2×1), upsampling uses transposed convolutions, and skip connections are concatenated.
  - About 30.8 million weights. The plans file nnU-Net generated from the training data was used unchanged.
- **Input:** T1, T1c, T2 and FLAIR. Each sequence is z-scored inside the brain mask.
- **Patch and batch:** 128×160×112 voxels at 1 mm, batch size 2.
- **Output:** three sigmoid region maps:
  - whole tumour (labels 1, 2, 3);
  - tumour core (1, 3);
  - enhancing tumour (3).

  They are combined into labels 0–3 in the order WT → TC → ET, so ET ⊂ TC ⊂ WT.
- **Loss:** soft Dice plus binary cross-entropy on the three regions, with deep supervision.
- **Optimiser:** SGD with Nesterov momentum 0.99, initial learning rate 0.01, polynomial decay (exponent 0.9).
- **Training length:** 120 epochs of 250 iterations each, seed 2027, on a single Kaggle T4. This run took 7.9 GPU-hours, about 235 s per epoch. A built-in guard would have stopped it at 8.9 GPU-hours.
- **Extra augmentation (ours):** thick-slice simulation on top of nnU-Net's default augmentation. Each sequence is degraded, at random, to 2–5 mm slices along z and brought back to 1 mm.
  - Probability per sequence: T1 0.15, T1c 0.10, T2 0.20, FLAIR 0.30.
  - See `ThickSliceTransform` in `code/nnUNetTrainer_P2P.py`.

## Inference

1. nnU-Net preprocessing: crop to the brain, then z-score per sequence.
2. Sliding window with 50% overlap and Gaussian weighting, averaged over mirroring on all three axes.
3. Region thresholds of 0.3 for WT, TC and ET (`thresholds.json`). These were chosen by cross-validation on the training set.
4. Post-processing (`postprocessing_p2p.json`, function `postprocess` in `p2p_eval.py`), in this order:
   - voxels outside the brain (all four sequences zero) become background;
   - tumour-core components under 200 voxels become edema;
   - enhancing components under 200 voxels become necrosis;
   - if all enhancing tumour adds up to under 200 voxels, it all becomes necrosis.
5. Each case is written as uint8 labels {0, 1, 2, 3} on the input grid (240×240×155, same affine as the input).

## How to reproduce the submission

On Kaggle, with a T4 GPU and internet on:

1. Put `checkpoint_final.pth` from the Release into `model/nnUNetTrainer_P2P_E120__nnUNetPlans__3d_fullres/fold_all/`, and check its SHA-256 against the table above. Attach that model folder and the competition data to the notebook.
2. Run `notebooks/inference_E120_thr.ipynb`. It takes about 21 minutes for 115 cases.

Anywhere else:

```bash
pip install nnunetv2==2.8.1
python code/install_trainer.py
# checkpoint_final.pth from the Release -> model/nnUNetTrainer_P2P_E120__nnUNetPlans__3d_fullres/fold_all/
python code/predict.py --input <folder of R2-xxxx case folders> --output pred \
       --model model/nnUNetTrainer_P2P_E120__nnUNetPlans__3d_fullres --folds all \
       --thr code/thresholds.json --pp code/postprocessing_p2p.json
```

To retrain the model, run `notebooks/train_E120_fold_all.ipynb` on Kaggle, which takes about 9 hours. Training on a GPU is not bit-for-bit deterministic. Two of our runs with the same recipe differed by about 0.4 points on the Round 2 test set.

## Finals

For the finals we may build on this model or change it. Any change, and the reason for it, will be covered in our presentation. Every model we use is trained only on Round 2 data.
