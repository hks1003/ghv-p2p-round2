"""Write the Kaggle submission.csv from a folder of <case_id>.nii.gz predictions (spec from the competition Evaluation
page): one row per id in test_case_ids.csv, columns Id,Prediction; Prediction = run-length encoding of the 240x240x155
label volume flattened in C order (numpy .ravel()), as space-separated 'value length' pairs, lengths summing to 8,928,000.
Same array orientation as the input volumes (nibabel dataobj, no reorientation). Includes a decode round-trip check.

  python make_submission_csv.py <pred_dir> <test_case_ids.csv> <submission.csv>
(The organisers' encode_submission.py can be used instead; this script is a checked equivalent.)
"""
import sys, csv, os
import numpy as np, nibabel as nib
from tqdm import tqdm

SHAPE = (240, 240, 155)


def rle(vol):
    f = vol.ravel()                                       # C order
    change = np.flatnonzero(np.diff(f)) + 1
    starts = np.concatenate([[0], change]); ends = np.concatenate([change, [f.size]])
    return " ".join(f"{int(f[s])} {int(e - s)}" for s, e in zip(starts, ends))


def unrle(s):
    t = np.array(s.split(), dtype=np.int64).reshape(-1, 2)
    return np.repeat(t[:, 0], t[:, 1]).astype(np.uint8).reshape(SHAPE)


def main(pred_dir, ids_csv, out_csv):
    ids = [r[0] for r in csv.reader(open(ids_csv))][1:]
    rows = []
    for cid in tqdm(ids, desc="encode"):
        p = os.path.join(pred_dir, f"{cid}.nii.gz")
        if not os.path.exists(p):
            sys.exit(f"MISSING prediction for {cid}")
        v = np.asarray(nib.load(p).dataobj).astype(np.uint8)
        if v.shape != SHAPE or not set(np.unique(v)) <= {0, 1, 2, 3}:
            sys.exit(f"BAD {cid}: shape {v.shape}, labels {np.unique(v)}")
        s = rle(v)
        assert np.array_equal(unrle(s), v), cid           # round trip
        assert sum(int(x) for x in s.split()[1::2]) == 8928000
        rows.append((cid, s))
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["Id", "Prediction"]); w.writerows(rows)
    print(f"wrote {out_csv}: {len(rows)} rows, {os.path.getsize(out_csv)/1e6:.1f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:4])
