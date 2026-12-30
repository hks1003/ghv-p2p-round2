"""
nnUNetTrainer_P2P - the Pixels-to-Prognosis trainer (nnU-Net v2.8.x).

Installed by install_trainer.py into  nnunetv2/training/nnUNetTrainer/variants/p2p/  (nnU-Net only finds
trainer classes inside its own package). Everything not listed below is stock nnU-Net 3d_fullres:
SGD + Nesterov (momentum 0.99), initial LR 0.01 with poly decay, Dice + BCE loss on the three regions
(region-based training, see prepare_dataset.py), deep supervision, 1/3 tumour-centred patch sampling,
random weights (no pretraining anywhere).

What this trainer adds, and why (each item traces back to the EDA report):
  1. Short schedules (P2P_E*): the final weights must be trained in <= 9 GPU-hours on a Colab T4, so the
     epoch count is fixed from a measured T4 benchmark. 250 iterations per epoch as stock.
  2. Thick-slice simulation per sequence (ThickSliceTransform): 56% of training and 64% of test FLAIRs (and
     26%/33% of T2, 25%/24% of T1, 13%/17% of T1c) are thick axial slices upsampled to 1 mm. The transform
     averages a randomly chosen 2-5 mm slab along z (area interpolation = partial-volume averaging, the
     physics of a thick slice) and interpolates back, independently per sequence, with probability
     P_THICK[c]. Effective blurred share in training then meets or exceeds the test share for every sequence.
  3. Reproducibility: fixed seed (P2P_SEED, default 2027) for python/numpy/torch; per-epoch CSV log with
     timestamps; per-session log (start, end, duration, GPU, host) so split Colab sessions add up to an
     auditable GPU-time total; a config JSON with every hyper-parameter; TensorBoard scalars.
     NOTE: bit-exact reruns are impossible with multi-process augmentation + cuDNN autotuning; the seed makes
     runs statistically reproducible, which is what nnU-Net itself guarantees.
  4. Budget guard (P2P_MAX_GPU_HOURS): stops cleanly (checkpoint saved) when the summed session time reaches
     the limit - a safety net for the 9 h rule, not a schedule (the epoch count is chosen to finish early).
  5. checkpoint_latest.pth every epoch (stock: every 50) so a disconnected Colab session loses <= 1 epoch.
  6. P2P_SKIP_VAL=1 skips nnU-Net's post-training full-volume validation (used for the final 'all' run,
     where it would only re-predict training cases and cost GPU time).
  7. tqdm progress bar over the iterations of each epoch.
"""
import csv, json, os, platform, random, socket, time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from batchgeneratorsv2.transforms.base.basic_transform import ImageOnlyTransform
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.utils.random import RandomTransform
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

# channel index -> probability of simulating a thick-slice acquisition (T1, T1c, T2, FLAIR).
# Observed thick share train/test: T1 25/24 %, T1c 13/17 %, T2 26/33 %, FLAIR 56/64 %.
# Effective share after augmentation = obs + (1-obs)*p: T1 36 %, T1c 22 %, T2 41 %, FLAIR 69 %.
P_THICK = {0: 0.15, 1: 0.10, 2: 0.20, 3: 0.30}
SLICE_MM = (2.0, 5.0)      # simulated slice thickness range (data are 1 mm on disk)
Z_AXIS = 0                 # spatial axis of z in nnU-Net arrays (SimpleITK order z,y,x; transpose_forward checked)


class ThickSliceTransform(ImageOnlyTransform):
    """Average a slab of `thick` mm along z for ONE channel, then interpolate back to 1 mm."""

    def __init__(self, channel: int, slice_mm=SLICE_MM, axis: int = Z_AXIS):
        super().__init__()
        self.channel, self.slice_mm, self.axis = channel, slice_mm, axis

    def get_parameters(self, **data_dict) -> dict:
        # torch RNG, like every stock batchgeneratorsv2 transform (numpy state can be duplicated by fork)
        lo, hi = self.slice_mm
        return {"thick": lo + (hi - lo) * torch.rand(1).item()}

    def _apply_to_image(self, img: torch.Tensor, **params) -> torch.Tensor:
        x = img[self.channel][None, None].float()            # 1,1,Z,Y,X
        size = list(x.shape[2:])
        size[self.axis] = max(1, int(round(size[self.axis] / params["thick"])))
        down = F.interpolate(x, size=size, mode="area")       # mean over each slab (partial-volume effect)
        img[self.channel] = F.interpolate(down, size=x.shape[2:], mode="trilinear", align_corners=False)[0, 0]
        return img


class nnUNetTrainer_P2P(nnUNetTrainer):
    P2P_EPOCHS = 150
    P2P_ITERS = 250
    P2P_VAL_ITERS = 50

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        self.p2p_seed = int(os.environ.get("P2P_SEED", "2027"))
        random.seed(self.p2p_seed); np.random.seed(self.p2p_seed)
        torch.manual_seed(self.p2p_seed); torch.cuda.manual_seed_all(self.p2p_seed)
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = self.P2P_EPOCHS
        self.num_iterations_per_epoch = self.P2P_ITERS
        self.num_val_iterations_per_epoch = self.P2P_VAL_ITERS
        self.save_every = 1
        self.p2p_budget_h = float(os.environ["P2P_MAX_GPU_HOURS"]) if os.environ.get("P2P_MAX_GPU_HOURS") else None
        self.p2p_session_start = None
        self.p2p_session_id = None
        self.p2p_tb = None

    # ------------------------------------------------------------------ augmentation
    @staticmethod
    def get_training_transforms(patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes,
                                do_dummy_2d_data_aug, use_mask_for_norm=None, is_cascaded=False,
                                foreground_labels=None, regions=None, ignore_label=None):
        base = nnUNetTrainer.get_training_transforms(patch_size, rotation_for_DA, deep_supervision_scales,
                                                     mirror_axes, do_dummy_2d_data_aug, use_mask_for_norm,
                                                     is_cascaded, foreground_labels, regions, ignore_label)
        tl = base.transforms
        # insert the per-sequence thick-slice simulation right before mirroring, i.e. after nnU-Net's own
        # intensity / low-resolution augmentations and BEFORE the brain-mask is re-applied (MaskImageTransform)
        idx = next(i for i, t in enumerate(tl) if isinstance(t, MirrorTransform))
        for c in sorted(P_THICK):
            tl.insert(idx, RandomTransform(ThickSliceTransform(c), apply_probability=P_THICK[c]))
            idx += 1
        return base

    def initialize(self):
        super().initialize()
        tf = list(self.plans_manager.transpose_forward)
        assert tf == [0, 1, 2], f"ThickSliceTransform assumes z is array axis 0, but transpose_forward={tf}"

    # ------------------------------------------------------------------ logging helpers
    def _sessions_path(self):
        return os.path.join(self.output_folder, "p2p_sessions.csv")

    def _read_sessions(self):
        p = self._sessions_path()
        if not os.path.isfile(p):
            return []
        with open(p, newline="") as f:
            return list(csv.DictReader(f))

    def _write_session(self, status):
        rows = [r for r in self._read_sessions() if r["session_id"] != str(self.p2p_session_id)]
        now = time.time()
        rows.append({
            "session_id": str(self.p2p_session_id), "host": socket.gethostname(),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "start_iso": datetime.fromtimestamp(self.p2p_session_start).isoformat(timespec="seconds"),
            "end_iso": datetime.fromtimestamp(now).isoformat(timespec="seconds"),
            "duration_h": f"{(now - self.p2p_session_start) / 3600:.4f}",
            "start_epoch": str(self.p2p_session_first_epoch), "epochs_completed_total": str(self.current_epoch),
            "status": status})
        rows.sort(key=lambda r: int(r["session_id"]))
        with open(self._sessions_path(), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[-1].keys())); w.writeheader(); w.writerows(rows)
        return sum(float(r["duration_h"]) for r in rows)

    def _log_dict(self):
        """nnU-Net's per-epoch log dict (v2.8: MetaLogger.local_logger; older: the logger itself)."""
        lg = getattr(self.logger, "local_logger", self.logger)
        return lg.my_fantastic_logging

    def _write_epoch_csv(self):
        """Rebuild the full per-epoch CSV from nnU-Net's logger (survives resumes, idempotent)."""
        L = self._log_dict()
        n = len(L["epoch_end_timestamps"])
        names = ["WT", "TC", "ET"]
        sess = self._read_sessions()
        with open(os.path.join(self.output_folder, "p2p_training_log.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "start_iso", "end_iso", "epoch_time_s", "train_loss", "val_loss",
                        *[f"pseudo_dice_{k}" for k in names], "mean_pseudo_dice", "ema_pseudo_dice", "lr",
                        "session_id"])
            for e in range(n):
                s_id = next((r["session_id"] for r in reversed(sess) if int(r["start_epoch"]) <= e), "")
                d = L["dice_per_class_or_region"][e]
                w.writerow([e, datetime.fromtimestamp(L["epoch_start_timestamps"][e]).isoformat(timespec="seconds"),
                            datetime.fromtimestamp(L["epoch_end_timestamps"][e]).isoformat(timespec="seconds"),
                            f"{L['epoch_end_timestamps'][e] - L['epoch_start_timestamps'][e]:.1f}",
                            f"{L['train_losses'][e]:.5f}", f"{L['val_losses'][e]:.5f}",
                            *[f"{x:.4f}" for x in d], f"{L['mean_fg_dice'][e]:.4f}", f"{L['ema_fg_dice'][e]:.4f}",
                            f"{L['lrs'][e]:.6f}", s_id])

    # ------------------------------------------------------------------ hooks
    def on_train_start(self):
        super().on_train_start()
        self.p2p_session_start = time.time()
        self.p2p_session_first_epoch = self.current_epoch
        prev = self._read_sessions()
        self.p2p_session_id = (max(int(r["session_id"]) for r in prev) + 1) if prev else 1
        self._write_session("running")
        cfg = self.configuration_manager.configuration
        config = {
            "trainer": self.__class__.__name__, "fold": self.fold, "seed": self.p2p_seed,
            "num_epochs": self.num_epochs, "iterations_per_epoch": self.num_iterations_per_epoch,
            "val_iterations_per_epoch": self.num_val_iterations_per_epoch, "initial_lr": self.initial_lr,
            "weight_decay": self.weight_decay, "optimizer": "SGD nesterov momentum 0.99, poly LR (exp 0.9)",
            "loss": "soft Dice + BCE on regions WT/TC/ET, deep supervision",
            "oversample_foreground_percent": self.oversample_foreground_percent,
            "batch_size": self.batch_size, "patch_size": list(cfg["patch_size"]),
            "regions_class_order": self.label_manager.regions_class_order,
            "thick_slice_aug": {"p_per_channel(T1,T1c,T2,FLAIR)": P_THICK, "slice_mm": SLICE_MM},
            "torch_compile": self._do_i_compile(), "budget_hours": self.p2p_budget_h,
            "torch": torch.__version__, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "n_proc_DA": os.environ.get("nnUNet_n_proc_DA", "default"),
            "pretrained_weights": None, "external_data": None,
        }
        with open(os.path.join(self.output_folder, f"p2p_config_session{self.p2p_session_id}.json"), "w") as f:
            json.dump(config, f, indent=2, default=str)
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.p2p_tb = SummaryWriter(os.path.join(self.output_folder, "tensorboard"))
        except Exception as e:  # tensorboard missing should never kill a training run
            self.print_to_log_file(f"TensorBoard disabled: {e}")
        self.print_to_log_file(f"P2P session {self.p2p_session_id} starts at epoch {self.current_epoch}, "
                               f"seed {self.p2p_seed}, budget {self.p2p_budget_h} h")

    def on_epoch_end(self):
        super().on_epoch_end()                     # logs, checkpoints, current_epoch += 1
        e = self.current_epoch - 1
        total_h = self._write_session("running")
        self._write_epoch_csv()
        if self.p2p_tb is not None:
            L = self._log_dict()
            self.p2p_tb.add_scalar("loss/train", L["train_losses"][e], e)
            self.p2p_tb.add_scalar("loss/val", L["val_losses"][e], e)
            for k, v in zip(["WT", "TC", "ET"], L["dice_per_class_or_region"][e]):
                self.p2p_tb.add_scalar(f"pseudo_dice/{k}", v, e)
            self.p2p_tb.add_scalar("pseudo_dice/ema_mean", L["ema_fg_dice"][e], e)
            self.p2p_tb.add_scalar("lr", L["lrs"][e], e)
            self.p2p_tb.add_scalar("time/epoch_s", L["epoch_end_timestamps"][e] - L["epoch_start_timestamps"][e], e)
            self.p2p_tb.add_scalar("time/total_session_hours", total_h, e)
            self.p2p_tb.flush()
        self.print_to_log_file(f"P2P GPU time so far (all sessions): {total_h:.3f} h")
        if self.p2p_budget_h is not None and total_h >= self.p2p_budget_h and self.current_epoch < self.num_epochs:
            self.print_to_log_file(f"P2P BUDGET STOP: {total_h:.3f} h >= {self.p2p_budget_h} h at epoch {e}")
            self._write_session("budget_stop")
            raise SystemExit(0)                    # checkpoint_latest.pth already written this epoch

    def on_train_end(self):
        super().on_train_end()
        if self.p2p_session_start is not None:
            total_h = self._write_session("finished")
            self.print_to_log_file(f"P2P training finished; total GPU time {total_h:.3f} h")
        if self.p2p_tb is not None:
            self.p2p_tb.close()

    def perform_actual_validation(self, save_probabilities: bool = False):
        if os.environ.get("P2P_SKIP_VAL", "0") == "1":
            self.print_to_log_file("P2P_SKIP_VAL=1: skipping full-volume validation")
            return
        super().perform_actual_validation(save_probabilities)

    def run_training(self):
        """Stock nnU-Net loop with a tqdm bar per epoch (rule: progress bars everywhere)."""
        self.on_train_start()
        for epoch in range(self.current_epoch, self.num_epochs):
            self.on_epoch_start()
            self.on_train_epoch_start()
            train_outputs = []
            for _ in tqdm(range(self.num_iterations_per_epoch), desc=f"epoch {epoch}/{self.num_epochs}",
                          mininterval=float(os.environ.get("P2P_TQDM_INTERVAL", "10")), leave=False):
                train_outputs.append(self.train_step(next(self.dataloader_train)))
            self.on_train_epoch_end(train_outputs)
            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = [self.validation_step(next(self.dataloader_val))
                               for _ in range(self.num_val_iterations_per_epoch)]
                self.on_validation_epoch_end(val_outputs)
            self.on_epoch_end()
        self.on_train_end()


# ---- fixed schedules (the final one is chosen from the measured Colab-T4 epoch time) ----
# Named classes (not an env var) so a resumed run can never silently change its LR schedule.
class nnUNetTrainer_P2P_E60(nnUNetTrainer_P2P):
    P2P_EPOCHS = 60


class nnUNetTrainer_P2P_E70(nnUNetTrainer_P2P):
    P2P_EPOCHS = 70


class nnUNetTrainer_P2P_E80(nnUNetTrainer_P2P):
    P2P_EPOCHS = 80


class nnUNetTrainer_P2P_E90(nnUNetTrainer_P2P):
    P2P_EPOCHS = 90


class nnUNetTrainer_P2P_E100(nnUNetTrainer_P2P):
    P2P_EPOCHS = 100


class nnUNetTrainer_P2P_E110(nnUNetTrainer_P2P):
    P2P_EPOCHS = 110


class nnUNetTrainer_P2P_E120(nnUNetTrainer_P2P):
    P2P_EPOCHS = 120


class nnUNetTrainer_P2P_E150(nnUNetTrainer_P2P):
    P2P_EPOCHS = 150


class nnUNetTrainer_P2P_E200(nnUNetTrainer_P2P):
    P2P_EPOCHS = 200


class nnUNetTrainer_P2P_Bench(nnUNetTrainer_P2P):
    """Timing benchmark: 4 full-length epochs (250 iterations each); validation skipped."""
    P2P_EPOCHS = 4


class nnUNetTrainer_P2P_Smoke(nnUNetTrainer_P2P):
    """Smoke test: 2 epochs x 5 iterations, 2 val iterations - exercises every code path quickly."""
    P2P_EPOCHS = 2
    P2P_ITERS = 5
    P2P_VAL_ITERS = 2


# ---- ResEnc M experiment (plans nnUNetResEncUNetMPlans, run with -p nnUNetResEncUNetMPlans) ----
# Identical training recipe (augmentation, seed, logging); separate class names only so that output folders and logs
# never collide with the PlainConvUNet runs. Epoch count is chosen from the measured T4 projection (PROTOCOL.md).
class nnUNetTrainer_P2P_M_Bench(nnUNetTrainer_P2P):
    """Timing benchmark for ResEnc M: 4 full-length epochs; validation skipped."""
    P2P_EPOCHS = 4


class nnUNetTrainer_P2P_M_Smoke(nnUNetTrainer_P2P_Smoke):
    pass


for _e in (30, 35, 40, 45, 50, 55, 60, 70):
    globals()[f"nnUNetTrainer_P2P_M_E{_e}"] = type(f"nnUNetTrainer_P2P_M_E{_e}", (nnUNetTrainer_P2P,), {"P2P_EPOCHS": _e})
del _e


# ---- Weight averaging (SWA-style tail averaging; Zhao et al. MICCAI 2022 used weight averaging with nnU-Net) ----
# Same recipe, schedule and T4 cost as nnUNetTrainer_P2P_E70. After every epoch in the last P2P_AVG_FRAC of training the
# network weights are added to a running mean; at the end the mean replaces the weights BEFORE checkpoint_final.pth is
# written and before validation, so validation/inference use the averaged model. The last raw (non-averaged) weights are
# also kept as checkpoint_final_raw.pth for a within-run A/B. Normalisation is InstanceNorm (no running statistics), so no
# BN re-estimation pass is needed. The running mean is persisted (swa_state.pt) so a resumed session continues it.
class nnUNetTrainer_P2P_SWA(nnUNetTrainer_P2P):
    P2P_AVG_FRAC = 0.25

    def _net(self):
        n = self.network.module if hasattr(self.network, "module") else self.network
        return n._orig_mod if hasattr(n, "_orig_mod") else n

    def _swa_path(self):
        return os.path.join(self.output_folder, "swa_state.pt")

    def on_epoch_end(self):
        super().on_epoch_end()                                  # current_epoch is now (finished epoch + 1)
        start = self.num_epochs - max(1, int(round(self.P2P_AVG_FRAC * self.num_epochs)))
        if self.current_epoch <= start:
            return
        sd = {k: v.detach().float().cpu() for k, v in self._net().state_dict().items() if v.is_floating_point()}
        st = torch.load(self._swa_path()) if os.path.isfile(self._swa_path()) else {"n": 0, "epochs": [], "mean": None}
        if self.current_epoch - 1 in st["epochs"]:
            return                                              # already counted (resume after a crash)
        n = st["n"]
        st["mean"] = sd if st["mean"] is None else {k: st["mean"][k] + (sd[k] - st["mean"][k]) / (n + 1) for k in sd}
        st["n"] = n + 1; st["epochs"].append(self.current_epoch - 1)
        torch.save(st, self._swa_path())
        self.print_to_log_file(f"P2P SWA: added epoch {self.current_epoch - 1} (n={st['n']})")

    def on_train_end(self):
        if os.path.isfile(self._swa_path()):
            self.current_epoch -= 1
            self.save_checkpoint(os.path.join(self.output_folder, "checkpoint_final_raw.pth"))
            self.current_epoch += 1
            st = torch.load(self._swa_path()); net = self._net(); cur = net.state_dict()
            net.load_state_dict({k: (st["mean"][k].to(v.dtype).to(v.device) if k in st["mean"] else v)
                                 for k, v in cur.items()})
            self.print_to_log_file(f"P2P SWA: final weights = mean of {st['n']} epochs {st['epochs'][0]}-{st['epochs'][-1]}")
        super().on_train_end()                                  # writes checkpoint_final.pth with the averaged weights


class nnUNetTrainer_P2P_SWA_E70(nnUNetTrainer_P2P_SWA):
    P2P_EPOCHS = 70


class nnUNetTrainer_P2P_SWA_Smoke(nnUNetTrainer_P2P_SWA):
    """2-epoch smoke test: averaging covers the last epoch."""
    P2P_EPOCHS = 2
    P2P_ITERS = 5
    P2P_VAL_ITERS = 2


# ---- Blob loss (Kofler et al., "blob loss: instance imbalance aware loss functions for semantic segmentation", IPMI 2023)
# Motivation (runs/lesion_miss, CV of E70): 2.83 of the 15 lost points are lesion sensitivity, all from small GT WT
# components (220 misses <=10 vox); global Dice+BCE is dominated by the big lesion. Blob loss adds, per GT connected
# component (26-conn, same as the Kaggle lesion definition), a soft Dice computed on that component with all OTHER
# components masked out, so every lesion - big or 1 voxel - gets equal weight. Applied to the full-resolution output only
# (deep-supervision terms unchanged), on the WT and ET region channels. Total = base + P2P_BLOB_W * mean(instance losses).
# Same data, augmentation, schedule, seed and budget as nnUNetTrainer_P2P_E120; only the loss differs.
from scipy import ndimage as _ndi

_S26 = np.ones((3, 3, 3), bool)


class _BlobLossWrapper(torch.nn.Module):
    def __init__(self, base, weight, channels, max_inst):
        super().__init__()
        self.base, self.w, self.ch, self.max_inst = base, weight, channels, max_inst

    def blob(self, out, tgt):
        """out: logits (B,C,X,Y,Z); tgt: binary regions (B,C,X,Y,Z). -> mean over instances of (1 - masked soft Dice)."""
        prob = torch.sigmoid(out.float())
        t_np = (tgt > 0.5).cpu().numpy()
        losses = []
        for b in range(out.shape[0]):
            for c in self.ch:
                lab, n = _ndi.label(t_np[b, c], _S26)
                if n == 0:
                    continue
                ids = np.arange(1, n + 1)
                if n > self.max_inst:                                    # cap per sample/channel (speed); random subset
                    ids = np.random.choice(ids, self.max_inst, replace=False)
                lab_t = torch.from_numpy(lab).to(out.device)
                p = prob[b, c]
                for i in ids:
                    inst = (lab_t == i)
                    keep = inst | (lab_t == 0)                           # mask out the other instances
                    pi = p * keep
                    inter = (pi * inst).sum()
                    dice = (2 * inter + 1e-5) / (pi.sum() + inst.sum() + 1e-5)
                    losses.append(1 - dice)
        return torch.stack(losses).mean() if losses else out.sum() * 0.0

    def forward(self, outputs, targets):
        l = self.base(outputs, targets)
        o0 = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        t0 = targets[0] if isinstance(targets, (list, tuple)) else targets
        return l + self.w * self.blob(o0, t0)


class nnUNetTrainer_P2P_Blob(nnUNetTrainer_P2P):
    P2P_BLOB_W = 1.0           # Kofler et al. use main:blob = 2:1; base Dice+BCE ~ 2 terms, so blob weight 1
    P2P_BLOB_CH = (0, 2)       # region channels: 0 = WT (lesion sensitivity / FP use WT), 2 = ET (smallest region)
    P2P_BLOB_MAX = 30

    def _build_loss(self):
        base = super()._build_loss()
        return _BlobLossWrapper(base, self.P2P_BLOB_W, self.P2P_BLOB_CH, self.P2P_BLOB_MAX)

    def on_train_start(self):
        super().on_train_start()
        self.print_to_log_file(f"P2P blob loss: weight {self.P2P_BLOB_W}, channels {self.P2P_BLOB_CH}, "
                               f"max {self.P2P_BLOB_MAX} instances/sample/channel, full-res output only")


class nnUNetTrainer_P2P_Blob_E120(nnUNetTrainer_P2P_Blob):
    P2P_EPOCHS = 120


class nnUNetTrainer_P2P_Blob_Smoke(nnUNetTrainer_P2P_Blob):
    P2P_EPOCHS = 2
    P2P_ITERS = 5
    P2P_VAL_ITERS = 2
