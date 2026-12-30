"""
install_trainer.py - copy nnUNetTrainer_P2P.py into the installed nnunetv2 package (nnU-Net discovers trainer
classes only inside nnunetv2.training.nnUNetTrainer). Idempotent; prints where it went and verifies import.
Usage: python install_trainer.py
"""
import importlib, shutil
from pathlib import Path

import nnunetv2

src = Path(__file__).with_name("nnUNetTrainer_P2P.py")
dst_dir = Path(nnunetv2.__file__).parent / "training" / "nnUNetTrainer" / "variants" / "p2p"
dst_dir.mkdir(parents=True, exist_ok=True)
(dst_dir / "__init__.py").touch()
shutil.copy2(src, dst_dir / src.name)
m = importlib.import_module("nnunetv2.training.nnUNetTrainer.variants.p2p.nnUNetTrainer_P2P")
names = [n for n in dir(m) if n.startswith("nnUNetTrainer_P2P")]
print(f"installed {src.name} -> {dst_dir}\n  trainers: {', '.join(names)}")
