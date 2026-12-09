"""Train a YOLO detector on the collected dataset (CPU).

Usage: python training/train.py [epochs] [--from weights.pt] [--name run_name] [--subset N] [--data yaml] [--device 0]
       GPU (AMD RX 9060 XT): .venv-gpu/Scripts/python.exe training/train.py ... --device 0
       (default 40 epochs, fresh model; --subset N: new-map frames + N random old ones)
Best weights end up in runs/detect/runs/maple/weights/best.pt
"""
import sys as _sys, pathlib as _pl  # (bot/ and training/ modules)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("bot", "training")]
import os
import sys

from pathlib import Path

from ultralytics import YOLO


# screenshots from maps whose platforms aren't labelled (yet) but whose monsters are: kept in
# training anyway - new monsters matter more than the platform class on those maps
MONSTER_ONLY_PREFIXES = ("perion", "synth", "ellinia")


def complete_frames_yaml(subset=None):
    """Platforms can only be auto-labelled on maps the bot has learned (and while standing).
    A frame without platform labels still shows platforms, and training on it would teach the
    model they're background - so once platforms are labelled anywhere, train only on frames
    that have them (--all trains on everything)."""
    root = Path(__file__).resolve().parents[1] / "dataset"
    lists = {}
    for split in ("train", "val"):
        keep = []
        for img in sorted((root / "images" / split).glob("*.png")):
            lab = root / "labels" / split / (img.stem + ".txt")
            if not lab.exists():
                continue
            new_map = img.stem.startswith(MONSTER_ONLY_PREFIXES)
            if new_map or any(l.split()[:1] == ["6"] for l in lab.read_text().splitlines()):
                keep.append((new_map, img.resolve().as_posix()))
        if subset:
            # quick round: every new-map frame plus a random sample of the old ones (so the
            # old classes aren't forgotten), ~3x faster per epoch
            import random
            random.seed(0)
            old = [k for k in keep if not k[0]]
            n = subset if split == "train" else max(1, subset // 5)
            keep = [k for k in keep if k[0]] + random.sample(old, min(n, len(old)))
        lists[split] = [k[1] for k in keep]
    if not lists["train"] or not lists["val"]:
        return None
    for split, keep in lists.items():
        (root / f"{split}_complete.txt").write_text("\n".join(keep) + "\n")
    names = (root / "maple.yaml").read_text().split("names:", 1)[1]
    out = root / "maple_complete.yaml"
    out.write_text(f"path: {root.as_posix()}\ntrain: train_complete.txt\nval: val_complete.txt\nnames:{names}")
    print(f"training on {len(lists['train'])} + {len(lists['val'])} fully labelled frames")
    return str(out)


def amd_batch_norm_fix():
    """AMD's ROCm PyTorch on Windows: MIOpen's batch-norm kernel fails to compile at runtime
    ('type_traits' file not found -> miopenStatusUnknownError). Run batch norm with MIOpen off
    (PyTorch's own GPU kernel); convolutions keep using MIOpen."""
    import torch
    if not getattr(torch.version, "hip", None):
        return
    import torch.nn.functional as F
    import torch.nn.modules.batchnorm as bnmod
    orig = F.batch_norm

    def batch_norm(*a, **k):
        with torch.backends.cudnn.flags(enabled=False):
            return orig(*a, **k)
    F.batch_norm = bnmod.F.batch_norm = batch_norm


if __name__ == "__main__":
    args = sys.argv[1:]
    opt = {args[i]: args[i + 1] for i in range(len(args) - 1) if args[i].startswith("--")}
    pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or not args[i - 1].startswith("--"))]
    epochs = int(pos[0]) if pos else 40
    if opt.get("--device", "cpu") != "cpu":
        amd_batch_norm_fix()
    # start from our previous model (keeps what it learned) or the small pretrained YOLO model
    model = YOLO(opt.get("--from", "yolo11n.pt"))
    data = "dataset/maple.yaml"
    if "--data" in opt:
        data = opt["--data"]          # a ready dataset yaml (dataset9/maple9.yaml: build_dataset9.py)
    elif "--all" not in sys.argv:
        data = complete_frames_yaml(int(opt["--subset"]) if "--subset" in opt else None) or data
    model.train(
        data=data,
        imgsz=960,            # snails are only ~43 px wide; keep resolution up
        epochs=epochs,
        batch=16,
        device=opt.get("--device", "cpu"),   # "0" = GPU (AMD needs .venv-gpu's ROCm PyTorch)
        workers=min(8, os.cpu_count() or 4),
        project="runs",
        name=opt.get("--name", "maple"),
        exist_ok=True,
        patience=15,
        plots=True,
    )
