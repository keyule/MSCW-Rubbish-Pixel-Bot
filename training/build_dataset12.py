"""Build dataset12: maple12 -> maple13, teaching the detector a foggy map (Excavation Site I).

    python training/build_dataset12.py [frames folder] [synthetic per frame] [--pseudo weights.pt]
    (defaults dataset_raw/excavation, 2)

Frames you labelled in the Learn tab (dataset/labels/*/review_exc_*) are used as they are (their
split kept: your val frames are the honest test). The rest get labels from --pseudo (a model
already trained on yours) or are left out. Pasted monsters only go onto your frames: theirs
are the only labels known to be complete.

maple12 lost the ghost stumps and wooden masks there: fog drifts over the lower half of the
screen, and it named ghost stumps "stump" / "dark stump" when it saw them at all.

- Real frames from the map (grab_frames.py while the bot roams). 20% are held out (val) and
  never trained on. Labels come from maple12 at a low threshold, with this map's look-alikes
  renamed (any stump -> ghost_stump, any mask -> wooden_mask); other monster names there are
  misreadings and dropped. Player and item boxes are kept from confident detections.
- Synthetic frames: the train frames again with the game's own sprites (templates/wz_sprites:
  ghost_stump, wooden_mask) pasted standing on the ground, flipped at random, and often with fog
  laid over them - a soft bright haze over the lower part, the way the map's fog drifts.
  Every pasted monster gets an exact box.
- Plus a sample of dataset11 (old maps, items, the character) so nothing is forgotten.
Writes dataset12/{images,labels}/{train,val}, dataset12/{train,val}.txt, dataset12/maple12.yaml
and logs/dataset12_review.png (a sheet of real-frame labels to check by eye).
"""
import sys as _sys, pathlib as _pl  # (bot/ and training/ modules)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("bot", "training")]
import glob
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_dataset10 import names
from tools_synth import overlaps, paste

PREV = ROOT / "dataset11"
DST = ROOT / "dataset12"
SPR = ROOT / "templates" / "wz_sprites"
MODEL = ROOT / "runs/detect/runs/maple12/weights/best.pt"
MAP_MOBS = ("ghost_stump", "wooden_mask")
OLD_TRAIN, OLD_VAL = 1400, 150
PSEUDO_CONF = 0.25


def map_name(n):
    """This map's kind for a detected name, or None (a misreading)."""
    if n.endswith("stump"):
        return "ghost_stump"
    if n.endswith("mask"):
        return "wooden_mask"
    return None


def sprites(kind):
    out = []
    for f in sorted(glob.glob(str(SPR / kind / "*.png"))):
        im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        if im is None or im.shape[2] != 4 or min(im.shape[:2]) < 20:
            continue
        rgba = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)
        ys, xs = np.nonzero(rgba[..., 3] > 20)
        out.append(rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    return out


def fog(img, box, rng):
    """A soft bright haze over the lower part of box (the map's drifting fog)."""
    x0, y0, x1, y1 = box
    H, W = img.shape[:2]
    pad = 30
    fx0, fx1 = max(0, x0 - pad), min(W, x1 + pad)
    top = int(y0 + (y1 - y0) * rng.uniform(0.0, 0.6))
    fy0, fy1 = max(0, top), min(H, y1 + pad)
    if fy1 - fy0 < 4 or fx1 - fx0 < 4:
        return
    h, w = fy1 - fy0, fx1 - fx0
    a = np.clip(np.linspace(0, 1, h)[:, None] * 1.6, 0, 1) * rng.uniform(0.35, 0.8)
    noise = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 9)
    noise = (noise - noise.min()) / (np.ptp(noise) + 1e-6)
    a = (a * (0.6 + 0.4 * noise))[..., None]
    side = np.minimum(np.arange(w), np.arange(w)[::-1]) / max(1, pad)
    a = a * np.clip(side, 0, 1)[None, :, None]
    white = np.array([238, 240, 245], np.float32)
    roi = img[fy0:fy1, fx0:fx1].astype(np.float32)
    img[fy0:fy1, fx0:fx1] = (roi * (1 - a) + white * a).astype(np.uint8)


def write(split, stem, img_rgb, labels, cls):
    ip = DST / "images" / split / f"{stem}.png"
    lp = DST / "labels" / split / f"{stem}.txt"
    cv2.imwrite(str(ip), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    H, W = img_rgb.shape[:2]
    with open(lp, "w") as f:
        for n, (x0, y0, x1, y1) in labels:
            f.write(f"{cls.index(n)} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                    f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")
    return ip


def reviewed(stem):
    """(split, [(name, box)]) for a frame labelled in the Learn tab, or None. This map's
    look-alikes are renamed (only ghost stumps live here)."""
    yaml = ROOT / "dataset" / "maple.yaml"
    cls = {}
    for line in yaml.read_text().split("names:", 1)[1].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            cls[int(k.strip())] = v.strip()
    for split in ("train", "val"):
        lp = ROOT / "dataset" / "labels" / split / f"review_exc_{stem}.txt"
        ip = ROOT / "dataset" / "images" / split / f"review_exc_{stem}.png"
        if not lp.exists():
            continue
        H, W = cv2.imread(str(ip)).shape[:2] if ip.exists() else (807, 1382)
        out = []
        for line in open(lp):
            if not line.strip():
                continue
            c, x, y, w, h = line.split()
            n = cls[int(c)]
            n = map_name(n) or n if n not in ("player", "item") else n
            x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
            out.append((n, (int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2))))
        return split, out
    return None


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = dict(zip(sys.argv[1::1], sys.argv[2::1]))
    src = Path(args[0]) if args else ROOT / "dataset_raw" / "excavation"
    per = int(args[1]) if len(args) > 1 else 2
    pseudo = opt.get("--pseudo")
    if pseudo and pseudo in args:
        args.remove(pseudo)
    rng = np.random.default_rng(7)
    random.seed(7)
    cls = names(PREV / "maple11.yaml")
    if DST.exists():
        shutil.rmtree(DST)
    for s in ("train", "val"):
        (DST / "images" / s).mkdir(parents=True)
        (DST / "labels" / s).mkdir(parents=True)

    from ultralytics import YOLO
    base = YOLO(str(MODEL))                       # (only for the character's box)
    model = YOLO(pseudo) if pseudo else None
    frames = sorted(glob.glob(str(src / "*.png")))
    random.shuffle(frames)
    n_val = 0
    spr = {k: sprites(k) for k in MAP_MOBS}
    print(f"{len(frames)} frames ({n_val} held out); sprites: "
          + ", ".join(f"{k} {len(v)}" for k, v in spr.items()))
    lists = {"train": [], "val": []}
    review = []
    counts = {"pseudo": 0, "synth": 0}
    counts["mine"] = 0
    for i, f in enumerate(frames):
        bgr = cv2.imread(f)
        img = bgr[..., ::-1].copy()
        rv = reviewed(Path(f).stem)
        mine = rv is not None
        if mine:
            split, labels = rv
            counts["mine"] += 1
        elif model is None:
            continue
        else:
            split = "train"
            r = model.predict(bgr, imgsz=960, conf=PSEUDO_CONF, verbose=False)[0]
            labels = []
            for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                n = r.names[int(c)]
                box = tuple(int(v) for v in b)
                if n in ("player", "item"):
                    if s >= 0.5:
                        labels.append((n, box))
                    continue
                m = map_name(n)
                if m:
                    labels.append((m, box))
                    counts["pseudo"] += 1
        # characters nobody boxed (yours, other players'): from the old model, which knows them
        rb = base.predict(bgr, imgsz=960, conf=0.4, verbose=False)[0]
        for b, c in zip(rb.boxes.xyxy.tolist(), rb.boxes.cls.tolist()):
            if rb.names[int(c)] == "player":
                box = tuple(int(v) for v in b)
                if not any(overlaps(box, bb, pad=0) for _, bb in labels):
                    labels.append(("player", box))
        stem = "exc_" + Path(f).stem
        lists[split].append(write(split, stem, img, labels, cls))
        if len(review) < 12 and i % 3 == 0:
            v = bgr.copy()
            for n, (x0, y0, x1, y1) in labels:
                cv2.rectangle(v, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.putText(v, n, (x0, max(12, y0 - 3)), 0, 0.5, (0, 255, 0), 2)
            review.append(cv2.resize(v, (v.shape[1] // 2, v.shape[0] // 2)))
        if split == "val" or not mine:
            continue
        H, W = img.shape[:2]
        for k in range(per):
            im2 = img.copy()
            lab2 = list(labels)
            for _ in range(rng.integers(2, 6)):
                kind = MAP_MOBS[rng.integers(0, 2)]
                sp = spr[kind][rng.integers(0, len(spr[kind]))]
                if rng.random() < 0.5:
                    sp = sp[:, ::-1]
                sc = rng.uniform(0.9, 1.1)
                sp = cv2.resize(sp, (max(1, int(sp.shape[1] * sc)), max(1, int(sp.shape[0] * sc))))
                h, w = sp.shape[:2]
                x = int(rng.integers(0, max(1, W - w)))
                y = int(rng.uniform(0.25, 0.92) * H) - h
                if any(overlaps((x, y, x + w, y + h), bb) for _, bb in lab2):
                    continue
                box = paste(im2, sp, x, y)
                if box is None:
                    continue
                if rng.random() < 0.65:
                    fog(im2, box, rng)
                lab2.append((kind, box))
                counts["synth"] += 1
            lists["train"].append(write("train", f"{stem}_s{k}", im2, lab2, cls))

    # old data, so the other maps, items and the character aren't forgotten
    for split, n in (("train", OLD_TRAIN), ("val", OLD_VAL)):
        old = [l.strip() for l in open(PREV / f"{split}.txt") if l.strip()]
        lists[split] += random.sample(old, min(n, len(old)))
    for split in ("train", "val"):
        with open(DST / f"{split}.txt", "w") as f:
            f.write("\n".join(str(p).replace("\\", "/") for p in lists[split]) + "\n")
    yaml = (PREV / "maple11.yaml").read_text().replace(str(PREV).replace("\\", "/"), str(DST).replace("\\", "/"))
    yaml = yaml.replace("dataset11", "dataset12")
    (DST / "maple12.yaml").write_text(yaml)
    if review:
        rows = [np.hstack(review[j:j + 3]) for j in range(0, len(review) - len(review) % 3, 3)]
        if rows:
            cv2.imwrite(str(ROOT / "logs" / "dataset12_review.png"), np.vstack(rows))
    print(f"your frames {counts['mine']}; train {len(lists['train'])}, val {len(lists['val'])}; "
          f"model-labelled monster boxes {counts['pseudo']}, "
          f"pasted {counts['synth']} -> {DST / 'maple12.yaml'}")


if __name__ == "__main__":
    main()
