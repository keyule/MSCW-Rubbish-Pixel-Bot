"""Find monsters / loot / players the real screenshots' labels missed, using a trained model.

    python find_missing_labels.py [weights] [conf]        -> logs/missing_labels.json + review sheets
    python find_missing_labels.py apply                   -> writes the kept additions into dataset/labels

The real frames were auto-labelled when captured, and that missed half-hidden, off-edge and
fogged monsters - training then taught the model those are background. A detection counts as
missing when it's confident and overlaps no existing label. Only classes that already occur
in the real labels are added (a Victoria monster "seen" on Maple Island is a mistake, not a gap).
Labels are added in dataset/ (maple8 class ids) so build_dataset9.py carries them into both
the real and the synthetic frames; dataset/labels is backed up first.
"""
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
OUT = ROOT / "logs" / "missing_labels.json"
SKIP = {"platform", "climbable", "copper_drake"}


def names(yaml):
    return [l.split(":", 1)[1].strip() for l in Path(yaml).read_text().split("names:", 1)[1].splitlines() if ":" in l]


def boxes(lab, W, H, cls):
    out = []
    for l in lab.read_text().splitlines():
        p = l.split()
        if p:
            x, y, w, h = map(float, p[1:5])
            out.append((cls[int(p[0])], ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)))
    return out


def overlap(a, b):
    """Intersection over the smaller box: a detection inside or around a label counts as covered."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) + 1e-9
    return ix * iy / small


def find(weights, conf):
    sys.path.insert(0, str(ROOT))
    from detect import UI_MASKS, YoloDetector
    old = names(ROOT / "dataset" / "maple.yaml")
    d = YoloDetector(str(weights), conf=conf)
    d.model.names  # loaded
    frames = [p for s in ("train", "val") for p in sorted((ROOT / "dataset9" / "images" / s).glob("*.png"))
              if not p.stem.startswith("synth9")]
    real_classes = set()
    for p in frames:
        lab = ROOT / "dataset" / "labels" / p.parent.name / (p.stem + ".txt")
        real_classes |= {old[int(l.split()[0])] for l in lab.read_text().splitlines() if l.strip()}
    adds, odd = [], Counter()
    t0 = time.time()
    for i, p in enumerate(frames):
        im = cv2.imread(str(p))
        H, W = im.shape[:2]
        lab = ROOT / "dataset" / "labels" / p.parent.name / (p.stem + ".txt")
        have = [b for n, b in boxes(lab, W, H, old) if n not in ("platform", "climbable")]
        for n, det, b in d._detect(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)):
            if n in SKIP or det.score < (0.45 if n == "item" else conf):
                continue
            if n not in real_classes:
                odd[n] += 1
                continue
            if any(overlap(b, h) > 0.3 for h in have):
                continue
            if any(x0 <= det.x <= x1 and y0 <= det.y <= y1 for x0, y0, x1, y1 in UI_MASKS):
                continue
            adds.append({"split": p.parent.name, "stem": p.stem, "cls": n, "score": round(det.score, 3),
                         "box": [int(v) for v in b], "W": W, "H": H})
            have.append(b)
        if i % 300 == 299:
            print(f"  {i + 1}/{len(frames)} frames, {len(adds)} missing so far ({time.time() - t0:.0f}s)", flush=True)
    OUT.write_text(json.dumps(adds, indent=1))
    print(f"{len(adds)} missing labels in {len({a['stem'] for a in adds})} of {len(frames)} frames: "
          f"{dict(Counter(a['cls'] for a in adds).most_common())}")
    print(f"not added (class never labelled on these maps): {dict(odd.most_common())}")
    sheets(adds)


def sheets(adds, per=48, cols=8):
    tiles = []
    for k, a in enumerate(sorted(adds, key=lambda a: (a["cls"], a["score"]))):
        im = cv2.imread(str(ROOT / "dataset9" / "images" / a["split"] / f"{a['stem']}.png"))
        x0, y0, x1, y1 = a["box"]
        pad = 30
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        crop = im[cy0:y1 + pad, cx0:x1 + pad].copy()
        cv2.rectangle(crop, (x0 - cx0, y0 - cy0), (x1 - cx0, y1 - cy0), (0, 0, 255), 1)
        t = np.full((140, 160, 3), 30, np.uint8)
        s = min(122 / crop.shape[0], 160 / crop.shape[1], 2.0)
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
        t[:crop.shape[0], :crop.shape[1]] = crop
        a["n"] = k + 1
        cv2.putText(t, f"{k + 1} {a['cls'][:14]} {a['score']:.2f}", (2, 136), 0, 0.36, (255, 255, 255), 1)
        tiles.append(t)
    OUT.write_text(json.dumps(adds, indent=1))
    for s in range(0, len(tiles), per):
        page = tiles[s:s + per]
        while len(page) % cols:
            page.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(ROOT / "logs" / f"missing_labels_{s // per + 1}.png"),
                    np.vstack([np.hstack(page[i:i + cols]) for i in range(0, len(page), cols)]))
    print(f"{(len(tiles) + per - 1) // per} review sheets -> logs/missing_labels_*.png")


def apply(drop=()):
    drop = set(drop)
    adds = [a for a in json.loads(OUT.read_text()) if a.get("n") not in drop]
    old = names(ROOT / "dataset" / "maple.yaml")
    bak = ROOT / "layouts" / f"_labels_backup_{time.strftime('%m%d_%H%M')}"
    shutil.copytree(ROOT / "dataset" / "labels", bak)
    per = {}
    for a in adds:
        per.setdefault((a["split"], a["stem"]), []).append(a)
    for (split, stem), lst in per.items():
        lab = ROOT / "dataset" / "labels" / split / f"{stem}.txt"
        lines = [l for l in lab.read_text().splitlines() if l.strip()]
        for a in lst:
            x0, y0, x1, y1 = a["box"]
            W, H = a["W"], a["H"]
            x0, x1 = max(0, x0), min(W, x1)
            y0, y1 = max(0, y0), min(H, y1)
            lines.append(f"{old.index(a['cls'])} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                         f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        lab.write_text("\n".join(lines) + "\n")
    print(f"added {len(adds)} labels to {len(per)} frames (backup: {bak})")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "apply":
        apply(int(x) for x in a[1:])
    else:
        find(Path(a[0]) if a else ROOT / "runs/detect/runs/maple9/weights/best.pt", float(a[1]) if len(a) > 1 else 0.6)
