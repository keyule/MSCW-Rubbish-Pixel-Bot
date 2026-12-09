"""Build dataset10: fine-tune set for maple10 -> maple11 from the Learn tab's reviewed frames.

    python training/build_dataset10.py [old sample]      (default 1200)

- Reviewed frames (dataset/{images,labels}/{split}/review_*) are labelled with dataset/maple.yaml's
  class numbers; they're rewritten to maple9.yaml's (the class list maple10 uses), by name.
- Train frames are repeated REPEAT times (hard links with a suffix) so 100 frames weigh enough
  against the old data; a random sample of dataset9 is mixed in so nothing is forgotten.
Writes dataset10/{images,labels}/{train,val}, dataset10/{train,val}.txt and dataset10/maple10.yaml.
"""
import sys as _sys, pathlib as _pl  # (bot/ and training/ modules)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("bot", "training")]
import os
import random
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dataset"
OLD = ROOT / "dataset9"
DST = ROOT / "dataset10"
REPEAT = 3


def names(yaml):
    out = {}
    for line in yaml.read_text().split("names:", 1)[1].splitlines():
        m = re.match(r"\s*(\d+):\s*(\S+)", line)
        if m:
            out[int(m.group(1))] = m.group(2)
    return [out[i] for i in sorted(out)]


def link(src, dst):
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    sample = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    old, new = names(SRC / "maple.yaml"), names(OLD / "maple9.yaml")
    remap = {i: new.index(c) for i, c in enumerate(old) if c in new}
    if DST.exists():
        shutil.rmtree(DST)
    random.seed(0)
    lists = {}
    for split in ("train", "val"):
        (DST / "images" / split).mkdir(parents=True)
        (DST / "labels" / split).mkdir(parents=True)
        mine, dropped = [], 0
        for img in sorted((SRC / "images" / split).glob("review_*.png")):
            lab = SRC / "labels" / split / (img.stem + ".txt")
            if not lab.exists():
                continue
            rows = [r.split() for r in lab.read_text().splitlines() if r.strip()]
            keep = [f"{remap[int(r[0])]} {' '.join(r[1:])}" for r in rows if int(r[0]) in remap]
            dropped += len(rows) - len(keep)
            for k in range(REPEAT if split == "train" else 1):
                stem = f"{img.stem}_{k}"
                link(img, DST / "images" / split / f"{stem}.png")
                (DST / "labels" / split / f"{stem}.txt").write_text("\n".join(keep) + ("\n" if keep else ""))
                mine.append((DST / "images" / split / f"{stem}.png").resolve().as_posix())
        prev = [l for l in (OLD / f"{split}.txt").read_text().splitlines() if l.strip()]
        n = sample if split == "train" else max(1, sample // 8)
        lists[split] = mine + random.sample(prev, min(n, len(prev)))
        print(f"{split}: {len(mine)} reviewed (+{len(lists[split]) - len(mine)} old), "
              f"{dropped} boxes of classes the model doesn't have dropped")
    for split, keep in lists.items():
        random.shuffle(keep)
        (DST / f"{split}.txt").write_text("\n".join(keep) + "\n")
    body = "\n".join(f"  {i}: {c}" for i, c in enumerate(new))
    (DST / "maple10.yaml").write_text(f"path: {DST.as_posix()}\ntrain: train.txt\nval: val.txt\nnames:\n{body}\n")


if __name__ == "__main__":
    main()
