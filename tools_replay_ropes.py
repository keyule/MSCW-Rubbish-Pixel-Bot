"""Offline check: how well does the trained model see the ropes/ladders on the learned map?

For every saved SHG2 frame, each mapped rope/ladder that should be on screen is projected from
minimap to screen coords and counted as seen (a detection within MATCH minimap px) or missed.
Detections matching no mapped rope are listed too (new ropes or false alarms).
    python tools_replay_ropes.py [folder]
"""
import glob
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from capture import find_minimap, player_position
from detect import YoloDetector
from hunt import pick_weights
from ropes import to_minimap

MATCH = 1.5          # minimap px
folder = sys.argv[1] if len(sys.argv) > 1 else "dataset_raw/shg2"
lay = json.loads(Path("layouts/map_200x131.json").read_text())
scale = lay["scale"]
ropes = lay["climbables"]
y = YoloDetector(weights=str(pick_weights(Path("runs/detect/runs"))))
stats = {i: [0, 0] for i in range(len(ropes))}
extra = {}
n = 0
for f in sorted(glob.glob(f"{folder}/*.png")):
    fr = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
    mm = find_minimap(fr)
    if mm is None or (mm[2] - mm[0], mm[3] - mm[1]) != (200, 131):
        continue
    dot = player_position(fr, mm)
    feet = y.player(fr)
    if dot is None or feet is None:
        continue
    n += 1
    H, W = fr.shape[:2]
    dets = [to_minimap(r, feet, dot, scale) for r in y.climbables(fr)]
    used = set()
    for i, r in enumerate(ropes):
        sx = feet[0] + (r["x"] - dot[0]) * scale
        sb = feet[1] + (r["bottom"] - dot[1]) * scale
        st = feet[1] + (r["top"] - dot[1]) * scale
        # fully in view sideways, and at least 60 px of it on screen below the HUD/minimap
        if not (40 <= sx <= W - 40) or min(sb, H - 80) - max(st, 0) < 60:
            continue
        hit = next((j for j, d in enumerate(dets) if abs(d[0] - r["x"]) <= MATCH), None)
        stats[i][0 if hit is not None else 1] += 1
        if hit is not None:
            used.add(hit)
    for j, d in enumerate(dets):
        if j not in used:
            k = round(d[0])
            extra[k] = extra.get(k, 0) + 1
print("frames used:", n)
tot = [0, 0]
for i, r in enumerate(ropes):
    s, m = stats[i]
    if s + m == 0:
        continue
    tot[0] += s; tot[1] += m
    tag = "DEAD" if r.get("dead") else ("climbed" if r.get("verified") else "not climbed")
    print(f"rope x={r['x']:6.1f} lvl {r['bottom']:5.1f}->{r['top']:5.1f} {tag:11s} seen {s:4d} missed {m:4d}"
          f"  ({s / (s + m):.0%})")
print(f"overall: {tot[0] / max(1, sum(tot)):.0%} of in-view mapped ropes detected")
print("detections at no mapped rope (minimap x: frames):", dict(sorted(extra.items())))
