import glob, os, cv2, types, json, sys
sys.path.insert(0, r"C:\Users\Admin\OneDrive\Desktop\maple")
import explore, worldmap
from capture import find_minimap, player_position
from detect import YoloDetector
from hunt import pick_weights
from pathlib import Path

w = worldmap.WorldMap("map_200x131", [], log=lambda s: None)
w.save = lambda *a, **k: None
scale = json.loads(Path("layouts/map_200x131.json").read_text())["scale"]
guesses = {d["id"]: (d["x0"], d["x1"], d["level"]) for d in w.live() if not d["confirmed"] and d.get("source") == "minimap"}
print("unconfirmed minimap guesses before:", sorted(guesses))
fake = types.SimpleNamespace(world=w, n=types.SimpleNamespace(scale=scale), log=print, DROP_UNSEEN=explore.Explorer.DROP_UNSEEN,
                             UNSEEN_NEEDED=explore.Explorer.UNSEEN_NEEDED)
clock = {"t": 0.0}
explore.time = types.SimpleNamespace(time=lambda: clock["t"])
y = YoloDetector(weights=str(pick_weights(Path("runs/detect/runs"))))
n = 0
for f in sorted(glob.glob("dataset_raw/shg2/*.png")):
    clock["t"] = int(os.path.basename(f)[:-4]) / 1000
    fr = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
    mm = find_minimap(fr)
    if mm is None or (mm[2]-mm[0], mm[3]-mm[1]) != (200, 131): continue
    dot = player_position(fr, mm); feet = y.player(fr)
    if dot is None or feet is None or w.find(dot[0], dot[1], tol=0.8, confirmed=True) is None: continue
    explore.Explorer.check_minimap_guesses(fake, y.platforms(fr), feet, dot, (fr.shape[1], fr.shape[0]))
    n += 1
print("frames used:", n)
for pid in sorted(guesses):
    d = w.plats[pid]
    print(pid, "x %.0f-%.0f level %.1f" % guesses[pid], "seen", d.get("seen", 0), "missed", d.get("unseen", 0), "-> DROPPED" if d.get("dead") else "")
