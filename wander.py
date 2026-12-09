"""Collect training screenshots on a map the bot can't hunt yet: wander around and fight.

Usage: python wander.py [minutes] [folder]        (defaults 10, dataset_raw/<map>)

No map knowledge needed: walks left/right for random stretches, jumps, holds Up to grab
ropes/ladders (climbs a bit, then hops off), drops down through floors now and then, and
swings constantly - unknown monsters (new maps) are hit by walking into them; ones the model
knows are faced and fought. A screenshot is saved every second unless it looks the same as
the last one. Safety: low HP -> stand still and defend until it's back up; stops if the map
changes or MapleStory stays in the background.
"""
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from capture import exp_fraction, find_minimap, hp_fraction
from controller import Controller, NotFocused

ROOT = Path(__file__).parent
SAVE_EVERY = 1.0
SAME_DIFF = 2.5          # mean grey-level difference below which a frame isn't worth saving
LOW_HP, OK_HP = 0.55, 0.8       # stumps hit ~40-60 HP each, and come in groups


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def flee(c, v, direction, secs=3.0):
    """Run one way, jumping, for a few seconds (and grab a rope going up on the way)."""
    c.release_all()
    c.down(direction)
    end = time.time() + secs
    while time.time() < end:
        c.jump()
        time.sleep(0.35)
    c.up(direction)
    c.down("up")                    # on a rope: climb out of reach (monsters can't climb)
    time.sleep(1.0)
    c.up("up")


def main():
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 10
    c = Controller()
    v = c.vision
    f = v.frame()
    mm = find_minimap(f)
    if mm is None:
        log("can't find the minimap - stopping")
        return
    size = (mm[2] - mm[0], mm[3] - mm[1])
    out = ROOT / (sys.argv[2] if len(sys.argv) > 2 else f"dataset_raw/map_{size[0]}x{size[1]}")
    out.mkdir(parents=True, exist_ok=True)
    try:
        sys.path.insert(0, str(ROOT))
        from detect import YoloDetector
        from hunt import pick_weights
        det = YoloDetector(weights=str(pick_weights(ROOT / "runs" / "detect" / "runs")))
    except Exception as e:
        det = None
        log(f"no detector ({e}) - swinging blind")
    log(f"wandering {minutes:.0f} min on map {size[0]}x{size[1]}, screenshots to {out}")

    end = time.time() + minutes * 60
    last_save, last_small, saved = 0.0, None, 0
    direction, leg_end = random.choice(["left", "right"]), 0.0
    last_pos, last_move = None, time.time()
    odd = 0
    next_attack = 0.0
    while time.time() < end:
        try:
            frame = v.frame()
            now = time.time()
            # map change: only after many reads in a row disagree (shop signs on town maps
            # cover the minimap and one misread stopped the script in the middle of a fight)
            m2 = find_minimap(frame)
            odd = odd + 1 if (m2 is not None and (m2[2] - m2[0], m2[3] - m2[1]) != size) else 0
            if odd >= 40:
                log("map changed - getting clear, then stopping")
                flee(c, v, direction)
                break
            # ---- screenshot
            if now - last_save >= SAVE_EVERY:
                small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (172, 100)).astype(np.float32)
                if last_small is None or np.abs(small - last_small).mean() >= SAME_DIFF:
                    cv2.imwrite(str(out / f"{int(now * 1000)}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    saved += 1
                    last_small = small
                last_save = now
            # ---- low HP: stand and defend until it recovers
            hp = hp_fraction(frame)
            if hp is not None and hp < LOW_HP:
                # get away from whatever is hitting us (standing still in a pack of 4 stumps
                # and swinging got the character killed), then wait where it's quiet
                log(f"HP {hp:.0%} - running away to recover")
                direction = "left" if direction == "right" else "right"
                flee(c, v, direction)
                while time.time() < end:
                    hp0 = hp_fraction(v.frame())
                    time.sleep(1.5)
                    hp = hp_fraction(v.frame())
                    if hp is None or hp >= OK_HP:
                        break
                    if hp0 is not None and hp < hp0 - 0.02:     # still being hit: move on
                        direction = "left" if direction == "right" else "right"
                        log(f"  still getting hit (HP {hp:.0%}) - moving again")
                        flee(c, v, direction)
                continue
            # ---- fight a known monster close by on our level
            p = det.player(frame) if det else None
            if p and det:
                near = [m for m in det.monsters(frame)
                        if abs(m.x - p[0]) < 140 and abs(m.y - (p[1] - 12)) < 45]
                if near:
                    m = min(near, key=lambda m: abs(m.x - p[0]))
                    c.release_all()
                    want = "right" if m.x > p[0] else "left"
                    c.face(want)
                    c.attack(times=2)
                    continue
            # ---- wander
            pos = v.player(frame)
            if pos and last_pos and abs(pos[0] - last_pos[0]) + abs(pos[1] - last_pos[1]) > 0.8:
                last_move = now
            last_pos = pos or last_pos
            if now > leg_end or now - last_move > 2.5:
                c.release_all()
                if now - last_move > 2.5:              # wall or edge: turn round and hop
                    direction = "left" if direction == "right" else "right"
                    last_move = now
                else:
                    direction = random.choice(["left", "right"])
                leg_end = now + random.uniform(1.0, 4.0)
                r = random.random()
                if r < 0.18:                           # try for a rope/ladder
                    c.down("up")
                    time.sleep(random.uniform(0.6, 2.0))
                    c.up("up")
                    c.down(direction)
                    c.jump()                           # hop off it sideways (no-op if none)
                    time.sleep(0.3)
                    c.up(direction)
                elif r < 0.28:                         # drop through the floor
                    c.down("down")
                    c.jump()
                    time.sleep(0.2)
                    c.up("down")
                c.down(direction)
            if random.random() < 0.08:
                c.jump()
            if now >= next_attack:
                c.attack()                             # hits anything we walk into
                next_attack = now + random.uniform(0.5, 1.0)
            time.sleep(0.05)
        except NotFocused as e:
            log(str(e))
            c.release_all()
            t = time.time()
            from capture import is_foreground
            while not is_foreground(v.hwnd) and time.time() - t < 120:
                time.sleep(0.5)
            if not is_foreground(v.hwnd):
                log("MapleStory stayed in the background - stopping")
                break
            time.sleep(1.0)
    hp = hp_fraction(v.frame())
    if hp is not None and hp < OK_HP:
        flee(c, v, direction)              # never leave the character standing in a fight
    c.release_all()
    log(f"done - saved {saved} screenshots to {out}")


if __name__ == "__main__":
    main()
