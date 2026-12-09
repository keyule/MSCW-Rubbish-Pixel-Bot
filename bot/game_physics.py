"""The game's own movement physics (Map.wz Physics.img), in screen px and seconds.

    walkSpeed 125 px/s     jumpSpeed 555 px/s up     gravityAcc 2000 px/s^2     fallSpeed 670 px/s max

What it's used for:
- jumps the bot hasn't measured yet (moves.py calibrate): a straight-up hop and a running jump
  worked out from these numbers, so it can plan leaps from the first run
- falls: the game caps falling at fallSpeed. A plain parabola falls ever faster, so it thought
  long drops end sooner (and shorter) than they do; fall_dy / fall_time keep to the cap
- how long a walk or a drop takes
Ice (slip*), water (swim*) and flying maps aren't handled.

    python bot/game_physics.py        # the numbers, and how the measured jumps compare
"""
import glob
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "Data"
DEFAULTS = {"walkSpeed": 125.0, "jumpSpeed": 555.0, "gravityAcc": 2000.0, "fallSpeed": 670.0}


@lru_cache(maxsize=1)
def constants():
    """Physics.img's numbers (the defaults above if the game data can't be read)."""
    out = dict(DEFAULTS)
    try:
        import wzread
        for f in sorted(glob.glob(str(DATA / "Map" / "Map*.wz"))):
            try:
                im = wzread.WzFile(f).image("Physics.img")
            except Exception:
                continue
            if im:
                out.update({k: float(v) for k, v in im.items() if isinstance(v, (int, float))})
                break
    except Exception:
        pass
    return out


def fall_speed():
    return constants()["fallSpeed"]


def fall_dy(t, v0=None, g=None, cap=None):
    """Height (screen px, + = below the start) t s after leaving the ground going up at v0
    (0 = stepping off / dropping through), falling no faster than the game's fallSpeed."""
    k = constants()
    v0 = k["jumpSpeed"] if v0 is None else v0
    g = k["gravityAcc"] if g is None else g
    cap = k["fallSpeed"] if cap is None else cap
    t = np.asarray(t, dtype=float)
    tc = (v0 + cap) / g                              # when it reaches the top falling speed
    free = -v0 * t + 0.5 * g * t * t
    yc = -v0 * tc + 0.5 * g * tc * tc
    out = np.where(t <= tc, free, yc + cap * (t - tc))
    return float(out) if out.ndim == 0 else out


def fall_time(dy, v0=None, g=None, cap=None):
    """Seconds until a jump (v0 up; 0 = a drop) comes down to dy screen px below its start
    (negative dy: above it), or None if it never gets that high."""
    k = constants()
    v0 = k["jumpSpeed"] if v0 is None else v0
    g = k["gravityAcc"] if g is None else g
    cap = k["fallSpeed"] if cap is None else cap
    if g <= 0 or v0 * v0 + 2 * g * dy < 0:
        return None
    tc = (v0 + cap) / g
    yc = -v0 * tc + 0.5 * g * tc * tc
    if dy <= yc:
        return (v0 + (v0 * v0 + 2 * g * dy) ** 0.5) / g     # still speeding up
    return tc + (dy - yc) / cap


def jump_height():
    k = constants()
    return k["jumpSpeed"] ** 2 / (2 * k["gravityAcc"])


def walk_time(px):
    return abs(px) / constants()["walkSpeed"]


def variants():
    """Jumps worked out from the game's numbers, in moves.py's format, for planning before the
    real ones are measured: hop0 (straight up) and run (a running jump keeps walking speed in
    the air). The standing jumps with a tap of direction depend on air control the data
    doesn't spell out, so they wait for calibration."""
    k = constants()
    v0, g, vx = k["jumpSpeed"], k["gravityAcc"], k["walkSpeed"]
    air = 2 * v0 / g
    t = np.round(np.arange(0, air + 1e-9, 0.02), 3)
    if t[-1] < air:
        t = np.append(t, round(air, 3))
    dy = fall_dy(t, v0, g)
    out = {}
    for name, speed in (("hop0", 0.0), ("run", vx)):
        dx = speed * t
        out[name] = {"t": [float(a) for a in t], "dx": [round(float(a), 2) for a in dx],
                     "dy": [round(float(a), 2) for a in dy], "v0": v0, "g": g,
                     "rise": round(jump_height(), 1), "reach": round(float(dx[-1]), 1),
                     "airtime": round(air, 3), "vx_end": speed, "samples": 0, "from_game_data": True}
    return out


def check(v, log=print, name="jump"):
    """Compare a measured jump with the game's numbers: a rise far off means the measurement
    went wrong (lag, a monster knocking us, a slope) rather than the game being different."""
    h = jump_height()
    if v.get("rise") and abs(v["rise"] - h) > 0.2 * h:
        log(f"  {name}: measured rise {v['rise']:.0f} px but the game's jump is {h:.0f} px - "
            f"that measurement looks off")
        return False
    return True


if __name__ == "__main__":
    k = constants()
    print({a: k[a] for a in ("walkSpeed", "jumpSpeed", "gravityAcc", "fallSpeed")})
    print(f"jump: {jump_height():.1f} px high, {2 * k['jumpSpeed'] / k['gravityAcc']:.3f} s in the air; "
          f"running jump {variants()['run']['reach']:.0f} px across")
    for d in (50, 100, 200, 400):
        print(f"drop {d} px: {fall_time(d, v0=0):.2f} s")
    import moves
    p = moves.load()
    for n, v in ((p or {}).get("variants") or {}).items():
        print(f"measured {n}: rise {v['rise']}, v0 {v['v0']}, g {v['g']}, air {v['airtime']}, "
              f"reach {v['reach']}", "ok" if check(v, name=n) else "")
