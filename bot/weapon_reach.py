"""How far a basic attack reaches, from the game's own hit boxes (Character/Afterimage).

Every weapon kind has a set of swings and stabs (the game picks one at random each attack),
each with a hit box (lt/rb, screen px, relative to the character's feet, facing left: negative
x is in front). A monster is hit when its body overlaps the box. So for a sure hit, the
monster's body must reach into the shortest box: `far` is the front edge of the shortest one.

    python bot/weapon_reach.py            # print the reach of every weapon kind
"""
import glob
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data"
# weapon kind per character profile when not set (swordsmen: the shortest sword, so the reach is
# never over-estimated whichever sword it is)
PROFILE_WEAPON = {"swordsman": "swordOS", "warrior": "swordOS", "beginner": "swordOS"}
MELEE = ("swordsman",)        # classes whose weapon says how far they hit; the others: a number of px
SPELL_RANGE = 300             # px, for those until one is set (a new mage's bolt, Mushroom Garden 12-26: cast
                              # from up to 340 px it landed within a second, from 360 it fell short)
MARGIN = 6            # px kept back from the exact edge (the detector's boxes wobble a few px)
HALF_BODY = 18        # px from a snail-sized monster's edge to its middle


@lru_cache(maxsize=None)
def kinds():
    """Weapon kind -> list of (swing name, lt, rb), at weapon level 0."""
    import wzread
    f = sorted(glob.glob(str(DATA / "Character" / "Afterimage" / "Afterimage_0*.wz")))
    if not f:
        return {}
    wz = wzread.WzFile(f[0])
    out = {}
    for img in wz.names():
        im = wz.image(img)
        lv = im.get("0") if isinstance(im.get("0"), dict) else None
        if not lv:
            continue
        swings = [(k, v["lt"], v["rb"]) for k, v in lv.items()
                  if isinstance(v, dict) and "lt" in v and "rb" in v and k != "proneStab"]
        if swings:
            out[img.rsplit(".", 1)[0]] = swings
    return out


def reach(kind):
    """{'far': px, 'near': px, 'up': px} for a weapon kind, or None if unknown.
    far:  a monster whose body comes this close (px in front of our centre) is hit by every swing
    near: ... and its body must still reach out past this (some stabs miss what's right on us)
    up:   how high above our feet every swing reaches"""
    swings = kinds().get(kind)
    if not swings:
        return None
    return {"far": min(-lt[0] for _, lt, _ in swings) - MARGIN,
            "near": max(-rb[0] for _, _, rb in swings),
            "up": min(-lt[1] for _, lt, _ in swings)}


def distance(kind):
    """Screen px between our middle and a snail-sized monster's at which every swing hits, or None."""
    r = reach(kind)
    return r["far"] + HALF_BODY if r else None


def range_of(s, cls):
    """The attack range of class `cls` in the settings: "auto" (its weapon's) or px. Every class keeps
    its own; the one of the class in use is s["attack_range"], which is what the main hunt reads."""
    now = cls == (s.get("profile") or "swordsman")
    rng = s.get("attack_range") if now else s.get("profiles", {}).get(cls, {}).get("range")
    if str(rng).strip().lower() in ("auto", "", "none"):
        return "auto" if cls in MELEE else SPELL_RANGE
    return rng


def weapon_for(setting, profile):
    if setting and setting != "auto":
        return setting
    return PROFILE_WEAPON.get((profile or "").lower(), "swordOS")


if __name__ == "__main__":
    for k in sorted(kinds()):
        r = reach(k)
        print(f"{k:10s} far {r['far']:4d}  near {r['near']:4d}  up {r['up']:4d}   "
              + ", ".join(f"{n} {-lt[0]}" for n, lt, _ in kinds()[k]))
    sys.exit(0)
