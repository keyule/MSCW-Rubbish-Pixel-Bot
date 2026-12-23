A Vibecoded rubbish maplestory classic Pixel bot. But it sorta works. Everything after this is from Claude

---

# MSCW Rubbish Pixel Bot (Mesos Watch)

A hunting bot for **MapleStory Classic** that only looks at the screen and presses keys, the same
way a person does. It never reads or changes the game's memory and never touches the game files
while the game runs. It:

- finds monsters, items, ropes and floors with a trained YOLO image detector,
- reads HP / MP / EXP, the minimap and the chat messages ("You received EXP", loot),
- knows every map's exact layout from the game's own data files (read once from disk),
- hunts across a whole map (or only the floors you pick), loots, climbs ropes, drinks potions,
  re-casts buffs and feeds the pet on timers,
- stops and calls you (sound + optional Discord message) when an event pop-up appears or the
  game closes - it does **not** solve lie detectors or event pop-ups. If the character dies, it
  stops.

> **Warning.** Bots are against MapleStory's terms of service. Using one can get your account
> banned. Use it at your own risk.

---

## Getting started (no programming needed)

Windows only. Takes about 20 minutes the first time.

### 1. Install Python

1. Go to <https://www.python.org/downloads/> and download the latest Python 3 for Windows.
2. Run the installer. On the first screen **tick "Add python.exe to PATH"**, then click
   *Install Now*.

### 2. Download the bot

1. On this GitHub page click the green **Code** button, then **Download ZIP**.
2. Right-click the downloaded ZIP, *Extract All...*, and put the folder somewhere simple, for
   example `C:\Maple\bot`.

### 3. Install the Interception keyboard driver

The game ignores the normal ways programs press keys; this driver is the one that works.

1. Download `Interception.zip` from <https://github.com/oblitum/Interception/releases>
   and extract it.
2. Open the Start menu, type `cmd`, right-click **Command Prompt**, *Run as administrator*.
3. In that window type `cd ` (with a space), drag the extracted `command line installer` folder
   into the window, press Enter, then type:

   ```
   install-interception.exe /install
   ```

4. **Restart your PC.** (The bot itself then runs without admin rights.)

### 4. Copy the game's map data (recommended)

The bot reads exact map layouts from the game's data files. Copy the game's **`Data`** folder
(in your MapleStory install folder, the one with `Map`, `String`, `Mob` ... inside) so it sits
**next to** the bot folder:

```
C:\Maple\
    bot\        <- this project
    Data\       <- copied from the game install
```

Without it the bot still runs, but has to learn each map by walking around it and is much worse
at moving between floors.

### 5. Run the setup

Double-click **`setup.bat`** in the bot folder. It installs the Python packages and reads the
map data. Wait until it says *Setup done*. (Run it again after a big game patch.)

### 6. Start the bot

1. Start MapleStory, log in, and go to the map you want to hunt. Keep the game window at its
   normal size, not minimised and not covered by other windows.
2. Double-click **`start.bat`**. The *Mesos Watch* window opens.
3. Open the **Settings** tab and set your keys (click the keyboard button next to a box and
   press the key): attack, pick up, jump, potions, your skill, buffs and pet food. Press
   **Save**.
4. Optional: open the **Rotation** tab and pick how it moves around the map (below).
5. Click into the game window and press **F9** to start. **F9** again stops it. **F10**
   walks to a safe spot first, then stops.

The bot pauses by itself whenever the game is not the active window, and lets go of every key.
Stop it before you take over the keyboard.

### Profiles

The **Profile** bar at the top of the window holds complete sets of settings: keys, potions,
buffs, rotation and its chosen floors, maps to hunt, monster rules, Discord alerts. Use one per
character or per hunting spot.

- **New** makes a copy of the current profile under any name you like, and switches to it.
- **Rename** and **Delete** act on the profile in use. You can't delete the last one.
- Picking another profile saves the current one first. Switching only works while the bot is stopped.

Your settings from before profiles existed become the first profile, called "Swordsman".
`python app.py -u --profile="Night grind"` starts with that profile.

### The tabs

| tab | what it's for |
|---|---|
| Log | what the bot is doing and why. Read this first when something looks wrong. |
| Loot | items and mesos picked up this run. |
| Map | the map as the bot understands it. Click floors and ropes to correct it. |
| Travel | walk to another map, or hunt several maps in turn. |
| Rotation | how it moves around the map - see below. |
| Settings | keys, potions (HP/MP %), buffs and pet food timers, run length, attack range. |
| Monsters | per monster: use the skill, plain attacks, or skip it. |
| Learn | fix frames the detector got wrong; these become training data. |

### Rotation modes

- **Rotate fast** - laps over the floors where monsters spawn and moves on as soon as a floor
  looks empty. Good when monsters are weak.
- **Clear each floor** - fights every monster it meets, also on floors it passes through, and
  walks each floor before moving on. Takes fewer hits.
- **Stay on chosen floors** - click floors on the map in the Rotation tab (in the order to walk
  them). It walks a floor until both ends have been in view, then goes to the next. Nothing
  picked = the floor it starts on. Knocked off, it fights its way back. Choose another map in the
  *Map* list to set it up before you go there. Changes save by themselves.
- **Off** - no laps; it goes wherever it sees monsters.

### Buffs and pet food

Up to three buffs and pet food, each with a key and a time in seconds (blank or 0 = off). The
time varies a little each cast (150 s becomes 140-160 s) so it isn't the exact same gap every
time.

### Discord alerts (optional)

Paste a Discord webhook URL as `"discord_webhook"` in `settings.json` (made the first time you
save). The bot sends a message with a screenshot when an event pop-up appears or the game
window closes.
**The webhook is a secret: never share `settings.json`.**

### When something goes wrong

- *"can't see the character"*: something covers the name tag, or the window is not the size
  the bot was tuned on (1382x806 client).
- It doesn't press keys: the Interception driver isn't installed, or you didn't restart.
- It walks into walls or misses jumps on a new map: let it run a while, it learns which moves
  work; or fix it in the Map tab.
- Look at the newest file in `logs/` - every decision is written there.

---

## For developers: how it works

```
capture.py --frame--> detect.py (YOLO) --monsters / player / items / ropes / floors--> brain.py
   | minimap, player dot, HP/MP/EXP bars, map name (OCR)                                  |
   |                                                                                      v
   +--------> nav.py / explore.py / worldmap.py / mapgraph.py / moves.py  <-- where to go next
                                                                                          |
                                                 controller.py (Interception keys) <------+
```

One loop does all the hunting (`Brain.tick()` in `brain.py`): about 10 times a second it takes a
screenshot, decides what is worth doing now, and does a bit of it. The same decision is asked
again while it walks, so a monster on the way is fought, not walked past. In order:

1. **Look** - the minimap dot gives the map position, the name tag the screen position. The map
   name (OCR) is the key for everything saved about a map in `layouts/`.
2. **Look after itself** - potions, buffs/pet timers, resting (`hunt.py`); `watch.py` notices death,
   other players and runes, and `alert.py` sounds the alarm for event pop-ups.
3. **Fight** - the nearest real monster on our floor: walk into range, hold the attack key until
   it's dead. A kill counts when a "You received EXP" message appears (`loot.py`).
4. **Loot** - nothing to fight: walk to the drops on our floor.
5. **Move** - nothing left here: `explore.py` picks the next floor (rotation mode) and plans a
   route over the map graph (`worldmap.py`), with jumps simulated against the real walls.

Get to 21 (`get21.py`, takes a new character through the beginner maps) and the fights on trips
between maps (`travel.py`) run this same loop through `stage_brain.py`, which only changes what
counts as worth fighting and where to rest. Get to 21 fights only where it trains:
walking to another map or a quest NPC it walks past monsters, and rests on a quiet ledge when HP
is low.

### Folders

| folder | what's in it |
|---|---|
| (main folder) | `app.py` (run this), `setup.bat`, `start.bat`, `requirements.txt`, your `settings.json` |
| `bot/` | everything the bot runs on - the files below |
| `training/` | building datasets, labelling and training the detector |
| `tools/` | extras the bot doesn't use while running: `sim.py` (offline simulator, below), `calibrate_jumps.py`, `mouse.py` |
| `layouts/` | what the bot knows per map (learned moves, your corrections, kill tallies) and `layouts/wz/`, the map data read from the game |
| `templates/` | small pictures the bot matches (damage digits, rope) and pictures read from the game |
| `runs/detect/runs/` | trained detector models (`maple13a` is the one in use) |
| `logs/`, `recordings/` | run logs and video clips (not uploaded) |

Scripts in `bot/` and `training/` are run from the main folder, e.g. `python bot/wzmaps.py export`
or `python training/train.py`.

### Main files (in `bot/`)

| file | what it does |
|---|---|
| `../app.py` | the Mesos Watch window (Tk), settings, hotkeys, starts the `Brain`. `python app.py --minutes=N` runs without a window. |
| `brain.py` | the hunting loop: look, decide (fight / loot / move on), act. |
| `hunt.py` | what the loop stands on (`Hunter`): telling real monsters from misreadings, kill counting, buffs, resting, channel changes, unsticking. |
| `stage_brain.py` | the same loop for Get to 21's stages and for fights on trips. |
| `get21.py` | Get to 21: the stages, their quests and NPC talks, dying and coming back. |
| `explore.py` | moving around the map: rotation modes, floor sweeps, executing moves (walk, jump, climb, drop...). |
| `worldmap.py` | the map graph: floors, moves that worked/failed, route planning. |
| `mapgraph.py` | `Platform` and the rules for which moves exist between floors. |
| `nav.py` | map identity, minimap/screen scale, climbing ropes and ladders. |
| `moves.py`, `game_physics.py` | jump measurements and landing prediction. |
| `controller.py` | keys through Interception, walking to a minimap x, attacks and skills. |
| `capture.py` | screen grabs, minimap, player dot, HP/MP/EXP bars, OCR. |
| `detect.py` | the YOLO detector and its filters. |
| `loot.py` | OCR of the chat: EXP messages (kills) and loot. |
| `wzmaps.py`, `wzread.py` | reads map layouts, ropes, portals and spawns from the game's WZ files into `layouts/wz/`. |
| `floorpick.py` | data for the Rotation tab's floor picker. |
| `travel.py` | walking between maps through portals. |
| `watch.py`, `alert.py` | safety checks, sound and Discord alerts. |
| `maphints.py` | what the Map tab reads and writes: the bot's current map, learned floors and your corrections. |

### Extending it

- **Another class** - `PROFILES` in `app.py` and `profiles` in the settings (inside each named
  profile, under the Class picker): skill key, when to use it (MP), chair. Attack reach per weapon is in `bot/weapon_reach.py`.
- **A new map** - nothing to do if the game data was read: the layout comes from `layouts/wz/`.
  Hunting quality depends on the detector knowing that map's monsters (see training).
- **Moves the bot gets wrong** - mark a rope or move as dead/works in the Map tab; corrections
  go to `layouts/<map>_hints.json` and the running bot picks them up.
- **Tuning** - constants are at the top of `bot/brain.py`, `bot/hunt.py` and `bot/explore.py`, each with a
  comment on why it has that value.
- **Debugging a run** - read the newest `logs/hunt_*.log` (`stats:` at the end); `logs/live_map.png`
  shows the map the bot believes in.

---

### Testing offline: the simulator

`tools/sim.py` runs the real hunting loop and explorer against a fake game built from the map's
game data: no game window, no keys pressed, nothing saved, and 8 minutes take a few seconds.
Monsters wander, come at you when hit, knock you back and are missed by the detector now and
then; drops fall. It prints kills per minute, where the time went, and more, averaged over seeds.

```
python tools/sim.py --map rockyroadi --wz 010004060 --style clear --respawn 40
python tools/sim.py --style stay --floors 40042 --knock 45          # pushed off its floor every 45 s
python tools/sim.py --style get21 --map snailhuntinggroundiii --wz 000000042   # HP, resting, dying
python tools/sim.py --brain my_brain.py                             # try another version of the loop
```

`--map` is a file name in `layouts/`, `--wz` the map's id in the game data (step 4). `--seed 1
--log run.log --picture run.png` looks at one run closely. A jump or climb is a flat 1-3 s, so it
tests the bot's decisions, not its movement.

## Training the detector

The included model (`runs/detect/runs/maple13a/weights/best.pt`) knows the monsters of the maps
it was trained on (Victoria Island areas around Henesys, Kerning City, Perion, Ellinia). On new
maps or monsters it needs more training. You need the game's `Data` folder (step 4).

1. **Collect frames** - hunt on the new map; the bot saves frames it was unsure about to
   `dataset_raw/review/`. `python training/grab_frames.py` saves frames while you play yourself.
2. **Label them** - open the **Learn** tab: each frame shows the model's boxes. *Correct* if
   they're right, otherwise delete wrong boxes, drag new ones, pick the class, *Save*.
   (`python training/label_tool.py` is the older full labelling tool.)
3. **Monster pictures from the game** - `python bot/wz_sprites.py` cuts every monster's animation
   frames out of the game data; `training/build_dataset*.py` paste them onto real frames to make more
   training data (`build_dataset12.py` is the latest and shows how).
4. **Train** - `python training/train.py 60 --from runs/detect/runs/maple13a/weights/best.pt --data <dataset yaml> --name maple14`
   (CPU works but takes hours; with an AMD/NVIDIA GPU use a GPU build of PyTorch and add
   `--device 0`). Scripts that train must keep the `if __name__ == "__main__":` guard on Windows.
5. **Use it** - pick the new model in Settings (*Model*).

Retrain rather than loosening the detector's filters: most false monsters are players, pets
or scenery the model hasn't seen.

---

## Privacy

`settings.json` (keys, character names, Discord webhook), `logs/` and `recordings/` (other
players' names) and `templates/nametag_*` / `chair_*` (your characters) are in `.gitignore`.
Keep it that way.
