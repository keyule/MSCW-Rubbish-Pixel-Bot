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
  re-casts buffs on timers,
- trains on one map or goes round several, as many minutes on each as you say,
- adds the stat points of a level-up by your goals (say DEX to 40, the rest into STR),
- can take a brand-new character through the beginner maps by itself (*Get to 21*, below),
- stops and calls you (sound + optional Discord message) when an event pop-up appears or the
  game closes - it does **not** solve lie detectors or event pop-ups. If the character dies while
  hunting, it stops.

> **Warning.** Bots are against MapleStory's terms of service. Using one can get your account
> banned. Use it at your own risk.

---

## Getting started (no programming needed)

Windows only. Takes about 20 minutes the first time.

### 1. Install Python

1. Go to <https://www.python.org/downloads/release/python-3146/>, scroll down to *Files* and download
   **Windows installer (64-bit)**. That's Python **3.14**. Don't take the newest one: on Python 3.15
   the package that reads text on the screen (RapidOCR) can't be installed.
2. Run the installer. On the first screen **tick "Add python.exe to PATH"**, then click
   *Install Now*.
3. Already have a newer Python? Leave it, and install 3.14 as well: `setup.bat` and `start.bat` find it.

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

1. Start MapleStory, log in, and go to the map you want to hunt. In the game's options
   choose **1366x768**, windowed - the bot only works at that size. Don't minimise the window or cover it.
2. Double-click **`start.bat`**. The *Mesos Watch* window opens.
3. On the **Settings** page click each key and press the one the game uses: attack, pick up,
   jump, potions, buffs. On the **Character** page: your skill keys. Everything saves itself.
   Each character has its own keys in the game: check that the potions are on these for a new one.
4. Optional: on the **Training** page pick the maps, and how it goes round them (below).
5. Press **Start**, or **F9** with the game in front. The same again stops it. **F10** walks to a
   safe spot first, then stops.

The bot pauses by itself whenever the game is not the active window, and lets go of every key.
Stop it before you take over the keyboard.

### Profiles

The **Profile** list at the bottom left holds complete sets of settings: keys, potions, buffs,
stat goals, training plan, chosen floors, monster rules, Discord alerts. Use one per character or
per hunting spot. The **...** beside it has:

- **New** makes a copy of the current profile under any name you like, and switches to it.
- **Rename** and **Delete** act on the profile in use. You can't delete the last one.
- Picking another profile saves the current one first. Switching only works while the bot is stopped.

Your settings from before profiles existed become the first profile, called "Swordsman".
`python app.py -u --profile="Night grind"` starts with that profile.

### The window

The top always shows who is playing: name, level, job, map, HP / MP / EXP, what Start will do
(or how long is left on this map), and one big **Start / Stop** button. It stops whatever is
playing the character. Below it, one page at a time:

| page | what it's for |
|---|---|
| Home | the live picture with what the bot sees, EXP and kills per hour, time to the next level, the log and the loot. Read the log first when something looks wrong. |
| Training | **Maps**: where to train and for how long. **Floors**: how it goes round a map. **Monsters**: per monster, use the skill, plain attacks, or skip it. |
| Character | stat goals, class, weapon, attack range, skill and chair keys. |
| Get to 21 | take a new character through the beginner maps - see below. |
| Settings | keys, potions, buffs, when to stop (minutes or level), channel changes, hotkeys. |
| Advanced | **Learned map**: the map as the bot understands it, click floors and ropes to correct it. **Fix detections**: frames the detector got wrong; these become training data. **Tools**: learn while you play, record a minute, detector model. |
| Click keys | not a page: a small window of keys to click, to play with the mouse only. Walking, jumps, dropping down and jumping onto ropes are one button each. Hold a button to hold its keys, right-click to lock one down. **Keyboard** adds a whole keyboard for typing. |

The top of the window always shows who is playing, HP, MP and EXP, and how fast the EXP goes up, also while you play
yourself. While the game is in front, clicks in the window leave it there: only its title bar, text fields, key fields
and drop-down lists take the keyboard.

Changes save themselves after a moment (the bottom line says so, or what's wrong with them) and
reach a running bot too. Only a changed list of maps waits for the next Start.

### Training plan

On **Training > Maps**, find a map and press **Add to plan**.

- **No map** - trains right where the character stands.
- **One map** - walks there and stays.
- **Several maps** - trains on each in turn, back and forth along the list. Set the minutes per map;
  *Vary each turn by 2* makes every turn 1-2 minutes longer or shorter at random. From map to map it
  always clears every floor.

### Stat points

On the **Character** page, give a stat a goal and say where everything else goes:

- **Up to 40** - points go in until the stat is 40.
- **Level + 5** - keeps the stat 5 above the character's level.
- Goals are filled from the top; what's left goes into the stat you pick, or is kept.

The orange line shows what the next level-up will do. With *Add points after a level-up* on, the
bot opens the stat window (key S, or yours) on its way between two floors after a level-up, checks
the numbers after every click and closes it. *Add points now* does it at once. Points can't be
taken back, so look at the goals before you turn it on.

### Rotation modes

On **Training > Floors**, for training on one map:

- **Rotate fast** - laps over the floors where monsters spawn and moves on as soon as a floor
  looks empty. Good when monsters are weak.
- **Clear each floor** - fights every monster it meets, also on floors it passes through, and
  walks each floor before moving on. Takes fewer hits.
- **Stay on chosen floors** - click floors on the map there (in the order to walk
  them). It goes to the next floor 1 second after the last kill on one, or after 45 seconds on
  it, and on the way fights only what's in the way. Nothing picked = the floor it starts on.
  Knocked off, it fights its way back. Choose another map in the list to set it up before you go
  there.
- **Off** - no laps; it goes wherever it sees monsters.

### Get to 21

For a new character: quests, training and travel from the first map to level 21, in 15 stages.
Press **Start Get to 21** on its page with the character logged in. It reads the map and carries on
from the stage that belongs there, so you can stop and start it anywhere; what is done is
remembered per character.

- In the game, set jump to Space, moving to the arrow keys, NPC chat to N, character stats to S
  and the quest log to Q. Keep the minimap open and the quest helper expanded.
- It fights only where it trains. Between maps and quest NPCs it walks past monsters, and rests on
  a quiet ledge when HP is low.
- Up to Mushroom Garden (the last stage) it rests instead of drinking potions. There it uses the
  potions, skill and monster choices of the profile named on its page.
- Pick the **First job** at the top of its page. Warrior: from Lith Harbor the taxi to Perion, two quests
  there and Dances with Balrog. Mage: the taxi to Ellinia and up to Grendel the Really Old in the Magic
  Library, at the very top. Then the cab to Henesys (on foot if that doesn't work) and on to Mushroom Garden.
  The game doesn't let you change a job later. With none picked it stops in Lith Harbor.
- If you changed job yourself, press Start in any town: it goes on to Mushroom Garden.
- A mage uses the attack skill and range of the class *mage* in that profile (Character page), on everything
  but the monsters set to Skip. It never uses its normal attack: when MP runs out it leaves the monsters
  alone, goes straight to a safe ledge and rests. MP potions are worth it: a rest takes 5 to 6 minutes.
- It adds no stat points. Put them in yourself, or stop it and press *Add points now* on the Character page.
- If the character dies it revives, heals up in town and walks back.
- Stages 1-13 and the mage's stage 14 have been played in the game with the current hunting loop. The
  warrior's stage 14 was last played with the one before it. Stage 15 has been started with a mage (level
  10 to 13), not yet played to 21. Keep an eye on those.
- **Known problem:** it believes a single misread of the quest helper. On The Field West of Amherst
  it can leave without the Orange Mushroom Cap; if that happens, look at the quest helper and get
  the cap yourself.

### Buffs

Up to three buffs, each with a key and a time in seconds (blank or 0 = off). The time varies a
little each cast (150 s becomes 140-160 s) so it isn't the exact same gap every time.

### Discord alerts (optional)

Paste a Discord webhook URL as `"discord_webhook"` in `settings.json` (made the first time you
save). The bot sends a message with a screenshot when an event pop-up appears or the game
window closes.
**The webhook is a secret: never share `settings.json`.**

### When something goes wrong

- *"can't see the character"*: something covers the name tag, or the window is not the size
  the bot was made for: choose **1366x768** in the game's options, windowed (1382x806 with its frame).
  At any other size, 1280x720 too, it looks for the HP bar and your name in the wrong places.
- It doesn't press keys: the Interception driver isn't installed, or you didn't restart.
- It walks into walls or misses jumps on a new map: let it run a while, it learns which moves
  work; or fix it under Advanced > Learned map.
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
2. **Look after itself** - potions, buff timers, resting (`hunt.py`); `watch.py` notices death,
   other players and runes, and `alert.py` sounds the alarm for event pop-ups.
3. **Fight** - the nearest real monster on our floor: walk into range, hold the attack key until
   it's dead. The game starts a swing on a key *press*, so while the key is held it is sent again
   and again, as a keyboard does (`keep_swinging` in `controller.py`). A kill counts when a "You
   received EXP" message appears (`loot.py`).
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
| `ui/` | the pages of the window |
| `training/` | building datasets, labelling and training the detector |
| `tests/` | the automatic tests (below) |
| `tools/` | `sim.py` (offline simulator, below); `test_climb.py`, `test_rope.py` and `calibrate_jumps.py` move the character in the running game to try climbs, ropes and jumps; `mouse.py` (the mouse, for `get21.py`) |
| `layouts/` | what the bot knows per map (learned moves, your corrections, kill tallies) and `layouts/wz/`, the map data read from the game |
| `templates/` | small pictures the bot matches (damage digits, rope) and pictures read from the game |
| `runs/detect/runs/` | trained detector models (`maple13a` is the one in use) |
| `logs/`, `recordings/` | run logs and video clips (not uploaded) |

Scripts in `bot/` and `training/` are run from the main folder, e.g. `python bot/wzmaps.py export`
or `python training/train.py`.

### Main files (in `bot/`)

| file | what it does |
|---|---|
| `../app.py` | the Mesos Watch window: header, sidebar, profiles, hotkeys, starts the training. `python app.py --minutes=N` runs without a window. |
| `../ui/` | its pages: `home.py`, `training.py`, `person.py` (Character), `get21page.py`, `settings.py`, `advanced.py`; `keypad.py` (the click keys' window); `theme.py` (colours and building blocks) on `widgets.py` (buttons, switches, sliders..., drawn with Tkinter, which comes with Python); `config.py` (settings.json, profiles, and handing them to the bot). |
| `session.py` | one training session: the maps of the plan in turn, how long on each, the trips between them. |
| `brain.py` | the hunting loop: look, decide (fight / loot / move on), act. |
| `hunt.py` | what the loop stands on (`Hunter`): telling real monsters from misreadings, kill counting, buffs, resting, channel changes, unsticking. |
| `stage_brain.py` | the same loop for Get to 21's stages and for fights on trips. |
| `get21.py` | Get to 21: the stages, their quests and NPC talks, dying and coming back. |
| `character.py` | who is playing: name, job and level off the status bar, and what is remembered per character. |
| `abilities.py` | stat goals: how to split the points, reading the stat window, clicking them in. |
| `explore.py` | moving around the map: rotation modes, floor sweeps, executing moves (walk, jump, climb, drop...). |
| `worldmap.py` | the map graph: floors, moves that worked/failed, route planning. |
| `mapgraph.py` | `Platform` and the rules for which moves exist between floors. |
| `nav.py` | map identity, minimap/screen scale, climbing ropes and ladders. |
| `moves.py`, `game_physics.py` | jump measurements and landing prediction. |
| `controller.py` | keys through Interception, walking to a minimap x, attacks and skills. |
| `capture.py` | screen grabs, minimap, player dot, HP/MP/EXP bars, OCR. |
| `minimapview.py`, `screenpos.py`, `screenfloor.py` | where we are, more exactly than the minimap dot: scrolling minimaps, the position from the scenery, the floor from the ledges on screen. |
| `detect.py` | the YOLO detector and its filters. |
| `dmg_numbers.py`, `drop_match.py`, `ropes.py` | things found by their exact game picture: damage numbers, drops, ropes. |
| `expmeter.py` | how fast the EXP bar fills, whoever plays (the line under the bars). |
| `keypad.py` | what the click keys press: held keys, and the moves (drop, running jump, rope) as combos. |
| `loot.py` | OCR of the chat: EXP messages (kills) and loot. |
| `wzmaps.py`, `wzread.py` | reads map layouts, ropes, portals and spawns from the game's WZ files into `layouts/wz/`. |
| `wz_sprites.py`, `wz_items.py`, `weapon_reach.py` | the same for monster pictures, item pictures and how far each weapon hits. |
| `floorpick.py` | data for the floor picker (Training > Floors). |
| `travel.py` | walking between maps through portals: Up once on the spot, and only if that misses across it with Up held. |
| `files.py` | saves the bot's JSON files so that none is left cut off, and keeps log lines whole when several threads print. |
| `watch.py`, `alert.py` | safety checks, sound and Discord alerts. |
| `maphints.py` | what the Learned map page reads and writes: the bot's current map, learned floors and your corrections. |
| `learn_ui.py` | the Fix detections page. |
| `record_clip.py` | records the game window to `recordings/`. |

### Extending it

- **Another class** - `PROFILES` in `ui/config.py` and `profiles` in the settings (inside each named
  profile, under the Class picker): attack range, skill key, when to use it (MP), chair. A class in `MELEE` can take its
  range from the weapon (`bot/weapon_reach.py`); for any other the window asks only for a distance.
- **A new map** - nothing to do if the game data was read: the layout comes from `layouts/wz/`.
  Hunting quality depends on the detector knowing that map's monsters (see training).
- **Moves the bot gets wrong** - mark a rope or move as dead/works under Advanced > Learned map; corrections
  go to `layouts/<map>_hints.json` and the running bot picks them up.
- **Tuning** - constants are at the top of `bot/brain.py`, `bot/hunt.py` and `bot/explore.py`, each with a
  comment on why it has that value.
- **Debugging a run** - read the newest `logs/hunt_*.log` (`stats:` at the end); `logs/live_map.png`
  shows the map the bot believes in.

---

### Tests

```
python tests/run.py                 # all of them, about 10 seconds
python tests/run.py rounds quests   # only tests/test_rounds.py and tests/test_quests.py
```

No game needed, no keys pressed, nothing of the bot's own files changed. Most tests let the bot's
real code play the simulator's fake game: attacking, hunting, trips, resting, rounds over a
monster's floors, planning routes, the training plan, stat goals, Get to 21's quests, the app's window. `test_project.py` checks
that every file compiles, that this README names files that exist, and that nothing private
(settings, name tags, webhook) is about to be uploaded. Tests on real maps are skipped without the
game's map data (step 4). Run them after every change; when the bot does something wrong in the
game, add a test for it to the file it belongs in - `fake.py` has what they share.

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
--log run.log --picture run.png` looks at one run closely. A jump or climb is a flat 1-3 s and
always works, so it tests the bot's decisions, not its movement. It is only as right as what it
assumes about the game: it once let a held key swing by itself, which hid that the real bot stood
still between swings. When live and simulated runs disagree, believe the live one.

## Training the detector

The included model (`runs/detect/runs/maple13a/weights/best.pt`) knows the monsters of the maps
it was trained on (Victoria Island areas around Henesys, Kerning City, Perion, Ellinia). On new
maps or monsters it needs more training. You need the game's `Data` folder (step 4).

1. **Collect frames** - hunt on the new map; the bot saves frames it was unsure about to
   `dataset_raw/review/`. `python training/grab_frames.py` saves frames while you play yourself.
2. **Label them** - open **Advanced > Fix detections**: each frame shows the model's boxes. *Correct* if
   they're right, otherwise delete wrong boxes, drag new ones, pick the class, *Save*.
   (`python training/label_tool.py` is the older full labelling tool.)
3. **Monster pictures from the game** - `python bot/wz_sprites.py` cuts every monster's animation
   frames out of the game data; `training/build_dataset*.py` paste them onto real frames to make more
   training data (`build_dataset13.py` is the latest and shows how).
4. **Train** - `python training/train.py 60 --from runs/detect/runs/maple13a/weights/best.pt --data <dataset yaml> --name maple14`
   (CPU works but takes hours; with an AMD/NVIDIA GPU use a GPU build of PyTorch and add
   `--device 0`). Scripts that train must keep the `if __name__ == "__main__":` guard on Windows.
5. **Use it** - pick the new model under Advanced > Tools (*Monster detector*).

Retrain rather than loosening the detector's filters: most false monsters are players, pets
or scenery the model hasn't seen.

---

## Privacy

`settings.json` (keys, character names, Discord webhook), `logs/` and `recordings/` (other
players' names), `templates/nametag_*` / `chair_*` and `layouts/physics_*` (your characters) are in
`.gitignore`.
Keep it that way.
