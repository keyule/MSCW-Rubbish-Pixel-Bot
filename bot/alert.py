"""Alerts for when the player needs to take over: a sound on this PC plus a Discord message
(with a screenshot) to the webhook in settings.json ("discord_webhook").

    python bot/alert.py test        -> plays the sound and sends a test message
    python bot/alert.py <image>     -> says whether the pop-up is in that picture
"""
import io
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

SETTINGS = Path(__file__).resolve().parents[1] / "settings.json"
CHECK_EVERY = 2.5          # s between pop-up checks (OCR runs in its own thread)
CHAT_AREA = (290, 640, 865, 760)   # game-frame px (x0, y0, x1, y1): chat lines + input line
WORDS = ("liedetector", "lie detector", "minigamewillstart", "mini-game will start",
             "increasinglytranslucent", "goto a safe place", "gotoasafeplace",
             # the number test (recordings/maple_20261220_055006): "Question in 18 seconds /
             # Answer within 10 seconds" counts down first, then "Type the numbers from
             # SMALLEST TO LARGEST" with a 10 s timer
             "answerwithin", "questionin", "smallesttolargest", "typethenumbers")


def webhook_url():
    try:
        return json.loads(SETTINGS.read_text()).get("discord_webhook") or None
    except Exception:
        return None


def play_sound(times=6):
    """Loud-ish repeating beeps in the background (doesn't block the bot)."""
    def run():
        try:
            import winsound
            for _ in range(times):
                for f in (880, 1320, 880):
                    winsound.Beep(f, 180)
                time.sleep(0.4)
        except Exception:
            print("\a")
    threading.Thread(target=run, daemon=True).start()


def send_discord(text, frame=None, url=None):
    """Post text (and the frame as a .png, RGB array) to the webhook. Returns True if sent."""
    url = url or webhook_url()
    if not url:
        print("[alert] no discord_webhook in settings.json - not sending")
        return False
    import requests
    try:
        files = None
        if frame is not None:
            ok, png = cv2.imencode(".png", np.ascontiguousarray(frame[..., ::-1]))
            if ok:
                files = {"file": ("screen.png", io.BytesIO(png.tobytes()), "image/png")}
        r = requests.post(url, data={"content": text}, files=files,
                          headers={"User-Agent": "MapleBot-alert/1.0"}, timeout=10)
        if r.status_code >= 300:
            print(f"[alert] discord answered {r.status_code}: {r.text[:200]}")
            return False
        return True
    except Exception as e:
        print(f"[alert] couldn't reach discord: {e}")
        return False


def alert(text, frame=None):
    print(f"[alert] {text}")
    play_sound()
    threading.Thread(target=send_discord, args=(text, frame), daemon=True).start()


def mini_game_on(frame):
    """True if the pop-up's text is on screen (OCR of the whole window)."""
    from capture import _ocr_reader
    ocr = _ocr_reader()
    if ocr is None:
        return False
    img = np.ascontiguousarray(frame[..., ::-1]).copy()
    # (blank the chat box: other players' lines like "lie detector again lol" stopped the bot
    # with nothing on screen. The real pop-up sits mid-window, its guide bottom-right - x 890+)
    img[CHAT_AREA[1]:CHAT_AREA[3], CHAT_AREA[0]:CHAT_AREA[2]] = 0
    res, _ = ocr(img)
    text = " ".join(t for _, t, sc in res or [] if float(sc) > 0.5).lower()
    squashed = text.replace(" ", "")
    return any(w.replace(" ", "") in squashed for w in WORDS)


class PopupWatch:
    """Looks for the mini game pop-up every few seconds in its own thread (grabbing its own
    screenshots, so it also works while the bot rests or travels). On finding it, calls
    on_seen(frame) once. The slow OCR never holds up fighting."""

    def __init__(self, hwnd, on_seen):
        self.hwnd, self.on_seen = hwnd, on_seen
        self.seen = None
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def close(self):
        self._stop.set()

    def _run(self):
        from capture import grab
        while not self._stop.wait(CHECK_EVERY):
            try:
                f = grab(self.hwnd)
                if mini_game_on(f):
                    self.seen = f
                    self.on_seen(f)
                    return
            except Exception as e:
                # (once, not every 12 s: when the game window is gone this repeats until the
                # bot notices and stops)
                if str(e) != getattr(self, "_last_err", None):
                    print(f"[alert] pop-up check failed: {e}")
                    self._last_err = str(e)
                self._stop.wait(10)


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        play_sound(2)
        ok = send_discord("Mesos Watch: test alert - alerts will arrive here.")
        print("sent" if ok else "not sent")
        time.sleep(2.5)
    elif sys.argv[1:]:
        img = cv2.imread(sys.argv[1])[..., ::-1]
        print("mini game pop-up:", mini_game_on(img))
