"""How fast the EXP bar fills, from looks at the bar alone: works whoever plays, the bot or you."""
import collections
import threading


class ExpMeter:
    """add() every look, read() for the numbers. EXP counts in levels: 1.0 = one whole bar."""
    WINDOW = 15 * 60       # s the speed is measured over: the hunting now, not the walk before it
    LEAST = 60             # s of looks before there's a speed at all
    GONE = 5 * 60          # s without the bar (game closed): a new start
    DEATH = 0.12           # of a bar: a death takes up to 10%. A bigger drop is a level-up

    def __init__(self):
        self.lock = threading.Lock()
        self.start(None)

    def start(self, name):
        self.name, self.last, self.gained, self.odd = name, None, 0.0, None
        self.looks = collections.deque()                       # (time, gained so far)

    def add(self, name, exp, now):
        if exp is None:
            return
        with self.lock:
            if (name and self.name and name != self.name) or (self.looks and now - self.looks[-1][0] > self.GONE):
                self.start(name)
            self.name = name or self.name
            if self.last is not None:
                step = exp - self.last
                if abs(step) > self.DEATH and (self.odd is None or abs(exp - self.odd) > self.DEATH / 2):
                    self.odd = exp                             # (one look may be wrong: believed at the second)
                    return
                if step > 0:
                    self.gained += step
                elif step < -self.DEATH:
                    self.gained += 1 - self.last + exp
            self.last, self.odd = exp, None
            self.looks.append((now, self.gained))
            while len(self.looks) > 2 and self.looks[1][0] <= now - self.WINDOW:
                self.looks.popleft()

    def read(self):
        """(bars an hour or None: too early, bars gained since the start)"""
        with self.lock:
            if not self.looks:
                return None, 0.0
            (t0, g0), (t1, g1) = self.looks[0], self.looks[-1]
            return (g1 - g0) / (t1 - t0) * 3600 if t1 - t0 >= self.LEAST else None, self.gained
