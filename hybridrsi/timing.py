"""Single leader wall clock. Nested work is charged only to the innermost stage."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import json
import time


active_timer = ContextVar("active_timer", default=None)


class Timing:
    def __init__(self, path, clock=time.monotonic):
        self.path, self.clock = path, clock
        self.start = self.last = clock()
        self.totals = Counter()
        self.stage = "coordination"
        self.attempt = 0

    def change(self, stage):
        now = self.clock()
        self.totals[self.stage] += now - self.last
        self.last, self.stage = now, stage

    @contextmanager
    def measure(self, stage):
        previous = self.stage
        self.change(stage)
        begin = self.last
        before = self.totals[stage]
        token = active_timer.set(self)
        ok = False
        try:
            yield
            ok = True
        finally:
            active_timer.reset(token)
            self.change(previous)
            if self.path:
                with self.path.open("a", encoding="utf8") as f:
                    print(json.dumps(dict(stage=stage, attempt=self.attempt, ok=ok,
                        start_s=begin-self.start, inclusive_s=self.last-begin,
                        exclusive_s=self.totals[stage]-before)), file=f)

    def summary(self):
        self.change(self.stage)
        return {key: dict(seconds=s, percent=100*s/max(self.last-self.start, 1e-12))
                for key, s in self.totals.items()}
