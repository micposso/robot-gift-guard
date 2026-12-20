"""Repeatable lookouts for the head-mounted camera. No motion until arm()."""

import numpy as np

# Never jump straight from one side of the tree to the other.
ROUTE = ("center", "left", "center", "right")
TURN = 1.05
SETTLE = 0.45


def look(mini, view, angle):
    """Use absolute poses so repeated sweeps cannot accumulate rotation."""
    from reachy_mini.utils import create_head_pose

    side = {"left": 1, "center": 0, "right": -1}[view]
    pose = create_head_pose(yaw=side * angle, roll=-side * 2, degrees=True)
    mini.goto_target(head=pose, body_yaw=None, duration=TURN)


class Patrol:
    """Drive a single head movement at a time, independently of inference."""

    def __init__(self, mini, pool, angle, window):
        self.mini = mini
        self.pool = pool
        self.angle = angle
        self.max_hold = max(10, window + 3)
        self.turn = None
        self.index = 0
        self.active = False
        self.generation = 0
        self.phase = "DISARMED"
        self.backgrounds = {}
        self.samples = []

    @property
    def view(self):
        return ROUTE[self.index] if self.angle else "fixed"

    @property
    def calibrating(self):
        return self.active and len(self.backgrounds) < (3 if self.angle else 1)

    def disarm(self):
        self.generation += 1
        self.phase = "DISARMED"
        self.active = False
        self.backgrounds.clear()
        self.samples.clear()
        if self.turn is not None:
            self.turn.cancel()  # A short turn already sent to the daemon may finish.

    def arm(self, now):
        self.disarm()
        self.active = True
        self.index = 0
        self._start_view(now)

    def _start_view(self, now):
        self.generation += 1
        self.samples.clear()
        self.first_motion = None
        self.last_motion = None
        self.since = now
        if not self.angle:
            self.phase = "CALIBRATING"
        elif self.turn is not None:
            self.phase = "WAITING"
        else:
            self.phase = "TURNING"
            self.turn = self.pool.submit(look, self.mini, self.view, self.angle)

    def advance(self, now):
        self.index = (self.index + 1) % len(ROUTE)
        self._start_view(now)

    def background(self, now, image):
        """Called on fresh frames only. Return None throughout a turn or calibration."""
        if self.turn is not None:
            if not self.turn.done():
                return None
            finished, self.turn = self.turn, None
            if not finished.cancelled():
                finished.result()  # Propagate SDK errors instead of using the wrong view.
            if self.phase == "WAITING":
                self._start_view(now)
                return None
            if self.active:
                self.phase, self.since = "SETTLING", now
            return None
        if not self.active:
            return None
        if self.phase == "SETTLING":
            if now - self.since < SETTLE:
                return None
            self.since = now
            if self.calibrating and self.view in self.backgrounds:
                # Pass through the already learned center en route to the other side.
                self.advance(now)
                return None
            self.phase = "ARMED" if self.view in self.backgrounds else "CALIBRATING"
        if self.phase == "CALIBRATING":
            elapsed = now - self.since
            duration = 1.6 if self.angle else 5.0
            if elapsed >= len(self.samples) * 0.2 and len(self.samples) < 25:
                self.samples.append(image.copy())
            if elapsed < duration or len(self.samples) < 5:
                return None
            self.backgrounds[self.view] = np.median(self.samples, axis=0).astype(
                np.uint8
            )
            self.samples.clear()
            if self.calibrating:
                self.advance(now)
                return None
            self.phase, self.since = "ARMED", now
        return self.backgrounds[self.view]

    def inspect(self, now, motion):
        """Pause on activity, then continue even if a displaced gift remains."""
        if not self.angle or self.phase != "ARMED":
            return
        if motion:
            if self.first_motion is None:
                self.first_motion = now
            self.last_motion = now
        if self.first_motion is not None:
            if now - self.first_motion < self.max_hold and now - self.last_motion < 3:
                return
        dwell = 3.5 if self.view == "center" else 3.2
        if now - self.since >= dwell:
            self.advance(now)
