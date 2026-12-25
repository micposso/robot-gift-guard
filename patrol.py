"""Head and antenna motion starts only on arm or explicit rehearsal."""

import numpy as np

# Never jump straight from one side of the tree to the other.
ROUTE = ("center", "left", "center", "right")
TURN = 1.05
SETTLE = 0.45
MOTION_HOLD = 5.0
# Right and left servos are mirrored. Keep the SDK's awake stance at center.
PATROL_ANTENNAS = {"center": (-10, 10), "left": (-30, 14), "right": (-14, 30)}

# Yaw, pitch, lift (mm), (right, left) antennas. All angles in degrees.
# Perk up on the upward nods and fan out on the downward beats.
ALERT_BEATS = (
    (0, -9, 6, (-10, 10)),
    (12, 6, -3, (-40, 26)),
    (0, -9, 6, (-10, 10)),
    (-12, 6, -3, (-26, 40)),
    (0, -9, 6, (-10, 10)),
    (8, 5, -3, (-38, 38)),
)


def lookout(view, angle):
    """Use absolute poses so repeated sweeps cannot accumulate rotation."""
    from reachy_mini.utils import create_head_pose

    side = {"left": 1, "center": 0, "right": -1}[view]
    head = create_head_pose(yaw=side * angle, roll=-side * 2, degrees=True)
    return head, np.deg2rad(PATROL_ANTENNAS[view])


def look(mini, view, angle):
    head, antennas = lookout(view, angle)
    mini.goto_target(head=head, antennas=antennas, body_yaw=None, duration=TURN)


class Patrol:
    """Drive a single head movement at a time, independently of inference."""

    def __init__(self, mini, pool, angle, window):
        self.mini = mini
        self.pool = pool
        self.angle = angle
        self.max_hold = max(10, window + 3)
        self.turn = None
        self.beats = iter(())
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
        self.beats = iter(())
        self.generation += 1
        self.phase = "DISARMED"
        self.active = False
        self.backgrounds.clear()
        self.samples.clear()
        if self.turn is not None:
            self.turn.cancel()  # A short turn already sent to the daemon may finish.

    def alert(self, *, rehearsal=False):
        from reachy_mini.utils import create_head_pose

        if self.phase != ("DISARMED" if rehearsal else "ARMED") or self.turn is not None:
            return False
        if rehearsal or not self.angle:
            origin = (
                self.mini.get_current_head_pose().copy(),
                self.mini.get_present_antenna_joint_positions().copy(),
            )
        else:
            origin = lookout(self.view, self.angle)
        self.generation += 1
        self.phase = "REHEARSAL" if rehearsal else "ALERT"
        poses = [
            (create_head_pose(yaw=y, pitch=p, z=z, mm=True, degrees=True),
             np.deg2rad(antennas))
            for y, p, z, antennas in ALERT_BEATS
        ]
        self.beats = iter([*poses, origin])
        self._next_beat()
        return True

    def _next_beat(self):
        beat = next(self.beats, None)
        if beat is not None:
            head, antennas = beat
            self.turn = self.pool.submit(
                self.mini.goto_target, head=head, antennas=antennas,
                body_yaw=None, duration=0.70,
            )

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
        if self.turn is not None:
            self.phase = "WAITING"
        elif not self.angle:
            self.phase = "CALIBRATING"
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
            if self.phase in ("ALERT", "REHEARSAL"):
                self._next_beat()
                if self.turn is not None:
                    return None
                if self.phase == "REHEARSAL":
                    self.phase = "DISARMED"
                    return None
                self.first_motion = self.last_motion = None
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

    def inspect(self, now, motion, *, candidate=False, checking_first=False):
        """Give the detector time to confirm a visitor without parking on noise."""
        if not self.angle or self.phase != "ARMED":
            return
        dwell = 3.5 if self.view == "center" else 3.2
        self.turn_due = self.since + dwell
        if motion:
            if self.first_motion is None:
                self.first_motion = now
            self.last_motion = now
        if self.first_motion is not None:
            # Allow a slow first inference, then reserve the full window for a match.
            limit = self.max_hold if candidate else MOTION_HOLD
            if checking_first and not candidate:
                limit = min(self.max_hold, 10.5)
            hold_until = self.first_motion + limit
            if not motion:
                hold_until = min(hold_until, self.last_motion + 3)
            self.turn_due = max(self.turn_due, hold_until)
        if now >= self.turn_due:
            self.advance(now)
