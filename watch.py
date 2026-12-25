"""Reachy Mini Grinch Watch. Run 'python watch.py --help' for modes."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from grounding import ROOT, Box, Detector, setup
from patrol import Patrol

SOUND = ROOT / "assets" / "alert.wav"
VOICE = ROOT / "assets" / "voice-alert.mp3"
WINDOW = "Reachy Mini | Grinch Watch"
DEFAULT_ZONE = Box(0.1, 0.50, 0.8, 0.47)


def region(image, box):
    x1, y1, x2, y2 = box.pixels(image)
    return image[y1:y2, x1:x2]


def changed(frame, background, *, jitter=False):
    """Compare against the armed scene, suppressing global brightness changes."""
    if jitter:
        # Allow slight return-position error near high-contrast edges.
        kernel = np.ones((5, 5), np.uint8)
        above = cv2.subtract(frame, cv2.dilate(background, kernel))
        below = cv2.subtract(cv2.erode(background, kernel), frame)
        delta = cv2.max(above, below).max(axis=2)
    else:
        delta = cv2.absdiff(frame, background).max(axis=2)
    mask = (delta > 38).astype(np.uint8)
    if mask.mean() > 0.80:
        return None
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def wearer(detections, zone, movement=None):
    """Return one unambiguous person and mask, or abstain."""
    matches = []
    for mask in detections["mask"]:
        if movement is not None:
            patch = region(movement, mask)
            if not patch.size or patch.mean() < 0.12:
                continue
        for head in detections["head"]:
            if head.iou(mask) < 0.28:
                continue
            owners = []
            for person in detections["person"]:
                if head.overlap(person) < 0.70 * head.w * head.h:
                    continue
                if head.center[1] > person.y + 0.55 * person.h:
                    continue
                # A close visitor's torso can fall below the camera frame.
                close_up = (
                    person.y + person.h >= 0.97
                    and head.h >= 0.55
                    and head.iou(mask) >= 0.60
                    and mask.score >= 0.34
                )
                if mask.h > 0.76 * person.h and not close_up:
                    continue
                owners.append(person)
            if len(owners) != 1:
                continue
            person = owners[0]
            if person.overlap(zone) < 0.04 * person.w * person.h:
                continue
            if movement is not None:
                inside = np.zeros_like(movement)
                region(inside, zone)[:] = 1
                active = region(movement & inside, person).sum()
                if active < 0.01 * region(movement, zone).size:
                    continue
            matches.append((person, mask))
    return matches[0] if len(matches) == 1 else None


class Alarm:
    """Only count fresh observations of a spatially consistent visitor."""

    def __init__(self, window=6):
        self.window = window
        self.history = deque(maxlen=5)
        self.last = None
        self.fired = None
        self.alert_view = None
        self.clear_since = None

    def clear(self, now, view=None):
        self.history.clear()
        self.last = None
        if self.alert_view is not None and view != self.alert_view:
            # A visitor outside this view may still be in the alert view.
            self.clear_since = None
            return
        if self.clear_since is None:
            self.clear_since = now
        if (
            self.fired is not None
            and now - self.fired >= 15
            and now - self.clear_since >= 3
        ):
            self.fired = self.alert_view = None

    def observe(self, now, match, view=None):
        self.clear_since = None
        if self.fired is not None:
            return False
        if self.history and now <= self.history[-1][0]:
            return False
        if match and self.last:
            person, mask = match
            if person.iou(self.last[0]) < 0.35 or mask.iou(self.last[1]) < 0.12:
                self.history.clear()
        if match:
            self.last = match
        self.history.append((now, bool(match)))
        if sum(hit for t, hit in self.history if now - t <= self.window) >= 3:
            self.fired = now
            self.alert_view = view
            return True
        return False


def annotate(frame, detections):
    colors = {"person": (220, 180, 60), "head": (50, 210, 240), "mask": (60, 240, 95)}
    for label, boxes in detections.items():
        for box in boxes:
            x, y, r, b = box.pixels(frame)
            cv2.rectangle(frame, (x, y), (r, b), colors[label], 2)
            cv2.putText(
                frame,
                f"{label} {box.score:.2f}",
                (x, max(16, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                colors[label],
                2,
            )


def evaluate(folder, threshold):
    files = sorted(
        p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not files:
        raise ValueError(
            f"No JPEG or PNG images in {folder}. Add full scenes before evaluating."
        )
    detector = Detector(threshold)
    counts = dict(TP=0, FN=0, FP=0, TN=0)
    times = []
    for path in files:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Unreadable image {path.name}")
        start = monotonic()
        detections = detector.detect(frame, all_queries=True)
        times.append(monotonic() - start)
        match = wearer(detections, Box(0, 0, 1, 1))
        outcome = "candidate" if match else "quiet"
        if path.name.lower().startswith(("yes-", "no-")):
            positive = path.name.lower().startswith("yes-")
            key = ("TP" if match else "FN") if positive else ("FP" if match else "TN")
            counts[key] += 1
            outcome += f" {key}"
        scores = " ".join(
            f"{k}={max((b.score for b in v), default=0):.2f}"
            for k, v in detections.items()
        )
        print(f"{path.name}  {outcome}  {scores}  {times[-1]:.2f}s", flush=True)
    print("Labeled stills:", counts, f"Median time {np.median(times):.2f}s")
    print(
        "Single images check appearance and placement only. Rehearse movement separately."
    )


def play(mini):
    try:
        if getattr(mini.media, "audio", None) is None:
            raise RuntimeError("Reachy audio unavailable")
        mini.media.play_sound(str(VOICE if VOICE.is_file() else SOUND))
    except Exception as exc:
        print(f"Audio fault: {exc}", flush=True)
        return False
    return True


def brightness_table(gamma):
    return np.rint(255 * (np.arange(256) / 255) ** (1 / gamma)).astype(np.uint8)


def low_light_table(frame):
    # Estimate once per arming so a visitor cannot change the background exposure.
    sample = frame[::8, ::8]
    black, white = np.percentile(sample, (1, 99))
    black = min(black, 24)
    span = max(40, white - black)
    levels = np.clip((np.arange(256) - black) / span, 0, 1)
    return np.rint(255 * levels ** 0.55).astype(np.uint8)


def live(mini, detector, zone, window=6, pan=14, gamma=1.0, low_light=False):
    """Capture and controls stay responsive while one model job runs."""
    table = brightness_table(gamma)
    diagnostic = ""
    max_age = min(3, window) if window <= 10 else window / 3
    muted = True
    alarm = Alarm(window)
    previous = job = None
    last_frame = monotonic()
    epoch = 0
    audio_fault = False
    status = ""
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 720)
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        ThreadPoolExecutor(max_workers=1) as motors,
    ):
        patrol = Patrol(mini, motors, pan, window)
        while True:
            raw = mini.media.get_frame()
            now = monotonic()
            if now - last_frame > 2:
                raise RuntimeError(
                    "Camera offline or frozen. Watch stopped. Reconnect and re-arm."
                )
            fresh = raw is not None and (
                previous is None or not np.array_equal(previous, raw)
            )
            if fresh:
                last_frame = now
                previous = raw.copy()
            if previous is None:
                if cv2.waitKey(30) & 255 in (27, ord("q")):
                    break
                continue
            frame = cv2.resize(previous, (640, 480))
            if low_light and not patrol.active:
                table = low_light_table(frame)
            if low_light or gamma != 1:
                frame = cv2.LUT(frame, table)
            small = cv2.GaussianBlur(frame, (7, 7), 0)
            if fresh:
                background = patrol.background(now, small)
                if background is not None:
                    move = changed(small, background, jitter=bool(pan))
                    if move is None:
                        patrol.disarm()
                        status = "Scene changed - re-arm"
                    else:
                        motion = region(move, zone).mean() >= 0.01
                        if motion:
                            alarm.clear_since = None
                            status = "Motion near gifts"
                        else:
                            if alarm.clear_since is None:
                                epoch += 1
                            alarm.clear(now, patrol.view)
                            status = "Clear"
                        patrol.inspect(
                            now, motion,
                            candidate=alarm.fired is None and any(hit for _, hit in alarm.history),
                            checking_first=job is not None and not alarm.history
                            and pending[0] == patrol.generation and pending[1] == epoch,
                        )
                        if patrol.phase != "ARMED":
                            # Discard observations from this angle, but keep the alert cooldown.
                            alarm.history.clear()
                            alarm.last = alarm.clear_since = None
                            diagnostic = ""
                            status = ""
                        elif (
                            motion
                            and detector is not None
                            and job is None
                            and alarm.fired is None
                        ):
                            image = cv2.LUT(previous, table) if low_light or gamma != 1 else previous
                            job = pool.submit(detector.detect, image)
                            pending = patrol.generation, epoch, now, move
            if fresh and job is not None and job.done():
                results = job.result()
                job = None
                generation, version, captured, movement = pending
                if (
                    generation == patrol.generation
                    and version == epoch
                    and patrol.phase == "ARMED"
                ):
                    annotate(frame, results)
                    counts = " ".join(f"{k}={len(v)}" for k, v in results.items())
                    if not results["mask"]:
                        counts = "mask=0 (person/head skipped)"
                    match = wearer(results, zone, movement)
                    stale = now - captured > max_age
                    outcome = "stale" if stale else ("match" if match else "no match")
                    diagnostic = f"{now - captured:.1f}s {counts} {outcome}"
                    if stale or window > 10:
                        print(diagnostic, flush=True)
                    if not stale and alarm.observe(captured, match, patrol.view):
                        print("Possible Grinch near presents!", flush=True)
                        patrol.alert()
                        if not muted:
                            audio_fault = not play(mini)
            if patrol.phase == "ALERT":
                status = "GRINCH ALERT!"
            elif patrol.phase == "ARMED" and alarm.fired is not None:
                status = f"GRINCH ALERT - waiting for clear {alarm.alert_view} view"
            x, y, r, b = zone.pixels(frame)
            cv2.rectangle(frame, (x, y), (r, b), (250, 187, 55), 2)
            mode = (
                "MOTION ONLY"
                if detector is None
                else ("MUTED" if muted else "SOUND ON")
            )
            keys = "A arm / D disarm / Q quit"
            if detector is not None:
                keys += " / M mute / T test sound"
            if patrol.calibrating:
                status = f"Learning views ({len(patrol.backgrounds)}/{3 if pan else 1}) - keep scene clear"
            lines = [f"{patrol.phase}  {patrol.view.upper()}  {mode}", keys, status]
            if not pan:
                lines.append("Scanning OFF - press P to arm 14 degree patrol")
            elif patrol.phase == "ARMED":
                lines.append(f"Next turn in {max(0, patrol.turn_due - now):.1f}s")
            elif patrol.phase == "DISARMED":
                lines.append(f"Patrol ready - {pan:g} degrees each side")
            if patrol.phase == "DISARMED":
                lines.append("R test alarm movement" + (" (M toggles voice)" if detector else ""))
            elif patrol.phase == "REHEARSAL":
                lines[2] = "Testing alarm movement - D stops"
            if low_light:
                lines[0] += "  LOW LIGHT"
            if detector is not None:
                lines.append(diagnostic or ("Checking..." if job else ""))
            if audio_fault:
                lines.append("Audio fault - see console")
            for i, line in enumerate(lines):
                cv2.putText(
                    frame,
                    line,
                    (10, 22 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.53,
                    (0, 0, 0),
                    4,
                )
                cv2.putText(
                    frame,
                    line,
                    (10, 22 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.53,
                    (255, 255, 255),
                    1,
                )
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(20) & 255
            if (
                key in (27, ord("q"))
                or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
            ):
                patrol.disarm()
                break
            if key == ord("m") and detector is not None:
                muted = not muted
            if key == ord("r") and patrol.alert(rehearsal=True):
                if not muted:
                    audio_fault = not play(mini)
            if key == ord("t") and not patrol.active and detector is not None:
                audio_fault = not play(mini)
            if key == ord("p") and not pan and patrol.phase in ("DISARMED", "ARMED"):
                pan = patrol.angle = 14
                key = ord("a")
            if key in (ord("a"), ord("d")):
                diagnostic = ""
                alarm, status = Alarm(window), ""
                if key == ord("a"):
                    patrol.arm(monotonic())
                else:
                    patrol.disarm()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser(
        "setup", help="download pinned public weights and run an inference check"
    )
    commands.add_parser(
        "check", help="run local inference on a blank image without network or robot"
    )
    evaluate_cmd = commands.add_parser(
        "evaluate", help="score full-scene photos locally"
    )
    evaluate_cmd.add_argument(
        "folder", type=Path, nargs="?", default=ROOT / "photos/test"
    )
    live_cmd = commands.add_parser(
        "live", help="use Reachy's camera, initially disarmed and muted"
    )
    live_cmd.add_argument(
        "--zone",
        type=float,
        nargs=4,
        default=(0.1, 0.50, 0.8, 0.47),
        metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"),
    )
    live_cmd.add_argument(
        "--window",
        type=float,
        default=6,
        help="seconds to collect 3 of 5 detections. Above 10, accept results up to one third of the window old",
    )
    live_cmd.add_argument(
        "--pan",
        type=float,
        default=14,
        help="patrol degrees per side, 0 disables scanning but keeps alarm motion (max 18)",
    )
    live_cmd.add_argument(
        "--motion-only",
        action="store_true",
        help="rehearse patrol and motion with no model, mask alerts or audio",
    )
    live_cmd.add_argument("--host", help="specific Wireless robot hostname or IP")
    for cmd in (evaluate_cmd, live_cmd):
        cmd.add_argument(
            "--threshold", type=float, default=0.23, help="mask word score, default .23"
        )
    lighting = live_cmd.add_mutually_exclusive_group()
    lighting.add_argument("--gamma", type=float, default=1, help="1 unchanged, 2 brightens shadows")
    lighting.add_argument("--low-light", action="store_true", help="stretch dark camera levels and lock them on arm")
    args = parser.parse_args()
    if args.mode in {"setup", "check"}:
        if args.mode == "setup":
            print(
                "Downloading public Grounding DINO Tiny files (~204 MB)...", flush=True
            )
            setup()
        detector = Detector()
        start = monotonic()
        result = detector.detect(np.zeros((480, 640, 3), np.uint8), all_queries=True)
        if wearer(result, DEFAULT_ZONE):
            raise RuntimeError("Unexpected positive on blank image")
        print(
            f"Blank image inference passed in {monotonic() - start:.2f}s. Test real photos next."
        )
        return
    if not 0 < args.threshold < 1:
        parser.error("Choose a threshold between 0 and 1")
    if args.mode == "evaluate":
        evaluate(args.folder, args.threshold)
        return
    if not 1 <= args.gamma <= 3:
        parser.error("Choose gamma from 1 to 3")
    if not 1 <= args.window <= 30:
        parser.error("Choose a window of 1 to 30 seconds")
    x, y, w, h = args.zone
    if not (0 <= x < x + w <= 1 and 0 <= y < y + h <= 1 and w >= 0.05 and h >= 0.05):
        parser.error(
            "Choose a normalized rectangle within the frame, at least 5% on each side"
        )
    if not 0 <= args.pan <= 18:
        parser.error("Choose a pan angle from 0 to 18 degrees")
    detector = None if args.motion_only else Detector(args.threshold)
    from reachy_mini import ReachyMini

    options = dict(connection_mode="network", host=args.host) if args.host else {}
    try:
        with ReachyMini(**options) as mini:
            live(mini, detector, Box(x, y, w, h), args.window, args.pan, args.gamma, args.low_light)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as error:
        raise SystemExit(f"Grinch Watch stopped: {error}") from error
