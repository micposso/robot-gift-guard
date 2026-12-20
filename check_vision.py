"""Offline feasibility check using synthetic BGR frames. No camera or robot access."""

from collections import deque

import cv2
import numpy as np


def green_change(reference, previous, frame):
    """Inputs are cropped to the gift area. Thresholds are illustrative."""
    difference = cv2.absdiff(reference, frame).max(axis=2)
    recent_change = cv2.absdiff(previous, frame).max(axis=2)
    moving = np.uint8((difference > 35) & (recent_change > 25)) * 255
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (35, 70, 60), (85, 255, 255))
    overlap = cv2.bitwise_and(moving, green)
    _, _, stats, _ = cv2.connectedComponentsWithStats(overlap)
    return any(area >= overlap.size * 0.01 for area in stats[1:, cv2.CC_STAT_AREA])


def demo():
    scene = np.full((120, 160, 3), 95, dtype=np.uint8)
    scene[:45] = (15, 125, 20)  # Stationary tree outside the gift area.
    scene[60:100, :25] = (20, 170, 30)  # Green wrapping inside it.
    gifts = np.s_[45:, :]
    green = (45, 200, 95)
    red = (20, 20, 195)
    cases = [
        ("Still tree and green gifts", None, 65, 0, 20, False),
        ("Red sleeve beside green wrapping", red, 65, 5, 50, False),
        ("Green above the gift area", green, 10, 5, 20, False),
        ("One-frame green flash", green, 65, 1, 20, False),
        ("Moving green prop", green, 65, 5, 20, True),
        ("Same green on ordinary clothing", green, 65, 5, 50, True),
    ]
    for label, color, y, duration, width, expected in cases:
        recent = deque(maxlen=5)
        previous = scene
        for t in range(5):
            frame = scene.copy()
            x = 40 + 6 * t
            if t < duration:
                frame[y:y + 20, x:x + width] = color
            recent.append(green_change(scene[gifts], previous[gifts], frame[gifts]))
            previous = frame
        detected = sum(recent) >= 3
        print(f"{label}: {'candidate' if detected else 'quiet'}")
        if detected != expected:
            raise AssertionError(label)


if __name__ == "__main__":
    demo()
