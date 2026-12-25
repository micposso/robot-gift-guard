"""Drive the patrol on a virtual clock without connecting to hardware."""

from concurrent.futures import Future
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from contextlib import ExitStack

import numpy as np
from reachy_mini import ReachyMini

from patrol import Patrol, TURN
from watch import changed, live, DEFAULT_ZONE, Alarm, Box


class Immediate:
    def submit(self, fn, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:
            future.set_exception(exc)
        return future


class PatrolTests(unittest.TestCase):
    def setUp(self):
        self.mini = SimpleNamespace(goto_target=Mock())
        self.patrol = Patrol(self.mini, Immediate(), 14, 6)
        self.pixels = {"left": 80, "center": 0, "right": 180}

    def step(self, t, motion=False):
        p = self.patrol
        level = self.pixels[p.view]
        frame = np.full((6, 8, 3), level, np.uint8)
        bg = p.background(t, frame)
        if bg is not None:
            self.assertTrue(np.all(bg == level))
            p.inspect(t, motion)
        return bg

    def calibrate(self):
        self.patrol.arm(0)
        for i in range(160):
            if self.step(i / 10) is not None:
                self.assertEqual(len(self.patrol.backgrounds), 3)
                return i / 10
        self.fail("Patrol never reached watch mode")

    def test_alarm_returns_to_patrol_pose_before_checking_frames(self):
        t = self.calibrate()
        start = self.mini.goto_target.call_args.kwargs["head"]
        start_antennas = self.mini.goto_target.call_args.kwargs["antennas"]
        view = self.patrol.view
        self.mini.goto_target.reset_mock()
        self.patrol.alert()
        for i in range(1, 8):
            self.assertIsNone(self.step(t + i * .6))
        poses = [call.kwargs["head"] for call in self.mini.goto_target.call_args_list]
        self.assertEqual(len(poses), 7)
        self.assertAlmostEqual(np.ptp([pose[2, 3] for pose in poses]), .009)
        self.assertGreater(np.ptp([pose[2, 0] for pose in poses]), .1)
        self.assertGreater(np.ptp([pose[1, 0] for pose in poses]), .05)
        np.testing.assert_allclose(poses[-1], start)
        antennas = np.rad2deg([
            call.kwargs["antennas"] for call in self.mini.goto_target.call_args_list
        ])
        np.testing.assert_allclose(antennas[-1], np.rad2deg(start_antennas))
        np.testing.assert_allclose(antennas[:6:2], [[-10, 10]] * 3)
        self.assertTrue(np.all(np.abs(antennas[1:6:2]) >= 25))
        self.assertTrue(np.all(np.abs(antennas) <= 40))
        self.assertIsNotNone(self.step(t + 5))
        self.assertEqual(self.patrol.view, view)
        self.assertEqual(self.patrol.phase, "ARMED")

    def test_rehearsal_returns_to_initial_pose_disarmed(self):
        initial = np.eye(4)
        initial[2, 3] = .002
        self.mini.get_current_head_pose = lambda: initial
        self.mini.get_present_antenna_joint_positions = lambda: [-.21, .37]
        self.assertTrue(self.patrol.alert(rehearsal=True))
        self.assertFalse(self.patrol.alert(rehearsal=True))
        for i in range(7):
            self.assertIsNone(self.step(i))
        self.assertEqual(self.patrol.phase, "DISARMED")
        self.assertFalse(self.patrol.active)
        self.assertEqual(self.mini.goto_target.call_count, 7)
        np.testing.assert_allclose(self.mini.goto_target.call_args.kwargs["head"], initial)
        np.testing.assert_allclose(
            self.mini.goto_target.call_args.kwargs["antennas"], [-.21, .37]
        )

    def test_disarm_stops_remaining_beats(self):
        t = self.calibrate()
        self.patrol.alert()
        self.patrol.disarm()
        self.mini.goto_target.reset_mock()
        self.step(t + 1)
        self.mini.goto_target.assert_not_called()

    def test_multiple_sweeps_and_sdk_poses(self):
        client = Mock()
        self.mini = SimpleNamespace(client=client)
        self.mini.goto_target = ReachyMini.goto_target.__get__(self.mini)
        self.patrol.mini = self.mini
        self.assertIsNone(self.step(0))
        client.send_task_request.assert_not_called()
        t = self.calibrate()
        for i in range(1, 601):
            self.step(t + i / 10)
        calls = client.send_task_request.call_args_list
        self.assertGreater(len(calls), 12)
        for i, call in enumerate(calls):
            req = call.args[0]
            mat = np.array(req.head).reshape(4, 4)
            yaw = np.rad2deg(np.arctan2(mat[1, 0], mat[0, 0]))
            self.assertAlmostEqual(yaw, [0, 14, 0, -14][i % 4])
            expected = [(-10, 10), (-30, 14), (-10, 10), (-14, 30)]
            np.testing.assert_allclose(np.rad2deg(req.antennas), expected[i % 4])
            self.assertIsNone(req.body_yaw)
            self.assertEqual(req.duration, TURN)

    def test_suppress_frames_in_transit(self):
        t = self.calibrate()
        old = self.patrol.generation
        self.step(t + 4)
        self.assertGreater(self.patrol.generation, old)
        self.assertIsNone(self.step(t + 4.1))
        self.assertIsNone(self.step(t + 4.4))
        self.assertIsNotNone(self.step(t + 4.7))

    def test_inspect_then_resume(self):
        t = self.calibrate()
        self.step(t + 3.4, True)
        self.step(t + 4, True)
        self.step(t + 6.9)
        self.assertEqual(self.patrol.phase, "ARMED")
        self.step(t + 7.1)
        self.assertEqual(self.patrol.phase, "TURNING")

    def test_permanent_change_does_not_trap_patrol(self):
        t = self.calibrate()
        self.step(t + 1, True)
        self.step(t + 11.1, True)
        self.assertEqual(self.patrol.phase, "TURNING")

    def test_long_window_only_holds_for_a_candidate(self):
        for candidate, checking, delay in [(False, False, 5), (False, True, 10.5),
                                           (True, False, 33)]:
            with self.subTest(candidate=candidate, checking=checking):
                self.patrol = Patrol(self.mini, Immediate(), 14, 30)
                t = self.calibrate()
                for elapsed in (0, delay - .1, delay + .1):
                    self.patrol.inspect(t + elapsed, True, candidate=candidate,
                                        checking_first=checking)
                    if elapsed < delay:
                        self.assertEqual(self.patrol.phase, "ARMED")
                        self.assertAlmostEqual(self.patrol.turn_due, t + delay)
                self.assertEqual(self.patrol.phase, "TURNING")

    def test_disarm_and_rearm(self):
        self.calibrate()
        self.patrol.disarm()
        count = self.mini.goto_target.call_count
        self.assertIsNone(self.step(99))
        self.assertEqual(self.mini.goto_target.call_count, count)
        self.assertFalse(self.patrol.backgrounds)
        self.patrol.arm(100)
        self.assertEqual(self.patrol.view, "center")

    def test_rearm_during_move_does_not_stack_commands(self):
        task = Future()
        task.set_running_or_notify_cancel()
        self.patrol.pool = Mock()
        self.patrol.pool.submit.return_value = task
        self.patrol.arm(0)
        self.patrol.arm(0.2)
        self.assertIsNone(self.step(0.3))
        self.assertEqual(self.patrol.pool.submit.call_count, 1)
        task.set_result(None)
        self.step(1.5)
        self.assertEqual(self.patrol.pool.submit.call_count, 2)

    def test_sdk_failure_stops_watch(self):
        self.mini.goto_target.side_effect = RuntimeError("motor fault")
        self.patrol.arm(0)
        with self.assertRaisesRegex(RuntimeError, "motor fault"):
            self.step(1)

    def test_empty_side_view_does_not_reset_center_alert(self):
        alarm = Alarm()
        box = Box(0.2, 0.15, 0.3, 0.2)
        for t in (1, 2, 3):
            alarm.observe(t, (box, box), "center")
        self.assertEqual(alarm.fired, 3)
        alarm.clear(19, "left")
        alarm.clear(23, "left")
        self.assertEqual(alarm.fired, 3)
        alarm.clear(25, "center")
        alarm.clear(28, "center")
        self.assertIsNone(alarm.fired)

    def test_small_shift_compensation(self):
        ref = np.zeros((60, 100, 3), np.uint8)
        ref[:, 30:60] = 200
        shifted = np.roll(ref, 2, axis=1)
        self.assertFalse(changed(shifted, ref, jitter=True).any())
        shifted[15:45, 70:92] = 150
        self.assertGreater(changed(shifted, ref, jitter=True).sum(), 500)

    def test_preview_suppresses_transit_and_runs_without_model(self):
        for detector, pan, key in ((None, 14, "a"), (Mock(), 14, "a"), (None, 0, "p")):
            mini = SimpleNamespace(media=Mock(), goto_target=Mock())

            def frame():
                # Huge changes between views would disarm a fixed background.
                pose = mini.goto_target.call_args
                side = 0 if not pose else np.sign(pose.kwargs["head"][1, 0])
                return np.full(
                    (60, 80, 3),
                    int(115 + side * 95) + mini.media.get_frame.call_count % 3,
                    np.uint8,
                )

            mini.media.get_frame.side_effect = frame
            with ExitStack() as stack:
                for func in ("namedWindow", "resizeWindow", "imshow"):
                    stack.enter_context(patch("watch.cv2." + func))
                stack.enter_context(
                    patch("watch.cv2.getWindowProperty", return_value=1)
                )
                stack.enter_context(
                    patch(
                        "watch.cv2.waitKey",
                        side_effect=[ord(key)] + [-1] * 95 + [ord("d"), ord("q")],
                    )
                )
                stack.enter_context(
                    patch(
                        "watch.monotonic",
                        side_effect=[0, 0, 0] + [i * 0.4 for i in range(1, 98)],
                    )
                )
                workers = stack.enter_context(patch("watch.ThreadPoolExecutor"))
                workers.return_value.__enter__.return_value = Immediate()
                live(mini, detector, DEFAULT_ZONE, pan=pan)
            self.assertGreater(mini.goto_target.call_count, 7)
            mini.media.play_sound.assert_not_called()
            if detector is not None:
                detector.detect.assert_not_called()
