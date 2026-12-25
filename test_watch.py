"""Offline checks. No model files, camera, network or audio device required."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np
from grounding import Box, Detector, PROMPTS, decode, tokenize
from watch import Alarm, DEFAULT_ZONE, SOUND, changed, live, play, wearer


PERSON = Box(0.23, 0.1, 0.45, 0.84)
HEAD = Box(0.31, 0.12, 0.19, 0.22)
MASK = Box(0.32, 0.13, 0.18, 0.20)
SCENE = {"person": [PERSON], "head": [HEAD], "mask": [MASK]}
MATCH = (PERSON, MASK)


class TestAssociation(unittest.TestCase):
    def test_close_up_requires_cropped_body_and_aligned_head(self):
        person = Box(0, .18, .50, .815)
        head = Box(.015, .19, .39, .76)
        mask = Box(.01, .19, .48, .79, .38)
        scene = dict(person=[person], head=[head], mask=[mask])
        self.assertEqual(wearer(scene, DEFAULT_ZONE), (person, mask))
        for change in (dict(person=[Box(0, .18, .50, .77)]),
                       dict(head=[Box(.015, .19, .20, .76)]),
                       dict(mask=[Box(.01, .19, .48, .79, .26)])):
            self.assertIsNone(wearer({**scene, **change}, DEFAULT_ZONE))

    def test_positive(self):
        self.assertEqual(wearer(SCENE, DEFAULT_ZONE), MATCH)

    def test_need_all_three(self):
        for key in SCENE:
            self.assertIsNone(wearer({**SCENE, key: []}, DEFAULT_ZONE))

    def test_carry_and_shirt(self):
        for y in [0.38, 0.65]:
            scene = {**SCENE, "mask": [Box(0.32, y, 0.18, 0.2)]}
            self.assertIsNone(wearer(scene, DEFAULT_ZONE))

    def test_out_of_zone(self):
        self.assertIsNone(wearer(SCENE, Box(0.75, 0.5, 0.24, 0.5)))

    def test_overlap_ambiguous(self):
        scene = {**SCENE, "person": [PERSON, Box(0.29, 0.1, 0.4, 0.8)]}
        self.assertIsNone(wearer(scene, DEFAULT_ZONE))

    def test_movement_must_overlap_both(self):
        movement = np.zeros((100, 100), np.uint8)
        movement[55:90, 30:55] = 1
        self.assertIsNone(wearer(SCENE, DEFAULT_ZONE, movement))
        movement[:35, 30:55] = 1
        self.assertEqual(wearer(SCENE, DEFAULT_ZONE, movement), MATCH)
        movement[50:] = 0
        movement[55:, 75:85] = 1
        self.assertIsNone(wearer(SCENE, DEFAULT_ZONE, movement))

    def test_suppress_lighting(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        self.assertIsNone(changed(frame + 100, frame))
        self.assertFalse(changed(frame, frame).any())
        new = frame.copy()
        new[40:60, 40:60] = 200
        self.assertEqual(changed(new, frame).sum(), 400)


class TestAlarms(unittest.TestCase):
    def test_three_fresh_hits_then_one_alert(self):
        alarm = Alarm()
        observed = [
            alarm.observe(i, match)
            for i, match in enumerate([MATCH, None, MATCH, None, MATCH, MATCH])
        ]
        self.assertEqual(observed, [False, False, False, False, True, False])
        alarm.clear(18)
        alarm.clear(20)
        self.assertIsNotNone(alarm.fired)
        alarm.clear(21)
        self.assertIsNone(alarm.fired)
        self.assertEqual(
            [alarm.observe(t, MATCH) for t in (22, 23, 24)], [False, False, True]
        )

    def test_no_duplicates_and_expire(self):
        alarm = Alarm()
        for t in [0, 0, 0, 1, 9, 10]:
            self.assertFalse(alarm.observe(t, MATCH))

    def test_clear_and_changed_subject(self):
        alarm = Alarm()
        other = (Box(0.7, 0.1, 0.25, 0.88), Box(0.75, 0.1, 0.11, 0.13))
        for i, match in enumerate([MATCH, MATCH, other, MATCH, MATCH]):
            self.assertFalse(alarm.observe(i, match))
        alarm.clear(5)
        self.assertFalse(alarm.observe(6, MATCH))

    def test_audio(self):
        with wave.open(str(SOUND)) as sound:
            samples = np.frombuffer(sound.readframes(sound.getnframes()), "<i2")
            self.assertGreater(samples.max(), 1000)
        calls = []
        speaker = SimpleNamespace(audio=True, play_sound=calls.append)
        from watch import VOICE
        for available in (False, True):
            with patch("watch.VOICE") as voice:
                voice.is_file.return_value = available
                voice.__str__.return_value = str(VOICE)
                self.assertTrue(play(SimpleNamespace(media=speaker)))
        self.assertEqual(calls, [str(SOUND), str(VOICE)])

    def test_end_to_end_fake_visit(self):
        from concurrent.futures import Future
        from contextlib import ExitStack

        def immediate(fn, *args, **kwargs):
            task = Future()
            task.set_result(fn(*args, **kwargs))
            return task

        for sound in [False, True]:
            frames = []
            for i in range(13):
                img = np.full((100, 100, 3), i, np.uint8)
                if i >= 7:
                    img[10:94, 23:68] = 190
                frames.append(img)
            calls = []
            media = SimpleNamespace(
                get_frame=iter(frames).__next__, audio=True, play_sound=calls.append
            )
            keys = [ord("a"), ord("m") if sound else -1] + [-1] * 10 + [ord("q")]
            with ExitStack() as stack:
                for func in ("namedWindow", "resizeWindow", "imshow"):
                    stack.enter_context(patch("watch.cv2." + func))
                stack.enter_context(
                    patch("watch.cv2.getWindowProperty", return_value=1)
                )
                stack.enter_context(patch("watch.cv2.waitKey", side_effect=keys))
                stack.enter_context(
                    patch("watch.monotonic", side_effect=[0, 0, 0] + list(range(1, 13)))
                )
                worker = stack.enter_context(patch("watch.ThreadPoolExecutor"))
                worker.return_value.__enter__.return_value.submit.side_effect = (
                    immediate
                )
                output = stack.enter_context(patch("builtins.print"))
                moves = []
                live(
                    SimpleNamespace(media=media, get_current_head_pose=lambda: np.eye(4),
                                    get_present_antenna_joint_positions=lambda: [-.2, .2],
                                    goto_target=lambda **kwargs: moves.append(kwargs)),
                    SimpleNamespace(detect=lambda _: SCENE),
                    DEFAULT_ZONE,
                    pan=0,
                )
                output.assert_called_once()
                self.assertTrue(moves)
                self.assertTrue(all(len(move["antennas"]) == 2 for move in moves))
                self.assertEqual(len(calls), int(sound))

    def test_live_disconnect(self):
        mini = SimpleNamespace(media=SimpleNamespace(get_frame=lambda: None))
        with (
            patch("watch.cv2.namedWindow"),
            patch("watch.cv2.resizeWindow"),
            patch("watch.monotonic", side_effect=[0, 3]),
        ):
            with self.assertRaisesRegex(RuntimeError, "offline"):
                live(mini, None, DEFAULT_ZONE)


class TestModelAdapter(unittest.TestCase):
    def test_subwords(self):
        vocab = {
            w: i for i, w in enumerate(["[CLS]", "grin", "##ch", "mask", ".", "[SEP]"])
        }
        ids, spans = tokenize("grinch mask", vocab)
        self.assertEqual(ids.tolist(), [list(range(6))])
        self.assertEqual(spans, [slice(1, 3), slice(3, 4)])

    def test_postprocess(self):
        logits = np.array([[[10, 3, 4], [0, 4, -8], [0, 3, 3]]], np.float32)
        boxes = np.array(
            [[[0.5, 0.5, 0.2, 0.4], [0.2, 0.2, 0.2, 0.2], [0.5, 0.5, 0.2, 0.4]]]
        )
        result = decode(logits, boxes, [slice(1, 2), slice(2, 3)], 0.23)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0].x, 0.4)
        self.assertAlmostEqual(result[0].y, 0.3)

    def test_mock_onnx_contract(self):
        detector = Detector.__new__(Detector)
        detector.threshold = 0.23
        vocab = {
            w: i
            for i, w in enumerate("[CLS] [SEP] grinch mask person human head .".split())
        }
        detector.tokens = {k: tokenize(v, vocab) for k, v in PROMPTS.items()}
        names = [
            "input_ids",
            "token_type_ids",
            "attention_mask",
            "pixel_mask",
            "pixel_values",
        ]
        detector.inputs = [
            SimpleNamespace(
                name=n, type="tensor(float)" if n == "pixel_values" else "tensor(int64)"
            )
            for n in names
        ]
        expected = iter([MASK, PERSON, HEAD])

        def run(outputs, feed):
            self.assertEqual(outputs, ["logits", "pred_boxes"])
            self.assertEqual(feed["pixel_values"].shape, (1, 3, 800, 800))
            self.assertGreater(feed["pixel_values"][0, 0, 0, 0], 2)
            box = next(expected)
            return np.ones((1, 1, 256)), np.array([[[*box.center, box.w, box.h]]])

        detector.session = SimpleNamespace(run=run)
        image = np.zeros((50, 50, 3), np.uint8)
        image[:, :, 2] = 255
        self.assertTrue(wearer(detector.detect(image), DEFAULT_ZONE))
