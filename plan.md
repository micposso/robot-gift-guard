# Reachy Mini Grinch Watch

**Goal** — Keep Reachy looking around the tree while armed. Alert once when a person who appears to be wearing a Grinch mask approaches the presents. Motion near the gifts should show quietly on the Mac. A green sweater, toy, ornament or mask carried at someone’s side should stay quiet.

**Decision** — Try [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) first. It locates objects using text prompts. Start with zero-shot detection, which needs no custom training or reference gallery. Use photos of the actual mask for evaluation. Keep image processing on the Mac. No paid API key or hosted deployment is needed.

## Try watch duty first

With the robot awake and its daemon running, close the Conversation App and leave room for the head and antennas to turn. Double-click [Rehearse Patrol.command](Rehearse%20Patrol.command) in Finder. Click in the preview and press **A** to begin. Keep everyone out of view until the display says **ARMED**. Press **D** to disarm or **Q** to quit. A turn already sent to the robot can finish.

This rehearsal works without the model download. It shows motion on the Mac and stays silent. It cannot recognize a Grinch. The full watcher uses the same patrol by default after setup.

| Behavior | What to expect |
| --- | --- |
| First sweep | Learn separate empty views at center, left and right in roughly 12 seconds. The camera passes through center between sides. |
| Normal patrol | Look 14° left, center, 14° right and center again. Tilt the head 2° at each side. Watch for 3.2 seconds at each side and 3.5 seconds at center. Repeat while armed. |
| Motion near a gift | Hold that view until the area has been clear for three seconds and the usual pause has elapsed. Resume after ten seconds by default even if a moved gift stays in the way. |
| Camera movement | Skip detection for the turn and settling period, about 1.5 seconds each time. Ignore small alignment differences. Discard any late model result from the previous view. A quick reach during a turn can be missed. |
| Adjust the sweep | Run `python watch.py live --motion-only --pan 8` for a smaller sweep. The range is 0–18° per side. Use `--pan 0` to watch one fixed view. |

## Current status

| Component | Status |
| --- | --- |
| Local environment | Installed in `.venv` with Python 3.12.12, Reachy Mini SDK 1.12.0, Conversation App 1.2.0, OpenCV 4.13.0.92 and ONNX Runtime 1.27.0. Dependency checks passed. |
| [Detector](grounding.py) and [watcher](watch.py) | Prototype written. Includes still-photo evaluation, a live preview, motion detection, mask placement checks and a muted-by-default [alert chime](assets/alert.wav). |
| [Patrol](patrol.py) | Uses the [SDK head movement API](https://huggingface.co/docs/reachy_mini/SDK/python-sdk). Tested with a simulated camera and SDK requests intercepted before they reach hardware. |
| [Watcher tests](test_watch.py) and [patrol tests](test_patrol.py) | 26 tests passed using synthetic frames, simulated detections and a mock speaker. The older [color experiment](check_vision.py) illustrates why green alone is unreliable. It cannot trigger the watcher. |
| Model download | Pending. This session could not resolve huggingface.co. The ONNX weights and vocabulary are missing. Actual inference, accuracy and speed are unverified. |
| Under-tree rehearsal | Pending. No evaluation photos were present. The physical camera, speaker and live preview have not been tested. No watch is active. |

## 1. Download and verify the model

On the Mac with network access, double-click [Setup Grinch Watch.command](Setup%20Grinch%20Watch.command) in Finder. It downloads the vocabulary and [quantized ONNX weights](https://huggingface.co/onnx-community/grounding-dino-tiny-ONNX/blob/main/onnx/model_quantized.onnx) to `local-models/`, verifies the model checksum and tries all three prompts on a blank image. It does not open a camera. The equivalent Terminal commands are

```sh
cd /Users/mp/NAVIDAD-ROBOT
source .venv/bin/activate
python watch.py setup
```

The model is about 204 MB. The watcher uses the installed CPU runtime with the [ONNX community export](https://huggingface.co/onnx-community/grounding-dino-tiny-ONNX). After setup, repeat the checks offline from the activated environment.

```sh
python -m pip check
python -m unittest -v
python watch.py check
```

Setup must finish with a blank-image inference time before testing photos. That check demonstrates that the model runs. Recognition accuracy is a separate test. If model files are missing or fail verification, full detection stops before connecting to Reachy. The motion-only rehearsal remains available.

## Where to put the photos

In Finder press **Shift + Command + G**, paste `/Users/mp/NAVIDAD-ROBOT/photos` and press Return. Copy original photos into the folders below. JPEG or PNG is easiest. Leave cropping to the preparation step. Only the test set needs filename labels. Keep the entire head and shoulders visible so the detector can see where the mask sits.

| Folder | What to put there |
| --- | --- |
| `mask/` | Start with a few views of the actual mask being worn. Include low angles, bending and tree lights. |
| `lookalikes/` | A few examples that should stay quiet, including green clothing, other masks and the Grinch mask carried at someone's side. |
| `test/` | A separate session for the final check. Use names starting with `yes-` for worn masks near the presents and `no-` for everything else. Keep these out of calibration and training. |

These counts are starting points. Keep the photos and derived files local. The project excludes `photos/` and `local-models/` from Git. [Hugging Face offline mode](https://huggingface.co/docs/transformers/installation#offline-mode) allows local model loading after the initial download. A hosted app is optional for a future demo.

## 2. Evaluate still photos

```sh
python watch.py evaluate photos/mask
python watch.py evaluate photos/lookalikes
python watch.py evaluate photos/test
```

Each line shows the filename, candidate or quiet decision, strongest retained scores and processing time. Scores are model signals, not probabilities. The last command also counts correct detections (TP), missed masks (FN), false alarms (FP) and correct rejections (TN) for labeled files. Stills use the entire image as the zone and skip motion and repeated confirmation. Keep other people outside the test frame for this first check. Test multiple people and the actual gift boundary live.

Try the same person in the same spot in a green sweater, carrying the mask at hip height and finally wearing it. Only the last should be a candidate. Use `--threshold 0.23` as the initial mask cutoff. Adjust on the first two folders only. Reserve the test folder for a fresh session. No photos are uploaded to Hugging Face.

## 3. Rehearse with Reachy

- **Wireless** — Power on Reachy and connect the Mac to the same Wi-Fi. Optionally pass `--host reachy-mini.local` or the robot’s actual address.
- **Lite** — Connect by USB and run one daemon through Reachy Mini Control or `reachy-mini-daemon`.
- Close the Conversation App during monitoring. Put Reachy on a level surface at the edge of the tree with room around the antennas. Point it across the presents. The preview must include the mask and upper body as the visitor bends. Use steady lighting. Verify that branches, ornaments and cables stay clear through the full sweep. Check the gift rectangle at all three angles. It covers the same portion of the image in every view.

```sh
python watch.py live
```

The preview starts **disarmed and muted**. The rectangle marks the gift area and approach. Adjust it by restarting with `python watch.py live --zone 0.10 0.50 0.80 0.47`. The four numbers give left, top, width and height as fractions of the frame. The mask can be above the rectangle.

| Key in the preview | Action |
| --- | --- |
| A | Arm or recalibrate all three views. Keep the scene still until ARMED. Fixed mode takes five seconds. |
| D | Disarm and discard pending detections. |
| M | Toggle the chime. Start the first rehearsal muted. |
| T | Test the chime while disarmed. This plays even when muted. |
| Q or Escape | Close the watcher. |

### What triggers an alert

1. Compare settled frames with the calibrated background for their view. A change covering at least 1% of the gift rectangle starts detection. A change across more than 80% of the whole frame disarms the watcher. Recalibrate after moving gifts or the camera.
2. Query the full image separately for `grinch mask.`, `person.` and `human head.` Raw green pixels never trigger an alert. Skip subsequent queries if the mask or person is missing.
3. Require a changed mask region overlapping a detected head near the top of a single person. That same person must overlap the gift rectangle and changed pixels inside it. Reject ambiguous overlaps. This geometric check can miss someone crouching or mistake a print held in front of a face for a worn mask.
4. Require three matching observations among the most recent five with consistent box positions. The prototype allows six seconds to gather them and skips results over three seconds old. Use `--window 2` to try a stricter two-second collection window after measuring inference speed. The end-to-end target remains two seconds.
5. Display a visual alert and, when unmuted, request one chime through Reachy. Require at least 15 seconds after an alert and three continuous clear seconds at the original alert angle before rearming. A missing or unchanged feed for over two seconds stops the loop once the camera read returns. Reconnect and restart if needed.

## 4. Acceptance tests

Use different passes for tuning and final testing. Record the outcome and time to alert for each pass. These are proposed acceptance targets.

| Test | Target |
| --- | --- |
| 10 empty patrol cycles with tree lights on | No motion events caused by turning or settling |
| Reach toward gifts at each stop, then remove the hand | Pause on activity, then resume the sweep. Verify D stops new turns. |
| 20 masked approaches including standing, bending and kneeling from both sides, near and far, in daylight and tree lights | At least 18 alerts within two seconds of the face becoming visible in a settled view during gift-zone activity. Separately record any visits missed during turns |
| 20 ordinary reaches, red sleeves, pets or moving shadows near gifts | Motion may show. No audible Grinch alerts |
| 30 minutes with tree lights cycling and green wrapping in view | Zero audible alerts |
| 50 passes with green clothing, wrapping, other green toys, an obscured mask or a hand moving below a stationary Grinch decoration | Zero audible alerts in this trial. Log any false matches for review |
| 10 visits carrying the actual mask at hip or chest height, plus 10 visits with an unmasked person reaching while a masked person stands outside the zone | Zero audible alerts |
| Masked visitor stays for 30 seconds, leaves, then returns after rearming | One alert per visit |
| Disconnect camera, mute, then disarm in separate trials | Clear fault on disconnect, visual-only alert while muted, silence while disarmed |

## 5. Decide whether more ML is needed

- If Grounding DINO passes the trials, keep the single-model version. Verify it works with the internet disconnected while retaining the robot’s local connection.
- If the mask is clear but head placement fails during crouches or reaching, test MediaPipe Pose Landmarker for shoulders, head and wrists. If the mask is outside the image, move Reachy first.
- If green clothing or other masks trigger detections, compare crops with the actual mask using [DINOv2 Small](https://huggingface.co/facebook/dinov2-small). Start with 15–30 worn-mask crops and 10–20 lookalikes. Keep the body placement check because an isolated mask crop cannot show whether it is being worn.
- If the mask is routinely missed, compare alternate prompts and a small trained detector using hand-labeled boxes. Only train after documenting failures. Separate tuning and evaluation by recording session. If the three queries are too slow, benchmark a faster detector before enabling sound.
- A spoken alert and optional Conversation App integration are future work. The current watcher plays the included chime and stores no live images.

## Technical references

- Pollen Robotics covers [SDK installation](https://huggingface.co/docs/reachy_mini/SDK/installation), [Wireless and Lite startup](https://huggingface.co/docs/reachy_mini/SDK/quickstart) and [camera and audio transport](https://huggingface.co/docs/reachy_mini/SDK/media-architecture).
- The [Conversation App README](https://github.com/pollen-robotics/reachy_mini_conversation_app#running-the-app) describes the UI and camera options.
- The [MediaPipe pose guide](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) lists the head, shoulder and wrist landmarks used to associate a mask with a visitor.
- The [DINOv2 model guide](https://huggingface.co/docs/transformers/model_doc/dinov2) shows how to extract image features for the gallery comparison.
