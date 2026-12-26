# Robot Gift Guard - Grinch Watch

Reachy Mini patrols the presents and looks for someone wearing a Grinch mask.
When it confirms a visitor near the gifts, Reachy nods, looks around and moves
its antennas. Enable sound to add a recorded voice alert. Ordinary motion
appears in the preview without triggering an alarm.

This is a holiday prototype. A quick visit during a turn, a hidden face or poor
lighting can lead to missed detections. Try the actual mask in your room before
relying on the effect.

[Setup](#one-time-setup) | [Start a patrol](#start-a-patrol) | [Controls](#arm-and-stop-the-patrol) | [Photo checks](#evaluate-photos) | [Options](#command-line-options)

## One-time setup

For live mode you need a Reachy Mini, a desktop with a graphical display and
access to the robot camera. The instructions below use a Mini Lite over USB.
You can run tests and evaluate photos without a robot.

Install [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/).
To get a new copy, run these commands in PowerShell or Terminal.

```sh
cd "$HOME"
git clone https://github.com/micposso/robot-gift-guard.git
```

If you already have the project, substitute its location in the commands below.
Run the setup for your platform once per computer.
It creates a Python 3.12 environment, installs dependencies and downloads about
204 MB of model files. Wait for **Blank image inference passed** before starting
the app. The daily commands call the virtual environment directly, so activation
is optional.

### Windows setup

```powershell
Set-Location "$HOME\robot-gift-guard"
uv venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe watch.py setup
```

### Mac setup

```sh
cd "$HOME/robot-gift-guard"
uv venv --python 3.12
uv pip install --python ./.venv/bin/python -r requirements.txt
./.venv/bin/python watch.py setup
```

On macOS, `Setup Grinch Watch.command` repeats the model setup and inference
check once the environment and dependencies are installed.

## Start a patrol

Power on Reachy, connect the USB cable and clear space around the head and antennas.
Close the Conversation App and any old Grinch Watch preview. The daemon wakes Reachy
and handles the motors. Leave it running while you use the app. If Reachy Mini Control
or another terminal already runs the daemon, skip straight to the second window.

## Windows PowerShell

### Window 1 — Start the daemon

Open PowerShell. Replace `COM3` with your robot's serial port.

```powershell
Set-Location "$HOME\robot-gift-guard"
.\.venv\Scripts\reachy-mini-daemon.exe -p COM3
```

### Window 2 — Start Grinch Watch

Once Reachy is awake, open a second PowerShell window.

```powershell
Set-Location "$HOME\robot-gift-guard"
.\.venv\Scripts\python.exe watch.py live --pan 14 --low-light --window 30 --threshold 0.34
```

You can also double-click **Grinch Patrol.cmd** in the project folder for this step.
It uses the same settings. Continue to [Arm and stop the patrol](#arm-and-stop-the-patrol).

## macOS Terminal

These examples use `~/robot-gift-guard`. If your project is elsewhere, replace that
path in each command with the folder containing `watch.py`.

### Tab 1 — Start the daemon

The daemon automatically looks for Reachy's USB port.

```sh
cd "$HOME/robot-gift-guard"
./.venv/bin/reachy-mini-daemon
```

### Tab 2 — Start Grinch Watch

Once Reachy is awake, press **Command+T** in Terminal to open a second tab.

```sh
cd "$HOME/robot-gift-guard"
./.venv/bin/python watch.py live --pan 14 --low-light --window 30 --threshold 0.34
```

Allow camera access if macOS prompts you. The separate **Rehearse Patrol.command**
launcher only tests motion and skips mask detection and sound.

## Arm and stop the patrol

The preview starts **disarmed and muted**. Click inside the preview before using the keys.

1. Press **M** and check that the preview says **SOUND ON**.
2. Press **A** to arm. Keep all three camera views clear for about 12 seconds
   while Reachy learns the room. Wait for **ARMED**.
3. Press **D** to disarm or **Q** to quit. A move already sent can finish.
4. After quitting the app, press **Ctrl+C** in the daemon terminal to stop it
   when you're done. On Mac, use **Control+C**.

While disarmed, press **T** to test audio alone or **R** to rehearse the head
and antenna movements. Enable sound with **M** before **R** to include the voice.
The test and alarm use `assets/voice-alert.mp3` and fall back to `assets/alert.wav`
if the recording is missing.

### What to expect

Both commands use low light, a 0.34 threshold, a 30-second confirmation window
and 14 degrees of pan per side. Fixed mode (`--pan 0`) disables scanning but keeps
alarm movement. If the preview says **Scanning OFF**, press **P** to arm the
14-degree patrol. Keep the views clear during recalibration.

The countdown shows when the next turn is due. Empty views take 3.2 to 3.5 seconds.
Ordinary motion pauses scanning for up to five seconds from the first change.
A pending first check can take up to 10.5 seconds. A possible wearer gets extra
time for confirmation.

Both antennas move with each patrol turn and return to their upright stance at center.
After three matching observations Reachy nods and looks around. The antennas fan
out and perk up with the nods, then return to the patrol pose.


## Command-line options

Run the following examples from the project directory with the virtual
environment active. Use `.\.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` in macOS Terminal. You can also substitute the
Python executable from the setup instructions for `python`.

```sh
python watch.py live --help
python watch.py live --motion-only --pan 8
python watch.py live --pan 0 --zone 0.2 0.55 0.6 0.4
```

The daily commands above use settings for a dim room. Running
`python watch.py live` alone uses these defaults.

| Option | Default | Effect |
| --- | --- | --- |
| `--pan` | 14 | Degrees per side, from 0 to 18. Zero keeps the camera fixed between alerts. |
| `--zone LEFT TOP WIDTH HEIGHT` | `0.1 0.50 0.8 0.47` | Gift area as fractions of each view, measured from the upper left. Keep the rectangle inside the frame and each dimension at least 0.05. |
| `--threshold` | 0.23 | Mask score cutoff between 0 and 1, exclusive. Higher values reject more candidates. Also available for photo evaluation. |
| `--window` | 6 | Seconds to confirm a visitor, from 1 to 30. Increase for slower inference. |
| `--low-light` | Off | Stretch dark levels and lock the adjustment on arm. |
| `--gamma` | 1 | Choose 1 to 3 to brighten shadows manually. Cannot be combined with `--low-light`. |
| `--motion-only` | Off | Rehearse scanning and motion detection without model files, mask alerts or audio. |
| `--host` | SDK default | Connect to a Wireless robot by hostname or IP address. |

## How detection works

1. [Patrol](patrol.py) learns a separate background for each view. Reachy scans
   center -> left -> center -> right. Detection pauses during turns and settling.
2. [The watcher](watch.py) compares the current view with its background.
   [The detector](grounding.py) runs Grounding DINO Tiny locally with ONNX
   Runtime using the prompts `grinch mask`, `human head` and `person`.
3. The watcher requires one unambiguous match between a mask, a head and a
   person. It checks for change at the mask and inside the gift zone where
   the person overlaps it. Green clothing alone is insufficient.
4. Three of the last five observations must agree on the visitor's location
   within the confirmation window. After an alert, at least 15 seconds must
   pass and the alert view must be clear for at least three seconds to reset.

Setup downloads a pinned [ONNX model and vocabulary](https://huggingface.co/onnx-community/grounding-dino-tiny-ONNX)
into `local-models/grounding-dino-tiny/`. The detector checks the weights
against a SHA-256 digest. Inference requires no cloud API key or custom training.
The watcher does not save camera frames. Git ignores `photos/` and `local-models/`.

## Evaluate photos

Create `photos/test/` and place full-scene JPEG or PNG files directly inside.
Include the head and shoulders. Try several angles and lighting conditions.
Use `yes-worn.jpg` for a worn mask and names like `no-carried.jpg` or
`no-green-sweater.png` for scenes that should stay quiet.

```sh
python watch.py evaluate
python watch.py evaluate photos/test --threshold 0.34
```

The report shows candidate or quiet, detection scores and elapsed time per
image, plus median inference time. Only filenames starting with `yes-` or
`no-` count toward true positives, false negatives, false positives and true
negatives. Stills use the entire frame. Test the gift zone, motion and
confirmation timing separately in live mode.

## Development checks

```sh
python -m unittest discover -v
python watch.py check
```

[Watcher tests](test_watch.py) and [patrol tests](test_patrol.py) use simulated
inputs and require no robot. The second command uses the downloaded model
offline to check a blank image. It does not measure real-world accuracy.
[check_vision.py](check_vision.py) is an independent synthetic experiment
showing why a color-only detector can mistake ordinary clothing for a prop.

## If the daemon cannot find Reachy

From the project folder, list the serial ports. Look for the USB device with
ID `1A86:55D3` or the CH343 description.

**PowerShell**

```powershell
.\.venv\Scripts\python.exe -m serial.tools.list_ports -v
```

Replace `COM3` in the daemon command with the reported port if it differs.

**Mac Terminal**

```sh
./.venv/bin/python -m serial.tools.list_ports -v
```

If automatic detection fails, use the reported device path in place of
`/dev/cu.example` and run the daemon again.

```sh
./.venv/bin/reachy-mini-daemon -p /dev/cu.example
```

