# Run Grinch Watch with Reachy Mini Lite over USB

On a new computer, complete [one-time setup](#one-time-setup) first. For daily use,
follow the [Windows](#windows-powershell) or [Mac](#macos-terminal) commands below.

Power on Reachy, connect the USB cable and clear space around the head and antennas.
Close the Conversation App and any old Grinch Watch preview. The daemon wakes Reachy
and handles the motors. Leave it running while you use the app. If Reachy Mini Control
or another terminal already runs the daemon, skip straight to the second window.

## Windows PowerShell

### Window 1 — Start the daemon

Open PowerShell. This PC uses `COM3` for Reachy.

```powershell
Set-Location 'C:\dev\REACHY\robot-gift-guard'
.\.venv\Scripts\reachy-mini-daemon.exe -p COM3
```

### Window 2 — Start Grinch Watch

Once Reachy is awake, open a second PowerShell window.

```powershell
Set-Location 'C:\dev\REACHY\robot-gift-guard'
.\.venv\Scripts\python.exe watch.py live --pan 14 --low-light --window 30 --threshold 0.34
```

You can also double-click **Grinch Patrol.cmd** in the project folder for this step.
It uses the same settings. Continue to [Arm and stop the patrol](#arm-and-stop-the-patrol).

## macOS Terminal

These examples use `~/NAVIDAD-ROBOT`. If your project is elsewhere, replace that
path in each command with the folder containing `watch.py`.

### Tab 1 — Start the daemon

The daemon automatically looks for Reachy's USB port.

```sh
cd "$HOME/NAVIDAD-ROBOT"
./.venv/bin/reachy-mini-daemon
```

### Tab 2 — Start Grinch Watch

Once Reachy is awake, press **Command+T** in Terminal to open a second tab.

```sh
cd "$HOME/NAVIDAD-ROBOT"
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

## One-time setup

Install Git and `uv` first. Run the setup for your platform once per computer.
It creates a Python 3.12 environment, installs dependencies and downloads about
204 MB of model files. Wait for **Blank image inference passed** before starting
the app. The daily commands call the virtual environment directly, so activation
is optional.

### Windows setup

```powershell
Set-Location 'C:\dev\REACHY\robot-gift-guard'
uv venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe watch.py setup
```

### Mac setup

```sh
cd "$HOME/NAVIDAD-ROBOT"
uv venv --python 3.12
uv pip install --python ./.venv/bin/python -r requirements.txt
./.venv/bin/python watch.py setup
```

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

