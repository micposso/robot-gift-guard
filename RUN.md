# Install dependencies on Windows

Run these commands in PowerShell from the project root.

```powershell
# Create a virtual environment
uv venv --python 3.12

# Activate it
.\.venv\Scripts\Activate.ps1

# Install all project dependencies
uv pip install -r requirements.txt
```
## Windows patrol

With the USB daemon running, close the old preview and double-click **Grinch Patrol.cmd**.
Leave room for the head and antennas. Press **T** while disarmed to test playback,
**M** to enable sound, and **A** to arm. Stay out of all three views until calibration
ends. **D** disarms and **Q** quits. A move already sent can finish.

The launcher uses low light, a 0.34 threshold, a 30-second window and 14 degrees of pan.
If the preview says **Scanning OFF**, press **P** to arm the 14-degree patrol from
fixed mode. This starts calibration, so keep all three views clear.
Once armed, the countdown shows when the next turn is due. Empty views take
3.2 to 3.5 seconds. Ordinary motion pauses scanning for up to five seconds
from the first change. A pending first check can take up to 10.5 seconds.
A possible wearer gets extra time for confirmation.
Both antennas move with each patrol turn and return to their upright stance at center.
After three matching observations Reachy nods and looks around. The antennas fan
out and perk up with the nods, then return to the patrol pose.
Fixed mode (`--pan 0`) disables scanning. Confirmed alerts still move the head.
While disarmed, press **R** to rehearse the head and antenna movements and return to the starting pose.
Enable sound with **M** first to include the voice. **T** tests audio alone.

The sound test and the alarm both play `assets/voice-alert.mp3`.
Reachy uses the chime when that file is absent. The suggested line is
"The Grinch is here! He's here! Everyone, wake up!"

