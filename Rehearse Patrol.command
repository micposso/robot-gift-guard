#!/bin/zsh
cd -- "${0:A:h}" || exit 1
echo "Motion-only rehearsal. Clear the space around Reachy's head and antennas."
echo "In the preview press A to start, D to disarm or Q to quit. No mask detection or sound."
if ! .venv/bin/python watch.py live --motion-only; then
    read -r "?Press Return to close."
    exit 1
fi
