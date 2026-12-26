#!/bin/zsh
cd -- "${0:A:h}" || exit 1
if .venv/bin/python watch.py setup; then
    echo "Model ready. See README.md for photo checks and live mode."
else
    echo "Setup incomplete. Nothing is monitoring the room."
    read -r "?Press Return to close."
    exit 1
fi
read -r "?Press Return to close."
