#!/bin/bash
# Dukart spustelėk šį failą, kad paleistum Beat Visualizer
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "Pirmas paleidimas: diegiamos bibliotekos (užtruks kelias minutes)..."
  brew install cairo pkgconf && { command -v ffmpeg >/dev/null || brew install ffmpeg; } && python3 -m venv .venv &&
  .venv/bin/python -m pip install --upgrade pip &&
  .venv/bin/python -m pip install -r requirements.txt || { rm -rf .venv; echo "Diegimas nepavyko."; exit 1; }
fi
.venv/bin/python app.py
