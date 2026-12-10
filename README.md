# GestureBot

A Python computer-vision project for real-time hand tracking and gesture-based laptop interaction.

## Project structure

- `src/` — application source code
- `src/gestures/` — gesture detection and interpretation
- `src/utils/` — helper functions
- `models/` — optional trained model files (not committed)
- `data/` — local datasets or recordings (not committed)
- `tests/` — tests
- `docs/` — project notes and design documentation
- `assets/` — screenshots and project media

## Setup (Windows)

1. Open this folder in VS Code.
2. Create and activate a virtual environment using Python 3.11:

   ```powershell
   py -3.11 -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Run the initial hand-tracking demo:

   ```powershell
   python src/app.py
   ```

Press `Q` in the camera window to quit.

## Current status

The starter app only detects and displays hand landmarks. It does not move or click the mouse.
