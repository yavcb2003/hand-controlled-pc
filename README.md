# Hand Controlled PC

Prototype for using a hand as a mouse on Windows.

## First pass

- Right hand index finger moves the cursor
- Left hand rapid index movement triggers left click
- Left hand rapid thumb movement triggers right click
- Left hand rapid index and thumb movement together triggers drag, with a short delay so drag wins over click
- Cursor motion is smoothed and stabilized to reduce shake

## Setup

Create a virtual environment and install the vision dependencies when your Python build supports them:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e .[vision]
```

If MediaPipe wheels are not available for your Python version, use a supported Python release for the vision environment.

The first launch downloads the Hand Landmarker model automatically into `models/hand_landmarker.task`.

## Run

```powershell
hand-controlled-pc
```

Press `q` or `Esc` to exit. Press `m` to toggle mouse output while keeping the preview running.

## License

[MIT](LICENSE).
