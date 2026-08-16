# CV Project — YOLOv8 Video Pipeline

Implements the TODOs from your script:
1. Convert frame to grayscale
2. Resize frame to (600, 400)
3. Draw a rectangle from (50,50) to (200,200)
4. Run object detection (YOLOv8n) on the frame
5. Put the detected class name at the top-left corner
6. Show the result in a window named `Classification`

## Folder structure you need

```
cv_project/
├── main.py
├── pyproject.toml
├── README.md
├── yolov8n.pt          <- copy this in from your Basics folder
├── Basics/
│   └── Cat2.jpg        <- copy your image in here
└── videos/
    └── video1.mp4       <- copy your video in here
```

Copy `yolov8n.pt`, your `Basics/Cat2.jpg`, and `videos/video1.mp4` from your
existing project into this folder (matching paths above) before running.
If `videos/video1.mp4` isn't found, the script automatically falls back to
your webcam (device 0) — handy if you're testing without the file.

## Running it (UV inside WSL, VS Code)

1. Open a WSL terminal in VS Code (`Ctrl+Shift+\`` → make sure it's a WSL
   terminal, not PowerShell).
2. `cd` into this project folder, e.g.:
   ```bash
   cd ~/cv_project
   ```
3. Sync the dependencies (creates a `.venv` and installs everything from
   `pyproject.toml`):
   ```bash
   uv sync
   ```
   This will take a few minutes the first time — `paddlepaddle`,
   `mediapipe`, and `ultralytics` are large packages.
4. Run the script:
   ```bash
   uv run main.py
   ```
   The first run will also auto-download `yolov8n.pt` from Ultralytics if
   it isn't already present in the folder.
5. Windows will pop up (`cat`, `Gray`, `Classification`, `Video`). Click on
   the video window and press **`d`** to quit — that's the key check the
   script uses to break the loop (matching your original `cv2.waitKey`
   logic).

### If you're on WSL without a display

WSL needs an X server (or WSLg on Windows 11, which is built in) to show
OpenCV windows. If `cv2.imshow` throws an error about no display:
- On **Windows 11**, WSLg is included by default — this should just work.
- On **Windows 10**, install an X server like VcXsrv, then before running:
  ```bash
  export DISPLAY=$(cat /etc/resolv.conf | grep nameserver | awk '{print $2}'):0
  ```

## Notes

- `gray` (grayscale) and `frame` (the resized color image with detections
  drawn on it) are separate — YOLO and `cv2.putText`/`cv2.rectangle` need a
  3-channel color image, so detection runs on `frame`, not `gray`. Both are
  shown in their own windows so you can see the grayscale requirement was
  satisfied too.
- Detection confidence threshold is set to `0.5` in `main.py`
  (`CONF_THRESHOLD`) — lower it if YOLO isn't finding your objects, raise it
  to cut down on false positives.
- If you'd rather use a plain image **classifier** (e.g. a Keras model like
  MobileNet) instead of YOLO detection, let me know and I can swap that in —
  the current version uses YOLOv8n since `ultralytics` and your `.pt` file
  were already part of your setup.
