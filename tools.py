"""
Tools: each function here does exactly one job, so the agent can call
them individually as "tools" rather than one big block of code.
"""

import cv2
from ultralytics import YOLO


def open_camera_tool(camera_index: int = 0):
    """Tool: opens the webcam and returns a cv2.VideoCapture object."""
    capture = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open camera index {camera_index}. "
            "If you're on WSL, make sure the USB webcam has been attached via "
            "usbipd (see README.md)."
        )
    return capture


def read_frame_tool(capture):
    """Tool: reads a single frame from the capture. Returns (success, frame)."""
    return capture.read()


def grayscale_tool(frame):
    """Tool: converts a color frame to grayscale."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def resize_tool(frame, width: int = 600, height: int = 400):
    """Tool: resizes a frame to (width, height)."""
    return cv2.resize(frame, (width, height))


def draw_rectangle_tool(frame, pt1=(50, 50), pt2=(200, 200),
                         color=(0, 255, 0), thickness: int = 2):
    """Tool: draws a rectangle on the frame from pt1 to pt2. Modifies in place, also returns frame."""
    cv2.rectangle(frame, pt1, pt2, color, thickness)
    return frame


def load_detection_model_tool(model_path: str = 'yolov8n.pt') -> YOLO:
    """Tool: loads the YOLOv8 object detection model."""
    return YOLO(model_path)


def detect_objects_tool(model: YOLO, frame, conf_threshold: float = 0.5):
    """
    Tool: runs object detection on a frame.
    Returns a list of detections: [{"box": (x1,y1,x2,y2), "class_name": str, "conf": float}, ...]
    """
    results = model.predict(frame, conf=conf_threshold, verbose=False)
    result = results[0]

    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        detections.append({
            "box": (x1, y1, x2, y2),
            "class_name": model.names[cls_id],
            "conf": conf,
        })
    return detections


def draw_detections_tool(frame, detections, color=(255, 0, 0)):
    """Tool: draws a box + label for every detection onto the frame."""
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = f"{det['class_name']} {det['conf']:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame


def put_class_text_tool(frame, text: str, position=(10, 30),
                         color=(0, 255, 0), scale: float = 1.0, thickness: int = 2):
    """Tool: writes the given text (e.g. the top detected class name) onto the frame."""
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)
    return frame


def show_frame_tool(window_name: str, frame):
    """Tool: displays a frame in a named window."""
    cv2.imshow(window_name, frame)


def release_camera_tool(capture):
    """Tool: releases the camera and closes all windows."""
    capture.release()
    cv2.destroyAllWindows()


def best_detection_class(detections):
    """Helper (not a standalone tool): returns the class name of the highest-confidence detection."""
    if not detections:
        return "No object detected"
    best = max(detections, key=lambda d: d["conf"])
    return best["class_name"]