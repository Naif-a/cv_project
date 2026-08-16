"""
Orchestrates the individual tools (see tools.py) into the full pipeline:
  1. Convert the frame to grayscale         -> grayscale_tool
  2. Resize the frame to (600, 400)         -> resize_tool
  3. Draw a rectangle (50,50) to (200,200)  -> draw_rectangle_tool
  4. Run object detection on the frame      -> detect_objects_tool
  5. Put the class name top-left            -> put_class_text_tool
  6. Show the frame in 'Classification'     -> show_frame_tool
"""

import cv2

from tools import (
    open_camera_tool,
    read_frame_tool,
    grayscale_tool,
    resize_tool,
    draw_rectangle_tool,
    load_detection_model_tool,
    detect_objects_tool,
    draw_detections_tool,
    put_class_text_tool,
    show_frame_tool,
    release_camera_tool,
    best_detection_class,
)

CAMERA_INDEX = 0  # change to 1, 2, etc. if you have multiple cameras
CONF_THRESHOLD = 0.5


def run_detection(camera_index: int = CAMERA_INDEX, model_path: str = 'yolov8n.pt') -> None:
    """
    Opens the webcam and runs the full detection pipeline, calling each
    tool in turn, until the user presses 'd' to quit.
    """
    try:
        capture = open_camera_tool(camera_index)
    except RuntimeError as e:
        print(e)
        return

    model = load_detection_model_tool(model_path)
    print("Camera opened. Press 'd' in the video window to close it.")

    while True:
        isTrue, frame = read_frame_tool(capture)

        if not isTrue:
            print("End of video or failed to read frame")
            break

        # 1) Grayscale
        gray = grayscale_tool(frame)

        # 2) Resize
        frame = resize_tool(frame, 600, 400)

        # 3) Fixed rectangle
        frame = draw_rectangle_tool(frame, (50, 50), (200, 200), (0, 255, 0), 2)

        # 4) Detect objects
        detections = detect_objects_tool(model, frame, CONF_THRESHOLD)
        frame = draw_detections_tool(frame, detections)
        class_name = best_detection_class(detections)

        # 5) Put class name top-left
        frame = put_class_text_tool(frame, class_name, (10, 30))

        # 6) Show windows
        show_frame_tool('Gray', gray)
        show_frame_tool('Classification', frame)

        if cv2.waitKey(20) & 0xFF == ord('d'):
            break

    release_camera_tool(capture)


if __name__ == "__main__":
    run_detection()