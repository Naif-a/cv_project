"""
Simple command-driven agent.

Type commands at the prompt. When you ask it to open/start the camera,
it runs the full detection pipeline (grayscale, resize, rectangle,
YOLOv8 detection, class label, 'Classification' window) until you press
'd' in the video window to close it, then the agent is ready for the
next command.

Example commands:
  open camera / open cam / start camera / start detection
  exit / quit / close agent
"""

from detection import run_detection

# Keywords that should trigger the camera pipeline.
OPEN_CAMERA_KEYWORDS = ["open cam", "open the cam", "start cam", "start detection", "open camera"]
EXIT_KEYWORDS = ["exit", "quit", "close agent", "stop agent"]


def handle_command(command: str) -> bool:
    """
    Interprets a single text command.
    Returns False if the agent should stop, True to keep listening.
    """
    text = command.strip().lower()

    if not text:
        return True

    if any(keyword in text for keyword in EXIT_KEYWORDS):
        print("Agent: shutting down. Goodbye.")
        return False

    if any(keyword in text for keyword in OPEN_CAMERA_KEYWORDS):
        print("Agent: opening the camera and starting detection...")
        run_detection()
        print("Agent: camera closed. Ready for the next command.")
        return True

    print(f"Agent: I don't recognize '{command}'. Try 'open camera' or 'exit'.")
    return True


def main():
    print("Agent ready. Type a command (e.g. 'open camera'), or 'exit' to quit.")
    running = True
    while running:
        try:
            command = input("> ")
        except (EOFError, KeyboardInterrupt):
            print("\nAgent: shutting down. Goodbye.")
            break
        running = handle_command(command)


if __name__ == "__main__":
    main()