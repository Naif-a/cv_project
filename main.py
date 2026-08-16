"""
Entry point: runs the detection pipeline directly (no agent commands).
For the command-driven agent, run agent.py instead.
"""

from detection import run_detection

if __name__ == "__main__":
    run_detection()