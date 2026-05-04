"""
src/violation/signal_manager.py
Simulates/tracks traffic signal state (RED/GREEN/YELLOW).

In production: replace with real signal feed (API / GPIO / ML classifier).
"""

from loguru import logger


class TrafficSignalManager:
    """
    Time-based signal state machine.

    Cycles: GREEN → YELLOW → RED → GREEN ...

    Usage:
        signal = TrafficSignalManager(config, fps=25)
        state  = signal.get_state(frame_id)
    """

    STATES = ["GREEN", "YELLOW", "RED"]

    def __init__(self, config: dict, fps: float):
        sig = config["signal"]
        self.fps = fps
        self.durations = {
            "GREEN":  int(sig["green_duration"]  * fps),
            "YELLOW": int(sig["yellow_duration"] * fps),
            "RED":    int(sig["red_duration"]    * fps),
        }
        self.cycle_len = sum(self.durations.values())
        logger.info(
            f"SignalManager | cycle={self.cycle_len} frames "
            f"| G={self.durations['GREEN']} Y={self.durations['YELLOW']} R={self.durations['RED']}"
        )

    def get_state(self, frame_id: int) -> str:
        """Return signal state for a given frame."""
        pos = frame_id % self.cycle_len
        if pos < self.durations["GREEN"]:
            return "GREEN"
        elif pos < self.durations["GREEN"] + self.durations["YELLOW"]:
            return "YELLOW"
        else:
            return "RED"

    def frames_until_next(self, frame_id: int) -> tuple:
        """Return (current_state, frames_remaining_in_state)."""
        state = self.get_state(frame_id)
        pos = frame_id % self.cycle_len

        if state == "GREEN":
            remaining = self.durations["GREEN"] - pos
        elif state == "YELLOW":
            remaining = self.durations["GREEN"] + self.durations["YELLOW"] - pos
        else:
            remaining = self.cycle_len - pos

        return state, max(0, remaining)