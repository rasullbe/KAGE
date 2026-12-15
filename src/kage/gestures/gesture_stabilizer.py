
from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class StabilizedGesture:
    name: str
    confidence: float
    stable: bool


class GestureStabilizer:
    """
    Confirms a gesture only after repeated consistent detections.

    Each hand should have its own stabilizer instance.
    """

    def __init__(
        self,
        required_frames: int = 6,
        history_size: int = 10
    ):
        if required_frames < 1:
            raise ValueError("required_frames must be at least 1")

        if history_size < required_frames:
            raise ValueError(
                "history_size must be >= required_frames"
            )

        self.required_frames = required_frames
        self.history = deque(maxlen=history_size)

        self.current_gesture = "Unknown"
        self.current_confidence = 0.0

    def update(
        self,
        gesture_name: Optional[str],
        confidence: float = 0.0
    ) -> StabilizedGesture:

        if not gesture_name or gesture_name == "Unknown":
            self.reset()
            return StabilizedGesture(
                name="Unknown",
                confidence=0.0,
                stable=False
            )

        self.history.append((gesture_name, confidence))

        matching = [
            item for item in self.history
            if item[0] == gesture_name
        ]

        stable = len(matching) >= self.required_frames

        if stable:
            self.current_gesture = gesture_name
            self.current_confidence = (
                sum(item[1] for item in matching) / len(matching)
            )

        return StabilizedGesture(
            name=self.current_gesture if stable else "Detecting...",
            confidence=self.current_confidence if stable else confidence,
            stable=stable
        )

    def reset(self):
        self.history.clear()
        self.current_gesture = "Unknown"
        self.current_confidence = 0.0
