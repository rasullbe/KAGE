
from dataclasses import dataclass
from typing import Optional
import time


@dataclass
class GestureEvent:
    event_name: str
    gesture_name: str
    hand_index: int
    timestamp: float


class GestureController:
    """
    Converts stabilized gestures into one-time events.

    Temporary detection instability does not reset
    the currently active gesture.
    """

    GESTURE_EVENTS = {
        "Open Palm": "palm_detected",
        "Fist": "fist_detected",
        "Peace": "peace_detected",
        "Pointing": "pointing_detected",
        "Thumbs Up": "thumbs_up_detected",
        "FUCK": "middle_finger_detected",
    }

    def __init__(self, cooldown: float = 0.5):
        self.cooldown = cooldown
        self.active_gestures = {}
        self.last_event_time = {}

    def update(
        self,
        gesture_name: str,
        stable: bool,
        hand_index: int
    ) -> Optional[GestureEvent]:

        # Ignore unstable frames without resetting active gesture.
        if not stable or gesture_name == "Unknown":
            return None

        previous_gesture = self.active_gestures.get(hand_index)

        # Same gesture is already active.
        if previous_gesture == gesture_name:
            return None

        self.active_gestures[hand_index] = gesture_name

        event_name = self.GESTURE_EVENTS.get(gesture_name)

        if event_name is None:
            return None

        now = time.monotonic()
        cooldown_key = (hand_index, gesture_name)

        last_time = self.last_event_time.get(cooldown_key, 0.0)

        if now - last_time < self.cooldown:
            return None

        self.last_event_time[cooldown_key] = now

        return GestureEvent(
            event_name=event_name,
            gesture_name=gesture_name,
            hand_index=hand_index,
            timestamp=now
        )

    def reset_hand(self, hand_index: int):
        self.active_gestures.pop(hand_index, None)

    def reset(self):
        self.active_gestures.clear()
        self.last_event_time.clear()
