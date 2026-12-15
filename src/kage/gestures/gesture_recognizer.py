
from dataclasses import dataclass
import math


@dataclass
class GestureResult:
    name: str
    fingers: tuple[bool, bool, bool, bool, bool]
    confidence: float


class GestureRecognizer:
    """
    Recognizes basic hand gestures using 21 MediaPipe landmarks.

    Finger order:
    Thumb, Index, Middle, Ring, Pinky.
    """

    THUMB_TIP = 4
    THUMB_IP = 3

    FINGER_TIPS = (8, 12, 16, 20)
    FINGER_PIPS = (6, 10, 14, 18)

    def recognize(self, landmarks) -> GestureResult:
        if len(landmarks) != 21:
            return GestureResult("Unknown", (False,) * 5, 0.0)

        fingers = self._get_fingers_state(landmarks)

        thumb, index, middle, ring, pinky = fingers

        if middle and not index and not ring and not pinky:
            name = "FUCK"

        elif all(fingers):
            name = "Open Palm"

        elif not any(fingers):
            name = "Fist"

        elif index and middle and not ring and not pinky:
            name = "Peace"

        elif index and not middle and not ring and not pinky:
            name = "Pointing"

        elif thumb and not index and not middle and not ring and not pinky:
            name = "Thumbs Up"

        else:
            name = "Unknown"

        confidence = self._calculate_confidence(
            landmarks, fingers, name
        )

        return GestureResult(name, fingers, confidence)

    def _get_fingers_state(self, landmarks):
        wrist = landmarks[0]

        thumb_tip = landmarks[self.THUMB_TIP]
        thumb_ip = landmarks[self.THUMB_IP]

        thumb_extended = (
            self._distance(thumb_tip, wrist)
            > self._distance(thumb_ip, wrist) * 1.15
        )

        fingers = [thumb_extended]

        for tip_id, pip_id in zip(
            self.FINGER_TIPS,
            self.FINGER_PIPS
        ):
            tip = landmarks[tip_id]
            pip = landmarks[pip_id]

            extended = (
                self._distance(tip, wrist)
                > self._distance(pip, wrist) * 1.1
            )

            fingers.append(extended)

        return tuple(fingers)

    @staticmethod
    def _distance(a, b):
        return math.sqrt(
            (a.x - b.x) ** 2
            + (a.y - b.y) ** 2
            + (a.z - b.z) ** 2
        )

    @staticmethod
    def _calculate_confidence(landmarks, fingers, name):
        if name == "Unknown":
            return 0.0

        return 0.85
