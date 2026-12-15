
import time
from pathlib import Path

from kage.camera.camera_engine import CameraEngine
from kage.tracking.hand_tracker import HandTracker
from kage.gestures.gesture_recognizer import GestureRecognizer
from kage.gestures.gesture_stabilizer import GestureStabilizer
from kage.core.gesture_controller import GestureController
from kage.segmentation.person_segmenter import PersonSegmenter


class VisionEngine:
    """
    Combines camera, hand tracking, gesture recognition
    and person segmentation into one processing pipeline.
    """

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root)

        hand_model = (
            self.project_root
            / "models"
            / "hand_landmarker.task"
        )

        segmentation_model = (
            self.project_root
            / "models"
            / "segmentation"
            / "selfie_segmenter_landscape.tflite"
        )

        self.camera = CameraEngine(
            camera_index=0,
            width=640,
            height=480,
            target_fps=30,
            mirror=True
        )

        self.hand_tracker = HandTracker(str(hand_model))
        self.person_segmenter = PersonSegmenter(
            str(segmentation_model)
        )

        self.gesture_recognizer = GestureRecognizer()
        self.gesture_controller = GestureController()

        self.gesture_stabilizers = [
            GestureStabilizer(required_frames=6)
            for _ in range(2)
        ]

        self.running = False

    def start(self):
        self.camera.open()
        self.running = True

    def process_frame(self):
        frame = self.camera.read()

        if frame is None:
            return None

        start_time = time.perf_counter()

        hand_result = self.hand_tracker.process(frame)
        person_mask = self.person_segmenter.process(frame)

        hands = []

        hand_count = len(hand_result.hand_landmarks)

        for index, landmarks in enumerate(
            hand_result.hand_landmarks
        ):
            gesture = self.gesture_recognizer.recognize(
                landmarks
            )

            stabilized = self.gesture_stabilizers[index].update(
                gesture.name,
                gesture.confidence
            )

            event = self.gesture_controller.update(
                gesture_name=stabilized.name,
                stable=stabilized.stable,
                hand_index=index
            )

            hands.append({
                "index": index,
                "landmarks": landmarks,
                "gesture": stabilized.name,
                "confidence": stabilized.confidence,
                "stable": stabilized.stable,
                "event": event
            })

        for index in range(
            hand_count,
            len(self.gesture_stabilizers)
        ):
            self.gesture_stabilizers[index].reset()
            self.gesture_controller.reset_hand(index)

        processing_time = time.perf_counter() - start_time

        return {
            "frame": frame,
            "person_mask": person_mask,
            "hands": hands,
            "processing_time": processing_time
        }

    def stop(self):
        self.running = False

        self.camera.close()
        self.hand_tracker.close()
        self.person_segmenter.close()
        self.gesture_controller.reset()
