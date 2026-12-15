
import time

import cv2
import numpy as np


class BackgroundManager:
    """
    Collects and maintains a clean background.

    Features:
    - Automatic background accumulation.
    - Three-second manual capture countdown.
    - Multi-frame background capture.
    - Per-pixel background validity tracking.
    - Inpainting for pixels never observed without a person.
    """

    def __init__(
        self,
        mask_threshold: float = 0.10,
        capture_delay: float = 3.0,
        capture_frames: int = 8,
        max_person_ratio: float = 0.025,
        learning_rate: float = 0.08,
    ):
        self.mask_threshold = mask_threshold
        self.capture_delay = capture_delay
        self.capture_frames = capture_frames
        self.max_person_ratio = max_person_ratio
        self.learning_rate = learning_rate

        self.background = None
        self.known_mask = None

        self.capture_requested_at = None
        self.capture_samples = []

        self.last_status = "Background is learning automatically"

    def _prepare_mask(self, person_mask, width, height):
        mask = cv2.resize(
            person_mask.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )

        return np.clip(
            np.nan_to_num(mask, nan=0.0),
            0.0,
            1.0,
        )

    def update(
        self,
        frame: np.ndarray,
        person_mask: np.ndarray,
        current_time: float = None,
        allow_learning: bool = True,
    ):
        if current_time is None:
            current_time = time.perf_counter()

        height, width = frame.shape[:2]

        if (
            self.background is None
            or self.background.shape[:2] != (height, width)
        ):
            self.background = np.zeros(
                (height, width, 3),
                dtype=np.float32,
            )

            self.known_mask = np.zeros(
                (height, width),
                dtype=bool,
            )

        mask = self._prepare_mask(
            person_mask,
            width,
            height,
        )

        # Pixels with low person confidence are considered visible.
        visible = mask < self.mask_threshold

        # Automatically learn the background where no person exists.
        if allow_learning and self.capture_requested_at is None:
            self._learn(frame, visible)

        # Process a requested manual capture.
        if self.capture_requested_at is not None:
            elapsed = current_time - self.capture_requested_at

            if elapsed < self.capture_delay:
                remaining = self.capture_delay - elapsed
                self.last_status = (
                    f"Leave the frame! Capturing in {remaining:.1f}s"
                )
            else:
                self._collect_capture_frame(
                    frame,
                    mask,
                    visible,
                )

        return self.last_status

    def _learn(self, frame, visible):
        if not np.any(visible):
            return

        if not np.any(self.known_mask):
            self.background[visible] = frame[visible].astype(
                np.float32
            )
            self.known_mask[visible] = True
            return

        # Update only pixels not covered by the person.
        existing = visible & self.known_mask
        new_pixels = visible & ~self.known_mask

        if np.any(existing):
            current = frame[existing].astype(np.float32)

            self.background[existing] = (
                self.background[existing]
                * (1.0 - self.learning_rate)
                + current * self.learning_rate
            )

        if np.any(new_pixels):
            self.background[new_pixels] = frame[new_pixels].astype(
                np.float32
            )
            self.known_mask[new_pixels] = True

    def request_capture(self):
        self.capture_requested_at = time.perf_counter()
        self.capture_samples = []

        self.last_status = (
            "Leave the frame! Background capture starts in 3 seconds"
        )

    def cancel_capture(self):
        self.capture_requested_at = None
        self.capture_samples = []
        self.last_status = "Background capture cancelled"

    def _collect_capture_frame(self, frame, mask, visible):
        person_ratio = float(np.mean(mask >= self.mask_threshold))

        if person_ratio > self.max_person_ratio:
            self.last_status = (
                "Person detected! Leave the frame to capture background"
            )
            return

        self.capture_samples.append(frame.copy())

        self.last_status = (
            f"Capturing clean background: "
            f"{len(self.capture_samples)}/{self.capture_frames}"
        )

        if len(self.capture_samples) >= self.capture_frames:
            self._finish_capture()

    def _finish_capture(self):
        # Median reduces noise and occasional camera artifacts.
        stack = np.stack(
            self.capture_samples,
            axis=0,
        )

        clean_background = np.median(
            stack,
            axis=0,
        ).astype(np.uint8)

        self.background = clean_background.astype(np.float32)

        height, width = clean_background.shape[:2]

        self.known_mask = np.ones(
            (height, width),
            dtype=bool,
        )

        self.capture_samples = []
        self.capture_requested_at = None

        self.last_status = "Clean background captured successfully!"

    def get_background(self):
        if self.background is None:
            return None

        background = np.clip(
            self.background,
            0,
            255,
        ).astype(np.uint8)

        unknown = ~self.known_mask

        if not np.any(unknown):
            return background

        known_count = int(np.count_nonzero(self.known_mask))

        if known_count < 100:
            return None

        # Reconstruct never-observed regions from nearby pixels.
        inpaint_mask = unknown.astype(np.uint8) * 255

        reconstructed = cv2.inpaint(
            background,
            inpaint_mask,
            7,
            cv2.INPAINT_TELEA,
        )

        return reconstructed

    def get_coverage(self):
        if self.known_mask is None:
            return 0.0

        return float(np.mean(self.known_mask)) * 100.0

    def reset(self):
        self.background = None
        self.known_mask = None

        self.capture_requested_at = None
        self.capture_samples = []

        self.last_status = "Background reset"
