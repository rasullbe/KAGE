
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


class PersonSegmenter:
    """
    Separates a person from the background using MediaPipe.
    """

    def __init__(self, model_path: str):
        model_file = Path(model_path)

        if not model_file.exists():
            raise FileNotFoundError(
                f"Segmentation model not found: {model_file}"
            )

        options = mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_file)
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            output_confidence_masks=True,
            output_category_mask=False,
        )

        self.segmenter = (
            mp.tasks.vision.ImageSegmenter.create_from_options(options)
        )

    def process(self, frame: np.ndarray) -> np.ndarray:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = self.segmenter.segment(mp_image)

        if not result.confidence_masks:
            raise RuntimeError(
                "Segmentation returned no confidence masks"
            )

        person_mask = result.confidence_masks[0].numpy_view()

        return np.array(person_mask, copy=True)

    def close(self):
        self.segmenter.close()
