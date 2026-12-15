
from abc import ABC, abstractmethod

import numpy as np


class BaseEffect(ABC):
    """
    Base interface for all KAGE visual effects.
    """

    def __init__(self, name: str):
        self.name = name
        self.is_active = False

    @abstractmethod
    def start(self):
        """Initialize and activate the effect."""
        pass

    @abstractmethod
    def update(
        self,
        frame: np.ndarray,
        person_mask: np.ndarray,
        delta_time: float
    ) -> np.ndarray:
        """Process a frame and return the modified frame."""
        pass

    @abstractmethod
    def stop(self):
        """Stop the effect and release its resources."""
        pass
