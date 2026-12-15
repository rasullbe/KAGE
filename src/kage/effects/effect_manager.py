
from typing import Optional

import numpy as np

from kage.effects.effect_base import BaseEffect


class EffectManager:
    """
    Controls the lifecycle of visual effects.
    """

    def __init__(self):
        self.effects: dict[str, BaseEffect] = {}
        self.active_effect: Optional[BaseEffect] = None

    def register(self, effect: BaseEffect):
        if effect.name in self.effects:
            raise ValueError(
                f"Effect '{effect.name}' is already registered"
            )

        self.effects[effect.name] = effect

    def activate(self, effect_name: str):
        if effect_name not in self.effects:
            raise KeyError(
                f"Effect '{effect_name}' is not registered"
            )

        if self.active_effect is not None:
            self.active_effect.stop()

        self.active_effect = self.effects[effect_name]
        self.active_effect.start()

    def update(
        self,
        frame: np.ndarray,
        person_mask: np.ndarray,
        delta_time: float
    ) -> np.ndarray:

        if self.active_effect is None:
            return frame

        if not self.active_effect.is_active:
            return frame

        return self.active_effect.update(
            frame,
            person_mask,
            delta_time
        )

    def deactivate(self):
        if self.active_effect is not None:
            self.active_effect.stop()
            self.active_effect = None

    def get_available_effects(self) -> list[str]:
        return list(self.effects.keys())
