
import cv2
import numpy as np

from kage.effects.effect_base import BaseEffect


class InfinityDisintegrationEffect(BaseEffect):
    """
    Thanos-inspired pixel disintegration.

    Features:
    - Top-to-bottom dissolution wave.
    - Randomized per-pixel disappearance thresholds.
    - Original person pixels become colored particles.
    - Particles drift upward and sideways.
    - Disappeared person pixels are fully replaced by a clean background.
    - Vectorized particle simulation.
    """

    def __init__(
        self,
        duration: float = 3.5,
        particle_rate: int = 1200,
        max_particles: int = 18000,
        wave_noise: float = 0.07,
        wind: float = 30.0,
    ):
        super().__init__("Infinity Disintegration")

        self.duration = max(0.1, duration)
        self.particle_rate = max(1, particle_rate)
        self.max_particles = max(1, max_particles)
        self.wave_noise = max(0.0, wave_noise)
        self.wind = wind

        self.progress = 0.0
        self.background = None

        self.threshold_map = None
        self.previous_gone = None

        # x, y, velocity_x, velocity_y, lifetime, size
        self.particles = np.empty((0, 6), dtype=np.float32)
        self.particle_colors = np.empty((0, 3), dtype=np.float32)

        self.random = np.random.default_rng()

    def set_background(self, background: np.ndarray):
        if background is None:
            raise ValueError("Background cannot be None")

        self.background = background.copy()

    def start(self):
        if self.background is None:
            raise RuntimeError(
                "Capture an empty background before starting."
            )

        self.progress = 0.0
        self.threshold_map = None
        self.previous_gone = None

        self.particles = np.empty((0, 6), dtype=np.float32)
        self.particle_colors = np.empty((0, 3), dtype=np.float32)

        self.is_active = True

    def _initialize_maps(self, height: int, width: int):
        y = np.linspace(
            0.0,
            1.0,
            height,
            dtype=np.float32
        )[:, None]

        random_offset = self.random.uniform(
            -self.wave_noise,
            self.wave_noise,
            (height, width)
        ).astype(np.float32)

        self.threshold_map = np.clip(
            y + random_offset,
            0.0,
            1.0
        )

        self.previous_gone = np.zeros(
            (height, width),
            dtype=bool
        )

    def update(
        self,
        frame: np.ndarray,
        person_mask: np.ndarray,
        delta_time: float
    ) -> np.ndarray:

        if not self.is_active:
            return frame

        if self.background is None:
            return frame

        height, width = frame.shape[:2]

        # Match the background to the camera frame.
        if self.background.shape[:2] != (height, width):
            background = cv2.resize(
                self.background,
                (width, height),
                interpolation=cv2.INTER_LINEAR
            )
        else:
            background = self.background

        # Initialize the disappearance wave.
        if self.threshold_map is None:
            self._initialize_maps(height, width)

        # Resize segmentation mask.
        mask = cv2.resize(
            person_mask.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )

        mask = np.nan_to_num(
            mask,
            nan=0.0,
            posinf=1.0,
            neginf=0.0
        )

        mask = np.clip(mask, 0.0, 1.0)

        # Create a stronger binary silhouette.
        person_region = (mask > 0.22).astype(np.uint8)

        # Fill small holes in the silhouette.
        kernel = np.ones((5, 5), dtype=np.uint8)

        person_region = cv2.morphologyEx(
            person_region,
            cv2.MORPH_CLOSE,
            kernel
        )

        # Expand the silhouette slightly to reduce gray edges.
        person_region = cv2.dilate(
            person_region,
            np.ones((3, 3), dtype=np.uint8),
            iterations=1
        ).astype(bool)

        # Advance the effect.
        delta_time = float(np.clip(delta_time, 0.0, 0.1))

        self.progress = min(
            1.0,
            self.progress + delta_time / self.duration
        )

        # Determine which pixels have disappeared.
        gone = self.progress >= self.threshold_map

        # Only spawn particles from the person silhouette.
        newly_gone = (
            gone
            & ~self.previous_gone
            & person_region
        )

        self.previous_gone = gone.copy()

        # Spawn particles before replacing the original pixels.
        self._spawn_particles(
            frame,
            newly_gone,
            width,
            height
        )

        # Completely replace disappeared person pixels.
        # No transparency blending with the original person.
        disappeared_region = gone & person_region

        result = frame.copy()
        result[disappeared_region] = background[disappeared_region]

        # Update and render particles.
        self._update_particles(delta_time)
        self._render_particles(result, width, height)

        # Stay active after completion.
        # This prevents the original person from reappearing.

        return result

    def _spawn_particles(
        self,
        frame: np.ndarray,
        newly_gone: np.ndarray,
        width: int,
        height: int
    ):
        ys, xs = np.where(newly_gone)

        if len(xs) == 0:
            return

        available = self.max_particles - len(self.particles)

        if available <= 0:
            return

        count = min(
            len(xs),
            self.particle_rate,
            available
        )

        indices = self.random.choice(
            len(xs),
            size=count,
            replace=False
        )

        x = xs[indices].astype(np.float32)
        y = ys[indices].astype(np.float32)

        # Preserve original BGR pixel colors.
        colors = frame[
            y.astype(np.int32),
            x.astype(np.int32)
        ].astype(np.float32)

        velocity_x = (
            self.random.normal(0.0, 55.0, count)
            + self.wind
        )

        velocity_y = self.random.normal(
            -75.0,
            35.0,
            count
        )

        lifetime = self.random.uniform(
            0.7,
            1.8,
            count
        )

        sizes = self.random.uniform(
            1.0,
            2.5,
            count
        )

        new_particles = np.column_stack((
            x,
            y,
            velocity_x,
            velocity_y,
            lifetime,
            sizes
        )).astype(np.float32)

        self.particles = np.vstack((
            self.particles,
            new_particles
        ))

        self.particle_colors = np.vstack((
            self.particle_colors,
            colors
        ))

    def _update_particles(self, delta_time: float):
        if len(self.particles) == 0:
            return

        # Update positions.
        self.particles[:, 0] += (
            self.particles[:, 2] * delta_time
        )

        self.particles[:, 1] += (
            self.particles[:, 3] * delta_time
        )

        # Wind acceleration.
        self.particles[:, 2] += (
            self.wind * 0.15 * delta_time
        )

        # Air resistance and gravity.
        self.particles[:, 2] *= 0.995
        self.particles[:, 3] += 12.0 * delta_time

        # Reduce lifetime.
        self.particles[:, 4] -= delta_time

        alive = (
            (self.particles[:, 4] > 0.0)
            & (self.particles[:, 0] >= -10)
            & (self.particles[:, 0] < 1e6)
            & (self.particles[:, 1] >= -10)
            & (self.particles[:, 1] < 1e6)
        )

        self.particles = self.particles[alive]
        self.particle_colors = self.particle_colors[alive]

    def _render_particles(
        self,
        frame: np.ndarray,
        width: int,
        height: int
    ):
        if len(self.particles) == 0:
            return

        x = self.particles[:, 0].astype(np.int32)
        y = self.particles[:, 1].astype(np.int32)

        valid = (
            (x >= 0)
            & (x < width)
            & (y >= 0)
            & (y < height)
        )

        if not np.any(valid):
            return

        particles = self.particles[valid]
        colors = self.particle_colors[valid]

        x = x[valid]
        y = y[valid]

        # Fade particles as their lifetime decreases.
        alpha = np.clip(
            particles[:, 4] / 1.8,
            0.0,
            1.0
        )

        color_sum = np.zeros_like(
            frame,
            dtype=np.float32
        )

        weight_sum = np.zeros(
            (height, width),
            dtype=np.float32
        )

        weighted_colors = colors * alpha[:, None]

        np.add.at(
            color_sum,
            (y, x),
            weighted_colors
        )

        np.add.at(
            weight_sum,
            (y, x),
            alpha
        )

        occupied = weight_sum > 0

        particle_alpha = np.clip(
            weight_sum,
            0.0,
            1.0
        )

        particle_color = np.zeros_like(
            color_sum
        )

        particle_color[occupied] = (
            color_sum[occupied]
            / weight_sum[occupied, None]
        )

        frame[occupied] = (
            frame[occupied].astype(np.float32)
            * (1.0 - particle_alpha[occupied, None])
            + particle_color[occupied]
            * particle_alpha[occupied, None]
        ).astype(np.uint8)

    def stop(self):
        self.is_active = False
        self.progress = 0.0

        self.threshold_map = None
        self.previous_gone = None

        self.particles = np.empty((0, 6), dtype=np.float32)
        self.particle_colors = np.empty((0, 3), dtype=np.float32)
