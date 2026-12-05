"""Common detector interface so fly circuit and baselines are swappable."""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Detection:
    danger: bool                    # should the robot react?
    direction: Optional[str]        # "left" | "center" | "right" | None
    score: float                    # detector-specific confidence (higher = more dangerous)
    debug: dict = field(default_factory=dict)  # anything the visualizer may want


class Detector:
    name = "base"

    def process(self, frame_bgr) -> Detection:  # pragma: no cover
        raise NotImplementedError

    def reset(self):
        pass

    def n_params(self) -> int:
        return 0


def column_to_direction(x_frac: float) -> str:
    """Map horizontal position (0..1) to left/center/right."""
    if x_frac < 1 / 3:
        return "left"
    if x_frac > 2 / 3:
        return "right"
    return "center"
