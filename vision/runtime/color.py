"""Lighting-calibrated Lab prototype classifier for the ten block colours."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

COLOR_NAMES = ("white", "qing", "skyblue", "yellow", "red", "gray", "green", "purple", "black", "orange")


def rgb_to_lab(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """Convert an sRGB sample to CIE Lab (D65)."""

    def linearize(value: float) -> float:
        value /= 255.0
        return ((value + 0.055) / 1.055) ** 2.4 if value > 0.04045 else value / 12.92

    red, green, blue = (linearize(value) for value in rgb)
    x = (red * 0.4124564 + green * 0.3575761 + blue * 0.1804375) / 0.95047
    y = red * 0.2126729 + green * 0.7151522 + blue * 0.0721750
    z = (red * 0.0193339 + green * 0.1191920 + blue * 0.9503041) / 1.08883

    def f(value: float) -> float:
        delta = 6 / 29
        return value ** (1 / 3) if value > delta**3 else value / (3 * delta**2) + 4 / 29

    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def trimmed_lab_summary(
    lab_samples: Sequence[tuple[float, float, float]],
    low_fraction: float = 0.15,
    high_fraction: float = 0.10,
) -> tuple[float, float, float]:
    """Median Lab after dropping the darkest and brightest pixels by L.

    Side faces in shadow and specular highlights on the top face pull a plain
    median towards black/white; dropping both tails keeps the body colour.
    """

    if not lab_samples:
        raise ValueError("no samples")
    ordered = sorted(lab_samples, key=lambda value: value[0])
    count = len(ordered)
    start = int(count * low_fraction)
    stop = count - int(count * high_fraction)
    kept = ordered[start:stop] if stop > start else ordered
    return tuple(sorted(channel)[len(channel) // 2] for channel in zip(*kept))  # type: ignore[return-value]


def white_balance_gains(reference_rgb: Iterable[tuple[float, float, float]]) -> tuple[float, float, float]:
    """Per-channel gains that make a neutral reference (tray or grey card) grey.

    Gains are normalised so green stays 1.0, which keeps exposure unchanged.
    """

    samples = list(reference_rgb)
    if not samples:
        raise ValueError("no reference samples")
    medians = [sorted(channel)[len(channel) // 2] for channel in zip(*samples)]
    if min(medians) <= 0:
        raise ValueError("reference must not contain a black channel")
    return (medians[1] / medians[0], 1.0, medians[1] / medians[2])


def apply_gains(rgb: tuple[float, float, float], gains: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(min(255.0, float(value) * gain) for value, gain in zip(rgb, gains))  # type: ignore[return-value]


@dataclass(frozen=True)
class ColorResult:
    name: str
    confidence: float
    distance: float
    margin: float


class ColorPrototypeClassifier:
    """Classify masked RGB pixels against measured per-colour Lab prototypes.

    Prototypes must be collected from the actual MaixCAM2, lens, lighting and
    printed blocks. The classifier abstains when distance or class margin is
    outside configured bounds.
    """

    def __init__(
        self,
        prototypes: dict[str, tuple[float, float, float]],
        max_distance: float = 24.0,
        min_margin: float = 3.0,
        *,
        summary: str = "median",
        lightness_weight: float = 1.0,
        chroma_weight: float = 1.0,
        gains: tuple[float, float, float] | None = None,
        allow_partial: bool = False,
    ) -> None:
        missing = set(COLOR_NAMES) - set(prototypes)
        extra = set(prototypes) - set(COLOR_NAMES)
        if extra or (missing and not allow_partial) or len(prototypes) < 2:
            raise ValueError(f"prototype names mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
        if summary not in {"median", "trimmed"}:
            raise ValueError("summary must be 'median' or 'trimmed'")
        if lightness_weight <= 0 or chroma_weight < 0:
            raise ValueError("lightness_weight must be positive and chroma_weight non-negative")
        self.prototypes = {name: tuple(map(float, prototypes[name])) for name in COLOR_NAMES if name in prototypes}
        self.missing = tuple(name for name in COLOR_NAMES if name not in prototypes)
        self.summary = summary
        self.lightness_weight = float(lightness_weight)
        self.chroma_weight = float(chroma_weight)
        self.gains = tuple(map(float, gains)) if gains is not None else None
        if any(len(value) != 3 or not all(math.isfinite(x) for x in value) for value in self.prototypes.values()):
            raise ValueError("each Lab prototype must contain three finite values")
        self.max_distance = max_distance
        self.min_margin = min_margin

    @classmethod
    def from_json(cls, path: str | Path) -> "ColorPrototypeClassifier":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            data["lab_prototypes"],
            data.get("max_distance", 24.0),
            data.get("min_margin", 3.0),
            summary=data.get("summary", "median"),
            lightness_weight=data.get("lightness_weight", 1.0),
            chroma_weight=data.get("chroma_weight", 1.0),
            gains=data.get("gains"),
            allow_partial=bool(data.get("partial", False)),
        )

    def distance(self, lab_a: Sequence[float], lab_b: Sequence[float]) -> float:
        """Weighted Lab distance split into lightness, chroma and hue terms.

        With both weights at 1.0 this is plain Euclidean Lab distance. Shadows
        lower L and chroma together but barely move hue, so weights below 1.0
        let hue decide between e.g. a shaded cobalt blue and a lit purple.
        """

        delta_l = lab_a[0] - lab_b[0]
        delta_a = lab_a[1] - lab_b[1]
        delta_b = lab_a[2] - lab_b[2]
        delta_c = math.hypot(lab_a[1], lab_a[2]) - math.hypot(lab_b[1], lab_b[2])
        delta_h_sq = max(0.0, delta_a**2 + delta_b**2 - delta_c**2)
        return math.sqrt((self.lightness_weight * delta_l) ** 2 + (self.chroma_weight * delta_c) ** 2 + delta_h_sq)

    def summarize(self, rgb_samples: Iterable[tuple[float, float, float]]) -> tuple[float, float, float] | None:
        samples = list(rgb_samples)
        if not samples:
            return None
        if self.gains is not None:
            samples = [apply_gains(tuple(map(float, sample)), self.gains) for sample in samples]
        lab_samples = [rgb_to_lab(tuple(map(float, sample))) for sample in samples]
        if self.summary == "trimmed":
            return trimmed_lab_summary(lab_samples)
        # The component-wise median rejects highlights and small background leaks.
        return tuple(sorted(channel)[len(channel) // 2] for channel in zip(*lab_samples))  # type: ignore[return-value]

    def classify(self, rgb_samples: Iterable[tuple[float, float, float]]) -> ColorResult | None:
        observed = self.summarize(rgb_samples)
        if observed is None:
            return None
        return self.classify_lab(observed)

    def classify_lab(self, observed: Sequence[float]) -> ColorResult | None:
        ranked = sorted(
            (self.distance(observed, prototype), name)
            for name, prototype in self.prototypes.items()
        )
        distance, name = ranked[0]
        margin = ranked[1][0] - distance
        if distance > self.max_distance or margin < self.min_margin:
            return None
        margin_factor = min(1.0, margin / (2 * self.min_margin)) if self.min_margin > 0 else 1.0
        confidence = max(0.0, min(1.0, (1.0 - distance / self.max_distance) * margin_factor))
        return ColorResult(name, confidence, distance, margin)
