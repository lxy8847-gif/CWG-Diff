"""Dependency-free training-loss history and SVG curve output."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Sequence


LossPoint = tuple[int, float]


def _validated_points(name: str, points: Sequence[LossPoint]) -> list[LossPoint]:
    validated: list[LossPoint] = []
    for step, loss in points:
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            raise ValueError(f"{name} loss steps must be positive integers")
        value = float(loss)
        if not math.isfinite(value):
            raise ValueError(f"{name} loss values must be finite")
        validated.append((step, value))
    return sorted(validated)


def _svg_polyline(
    points: Sequence[LossPoint],
    x_scale,
    y_scale,
    color: str,
) -> str:
    coordinates = " ".join(
        f"{x_scale(step):.2f},{y_scale(loss):.2f}" for step, loss in points
    )
    circles = "".join(
        f'<circle cx="{x_scale(step):.2f}" cy="{y_scale(loss):.2f}" '
        f'r="2.5" fill="{color}"/>'
        for step, loss in points
    )
    return (
        f'<polyline points="{coordinates}" fill="none" stroke="{color}" '
        f'stroke-width="2.5" stroke-linejoin="round"/>{circles}'
    )


def _loss_curve_svg(
    training: Sequence[LossPoint], validation: Sequence[LossPoint]
) -> str:
    width, height = 960, 540
    left, right, top, bottom = 90, 35, 55, 70
    plot_width = width - left - right
    plot_height = height - top - bottom
    all_points = [*training, *validation]
    max_step = max(step for step, _ in all_points)
    losses = [loss for _, loss in all_points]
    y_min, y_max = min(losses), max(losses)
    if y_min == y_max:
        padding = max(abs(y_min) * 0.05, 1e-6)
    else:
        padding = (y_max - y_min) * 0.08
    y_min -= padding
    y_max += padding

    def x_scale(step: int) -> float:
        return left + plot_width * step / max(max_step, 1)

    def y_scale(loss: float) -> float:
        return top + plot_height * (y_max - loss) / (y_max - y_min)

    grid: list[str] = []
    for index in range(6):
        fraction = index / 5
        x = left + plot_width * fraction
        step_label = round(max_step * fraction)
        grid.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" '
            f'y2="{top + plot_height}" stroke="#e5e7eb"/>'
        )
        grid.append(
            f'<text x="{x:.2f}" y="{top + plot_height + 28}" '
            f'text-anchor="middle" font-size="14">{step_label}</text>'
        )
        y = top + plot_height * fraction
        loss_label = y_max - (y_max - y_min) * fraction
        grid.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" '
            f'y2="{y:.2f}" stroke="#e5e7eb"/>'
        )
        grid.append(
            f'<text x="{left - 12}" y="{y + 5:.2f}" text-anchor="end" '
            f'font-size="14">{loss_label:.4g}</text>'
        )

    series = [_svg_polyline(training, x_scale, y_scale, "#2563eb")]
    legend = [
        '<line x1="720" y1="24" x2="750" y2="24" stroke="#2563eb" '
        'stroke-width="3"/><text x="758" y="29" font-size="14">Training</text>'
    ]
    if validation:
        series.append(_svg_polyline(validation, x_scale, y_scale, "#dc2626"))
        legend.append(
            '<line x1="820" y1="24" x2="850" y2="24" stroke="#dc2626" '
            'stroke-width="3"/><text x="858" y="29" font-size="14">Validation</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        '<g font-family="Arial, sans-serif" fill="#111827">'
        '<text x="480" y="32" text-anchor="middle" font-size="22" '
        'font-weight="bold">Training Loss</text>'
        + "".join(grid)
        + f'<line x1="{left}" y1="{top + plot_height}" '
        f'x2="{left + plot_width}" y2="{top + plot_height}" stroke="#111827"/>'
        f'<line x1="{left}" y1="{top}" x2="{left}" '
        f'y2="{top + plot_height}" stroke="#111827"/>'
        '<text x="480" y="520" text-anchor="middle" font-size="16">Step</text>'
        '<text x="22" y="270" text-anchor="middle" font-size="16" '
        'transform="rotate(-90 22 270)">MSE Loss</text>'
        + "".join(series)
        + "".join(legend)
        + "</g></svg>\n"
    )


def save_loss_artifacts(
    directory: str | Path,
    training: Sequence[LossPoint],
    validation: Sequence[LossPoint] = (),
) -> tuple[Path, Path]:
    """Save CSV values and an SVG curve; return ``(history_path, curve_path)``."""
    training_points = _validated_points("training", training)
    validation_points = _validated_points("validation", validation)
    if not training_points:
        raise ValueError("at least one training loss point is required")

    output_directory = Path(directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    history_path = output_directory / "loss_history.csv"
    curve_path = output_directory / "loss_curve.svg"

    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("series", "step", "loss"))
        writer.writerows(("train", step, f"{loss:.12g}") for step, loss in training_points)
        writer.writerows(
            ("validation", step, f"{loss:.12g}")
            for step, loss in validation_points
        )
    curve_path.write_text(
        _loss_curve_svg(training_points, validation_points), encoding="utf-8"
    )
    return history_path, curve_path
