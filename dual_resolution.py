"""
Dual Resolution Selector
Primary goal: make downscaled & upscaled aspects as close as possible.
Secondary: stay near the requested aspect ratio and inside megapixel budgets.
"""

from __future__ import annotations
import math
from typing import List, Tuple


def _actual_aspect(width: int, height: int) -> float:
    if height == 0:
        return 0.0
    return round(width / height, 3)


def _generate_candidates(
    aspect_ratio: float,
    megapixels: float,
    multiple: int,
    tolerance_size: float,
    tolerance_ratio: float,
) -> List[Tuple[int, int, float, float]]:
    """
    Return list of (w, h, aspect, area_err) that satisfy:
      - area within ±tolerance_size of target
      - aspect within ±tolerance_ratio of requested aspect_ratio
    """
    target_pixels = megapixels * 1024.0 * 1024.0
    min_pixels = target_pixels * (1.0 - tolerance_size)
    max_pixels = target_pixels * (1.0 + tolerance_size)

    min_aspect = aspect_ratio * (1.0 - tolerance_ratio)
    max_aspect = aspect_ratio * (1.0 + tolerance_ratio)

    ideal_h = math.sqrt(target_pixels / aspect_ratio)
    # Generous search window so we don't miss good lattice points
    search_radius = max(
        multiple * 12,
        int(ideal_h * (math.sqrt(1.0 + max(tolerance_size, 0.05)) - 1.0) * 3)
        + multiple * 6,
    )
    h_min = max(multiple, int((ideal_h - search_radius) // multiple) * multiple)
    h_max = int((ideal_h + search_radius) // multiple) * multiple + multiple

    candidates = []
    seen = set()

    for h in range(h_min, h_max + 1, multiple):
        # Ideal width for this height at the *requested* aspect
        ideal_w = h * aspect_ratio
        # Also explore a small band of widths so we can hit different aspects
        for delta in range(-4, 5):
            w = max(multiple, int(round((ideal_w + delta * multiple) / multiple)) * multiple)
            if (w, h) in seen:
                continue
            seen.add((w, h))

            area = w * h
            if area < min_pixels or area > max_pixels:
                continue

            asp = w / h
            if asp < min_aspect or asp > max_aspect:
                continue

            area_err = abs(area - target_pixels)
            candidates.append((w, h, asp, area_err))

    # Fallback: classic rounding if nothing survived the filters
    if not candidates:
        h = max(multiple, int(round(ideal_h / multiple)) * multiple)
        w = max(multiple, int(round(h * aspect_ratio / multiple)) * multiple)
        candidates.append((w, h, w / h, abs(w * h - target_pixels)))

    return candidates


class DualResolutionSelector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "aspect_ratio": (
                    "FLOAT",
                    {
                        "default": 1.7777778,
                        "min": 0.05,
                        "max": 20.0,
                        "step": 0.001,
                        "tooltip": "Desired width/height ratio (guide only).",
                    },
                ),
                "multiple": (
                    "INT",
                    {
                        "default": 32,
                        "min": 8,
                        "max": 128,
                        "step": 8,
                        "tooltip": "Both dimensions will be multiples of this value (32 for Minimax H3).",
                    },
                ),
                "upscaled_megapixels": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.05,
                        "max": 32.0,
                        "step": 0.05,
                        "tooltip": "Target megapixels for the higher-resolution pass.",
                    },
                ),
                "downscaled_megapixels": (
                    "FLOAT",
                    {
                        "default": 0.4,
                        "min": 0.05,
                        "max": 16.0,
                        "step": 0.05,
                        "tooltip": "Target megapixels for the lower-resolution pass.",
                    },
                ),
                "tolerance_size": (
                    "FLOAT",
                    {
                        "default": 0.15,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "± percentage allowed on each megapixel target (0.15 = ±15 %).",
                    },
                ),
                "tolerance_ratio": (
                    "FLOAT",
                    {
                        "default": 0.03,
                        "min": 0.0,
                        "max": 0.5,
                        "step": 0.005,
                        "tooltip": "How far either resolution may drift from the requested "
                                   "aspect ratio (0.03 ≈ ±3 %). Candidates outside this band are discarded.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("INT", "INT", "FLOAT", "INT", "INT", "FLOAT")
    RETURN_NAMES = (
        "upscaled_width",
        "upscaled_height",
        "upscaled_aspect",
        "downscaled_width",
        "downscaled_height",
        "downscaled_aspect",
    )
    FUNCTION = "calculate"
    CATEGORY = "utils/resolution"
    DESCRIPTION = (
        "Searches for downscaled & upscaled resolution pairs whose aspect ratios "
        "are as close to each other as possible, while staying inside the size "
        "tolerance and near the requested aspect ratio."
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def calculate(
        self,
        aspect_ratio: float,
        multiple: int,
        upscaled_megapixels: float,
        downscaled_megapixels: float,
        tolerance_size: float,
        tolerance_ratio: float,
    ):
        down_cands = _generate_candidates(
            aspect_ratio, downscaled_megapixels, multiple,
            tolerance_size, tolerance_ratio,
        )
        up_cands = _generate_candidates(
            aspect_ratio, upscaled_megapixels, multiple,
            tolerance_size, tolerance_ratio,
        )

        best = None
        best_pair_err = float("inf")
        best_guide_err = float("inf")
        best_area_err = float("inf")

        for dw, dh, d_asp, d_area_err in down_cands:
            for uw, uh, u_asp, u_area_err in up_cands:
                pair_err = abs(u_asp - d_asp)
                guide_err = abs(u_asp - aspect_ratio) + abs(d_asp - aspect_ratio)
                area_err = u_area_err + d_area_err

                # Primary: closest aspects to each other
                # Secondary: closer to the requested aspect
                # Tertiary: closer to target areas
                if (
                    pair_err < best_pair_err - 1e-12
                    or (
                        abs(pair_err - best_pair_err) < 1e-12
                        and guide_err < best_guide_err - 1e-12
                    )
                    or (
                        abs(pair_err - best_pair_err) < 1e-12
                        and abs(guide_err - best_guide_err) < 1e-12
                        and area_err < best_area_err
                    )
                ):
                    best_pair_err = pair_err
                    best_guide_err = guide_err
                    best_area_err = area_err
                    best = (uw, uh, u_asp, dw, dh, d_asp)

        if best is None:
            # Absolute fallback (should almost never happen)
            ideal_h = math.sqrt(downscaled_megapixels * 1024 ** 2 / aspect_ratio)
            dh = max(multiple, int(round(ideal_h / multiple)) * multiple)
            dw = max(multiple, int(round(dh * aspect_ratio / multiple)) * multiple)
            ideal_h = math.sqrt(upscaled_megapixels * 1024 ** 2 / aspect_ratio)
            uh = max(multiple, int(round(ideal_h / multiple)) * multiple)
            uw = max(multiple, int(round(uh * aspect_ratio / multiple)) * multiple)
            best = (uw, uh, uw / uh, dw, dh, dw / dh)

        uw, uh, u_asp, dw, dh, d_asp = best
        return (
            uw,
            uh,
            _actual_aspect(uw, uh),
            dw,
            dh,
            _actual_aspect(dw, dh),
        )


NODE_CLASS_MAPPINGS = {
    "DualResolutionSelector": DualResolutionSelector,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DualResolutionSelector": "Dual Resolution Selector",
}
