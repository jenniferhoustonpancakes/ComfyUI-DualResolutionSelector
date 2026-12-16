"""
Dual Resolution Selector
Primary: match upscaled & downscaled aspects to each other.
Secondary: stay near the requested aspect and inside megapixel budgets.
Hard limits via tolerance_ratio_match and tolerance_ratio_target.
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
    tolerance_ratio_target: float,
) -> List[Tuple[int, int, float, float]]:
    """
    Candidates whose area is inside ±tolerance_size and whose aspect
    is inside ±tolerance_ratio_target of the requested aspect_ratio.
    """
    target_pixels = megapixels * 1024.0 * 1024.0
    min_pixels = target_pixels * (1.0 - tolerance_size)
    max_pixels = target_pixels * (1.0 + tolerance_size)

    min_aspect = aspect_ratio * (1.0 - tolerance_ratio_target)
    max_aspect = aspect_ratio * (1.0 + tolerance_ratio_target)

    ideal_h = math.sqrt(target_pixels / aspect_ratio)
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
        ideal_w = h * aspect_ratio
        for delta in range(-6, 7):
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
                        "tooltip": "Desired width/height ratio (guide).",
                    },
                ),
                "multiple": (
                    "INT",
                    {
                        "default": 32,
                        "min": 8,
                        "max": 128,
                        "step": 8,
                        "tooltip": "Dimension multiple (32 for Minimax H3).",
                    },
                ),
                "upscaled_megapixels": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.05,
                        "max": 32.0,
                        "step": 0.05,
                    },
                ),
                "downscaled_megapixels": (
                    "FLOAT",
                    {
                        "default": 0.4,
                        "min": 0.05,
                        "max": 16.0,
                        "step": 0.05,
                    },
                ),
                "tolerance_size": (
                    "FLOAT",
                    {
                        "default": 0.15,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "± percentage allowed on each megapixel target.",
                    },
                ),
                "tolerance_ratio_match": (
                    "FLOAT",
                    {
                        "default": 0.01,
                        "min": 0.0,
                        "max": 0.5,
                        "step": 0.001,
                        "tooltip": "Maximum allowed absolute difference between the "
                                   "upscaled and downscaled aspect ratios. "
                                   "0.01 ≈ aspects must be within 0.01 of each other. "
                                   "Pairs that exceed this raise an error.",
                    },
                ),
                "tolerance_ratio_target": (
                    "FLOAT",
                    {
                        "default": 0.05,
                        "min": 0.0,
                        "max": 0.5,
                        "step": 0.005,
                        "tooltip": "Maximum relative deviation of either resolution "
                                   "from the requested aspect ratio (0.05 = ±5 %). "
                                   "Candidates outside this band are discarded; "
                                   "if none remain an error is raised.",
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
        "Finds downscaled & upscaled resolutions whose aspects match each other "
        "as closely as possible, while staying inside size and target-ratio limits. "
        "Raises an error if no valid pair exists."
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
        tolerance_ratio_match: float,
        tolerance_ratio_target: float,
    ):
        down_cands = _generate_candidates(
            aspect_ratio, downscaled_megapixels, multiple,
            tolerance_size, tolerance_ratio_target,
        )
        up_cands = _generate_candidates(
            aspect_ratio, upscaled_megapixels, multiple,
            tolerance_size, tolerance_ratio_target,
        )

        if not down_cands or not up_cands:
            raise ValueError(
                f"No candidate resolutions within tolerance_size={tolerance_size} "
                f"and tolerance_ratio_target={tolerance_ratio_target} for the given "
                f"megapixel targets. Try relaxing the tolerances."
            )

        best = None
        best_pair_err = float("inf")
        best_guide_err = float("inf")
        best_area_err = float("inf")

        for dw, dh, d_asp, d_area_err in down_cands:
            for uw, uh, u_asp, u_area_err in up_cands:
                pair_err = abs(u_asp - d_asp)

                # Hard limit: aspects must be close enough to each other
                if pair_err > tolerance_ratio_match + 1e-12:
                    continue

                guide_err = abs(u_asp - aspect_ratio) + abs(d_asp - aspect_ratio)
                area_err = u_area_err + d_area_err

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
            raise ValueError(
                f"No resolution pair satisfies tolerance_ratio_match={tolerance_ratio_match} "
                f"(max |up_aspect − down_aspect|) while also staying inside "
                f"tolerance_ratio_target={tolerance_ratio_target} and "
                f"tolerance_size={tolerance_size}. "
                f"Relax one or more tolerances."
            )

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
