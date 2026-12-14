"""
Dual Resolution Selector for paired upscaled/downscaled sampling
(useful for Minimax H3 and other dual-pass / two-stage workflows).

Given one aspect ratio, two megapixel budgets and a percentage tolerance,
searches for integer dimensions (multiples of `multiple`) whose area stays
inside the tolerance band and whose aspect ratio is closest to the target.
"""

from __future__ import annotations
import math


def _actual_aspect(width: int, height: int) -> float:
    """Return width/height rounded to three decimal places."""
    if height == 0:
        return 0.0
    return round(width / height, 3)


def _fit_with_tolerance(
    aspect_ratio: float,
    megapixels: float,
    multiple: int,
    tolerance: float,
) -> tuple[int, int]:
    """
    Find width/height (both multiples of `multiple`) such that:
      - area is within ±tolerance of the target megapixel count
      - realized aspect ratio is as close as possible to `aspect_ratio`

    When tolerance == 0 the classic independent-rounding behaviour is used.
    """
    if aspect_ratio <= 0:
        raise ValueError("aspect_ratio must be > 0")
    if megapixels <= 0:
        raise ValueError("megapixels must be > 0")
    if multiple < 1:
        raise ValueError("multiple must be >= 1")
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")

    target_pixels = megapixels * 1024.0 * 1024.0

    # Zero-tolerance fast path (original behaviour)
    if tolerance == 0.0:
        height = math.sqrt(target_pixels / aspect_ratio)
        width = height * aspect_ratio
        width = max(multiple, int(round(width / multiple)) * multiple)
        height = max(multiple, int(round(height / multiple)) * multiple)
        return width, height

    min_pixels = target_pixels * (1.0 - tolerance)
    max_pixels = target_pixels * (1.0 + tolerance)

    # Ideal (unrounded) height for the exact target
    ideal_h = math.sqrt(target_pixels / aspect_ratio)

    # Search a generous window of candidate heights around the ideal
    # (enough to cover the tolerance band for typical aspect ratios)
    search_radius = max(
        multiple * 8,
        int(ideal_h * (math.sqrt(1.0 + tolerance) - 1.0) * 2) + multiple * 4,
    )
    h_min = max(multiple, int((ideal_h - search_radius) // multiple) * multiple)
    h_max = int((ideal_h + search_radius) // multiple) * multiple + multiple

    best_w, best_h = None, None
    best_aspect_err = float("inf")
    best_area_err = float("inf")

    for h in range(h_min, h_max + 1, multiple):
        # Ideal width for this height at the desired aspect
        ideal_w = h * aspect_ratio
        # Two nearest multiples are usually enough; also try the exact round
        candidates_w = {
            max(multiple, int(round(ideal_w / multiple)) * multiple),
            max(multiple, int(math.floor(ideal_w / multiple)) * multiple),
            max(multiple, int(math.ceil(ideal_w / multiple)) * multiple),
        }

        for w in candidates_w:
            area = w * h
            if area < min_pixels or area > max_pixels:
                continue

            aspect = w / h
            aspect_err = abs(aspect - aspect_ratio)
            area_err = abs(area - target_pixels)

            # Prefer closer aspect; break ties by closer area
            if (aspect_err < best_aspect_err - 1e-12) or (
                abs(aspect_err - best_aspect_err) < 1e-12 and area_err < best_area_err
            ):
                best_aspect_err = aspect_err
                best_area_err = area_err
                best_w, best_h = w, h

    # Fallback: if the tolerance window was too tight for the grid, fall back
    # to the classic rounding so the node never fails.
    if best_w is None:
        height = math.sqrt(target_pixels / aspect_ratio)
        width = height * aspect_ratio
        best_w = max(multiple, int(round(width / multiple)) * multiple)
        best_h = max(multiple, int(round(height / multiple)) * multiple)

    return best_w, best_h


class DualResolutionSelector:
    """
    Calculate a pair of resolutions that share the same target aspect ratio
    but different megapixel budgets.  A percentage tolerance lets the node
    trade a little area for a closer aspect match on the integer grid.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "aspect_ratio": (
                    "FLOAT",
                    {
                        "default": 1.7777778,  # 16:9
                        "min": 0.05,
                        "max": 20.0,
                        "step": 0.001,
                        "tooltip": "Desired width/height ratio (e.g. 1.777... for 16:9, 1.0 for square).",
                    },
                ),
                "multiple": (
                    "INT",
                    {
                        "default": 32,
                        "min": 8,
                        "max": 128,
                        "step": 8,
                        "tooltip": "Both width and height will be multiples of this value. "
                                   "Use 32 for Minimax H3, 16 for many DiT models, 8/64 for UNet models.",
                    },
                ),
                "upscaled_megapixels": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.05,
                        "max": 32.0,
                        "step": 0.05,
                        "tooltip": "Target megapixels for the higher-resolution (upscaled) pass. "
                                   "1.0 MP ≈ 1024×1024.",
                    },
                ),
                "downscaled_megapixels": (
                    "FLOAT",
                    {
                        "default": 0.4,
                        "min": 0.05,
                        "max": 16.0,
                        "step": 0.05,
                        "tooltip": "Target megapixels for the lower-resolution (downscaled / first) pass.",
                    },
                ),
                "tolerance": (
                    "FLOAT",
                    {
                        "default": 0.15,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Allowed percentage deviation from each megapixel target "
                                   "(0.20 = ±20 %).  Within this band the node prefers "
                                   "dimensions whose aspect ratio is closest to the requested value. "
                                   "0 disables the search and uses classic independent rounding.",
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
        "Produces two resolution pairs that share a target aspect ratio but "
        "different megapixel budgets.  A percentage tolerance lets the search "
        "trade a little area for a closer aspect match on the integer grid. "
        "Useful for dual-sampling / two-stage workflows (e.g. Minimax H3)."
    )

    @classmethod
    def IS_CHANGED(cls, aspect_ratio, multiple, upscaled_megapixels,
                   downscaled_megapixels, tolerance):
        # Force re-evaluation whenever any input changes.
        # Returning a tuple of the inputs is enough for ComfyUI’s cache key.
        return (aspect_ratio, multiple, upscaled_megapixels,
                downscaled_megapixels, tolerance)

    def calculate(
        self,
        aspect_ratio: float,
        multiple: int,
        upscaled_megapixels: float,
        downscaled_megapixels: float,
        tolerance: float,
    ):
        up_w, up_h = _fit_with_tolerance(
            aspect_ratio, upscaled_megapixels, multiple, tolerance
        )
        down_w, down_h = _fit_with_tolerance(
            aspect_ratio, downscaled_megapixels, multiple, tolerance
        )

        up_aspect = _actual_aspect(up_w, up_h)
        down_aspect = _actual_aspect(down_w, down_h)

        return (up_w, up_h, up_aspect, down_w, down_h, down_aspect)


NODE_CLASS_MAPPINGS = {
    "DualResolutionSelector": DualResolutionSelector,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DualResolutionSelector": "Dual Resolution Selector",
}