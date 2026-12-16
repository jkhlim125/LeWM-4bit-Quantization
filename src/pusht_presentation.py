"""Disclosed, offline PushT presentation overlay; never edits recorded inputs.

The native green target is NOT assumed to be the evaluation goal. Only its
green-dominant pixels are replaced with white. The actual goal outline and
manipulator ring are recovered once from the supplied goal observation. No
models, environment state, simulation, or image synthesis are used.

RGB thresholds (signed arithmetic): green seeds have G-R/G-B >=25; green
fringes have both differences >=4 and lie within two pixels of a seed. Blue
agent seeds have B-R >=60, B-G >=30, R <180. Blue-gray block seeds have
12 <= B-R <100, G-R >=4, B-G >=3, 60 <R <235. The largest 8-connected
component separates the block from the blue disk's antialiased rim. Internal
holes are filled; the pink outline is a two-pixel outer silhouette boundary.
The pink agent ring uses the blue component centroid and area-equivalent
radius plus two pixels. Current blue/gray body pixels and a one-pixel border
are protected from the overlay. Thus goal lines can be occluded by bodies.

This color-based helper is specific to the white-background 224px PushT
recordings. It cannot reconstruct occluded pixels or recover a goal block
hidden by another object. Antialiasing at mixed-color occlusion edges remains
an image-segmentation limitation. Use .audit to disclose the transformation.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math

import numpy as np
from PIL import Image


PINK = (206, 39, 126)


def _rgb(image: Image.Image) -> np.ndarray:
    if image.mode != 'RGB':
        raise ValueError('PushT presentation expects a PIL RGB image')
    return np.array(image, dtype=np.uint8, copy=True)


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    h, w = mask.shape
    padded = np.pad(mask, radius)
    result = np.zeros_like(mask)
    for y in range(2 * radius + 1):
        for x in range(2 * radius + 1):
            result |= padded[y:y + h, x:x + w]
    return result


def _largest(mask: np.ndarray) -> np.ndarray:
    """Largest 8-connected component, using only NumPy and the standard library."""
    remaining = mask.copy()
    best = []
    h, w = mask.shape
    for y, x in zip(*np.where(mask)):
        if not remaining[y, x]:
            continue
        queue = deque([(int(y), int(x))])
        remaining[y, x] = False
        component = []
        while queue:
            cy, cx = queue.popleft()
            component.append((cy, cx))
            for ny in range(max(0, cy - 1), min(h, cy + 2)):
                for nx in range(max(0, cx - 1), min(w, cx + 2)):
                    if remaining[ny, nx]:
                        remaining[ny, nx] = False
                        queue.append((ny, nx))
        if len(component) > len(best):
            best = component
    result = np.zeros_like(mask)
    if best:
        yy, xx = zip(*best)
        result[yy, xx] = True
    return result


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    # Flood the complement from outside the image, using four-connectivity.
    complement = np.pad(~mask, 1, constant_values=True)
    outside = np.zeros_like(complement)
    queue = deque([(0, 0)])
    outside[0, 0] = True
    h, w = complement.shape
    while queue:
        y, x = queue.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if (0 <= ny < h and 0 <= nx < w and complement[ny, nx]
                    and not outside[ny, nx]):
                outside[ny, nx] = True
                queue.append((ny, nx))
    return ~outside[1:-1, 1:-1]


def _channels(pixels: np.ndarray):
    return pixels.astype(np.int16).transpose(2, 0, 1)


def green_marker_mask(pixels: np.ndarray) -> np.ndarray:
    """Return the exact presentation removal mask; input must be RGB uint8."""
    r, g, b = _channels(pixels)
    core = (g - r >= 25) & (g - b >= 25)
    fringe = (g - r >= 4) & (g - b >= 4)
    return fringe & _dilate(core, 2)


def _body_candidates(pixels: np.ndarray):
    r, g, b = _channels(pixels)
    blue = (b - r >= 60) & (b - g >= 30) & (r < 180)
    gray = ((b - r >= 12) & (b - r < 100) & (g - r >= 4)
            & (b - g >= 3) & (r > 60) & (r < 235))
    return gray, blue


def clean_goal(goal_image: Image.Image) -> Image.Image:
    """Remove only supported green chroma; preserve every other pixel exactly."""
    pixels = _rgb(goal_image)
    pixels[green_marker_mask(pixels)] = 255
    return Image.fromarray(pixels)


@dataclass(frozen=True)
class GoalOverlay:
    clean_image: Image.Image
    block_mask: np.ndarray
    block_outline_mask: np.ndarray
    agent_ring_mask: np.ndarray
    agent_center: tuple[float, float]
    agent_radius: float
    audit: dict


def prepare_goal(goal_image: Image.Image) -> GoalOverlay:
    """Extract fixed goal geometry once. Fail explicitly if bodies are absent."""
    pixels = _rgb(goal_image)
    gray, blue = _body_candidates(pixels)
    block = _fill_holes(_largest(gray))
    agent = _largest(blue)
    if block.sum() < 50 or agent.sum() < 10:
        raise ValueError('goal observation lacks a recoverable gray block or blue agent')
    yy, xx = np.where(agent)
    center = (float(xx.mean()), float(yy.mean()))
    radius = math.sqrt(float(agent.sum()) / math.pi)
    grid_y, grid_x = np.indices(block.shape)
    distance = np.hypot(grid_x - center[0], grid_y - center[1])
    ring = (distance >= radius + 1) & (distance <= radius + 3)
    outline = _dilate(block, 2) & ~block
    for mask in (block, outline, ring):
        mask.flags.writeable = False
    removed = green_marker_mask(pixels)
    clean = pixels.copy()
    clean[removed] = 255
    audit = dict(
        algorithm='pusht_goal_observation_chroma_v1', presentation_only=True,
        native_green_marker_is_evaluation_goal=False,
        source_goal_pixels_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
        size=list(goal_image.size), green_pixels_removed=int(removed.sum()),
        goal_block_pixels=int(block.sum()), goal_blue_pixels=int(agent.sum()),
        agent_center_xy=list(center), agent_radius_px=radius,
        color_rgb=list(PINK), goal_source='supplied goal observation RGB pixels',
        thresholds=dict(green_seed_difference=25, green_fringe_difference=4,
                        fringe_seed_distance_chebyshev_px=2,
                        block_b_minus_r=[12, 100], block_g_minus_r_min=4,
                        block_b_minus_g_min=3, block_r_exclusive=[60, 235],
                        blue_b_minus_r_min=60, blue_b_minus_g_min=30,
                        blue_r_exclusive_max=180),
        outline_outer_width_px=2, ring_radius_offset_px=[1, 3],
        current_bodies_protected=True, raw_inputs_modified=False,
        limitation='Chroma segmentation of visible pixels; no occlusion reconstruction.',
    )
    return GoalOverlay(Image.fromarray(clean), block, outline, ring, center, radius, audit)


def present(frame: Image.Image, goal_data: GoalOverlay, overlay: bool = True) -> Image.Image:
    """Return a new frame with green removed and optionally the fixed pink goal.

    The same prepared goal is reused without mutation across every video frame.
    With overlay=False, only green_marker_mask pixels can change. With the
    overlay enabled, current gray/blue body candidates plus a one-pixel margin
    remain byte-identical, and pink is drawn only outside this protected region.
    """
    pixels = _rgb(frame)
    if frame.size != goal_data.clean_image.size:
        raise ValueError('frame and prepared goal sizes differ')
    gray, blue = _body_candidates(pixels)
    pixels[green_marker_mask(pixels)] = 255
    if overlay:
        protected = _dilate(gray | blue, 1)
        drawing = (goal_data.block_outline_mask | goal_data.agent_ring_mask) & ~protected
        pixels[drawing] = PINK
    return Image.fromarray(pixels)
