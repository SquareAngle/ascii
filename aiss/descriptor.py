"""Alignment-insensitive shape similarity from Section 4 and Equation 1."""

from dataclasses import dataclass

from numba import njit
import numpy as np
from scipy.ndimage import correlate1d, gaussian_filter1d
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class Shape:
    histogram: np.ndarray
    ink: float


class AISS:
    def __init__(self, width: int, height: int, sigma: float):
        self.width, self.height, self.sigma = width, height, sigma
        impulse = np.zeros(7)
        impulse[3] = 1.0
        self.kernel = gaussian_filter1d(impulse, sigma, radius=3, mode="constant") if sigma > 1e-15 else None
        self.radius = min(width, height) / 2
        self.anchors = tuple((x, y) for y in range(1, height, 2) for x in range(1, width, 2))
        # The central disk begins at zero. Its outer edge and the next four
        # outer edges are equally spaced in log radius, starting at one pixel.
        self.radial_edges = np.geomspace(1, self.radius, 5)
        yy, xx = np.indices((height, width))
        bins, pixels = [], []
        for anchor, (x, y) in enumerate(self.anchors):
            dx, dy = xx - x, yy - y
            radius = np.hypot(dx, dy)
            valid = radius <= self.radius
            rings = np.minimum(4, np.searchsorted(self.radial_edges, radius[valid], side="right"))
            angle = np.arctan2(dy[valid], dx[valid]) % (2 * np.pi)
            sectors = np.floor(angle * (12 / (2 * np.pi))).astype(int) % 12
            bins.extend(anchor * 60 + rings * 12 + sectors)
            pixels.extend(np.flatnonzero(valid))
        self.operator = csr_matrix((np.ones(len(pixels)), (bins, pixels)),
                                   shape=(len(self.anchors) * 60, width * height))
        active = np.diff(self.operator.indptr) != 0
        self.offsets = np.r_[0, np.cumsum(active.reshape(-1, 60).sum(axis=1))]
        self.compact = self.operator[active]

    def _blur(self, image: np.ndarray) -> np.ndarray:
        blurred = image.reshape(self.height, self.width).astype(float)
        if self.kernel is not None:
            for axis in (0, 1):
                correlate1d(blurred, self.kernel, axis=axis, output=blurred, mode="constant")
        return blurred.ravel()

    def describe(self, image: np.ndarray) -> Shape:
        return Shape((self.operator @ self._blur(image)).reshape(-1, 60), float(image.sum()))


def distance(first: Shape, second: Shape) -> float:
    mass = first.ink + second.ink
    if mass == 0:
        return 0.0
    return float(np.linalg.norm(first.histogram - second.histogram, axis=1).sum() / mass)


@njit(inline="always")
def anchor_distance(query, glyph, start, stop):
    squared = 0.0
    for index in range(start, stop):
        delta = query[index] - glyph[index]
        squared += delta * delta
    return np.sqrt(squared)


@njit(cache=True)
def nearest(query, ink, glyphs, glyph_ink, offsets, hint=0):
    # Score the hint exactly to give the ordered scan a tighter initial bound.
    best_index = hint
    total = 0.0
    for anchor in range(len(offsets) - 1):
        total += anchor_distance(query, glyphs[hint], offsets[anchor], offsets[anchor + 1])
    best_score = total / (ink + glyph_ink[hint])
    for glyph in range(len(glyphs)):
        if glyph == hint:
            continue
        mass = ink + glyph_ink[glyph]
        cutoff = best_score * mass
        total = 0.0
        for anchor in range(len(offsets) - 1):
            total += anchor_distance(query, glyphs[glyph], offsets[anchor], offsets[anchor + 1])
            # The first glyph wins ties, including when division rounds to a tie.
            if total > cutoff and (glyph > best_index or total / mass > best_score):
                break
        score = total / mass
        if score < best_score or (score == best_score and glyph < best_index):
            best_index, best_score = glyph, score
    return best_index, best_score
