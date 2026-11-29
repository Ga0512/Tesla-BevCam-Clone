"""Remove céu e estabiliza profundidade antes de gerar a nuvem 3D."""

from __future__ import annotations

import cv2
import numpy as np


def sky_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Isola regiões claras do céu conectadas ao topo, sem cortar árvores e postes."""
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    neutral = (saturation < 90) & (value > 115)
    blue = ((frame_bgr[:, :, 0].astype(np.int16) >
             frame_bgr[:, :, 2].astype(np.int16) * 1.06)
            & (value > 90) & (saturation < 155))
    candidate = (neutral | blue).astype(np.uint8)
    candidate[int(h * 0.72):] = 0
    count, labels = cv2.connectedComponents(candidate, connectivity=8)
    if count <= 1:
        return np.zeros((h, w), dtype=bool)
    seeds = np.unique(labels[:max(2, h // 30)])
    seeds = seeds[seeds != 0]
    if not len(seeds):
        return np.zeros((h, w), dtype=bool)
    mask = np.isin(labels, seeds)
    # Componentes pequenas no topo são reflexos e ruído, não o céu.
    if mask.sum() < h * w * 0.02:
        return np.zeros((h, w), dtype=bool)
    return mask


def filter_sky_and_hood(frame_bgr: np.ndarray, depth: np.ndarray,
                        hood_fraction: float = 0.92) -> np.ndarray:
    filtered = depth.astype(np.float32, copy=True)
    filtered[sky_mask(frame_bgr)] = np.nan
    filtered[int(len(filtered) * hood_fraction):, :] = np.nan
    return filtered


class DepthStabilizer:
    """Alinha o depth anterior por fluxo óptico e amortece variações pequenas."""

    def __init__(self, previous_weight: float = 0.45):
        self.previous_weight = previous_weight
        self.prev_gray: np.ndarray | None = None
        self.prev_depth: np.ndarray | None = None

    def update(self, frame_bgr: np.ndarray, depth: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        result = depth.astype(np.float32, copy=True)
        if self.prev_gray is not None and self.prev_depth is not None:
            flow = cv2.calcOpticalFlowFarneback(
                gray, self.prev_gray, None, pyr_scale=0.5, levels=3,
                winsize=17, iterations=2, poly_n=5, poly_sigma=1.1,
                flags=0)
            h, w = gray.shape
            yy, xx = np.mgrid[:h, :w].astype(np.float32)
            warped = cv2.remap(self.prev_depth, xx + flow[:, :, 0],
                               yy + flow[:, :, 1], cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT,
                               borderValue=np.nan)
            valid = (np.isfinite(result) & np.isfinite(warped)
                     & (result > 0.5) & (warped > 0.5))
            if np.count_nonzero(valid) > 1000:
                difference = result[valid] - warped[valid]
                stable = difference[np.abs(difference) < 4.0]
                correction = float(np.median(stable)) if len(stable) > 1000 else 0.0
                warped += 0.25 * correction
                consistent = (valid & (np.abs(result - warped)
                                       < np.maximum(1.0, result * 0.1)))
                result[consistent] = ((1.0 - self.previous_weight) * result[consistent]
                                      + self.previous_weight * warped[consistent])
        self.prev_gray = gray
        self.prev_depth = result.copy()
        return result

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prévia da máscara de céu")
    parser.add_argument("image")
    parser.add_argument("output")
    args = parser.parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(args.image)
    mask = sky_mask(image)
    cv2.imwrite(args.output, (mask.astype(np.uint8) * 255))
    print(f"céu: {mask.mean():.1%} dos pixels")
