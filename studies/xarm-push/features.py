"""Color centers from public images or a new 84x84 frame and a 4-number arm reading."""

import cv2
import numpy as np

cv2.setNumThreads(1)
# Fixed optics from FOWM camera0. Convert centroids to approximate table coordinates.
R = np.array(
    [
        [-0.79793298, 0.21090717, -0.56464247],
        [-0.60241838, -0.30994417, 0.73554517],
        [-0.01987589, 0.92706676, 0.37436903],
    ]
)
F = 42 / np.tan(np.deg2rad(25))


def xy(mask, h):
    M = cv2.moments(mask, binaryImage=True)
    if M["m00"] < 4:
        return None
    x = M["m10"] / M["m00"]
    y = M["m01"] / M["m00"]
    ray = R @ np.array([(x - 41.5) / F, (41.5 - y) / F, -1])
    return [0.9559, 1.0] + (h - 1.1) / ray[2] * ray[:2]


class Tracker:
    def __init__(self):
        self.block = np.array([1.405, 0.30])
        self.goal = None
        self.misses = [0, 0]

    def extract(self, s, im, t):
        r, g, b = im.astype(np.int16).transpose(2, 0, 1)
        center = xy(((g - r > 28) & (b - r > 18) & (g > 55)).astype(np.uint8), 0.5665)
        if center is not None:
            self.block = center
        else:
            self.misses[0] += 1
        if self.goal is None:
            self.goal = xy(((r - g > 70) & (r - b > 70)).astype(np.uint8), 0.545)
            if self.goal is None:
                self.misses[1] += 1
        goal = np.array([1.60, 0.20]) if self.goal is None else self.goal
        b = self.block
        p = s[:2]
        a = (b - p) * 10
        g = (goal - b) * 10
        ga = g / (np.linalg.norm(g) + 1e-6)
        return np.array(
            [
                *a,
                *g,
                *(ga),
                a @ ga,
                a[0] * ga[1] - a[1] * ga[0],
                np.linalg.norm(a),
                np.linalg.norm(g),
                (s[2] - 0.57) * 20,
                (s[3] - 0.835) * 12,
                *(10 * (p - [1.42, 0.25])),
                t / 12.0 - 1,
            ]
        )
