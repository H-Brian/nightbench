"""Plot the six matched trajectories from replay.py as an offline SVG."""

import numpy as np

x = np.load("trace.npy")
assert x.shape == (6, 400, 4)
print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="640" viewBox="0 0 980 640">'
)
print(
    '<title>Placement replay for scene 7006</title><rect width="100%" height="100%" fill="#10171e"/>'
)


def label(a, b, t, size=14, color="#dce8ee", anchor="start"):
    print(
        f'<text x="{a}" y="{b}" fill="{color}" font-size="{size}" font-family="sans-serif" text-anchor="{anchor}">{t}</text>'
    )


def line(a, b, c, d, color="#35404d", width=1):
    print(f'<path d="M{a} {b} L{c} {d}" stroke="{color}" stroke-width="{width}"/>')


label(34, 40, "One start, three training conditions", 26)
label(34, 66, "SO-101  /  scene 7006  /  seed 101  /  simulation time in seconds")
colors = ["#ffa579", "#69f8cb", "#b7acff"]
for i, t in enumerate(["Mixed offsets", "After timing repair", "Original"]):
    u = 40 + i * 285
    line(u, 95, u + 30, 95, colors[i], 4)
    label(u + 40, 100, t, 16)
for j, title in enumerate(["With a clock", "Without a clock"]):
    left = 65 + 465 * j
    label(left, 144, title, 20)
    for h, (col, name, unit, limit, threshold) in enumerate(
        [
            (0, "Cube lift (mm)", 1000, 100, 40),
            (1, "Distance to goal (mm)", 1000, 240, 30),
            (3, "Jaw angle (rad)", 1, 0.75, 0.35),
        ]
    ):
        top = 193 + h * 148
        low = -0.25 if h == 2 else 0

        def y(v):
            return top + 90 - (v - low) / (limit - low) * 90

        label(left, top - 13, name, 15)
        for v in (low, limit):
            line(left, y(v), left + 394, y(v))
            label(left - 7, y(v) + 5, v, 12, anchor="end")
        for t in range(0, 9, 2):
            a = left + t * 394 / 8
            line(a, top, a, top + 90)
            if h == 2:
                label(a, top + 121, t, 14, anchor="middle")
        print(
            f'<path d="M{left} {y(threshold)}h394" stroke="#91a0a9" stroke-dasharray="4 5"/>'
        )
        for k in [2, 0, 1]:
            vals = x[3 * j + k, :, col] * unit
            points = " ".join(
                f"{left + (i + 1) * 394 / 400:.1f},{y(v):.1f}"
                for i, v in enumerate(vals)
                if i % 4 == 3
            )
            print(
                f'<polyline points="{points}" stroke="{colors[k]}" fill="none" stroke-width="2"/>'
            )
label(
    34,
    632,
    "Dashed lines mark 40 mm of lift, 30 mm from goal and 0.35 radians of jaw angle.",
    13,
)
print("</svg>")
