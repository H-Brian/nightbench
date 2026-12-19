"""Recreate matched SO-101 picks from the checked movement models and actual simulator.

Requires the original simulation environment plus Pillow, ffmpeg/libx264 and
DejaVu Sans or Inter. Run from the study folder with python video.py.
"""

import os

for var in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "LP_NUM_THREADS",
]:
    os.environ[var] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from bench import make, fit, play, mj, polar
from experiment import student, verify_lock
from audit import read, score, radius
import json

W, H = 1280, 960
DARK = "#0D2732"
MINT = "#A2EFDB"
INK = "#102D37"
NOTE = "#405D65"
TEAL = "#047461"
BLUE = "#30618A"
PAPER = "#EFF5F5"
METHODS = ("gap", "random")
VIEWS = ("8 + 4  ·  Fill gaps", "8 + 4  ·  Random")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def renderer(e):
    # Decimate only a separate visual copy. Physics and contact surfaces
    # stay at full precision in the original env. A lighter charcoal makes
    # the black parts readable. The cube colors are preserved.
    from copy import copy

    v = copy(e.model)
    for i, start in enumerate(v.mesh_vertadr):
        n = v.mesh_vertnum[i]
        f = v.mesh_faceadr[i]
        count = v.mesh_facenum[i]
        verts = v.mesh_vert[start : start + n]
        faces = v.mesh_face[f : f + count]
        # Group nearby vertices into 3 mm bins for faster replay only.
        bins = np.rint(verts / 0.003).astype(np.int64)
        token = bins[:, 0] * 1000000 + bins[:, 1] * 1000 + bins[:, 2]
        _, sample, inv = np.unique(token, return_index=True, return_inverse=True)
        vx = verts[sample]
        ix = inv[faces]
        ix = ix[
            (ix[:, 0] != ix[:, 1]) & (ix[:, 1] != ix[:, 2]) & (ix[:, 0] != ix[:, 2])
        ]
        check(len(vx) <= n and len(ix) <= count, "Mesh size")
        verts[: len(vx)] = vx
        faces[: len(ix)] = ix
        v.mesh_facenum[i] = len(ix)
        a, b, c = vx[ix].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
        j = v.mesh_normaladr[i]
        if len(normals) <= v.mesh_normalnum[i]:
            v.mesh_normal[j : j + len(ix)] = normals
            v.mesh_facenormal[f : f + len(ix)] = np.arange(len(ix))[:, None]
        else:
            v.mesh_normal[j : j + len(vx)] = v.mesh_normal[j + sample].copy()
            v.mesh_facenormal[f : f + len(ix)] = ix
    v.vis.quality.offsamples = 0
    v.vis.quality.shadowsize = 1024
    v.vis.global_.offwidth = 640
    v.vis.global_.offheight = 480
    return mj.Renderer(v, 400, 560)


def camera(xy):
    x, y = xy
    r, a = polar([x, y])
    c = mj.MjvCamera()
    c.lookat[:] = [0.04 + 0.62 * (x - 0.04), 0.62 * y, 0.128]
    c.distance = max(0.635, 0.46 + 0.55 * r)
    c.azimuth = 105 + np.degrees(a)
    c.elevation = -22
    return c


def render(env, render_obj, c):
    render_obj.model.mat_rgba[:, :3] = np.maximum(env.model.mat_rgba[:, :3], 0.30)
    render_obj.model.geom_rgba[:] = env.model.geom_rgba
    render_obj.update_scene(env.data, camera=c)
    render_obj.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
    return Image.fromarray(render_obj.render())


def replay(env, renderer, model, d, i):
    seed = int(d["seeds"][i])
    frames = {}
    cam = camera(d["initial"][i, :2])

    def sample(e, j, h, g):
        if j in range(0, 226, 4) or j == 225:
            frames[j] = render(e, renderer, cam)

    initial, trace = play(env, model, seed, watch=sample, noise=float(d["sigma"]))
    check(np.array_equal(initial, d["initial"][i]), "Start changed")
    check(np.array_equal(trace[:, 0], d["height"][i]), "Cube heights changed")
    check(np.array_equal(trace[:, 1], d["grip"][i]), "Grasp outcomes changed")
    print(
        "Verified",
        seed,
        "noise",
        float(d["sigma"]),
        "lift",
        bool(trace[:, 1].any()),
        flush=True,
    )
    return frames, trace


@lru_cache(None)
def font(size, bold=False):
    src = Path(
        os.environ.get("INTER_DIR", "/usr/share/fonts/truetype/artifacts/inter")
    ) / ("Inter_700Bold.ttf" if bold else "Inter_400Regular.ttf")
    if not src.is_file():
        src = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(src), size)


def panel(title, tag, sub):
    im = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 176), fill=DARK)

    def label(x, y, t, size, color=INK, bold=False, right=False, limit=1190):
        while size > 15 and d.textlength(t, font=font(size, bold)) > limit:
            size -= 1
        d.text(
            (x, y), t, font=font(size, bold), fill=color, anchor="rm" if right else "lm"
        )

    label(40, 34, "Nightbench   /   SO-101 simulation", 26, MINT, True)
    label(1240, 34, tag, 26, MINT, True, True)
    label(40, 88, title, 44, "white", True)
    label(40, 141, sub, 29, "#DBE8E9")
    return im, d, label


def compare(case, series, t, n):
    seed, r = case
    subj = (
        "Inside the planned range" if 16 <= r <= 39.5 else "Outside the planned range"
    )
    title = f"{r:.1f} cm    /    {subj}"
    sub = "Same starter, same test cube. Only the four extra training examples differ."
    im, d, label = panel(title, f"Replay {n} of 2", sub)
    for i, (frames, tr) in enumerate(series):
        col = [TEAL, BLUE][i]
        x = 34 + 616 * i
        h = tr[t, 0] * 100
        hit = bool(tr[: t + 1, 1].any())
        d.rounded_rectangle((x, 199, x + 596, 802), 22, fill="white")
        label(x + 20, 240, VIEWS[i], 34, col, True)
        im.paste(frames[t].crop((0, 34, 560, 342)), (x + 18, 281))
        label(x + 20, 633, "Lift height", 26, NOTE)
        label(x + 20, 691, f"{max(0, h):.1f} cm", 47, INK, True)
        status = (
            "Lifted"
            if tr[t, 1]
            else "Lifted earlier"
            if hit
            else "Missed"
            if t == 225
            else "In motion"
        )
        bg, fg = (
            ("#D2F7EB", TEAL)
            if hit
            else ("#FFE6D5", "#904619")
            if t == 225
            else ("#EBF1F3", NOTE)
        )
        d.rounded_rectangle((x + 358, 605, x + 578, 660), 14, bg)
        d.text(
            (x + 468, 632),
            status,
            font=font(25 if len(status) > 10 else 29, True),
            fill=fg,
            anchor="mm",
        )
        a, b = x + 20, x + 576
        d.rounded_rectangle((a, 743, b, 763), 6, fill="#D6E5E7")
        end = a + (b - a) * min(1, max(0, h / 10))
        if end > a + 2:
            d.rounded_rectangle((a, 743, end, 763), 6, fill=col)
        d.line(((a + b) / 2, 734, (a + b) / 2, 774), fill=DARK, width=4)
        label((a + b) / 2 - 27, 710, "5 cm", 22, NOTE, True)
    label(
        38,
        852,
        "Success means pinching the cube more than 5 cm above its start.",
        32,
        INK,
        True,
    )
    label(38, 918, f"Layout {seed}   /   Move {t + 1} of 226", 25, NOTE)
    label(
        1242,
        918,
        "First disagreement in each direction",
        25,
        NOTE,
        False,
        True,
    )
    return im


def opener(ch):
    im, d, label = panel(
        "Where should the next four pickups start?",
        "The test",
        "The simulator gives each student eight examples, then four more.",
    )
    d.rounded_rectangle((36, 205, 1244, 680), 22, fill="white")
    label(70, 267, "The first starting set", 36, INK, True)
    label(
        70,
        338,
        "Each dot marks a distance from the arm’s shoulder to the cube.",
        30,
        NOTE,
    )

    def pt(x):
        return 104 + (x - 16) / (39.5 - 16) * 1064

    d.line((104, 480, 1168, 480), fill=NOTE, width=4)
    for x in [16, 20, 25, 30, 35, 39.5]:
        a = pt(x)
        d.line((a, 472, a, 491), fill=NOTE, width=3)
        d.text((a, 501), str(x), font=font(24), anchor="mt", fill=NOTE)
    used = []
    for key in ch["before"]:
        a = pt(ch["cm"][str(key)])
        y = 430 if all(abs(t - a) > 36 for t in used) else 388
        used.append(a)
        d.line((a, y, a, 472), fill=BLUE, width=2)
        d.ellipse((a - 14, y - 14, a + 14, y + 14), fill=BLUE)
    for i, x in enumerate(ch["targets"]["gap"]):
        a = pt(x)
        d.line((a, 492, a, 557), fill=TEAL, width=2)
        d.ellipse((a - 19, 550, a + 19, 588), fill=TEAL)
        d.text((a, 569), str(i + 1), font=font(23, True), fill="white", anchor="mm")
        d.text((a, 620), str(x), font=font(25, True), fill=TEAL, anchor="mm")
    d.rounded_rectangle((36, 710, 1244, 929), 20, fill=DARK)
    label(
        70,
        765,
        "Green targets fill gaps in the distances already tried.",
        33,
        MINT,
        True,
    )
    label(70, 832, "The first plan requests 39.5, 23.2, 16.0 and 37.3 cm.", 33, "white")
    label(
        70,
        886,
        "We tested 24 starting sets. The next two replays show opposite outcomes.",
        27,
        "white",
    )
    return im


def summary(n):
    im, d, label = panel(
        "Did the planner help?",
        "Exact position",
        "24 starting sets  ×  80 new scenes for each strategy",
    )
    d.rounded_rectangle((36, 201, 1244, 680), 22, fill="white")
    for i, (key, title, color) in enumerate(
        [
            ("before", "8 starters only", NOTE),
            ("random", "8 + 4 random", BLUE),
            ("fixed", "8 + 4 evenly spaced", "#A16218"),
            ("gap", "8 + 4 to fill gaps", TEAL),
        ]
    ):
        y = 277 + 107 * i
        label(64, y, title, 29, color, True, limit=340)
        d.rounded_rectangle((421, y - 14, 943, y + 14), 9, fill="#D6E5E7")
        d.rounded_rectangle(
            (421, y - 14, 421 + 522 * n[key] / 1920, y + 14), 9, fill=color
        )
        label(1204, y, f"{n[key]:,} / 1,920", 32, color, True, True)
    d.rounded_rectangle((36, 715, 1244, 930), 20, fill=DARK)
    label(68, 767, "Filling gaps beat random placement by 75 lifts.", 35, MINT, True)
    label(68, 832, "Even spacing came within two lifts of the planner.", 32, "white")
    label(
        68,
        886,
        "This test used simulated demonstrations and known cube positions.",
        27,
        "white",
    )
    return im


def main():
    verify_lock()
    starts = json.loads(Path("choices.json").read_text())["new"]
    n = {m: 0 for m in ["before", "gap", "fixed", "random"]}
    selected = {}
    for i, b in enumerate(starts):
        masks = {}
        for m in n:
            z = read(f"results/exact-{i:02d}-{m}.npz")
            assert z["ids"].tolist() == b[m]
            masks[m] = score(z["height"], z["grip"])[:, 0]
            n[m] += int(masks[m].sum())
        for j, flag in enumerate(zip(masks["gap"], masks["random"])):
            if flag[0] != flag[1]:
                selected.setdefault(flag, (i, j))
    assert n == dict(before=1727, gap=1888, fixed=1886, random=1813)
    assert starts[0]["targets"]["gap"] == [39.5, 23.2, 16.0, 37.3]
    env = make()
    output = Path("Nightbench-Next.mp4")
    try:
        with TemporaryDirectory(dir=".") as tmp, renderer(env) as painter:
            path = Path(tmp) / "render.mp4"
            args = [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{W}x{H}",
                "-framerate",
                "25",
                "-i",
                "pipe:0",
                "-an",
                "-threads",
                "1",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-movflags",
                "+faststart",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ]
            with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:

                def hold(image, frames):
                    payload = image.tobytes()
                    for _ in range(frames):
                        proc.stdin.write(payload)

                hold(opener(starts[0]), 140)
                for k, flag in enumerate([(1, 0), (0, 1)], 1):
                    i, j = selected[flag]
                    shots = []
                    demos = read(f"results/demo-{i:02d}.npz")
                    for m in METHODS:
                        z = read(f"results/exact-{i:02d}-{m}.npz")
                        model = student(demos, starts[i][m])
                        shots.append(replay(env, painter, model, z, j))
                    case = int(z["seeds"][j]), radius(z["initial"][j, :2])
                    for t in shots[0][0]:
                        hold(
                            compare(case, shots, t, k),
                            32 if t == 0 else 52 if t == 225 else 2,
                        )
                hold(summary(n), 175)
                proc.stdin.close()
                check(proc.wait() == 0, "Video export failed")
            path.replace(output)
    finally:
        env.close()
    print("Wrote", output, "with", len(selected), "examples", flush=True)


if __name__ == "__main__":
    main()
