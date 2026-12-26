#!/usr/bin/env python3
"""Render scenario B, QP-WBC next to the DLS baseline, to outputs/wbc_demo.gif.

The controllers only know the obstacles as spheres. For the animation each sphere
is dressed as an industrial object that follows the same path: an overhead crane
payload, an operator carrying a toolbox and a lift AGV. The wire shells are the
spheres used by the controller: one each around the payload and the AGV, and a
cluster covering the whole operator, defined in wbc_sim.py together with the
placement of the operator.

The furniture of the workcell is hidden: it is decoration without collision
geometry and is not part of the scenario.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

import wbc_sim as sim
from wbc_bridge import ROOT

PANEL_W, PANEL_H = 500, 408
LEGEND_H = 32
WIDTH, HEIGHT = 2 * PANEL_W, PANEL_H + LEGEND_H
SUPERSAMPLE = 2
FPS = 25
COLORS = 96
FURNITURE = ("table", "part", "rack")

CAMERA_LOOKAT = (0.50, -0.42, 0.89)
CAMERA_DISTANCE, CAMERA_AZIMUTH, CAMERA_ELEVATION = 3.85, 22.0, -26.0

RAIL_Z = 1.56
RAIL_EXTENT = 2.20  # the gantry posts stand at y = +-RAIL_EXTENT, clear of the operator

YELLOW = (0.98, 0.74, 0.05, 1.0)
ORANGE = (1.00, 0.42, 0.02, 1.0)
DARK = (0.14, 0.15, 0.17, 1.0)
STEEL = (0.36, 0.39, 0.44, 1.0)
CABLE = (0.08, 0.08, 0.09, 1.0)
REFLECTIVE = (0.93, 0.95, 0.96, 1.0)
NAVY = (0.12, 0.20, 0.38, 1.0)
SKIN = (0.80, 0.58, 0.43, 1.0)
CARDBOARD = (0.70, 0.50, 0.28, 1.0)
AGV_BLUE = (0.05, 0.42, 0.72, 1.0)
TOOLBOX_RED = (0.95, 0.04, 0.06, 1.0)
PATH_RGBA = (0.00, 0.62, 0.55, 1.0)
SHELL_RGB = ((1.00, 0.95, 0.45), (1.00, 0.92, 0.85), (0.55, 0.85, 1.00))
SHELL_ALPHA = 0.75

AXIS_COLORS = ((235, 30, 30), (20, 200, 40), (30, 80, 255))
MARKER_COLOR = (0, 255, 220)
UP = np.array([0.0, 0.0, 1.0])


def add_geom(scene, kind, size, position, rgba, rotation=None, emission=0.0):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.asarray(size, dtype=float),
                        np.asarray(position, dtype=float),
                        (np.eye(3) if rotation is None else rotation).ravel(),
                        np.asarray(rgba, dtype=np.float32))
    geom.emission = emission
    scene.ngeom += 1
    return geom


def add_link(scene, start, end, radius, rgba, kind=mujoco.mjtGeom.mjGEOM_CAPSULE, emission=0.0):
    geom = add_geom(scene, kind, (radius, radius, radius), start, rgba, emission=emission)
    mujoco.mjv_connector(geom, kind, radius, np.asarray(start, dtype=float),
                         np.asarray(end, dtype=float))


class Frame:
    """Places primitives in a yawed frame: x forward, y left, z world height."""

    def __init__(self, scene, origin, forward):
        self.scene = scene
        self.origin = np.array([origin[0], origin[1], 0.0])
        forward = np.array([forward[0], forward[1], 0.0])
        forward /= np.linalg.norm(forward)
        self.rotation = np.column_stack([forward, np.cross(UP, forward), UP])

    def at(self, x, y, z):
        return self.origin + self.rotation @ np.array([x, y, z])

    def box(self, position, half, rgba):
        add_geom(self.scene, mujoco.mjtGeom.mjGEOM_BOX, half, self.at(*position), rgba,
                 self.rotation)

    def ball(self, position, radii, rgba):
        add_geom(self.scene, mujoco.mjtGeom.mjGEOM_ELLIPSOID, radii, self.at(*position), rgba,
                 self.rotation)

    def capsule(self, start, end, radius, rgba):
        add_link(self.scene, self.at(*start), self.at(*end), radius, rgba)

    def cylinder(self, start, end, radius, rgba):
        add_link(self.scene, self.at(*start), self.at(*end), radius, rgba,
                 mujoco.mjtGeom.mjGEOM_CYLINDER)


def draw_crane(scene, center, path_start, path_end):
    """Gantry rail along the path, trolley, cable, hook and the crate."""
    direction = (path_end - path_start)[:2]
    frame = Frame(scene, center[:2], direction)
    z = center[2]

    h = 0.068
    frame.box((0, 0, z), (h, h, h), YELLOW)
    for a in (-h, h):
        for b in (-h, h):
            frame.box((0, a, z + b), (h + 0.006, 0.009, 0.009), DARK)
            frame.box((a, 0, z + b), (0.009, h + 0.006, 0.009), DARK)
            frame.box((a, b, z), (0.009, 0.009, h + 0.006), DARK)
    apex = z + h + 0.09
    for a in (-h, h):
        for b in (-h, h):
            frame.capsule((a, b, z + h), (0, 0, apex), 0.004, CABLE)
    frame.box((0, 0, apex + 0.015), (0.022, 0.022, 0.028), DARK)
    frame.cylinder((0, 0, apex), (0, 0, RAIL_Z - 0.09), 0.008, CABLE)
    frame.box((0, 0, RAIL_Z - 0.065), (0.09, 0.06, 0.028), YELLOW)
    for a in (-0.06, 0.06):
        frame.cylinder((a, -0.05, RAIL_Z - 0.028), (a, 0.05, RAIL_Z - 0.028), 0.022, DARK)

    # Rail and posts, fixed in the world along the straight obstacle path.
    slope = (path_end[0] - path_start[0]) / (path_end[1] - path_start[1])
    ends = [np.array([path_start[0] + slope * (y - path_start[1]), y, RAIL_Z])
            for y in (-RAIL_EXTENT, RAIL_EXTENT)]
    add_link(scene, ends[0], ends[1], 0.026, STEEL, mujoco.mjtGeom.mjGEOM_CYLINDER)
    for end in ends:
        post = Frame(scene, end[:2], direction)
        post.box((0, 0, RAIL_Z / 2), (0.028, 0.028, RAIL_Z / 2 + 0.03), YELLOW)
        post.box((0, 0, 0.012), (0.09, 0.09, 0.012), DARK)


def draw_operator(scene, center, direction, travelled, speed):
    """Operator walking next to the path, holding a toolbox at the obstacle center.

    The body is on the side of the path away from the robot and trails the box, and
    the torso is turned toward it, so the camera sees the reaching arm and the box
    beside the body instead of in front of the legs.
    """
    travel = direction[:2] / np.linalg.norm(direction[:2])
    offset, rotation = sim.operator_frame(direction)
    reach = sim.OPERATOR_REACH
    frame = Frame(scene, center[:2] + offset, rotation[:2, 0])
    z = center[2]
    swing = 0.17 * min(speed / 0.5, 1.0) * np.sin(2.0 * np.pi * travelled / 0.9)
    # Walking direction in the turned body frame.
    step = frame.rotation[:2, :2].T @ travel

    for y, s in ((0.085, swing), (-0.085, -swing)):
        knee = (0.5 * s * step[0] + 0.015, y + 0.5 * s * step[1], 0.48)
        foot = s * step + (0.0, y)
        frame.capsule((0, y, 0.86), knee, 0.068, NAVY)
        frame.capsule(knee, (*foot, 0.11), 0.055, NAVY)
        frame.box((foot[0] + 0.04, foot[1], 0.045), (0.10, 0.055, 0.045), DARK)
    frame.ball((0, 0, 0.90), (0.11, 0.15, 0.09), NAVY)
    frame.box((0, 0, 1.17), (0.095, 0.155, 0.22), ORANGE)
    frame.capsule((0, -0.13, 1.36), (0, 0.13, 1.36), 0.07, ORANGE)
    for height in (1.02, 1.15):
        frame.box((0, 0, height), (0.100, 0.160, 0.022), REFLECTIVE)
    for y in (-0.08, 0.08):
        frame.box((0, y, 1.29), (0.100, 0.022, 0.12), REFLECTIVE)
    frame.cylinder((0, 0, 1.40), (0, 0, 1.48), 0.045, SKIN)
    frame.ball((0, 0, 1.55), (0.090, 0.085, 0.105), SKIN)
    frame.ball((0, 0, 1.625), (0.112, 0.108, 0.075), YELLOW)
    frame.cylinder((0.01, 0, 1.61), (0.01, 0, 1.628), 0.135, YELLOW)
    frame.capsule((0, -0.21, 1.36), (-0.4 * swing, -0.245, 1.08), 0.048, ORANGE)
    frame.capsule((-0.4 * swing, -0.245, 1.08), (-0.8 * swing, -0.25, 0.80), 0.038, SKIN)
    hand = (reach, 0, z + 0.095)
    elbow = (0.17, 0.20, 1.02)
    wrist = tuple(0.2 * e + 0.8 * h for e, h in zip(elbow, hand))
    frame.capsule((0, 0.19, 1.36), elbow, 0.052, ORANGE)
    frame.capsule(elbow, wrist, 0.047, ORANGE)
    frame.capsule(wrist, hand, 0.032, SKIN)
    frame.ball(hand, (0.042, 0.042, 0.042), DARK)
    frame.box((reach, 0, z - 0.025), (0.062, 0.090, 0.058), TOOLBOX_RED)
    frame.box((reach, 0, z + 0.038), (0.066, 0.094, 0.008), DARK)
    for y in (-0.058, 0.058):
        frame.capsule((reach, y, z + 0.04), (reach, y, z + 0.09), 0.008, DARK)
    frame.capsule((reach, -0.058, z + 0.09), (reach, 0.058, z + 0.09), 0.010, DARK)


def draw_agv(scene, center, direction, travelled):
    """Lift AGV: chassis on four wheels, lift column and a cargo box."""
    frame = Frame(scene, center[:2], direction)
    z = center[2]
    wheel = 0.055
    angle = travelled / wheel
    for x in (-0.095, 0.095):
        for y in (-0.105, 0.105):
            frame.cylinder((x, y - 0.022, wheel), (x, y + 0.022, wheel), wheel, DARK)
            hub = y + 0.025 * np.sign(y)
            frame.cylinder((x, y, wheel), (x, hub, wheel), 0.024, REFLECTIVE)
            spoke = 0.045 * np.array([np.cos(angle), np.sin(angle)])
            for u, w in (spoke, (-spoke[1], spoke[0])):
                frame.capsule((x - u, hub, wheel - w), (x + u, hub, wheel + w), 0.006,
                              REFLECTIVE)
    frame.box((0, 0, 0.102), (0.155, 0.080, 0.045), AGV_BLUE)
    frame.box((0, 0, 0.142), (0.158, 0.083, 0.008), DARK)
    frame.box((0.158, 0, 0.102), (0.006, 0.06, 0.016), YELLOW)
    frame.ball((0.162, 0.045, 0.102), (0.008, 0.016, 0.012), REFLECTIVE)

    bottom = z - 0.055
    frame.cylinder((0, 0, 0.14), (0, 0, bottom), 0.03, STEEL)
    frame.box((0, 0, bottom), (0.11, 0.09, 0.010), STEEL)
    frame.box((0, 0, z + 0.022), (0.095, 0.078, 0.067), CARDBOARD)
    frame.box((0, 0, z + 0.090), (0.096, 0.016, 0.002), YELLOW)
    for x in (-0.096, 0.096):
        frame.box((x, 0, z + 0.022), (0.002, 0.016, 0.067), YELLOW)


def draw_obstacles(scene, run, i):
    rows = run["obstacles"]
    for (name, span), rgb in zip(sim.OBSTACLE_ROWS.items(), SHELL_RGB):
        k = span.start  # the row the object is drawn at
        row = rows[i, k]
        center = row[:3]
        start, end = rows[0, k, :3], rows[-1, k, :3]
        travelled = float(np.linalg.norm((center - start)[:2]))
        if name == "crane":
            draw_crane(scene, center, start, end)
        elif name == "operator":
            draw_operator(scene, center, end - start, travelled,
                          float(np.linalg.norm(row[3:5])))
        else:
            draw_agv(scene, center, end - start, travelled)
        for sphere in rows[i, span]:
            draw_shell(scene, sphere[:3], sphere[6], rgb)


def draw_shell(scene, center, radius, rgb):
    """CBF sphere as three thin circles; a filled sphere would hide the object."""
    angles = np.linspace(0.0, 2.0 * np.pi, 37)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        points = np.tile(center, (len(angles), 1))
        points[:, a] += radius * np.cos(angles)
        points[:, b] += radius * np.sin(angles)
        for start, end in zip(points[:-1], points[1:]):
            add_link(scene, start, end, 0.0028, (*rgb, SHELL_ALPHA), emission=0.8)


def draw_target_path(scene, points):
    """Dashed line along the whole path of the target."""
    for start in range(0, len(points) - 2, 3):
        add_link(scene, points[start], points[start + 2], 0.0045, PATH_RGBA, emission=0.6)


def project(model, point):
    """World point to supersampled panel pixels, for the fixed camera."""
    az, el = np.radians(CAMERA_AZIMUTH), np.radians(CAMERA_ELEVATION)
    forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.array([np.sin(az), -np.cos(az), 0.0])
    up = np.cross(right, forward)
    relative = point - (np.array(CAMERA_LOOKAT) - CAMERA_DISTANCE * forward)
    focal = 0.5 * PANEL_H * SUPERSAMPLE / np.tan(0.5 * np.radians(model.vis.global_.fovy))
    scale = focal / (relative @ forward)
    return (float(0.5 * PANEL_W * SUPERSAMPLE + scale * (relative @ right)),
            float(0.5 * PANEL_H * SUPERSAMPLE - scale * (relative @ up)))


def draw_target(image, model, position, rotation):
    """Ring and RGB triad at the target pose, drawn on top so never hidden."""
    draw = ImageDraw.Draw(image)
    s = SUPERSAMPLE
    cx, cy = project(model, position)
    for radius, width, color in ((12, 4, (10, 40, 45)), (11, 2, MARKER_COLOR)):
        r = radius * s
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=width * s)
    tips = [project(model, position + 0.12 * rotation[:, axis]) for axis in range(3)]
    for tip in tips:
        draw.line((cx, cy, *tip), fill=(10, 12, 16), width=5 * s)
    for tip, color in zip(tips, AXIS_COLORS):
        draw.line((cx, cy, *tip), fill=color, width=3 * s)
        r = 2.5 * s
        draw.ellipse((tip[0] - r, tip[1] - r, tip[0] + r, tip[1] + r), fill=color)


def font(size, weight="normal", family="DejaVu Sans"):
    path = font_manager.findfont(font_manager.FontProperties(family=family, weight=weight))
    return ImageFont.truetype(path, size)


def draw_header(image, title, run, i, proposed):
    colliding = run["clearance"][i] < 0.0
    overlay = Image.new("RGBA", image.size)
    ImageDraw.Draw(overlay).rectangle((0, 0, PANEL_W, 62), fill=(16, 19, 26, 222))
    image.paste(overlay, (0, 0), overlay)
    draw = ImageDraw.Draw(image)
    draw.text((12, 9), title, font=font(19, "bold"), fill=(245, 247, 250))

    if colliding:
        text, color = "COLLISION!", (220, 25, 25)
    elif proposed:
        text, color = "SAFE", (20, 140, 60)
    else:
        text, color = "NO CONTACT", (90, 96, 108)
    badge_font = font(16, "bold")
    width = draw.textlength(text, font=badge_font) + 22
    draw.rounded_rectangle((PANEL_W - 10 - width, 7, PANEL_W - 10, 33), radius=5, fill=color)
    draw.text((PANEL_W - 10 - width / 2, 20), text, font=badge_font, fill=(255, 255, 255),
              anchor="mm")

    mono = font(13, family="DejaVu Sans Mono")
    values = (
        (10, f"EE error {1e3 * run['position_error'][i]:5.1f} mm", (222, 227, 235)),
        (160, f"Min clearance {run['clearance'][i]:+6.3f} m",
         (255, 95, 85) if colliding else (222, 227, 235)),
        (350, f"Solve time {run['solve_time_us'][i]:3.0f} us", (222, 227, 235)),
    )
    for x, text, color in values:
        draw.text((x, 40), text, font=mono, fill=color)

    if colliding:
        draw.rectangle((0, 0, PANEL_W - 1, PANEL_H - 1), outline=(230, 30, 30), width=6)


def draw_legend(canvas, t):
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, PANEL_H, WIDTH, HEIGHT), fill=(16, 19, 26))
    draw.line((PANEL_W, 0, PANEL_W, PANEL_H), fill=(16, 19, 26), width=4)
    text = ("Target: RGB frame in cyan ring, dashed path  |  Obstacles: crane payload / "
            "operator / lift AGV (wire shells = CBF spheres)")
    middle = PANEL_H + LEGEND_H / 2
    draw.text((12, middle), text, font=font(13), fill=(225, 230, 238), anchor="lm")
    draw.text((WIDTH - 12, middle), f"t = {t:4.1f} s", font=font(13, family="DejaVu Sans Mono"),
              fill=(225, 230, 238), anchor="rm")


def render() -> list[Image.Image]:
    scenario = sim.SCENARIOS["B"]
    runs = [sim.simulate(scenario, "qp"), sim.simulate(scenario, "dls")]
    plant = sim.Plant(scenario)
    model, data = plant.model, plant.data
    p0, r0 = plant.ee_pose()
    for i in range(model.ngeom):
        if model.geom(i).name.startswith(FURNITURE):
            model.geom_group[i] = 4  # not drawn by default

    model.vis.map.shadowclip = 2.0  # avoids speckled shadows far from the robot
    camera = mujoco.MjvCamera()
    camera.lookat[:] = CAMERA_LOOKAT
    camera.distance = CAMERA_DISTANCE
    camera.azimuth, camera.elevation = CAMERA_AZIMUTH, CAMERA_ELEVATION
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0
    path = [scenario.target(t, p0, r0).position for t in np.arange(0.0, scenario.duration, 0.05)]
    path = path[: round((6.0 + 1.0) / 0.05) + 1]  # one full period after the ramp

    stride = round(1.0 / (FPS * sim.CONTROL_DT))
    frames = []
    with mujoco.Renderer(model, height=PANEL_H * SUPERSAMPLE,
                         width=PANEL_W * SUPERSAMPLE) as renderer:
        for i in range(stride - 1, len(runs[0]["t"]), stride):
            t = runs[0]["t"][i]
            rotation = scenario.target(t, p0, r0).rotation
            canvas = Image.new("RGB", (WIDTH, HEIGHT))
            for column, (title, run) in enumerate(zip(("QP-WBC (Proposed)", "DLS Baseline"),
                                                      runs)):
                data.qpos[:] = run["qpos"][i]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera, scene_option=option)
                draw_target_path(renderer.scene, path)
                draw_obstacles(renderer.scene, run, i)

                image = Image.fromarray(renderer.render())
                draw_target(image, model, run["target_position"][i], rotation)
                image = image.resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS)
                draw_header(image, title, run, i, proposed=column == 0)
                canvas.paste(image, (column * PANEL_W, 0))
            draw_legend(canvas, t)
            frames.append(canvas)
    return frames


def make_palette(frames) -> Image.Image:
    """One palette for the whole clip, so nothing flickers.

    Small but important colors (badges, target axes) are added by hand because
    median cut would merge them into larger areas.
    """
    fixed = [*AXIS_COLORS, MARKER_COLOR, (220, 25, 25), (230, 30, 30), (20, 140, 60),
             (255, 95, 85), (200, 15, 18), (140, 12, 14), (255, 255, 255), (16, 19, 26)]
    samples = frames[:: max(1, len(frames) // 12)]
    sheet = Image.new("RGB", (WIDTH, HEIGHT * len(samples)))
    for i, frame in enumerate(samples):
        sheet.paste(frame, (0, HEIGHT * i))
    colors = sheet.quantize(colors=COLORS - len(fixed), method=Image.Quantize.MEDIANCUT)
    values = colors.getpalette()[: 3 * (COLORS - len(fixed))]
    palette = Image.new("P", (1, 1))
    palette.putpalette(values + [channel for color in fixed for channel in color])
    return palette


def main() -> None:
    frames = render()
    palette = make_palette(frames)
    indexed = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]

    output = ROOT / "outputs" / "wbc_demo.gif"
    output.parent.mkdir(exist_ok=True)
    indexed[0].save(output, save_all=True, append_images=indexed[1:],
                    duration=round(1000 / FPS), loop=0, optimize=True, disposal=1)
    print(f"wrote {output.relative_to(ROOT)}: {len(frames)} frames, {WIDTH}x{HEIGHT}, "
          f"{FPS} fps, {output.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
