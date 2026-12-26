#!/usr/bin/env python3
"""Render a labelled multi-view preview of the robot in its workspace.

Usage: python scripts/preview_model.py [--output FILE]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MJCF = ROOT / "models" / "mobile_manipulator.xml"

# base_x, base_y, base_yaw, arm joints 1..6: reaching towards the table.
POSE = np.array([0.0, 0.0, 0.0, -0.10, 0.45, 1.25, 0.0, 0.95, 0.0])

TARGET = (0.93, -0.03, 0.66)
OBSTACLES = (((0.70, 0.70, 1.20), 0.11), ((0.80, -0.50, 0.30), 0.09))

WIDTH, HEIGHT = 1600, 900
SMALL_WIDTH, SMALL_HEIGHT = 795, 600
MARGIN, BANNER = 10, 56
BACKGROUND, INK = (24, 27, 32), (240, 242, 245)


def add_sphere(scene, position, radius, rgba):
    """Append a decorative sphere to the current render scene."""
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0]),
        np.array(position, dtype=float),
        np.eye(3).ravel(),
        np.array(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def render(model, data, size, lookat, distance, azimuth, elevation, *, collision=False,
           markers=True):
    camera = mujoco.MjvCamera()
    camera.lookat[:] = lookat
    camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation

    option = mujoco.MjvOption()
    option.geomgroup[3] = int(collision)
    option.sitegroup[:] = 0

    width, height = size
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera=camera, scene_option=option)
        if markers:
            add_sphere(renderer.scene, TARGET, 0.045, (0.10, 0.85, 0.25, 1.0))
            for position, radius in OBSTACLES:
                add_sphere(renderer.scene, position, radius, (0.90, 0.15, 0.12, 0.80))
        return Image.fromarray(renderer.render())


def font(size, weight="normal"):
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=weight))
    return ImageFont.truetype(path, size)


def panel(image, title, subtitle):
    canvas = Image.new("RGB", (image.width, image.height + BANNER), BACKGROUND)
    canvas.paste(image, (0, BANNER))
    draw = ImageDraw.Draw(canvas)
    title_font = font(26, "bold")
    draw.text((16, BANNER // 2), title, font=title_font, fill=INK, anchor="lm")
    offset = 16 + draw.textlength(title, font=title_font) + 18
    draw.text((offset, BANNER // 2 + 2), subtitle, font=font(19), fill=(165, 173, 184),
              anchor="lm")
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "model_preview.png")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(MJCF))
    data = mujoco.MjData(model)
    data.qpos[:] = POSE
    mujoco.mj_forward(model, data)
    ee = data.site("ee_site").xpos

    overview = panel(
        render(model, data, (WIDTH, HEIGHT), (0.15, 0.0, 0.68), 3.25, 106.0, -17.0),
        "Overview",
        "9-DoF mobile manipulator; green: sample target, red: sample obstacles",
    )
    closeup = panel(
        render(model, data, (SMALL_WIDTH, SMALL_HEIGHT), ee + (0.04, 0.0, 0.05), 0.80, 48.0,
               -18.0),
        "Close-up",
        "wrist, gripper and target",
    )
    spheres = panel(
        render(model, data, (SMALL_WIDTH, SMALL_HEIGHT), (0.20, 0.0, 0.62), 2.3, 90.0, -8.0,
               collision=True, markers=False),
        "Collision model",
        "spheres on base and arm (side view)",
    )

    width = overview.width + 2 * MARGIN
    height = overview.height + closeup.height + 3 * MARGIN
    canvas = Image.new("RGB", (width, height), BACKGROUND)
    canvas.paste(overview, (MARGIN, MARGIN))
    bottom = overview.height + 2 * MARGIN
    canvas.paste(closeup, (MARGIN, bottom))
    canvas.paste(spheres, (width - MARGIN - spheres.width, bottom))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output, optimize=True)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
