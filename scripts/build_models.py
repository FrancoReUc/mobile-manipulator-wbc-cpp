#!/usr/bin/env python3
"""Generate the URDF and MJCF models of the mobile manipulator from one spec.

Both files are written from the same Python data, so kinematics, inertial
parameters, limits, collision spheres and the end-effector frame are identical.

Usage: python scripts/build_models.py [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "mobile_manipulator"
GRAVITY = 9.81
ZERO = (0.0, 0.0, 0.0)
ALONG_Y = (-math.pi / 2.0, 0.0, 0.0)  # turns a z-aligned cylinder onto +y

MATERIALS = {
    "chassis": (0.93, 0.62, 0.10, 1.0),
    "deck": (0.22, 0.24, 0.27, 1.0),
    "tire": (0.06, 0.06, 0.07, 1.0),
    "metal": (0.70, 0.72, 0.75, 1.0),
    "arm": (0.88, 0.89, 0.91, 1.0),
    "joint": (0.16, 0.36, 0.62, 1.0),
    "sensor": (0.10, 0.11, 0.12, 1.0),
}


@dataclass(frozen=True)
class Solid:
    """A uniform primitive used for visuals and, if mass > 0, for inertia.

    size is (x, y, z) for a box, (radius, length) for a z-aligned cylinder
    and (radius,) for a sphere.
    """

    shape: str
    size: tuple[float, ...]
    material: str
    pos: tuple[float, float, float] = ZERO
    rpy: tuple[float, float, float] = ZERO
    mass: float = 0.0


@dataclass(frozen=True)
class Sphere:
    """Collision sphere in the body frame."""

    pos: tuple[float, float, float]
    radius: float


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str  # "prismatic" or "revolute"
    axis: tuple[float, float, float]
    origin: tuple[float, float, float]  # in the parent body frame, no rotation
    lower: float
    upper: float
    velocity: float
    effort: float


@dataclass(frozen=True)
class Body:
    name: str
    joint: Joint
    solids: tuple[Solid, ...] = ()
    spheres: tuple[Sphere, ...] = ()
    # Point mass with isotropic inertia, for the virtual base carriages.
    carriage_mass: float = 0.0


@dataclass(frozen=True)
class Frame:
    urdf_name: str
    mjcf_site: str
    pos: tuple[float, float, float]
    rpy: tuple[float, float, float]


def box(size, material, pos=ZERO, rpy=ZERO, mass=0.0) -> Solid:
    return Solid("box", size, material, pos, rpy, mass)


def cylinder(radius, length, material, pos=ZERO, rpy=ZERO, mass=0.0) -> Solid:
    return Solid("cylinder", (radius, length), material, pos, rpy, mass)


def _base_solids() -> tuple[Solid, ...]:
    solids = [
        box((0.70, 0.50, 0.22), "chassis", (0.0, 0.0, 0.21), mass=40.0),
        box((0.72, 0.52, 0.03), "deck", (0.0, 0.0, 0.335), mass=5.0),
        box((0.16, 0.38, 0.09), "deck", (-0.25, 0.0, 0.395), mass=8.0),
        box((0.012, 0.30, 0.03), "sensor", (0.352, 0.0, 0.22)),
        cylinder(0.050, 0.045, "sensor", (0.29, 0.0, 0.3725), mass=0.8),
        cylinder(0.052, 0.008, "joint", (0.29, 0.0, 0.375)),
        cylinder(0.095, 0.050, "metal", (0.10, 0.0, 0.375), mass=4.0),
        cylinder(0.014, 0.050, "metal", (-0.29, 0.15, 0.465)),
        cylinder(0.018, 0.025, "chassis", (-0.29, 0.15, 0.502)),
    ]
    for x in (-0.24, 0.24):
        for y in (-0.285, 0.285):
            solids.append(cylinder(0.09, 0.07, "tire", (x, y, 0.09), ALONG_Y, mass=2.0))
            solids.append(cylinder(0.045, 0.074, "metal", (x, y, 0.09), ALONG_Y))
    for y in (-0.253, 0.253):
        solids.append(box((0.24, 0.006, 0.05), "deck", (0.0, y, 0.23)))
    return tuple(solids)


BODIES: tuple[Body, ...] = (
    Body(
        "base_x_link",
        Joint("base_x", "prismatic", (1, 0, 0), ZERO, -10.0, 10.0, 1.0, 400.0),
        carriage_mass=1.0,
    ),
    Body(
        "base_y_link",
        Joint("base_y", "prismatic", (0, 1, 0), ZERO, -10.0, 10.0, 1.0, 400.0),
        carriage_mass=1.0,
    ),
    Body(
        "base_link",
        Joint("base_yaw", "revolute", (0, 0, 1), ZERO, -4 * math.pi, 4 * math.pi, 1.5, 150.0),
        solids=_base_solids(),
        spheres=(
            *(Sphere((x, y, 0.22), 0.235) for x in (-0.22, 0.0, 0.22) for y in (-0.13, 0.13)),
            *(Sphere((x, y, 0.09), 0.10) for x in (-0.24, 0.24) for y in (-0.285, 0.285)),
            Sphere((-0.26, -0.11, 0.41), 0.15),
            Sphere((-0.26, 0.11, 0.41), 0.15),
            Sphere((0.29, 0.0, 0.37), 0.08),
        ),
    ),
    Body(
        "arm_link_1",
        Joint("arm_joint_1", "revolute", (0, 0, 1), (0.10, 0.0, 0.40), -3.0, 3.0, 2.0, 150.0),
        solids=(
            cylinder(0.075, 0.10, "joint", (0.0, 0.0, 0.05), mass=3.0),
            cylinder(0.062, 0.11, "arm", (0.0, 0.01, 0.12), ALONG_Y, mass=1.5),
        ),
        spheres=(
            Sphere((0.0, 0.0, 0.05), 0.092),
            Sphere((0.0, 0.01, 0.12), 0.084),
        ),
    ),
    Body(
        "arm_link_2",
        Joint("arm_joint_2", "revolute", (0, 1, 0), (0.0, 0.11, 0.12), -2.0, 2.0, 2.0, 150.0),
        solids=(
            cylinder(0.066, 0.09, "joint", (0.0, -0.001, 0.0), ALONG_Y, mass=2.0),
            cylinder(0.044, 0.40, "arm", (0.0, 0.0, 0.20), mass=4.5),
            cylinder(0.058, 0.09, "arm", (0.0, 0.0, 0.40), ALONG_Y, mass=1.5),
        ),
        spheres=(
            Sphere((0.0, 0.0, 0.0), 0.082),
            Sphere((0.0, 0.0, 0.10), 0.067),
            Sphere((0.0, 0.0, 0.20), 0.067),
            Sphere((0.0, 0.0, 0.30), 0.067),
            Sphere((0.0, 0.0, 0.40), 0.075),
        ),
    ),
    Body(
        "arm_link_3",
        Joint("arm_joint_3", "revolute", (0, 1, 0), (0.0, -0.09, 0.40), -2.6, 2.6, 2.5, 100.0),
        solids=(
            cylinder(0.056, 0.09, "joint", (0.0, 0.0, 0.0), ALONG_Y, mass=1.5),
            cylinder(0.039, 0.24, "arm", (0.0, 0.0, 0.12), mass=2.0),
        ),
        spheres=(
            Sphere((0.0, 0.0, 0.0), 0.073),
            Sphere((0.0, 0.0, 0.10), 0.062),
            Sphere((0.0, 0.0, 0.195), 0.062),
        ),
    ),
    Body(
        "arm_link_4",
        Joint("arm_joint_4", "revolute", (0, 0, 1), (0.0, 0.0, 0.24), -6.0, 6.0, 3.14, 50.0),
        solids=(
            cylinder(0.044, 0.075, "joint", (0.0, 0.0, 0.035), mass=0.9),
            cylinder(0.036, 0.05, "arm", (0.0, 0.0, 0.095), mass=0.5),
        ),
        spheres=(
            Sphere((0.0, 0.0, 0.035), 0.06),
            Sphere((0.0, 0.0, 0.095), 0.046),
        ),
    ),
    Body(
        "arm_link_5",
        Joint("arm_joint_5", "revolute", (0, 1, 0), (0.0, 0.0, 0.12), -2.1, 2.1, 3.14, 50.0),
        solids=(
            cylinder(0.041, 0.085, "joint", (0.0, 0.0, 0.0), ALONG_Y, mass=0.8),
            cylinder(0.033, 0.05, "arm", (0.0, 0.0, 0.045), mass=0.4),
        ),
        spheres=(
            Sphere((0.0, 0.0, 0.0), 0.06),
            Sphere((0.0, 0.0, 0.05), 0.04),
        ),
    ),
    Body(
        "arm_link_6",
        Joint("arm_joint_6", "revolute", (0, 0, 1), (0.0, 0.0, 0.08), -6.0, 6.0, 3.14, 50.0),
        solids=(
            cylinder(0.038, 0.022, "metal", (0.0, 0.0, 0.011), mass=0.2),
            box((0.052, 0.12, 0.045), "sensor", (0.0, 0.0, 0.045), mass=0.6),
            box((0.022, 0.014, 0.08), "metal", (0.0, -0.04, 0.105), mass=0.08),
            box((0.022, 0.014, 0.08), "metal", (0.0, 0.04, 0.105), mass=0.08),
            # Tilted wrist camera: gives the last body off-diagonal inertia terms.
            box((0.03, 0.06, 0.028), "joint", (0.040, 0.01, 0.045), (0.3, 0.4, 0.2), mass=0.15),
        ),
        spheres=(
            Sphere((0.0, 0.0, 0.045), 0.075),
            Sphere((0.0, 0.0, 0.11), 0.061),
        ),
    ),
)

# Tool center point between the finger tips, attached to the last body.
EE_FRAME = Frame("ee_link", "ee_site", (0.0, 0.0, 0.13), (0.0, 0.0, math.pi / 2.0))


def rotation_from_rpy(rpy) -> np.ndarray:
    """URDF convention: fixed-axis roll, pitch, yaw (R = Rz * Ry * Rx)."""
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def quat_from_rpy(rpy) -> tuple[float, float, float, float]:
    """Unit quaternion (w, x, y, z) of the URDF roll-pitch-yaw rotation."""
    (cr, cp, cy) = (math.cos(a / 2.0) for a in rpy)
    (sr, sp, sy) = (math.sin(a / 2.0) for a in rpy)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def solid_inertia(solid: Solid) -> np.ndarray:
    """Inertia about the solid center, in the body frame axes."""
    m = solid.mass
    if solid.shape == "box":
        x, y, z = solid.size
        local = np.diag([y * y + z * z, x * x + z * z, x * x + y * y]) * m / 12.0
    elif solid.shape == "cylinder":
        r, length = solid.size
        side = m * (3.0 * r * r + length * length) / 12.0
        local = np.diag([side, side, 0.5 * m * r * r])
    else:
        raise ValueError(f"unsupported massive shape: {solid.shape}")
    rotation = rotation_from_rpy(solid.rpy)
    return rotation @ local @ rotation.T


def body_inertial(body: Body) -> tuple[float, np.ndarray, np.ndarray]:
    """Return mass, center of mass and inertia about it, in the body frame."""
    if body.carriage_mass > 0.0:
        return body.carriage_mass, np.zeros(3), np.eye(3) * 0.01 * body.carriage_mass
    parts = [s for s in body.solids if s.mass > 0.0]
    mass = sum(s.mass for s in parts)
    com = sum(s.mass * np.array(s.pos) for s in parts) / mass
    inertia = np.zeros((3, 3))
    for solid in parts:
        d = np.array(solid.pos) - com
        inertia += solid_inertia(solid) + solid.mass * (d @ d * np.eye(3) - np.outer(d, d))
    return mass, com, inertia


def fmt(*values) -> str:
    """Deterministic number formatting shared by both files."""
    out = []
    for value in values:
        value = float(value)
        out.append("0" if abs(value) < 1e-12 else f"{value:.12g}")
    return " ".join(out)


def sub(parent: ET.Element, tag: str, **attributes: str) -> ET.Element:
    return ET.SubElement(parent, tag, attributes)


def sphere_name(body: Body, index: int) -> str:
    # Pinocchio names URDF collision geometry "<link>_<index>"; MJCF follows it.
    return f"{body.name}_{index}"


def urdf_geometry(parent: ET.Element, solid: Solid) -> None:
    geometry = sub(parent, "geometry")
    if solid.shape == "box":
        sub(geometry, "box", size=fmt(*solid.size))
    else:
        sub(geometry, "cylinder", radius=fmt(solid.size[0]), length=fmt(solid.size[1]))


def urdf_link(robot: ET.Element, body: Body) -> None:
    link = sub(robot, "link", name=body.name)
    mass, com, inertia = body_inertial(body)
    inertial = sub(link, "inertial")
    sub(inertial, "origin", xyz=fmt(*com), rpy="0 0 0")
    sub(inertial, "mass", value=fmt(mass))
    sub(
        inertial,
        "inertia",
        ixx=fmt(inertia[0, 0]),
        ixy=fmt(inertia[0, 1]),
        ixz=fmt(inertia[0, 2]),
        iyy=fmt(inertia[1, 1]),
        iyz=fmt(inertia[1, 2]),
        izz=fmt(inertia[2, 2]),
    )
    for solid in body.solids:
        visual = sub(link, "visual")
        sub(visual, "origin", xyz=fmt(*solid.pos), rpy=fmt(*solid.rpy))
        urdf_geometry(visual, solid)
        sub(visual, "material", name=solid.material)
    for i, sphere in enumerate(body.spheres):
        collision = sub(link, "collision", name=sphere_name(body, i))
        sub(collision, "origin", xyz=fmt(*sphere.pos), rpy="0 0 0")
        sub(sub(collision, "geometry"), "sphere", radius=fmt(sphere.radius))


def build_urdf() -> ET.Element:
    robot = ET.Element("robot", name=MODEL_NAME)
    for name, rgba in MATERIALS.items():
        sub(sub(robot, "material", name=name), "color", rgba=fmt(*rgba))
    sub(robot, "link", name="world")

    parent = "world"
    for body in BODIES:
        urdf_link(robot, body)
        j = body.joint
        joint = sub(robot, "joint", name=j.name, type=j.kind)
        sub(joint, "parent", link=parent)
        sub(joint, "child", link=body.name)
        sub(joint, "origin", xyz=fmt(*j.origin), rpy="0 0 0")
        sub(joint, "axis", xyz=fmt(*j.axis))
        sub(
            joint,
            "limit",
            lower=fmt(j.lower),
            upper=fmt(j.upper),
            velocity=fmt(j.velocity),
            effort=fmt(j.effort),
        )
        parent = body.name

    sub(robot, "link", name=EE_FRAME.urdf_name)
    joint = sub(robot, "joint", name="ee_joint", type="fixed")
    sub(joint, "parent", link=parent)
    sub(joint, "child", link=EE_FRAME.urdf_name)
    sub(joint, "origin", xyz=fmt(*EE_FRAME.pos), rpy=fmt(*EE_FRAME.rpy))
    return robot


def mjcf_solid(parent: ET.Element, solid: Solid) -> None:
    if solid.shape == "box":
        size = fmt(*(0.5 * s for s in solid.size))
    else:
        size = fmt(solid.size[0], 0.5 * solid.size[1])
    sub(
        parent,
        "geom",
        **{"class": "visual"},
        type=solid.shape,
        size=size,
        pos=fmt(*solid.pos),
        quat=fmt(*quat_from_rpy(solid.rpy)),
        material=solid.material,
    )


def mjcf_body(parent: ET.Element, body: Body) -> ET.Element:
    j = body.joint
    element = sub(parent, "body", name=body.name, pos=fmt(*j.origin))
    mass, com, inertia = body_inertial(body)
    sub(
        element,
        "inertial",
        pos=fmt(*com),
        mass=fmt(mass),
        fullinertia=fmt(
            inertia[0, 0],
            inertia[1, 1],
            inertia[2, 2],
            inertia[0, 1],
            inertia[0, 2],
            inertia[1, 2],
        ),
    )
    sub(
        element,
        "joint",
        name=j.name,
        type="slide" if j.kind == "prismatic" else "hinge",
        axis=fmt(*j.axis),
        range=fmt(j.lower, j.upper),
        actuatorfrcrange=fmt(-j.effort, j.effort),
    )
    for solid in body.solids:
        mjcf_solid(element, solid)
    for i, sphere in enumerate(body.spheres):
        sub(
            element,
            "geom",
            **{"class": "collision"},
            name=sphere_name(body, i),
            size=fmt(sphere.radius),
            pos=fmt(*sphere.pos),
        )
    return element


def mjcf_workspace(world: ET.Element) -> None:
    """Static, non-colliding industrial scenery. It does not affect dynamics."""

    def static(name, kind, size, pos, material):
        sub(
            world,
            "geom",
            **{"class": "visual"},
            name=name,
            type=kind,
            size=fmt(*size),
            pos=fmt(*pos),
            material=material,
        )

    static("floor", "plane", (6.0, 6.0, 0.1), (0.0, 0.0, 0.0), "floor")

    static("table_top", "box", (0.30, 0.55, 0.02), (1.45, 0.0, 0.70), "wood")
    for i, (dx, dy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        static(f"table_leg_{i}", "box", (0.025, 0.025, 0.34),
               (1.45 + 0.26 * dx, 0.50 * dy, 0.34), "steel")
    static("part_box", "box", (0.07, 0.09, 0.05), (1.42, 0.28, 0.77), "crate")
    static("part_drum", "cylinder", (0.05, 0.07), (1.50, -0.30, 0.79), "steel")

    for i, y in enumerate((-0.6, 0.6)):
        for k, x in enumerate((-1.75, -1.35)):
            static(f"rack_post_{i}{k}", "box", (0.02, 0.02, 0.75), (x, y, 0.75), "steel")
    for i, z in enumerate((0.45, 0.95, 1.45)):
        static(f"rack_shelf_{i}", "box", (0.22, 0.62, 0.012), (-1.55, 0.0, z), "steel")
    for i, (y, z) in enumerate(((-0.30, 0.56), (0.25, 0.56), (0.0, 1.06))):
        static(f"rack_crate_{i}", "box", (0.15, 0.18, 0.098), (-1.55, y, z), "crate")

    for i, (pos, size) in enumerate(
        (
            ((0.0, 1.3, 0.002), (2.1, 0.035, 0.002)),
            ((0.0, -1.3, 0.002), (2.1, 0.035, 0.002)),
            ((2.1, 0.0, 0.002), (0.035, 1.335, 0.002)),
            ((-2.1, 0.0, 0.002), (0.035, 1.335, 0.002)),
        )
    ):
        static(f"marking_{i}", "box", size, pos, "marking")


def build_mjcf() -> ET.Element:
    mujoco = ET.Element("mujoco", model=MODEL_NAME)
    sub(mujoco, "compiler", angle="radian", inertiafromgeom="false", autolimits="true")
    sub(mujoco, "option", gravity=fmt(0.0, 0.0, -GRAVITY), integrator="implicitfast")

    # A tight extent keeps shadow maps and clipping planes sharp around the robot.
    sub(mujoco, "statistic", center="0 0 0.6", extent="2.5")
    visual = sub(mujoco, "visual")
    sub(visual, "global", offwidth="1920", offheight="1440")
    sub(visual, "quality", shadowsize="4096", offsamples="8")
    sub(visual, "headlight", ambient="0.35 0.35 0.35", diffuse="0.25 0.25 0.25",
        specular="0.1 0.1 0.1")

    default = sub(mujoco, "default")
    sub(sub(default, "default", **{"class": "visual"}), "geom",
        contype="0", conaffinity="0", group="1")
    sub(sub(default, "default", **{"class": "collision"}), "geom",
        type="sphere", contype="0", conaffinity="0", group="3", rgba="0.9 0.2 0.2 0.25")

    asset = sub(mujoco, "asset")
    sub(asset, "texture", type="skybox", builtin="gradient", rgb1="0.82 0.85 0.89",
        rgb2="0.52 0.57 0.64", width="256", height="1536")
    sub(asset, "texture", name="floor", type="2d", builtin="checker", rgb1="0.46 0.47 0.48",
        rgb2="0.52 0.53 0.54", width="512", height="512")
    sub(asset, "material", name="floor", texture="floor", texrepeat="10 10",
        reflectance="0")
    scenery = {
        "wood": (0.62, 0.46, 0.30, 1.0),
        "steel": (0.34, 0.37, 0.41, 1.0),
        "crate": (0.20, 0.45, 0.33, 1.0),
        "marking": (0.95, 0.80, 0.10, 1.0),
    }
    for name, rgba in {**MATERIALS, **scenery}.items():
        sub(asset, "material", name=name, rgba=fmt(*rgba))

    # MJCF has no joint velocity limit, so it is stored as custom data.
    custom = sub(mujoco, "custom")
    sub(custom, "numeric", name="velocity_limits",
        data=fmt(*(body.joint.velocity for body in BODIES)))

    world = sub(mujoco, "worldbody")
    sub(world, "light", name="sun", directional="true", pos="1 -1.5 3.5",
        dir="-0.3 0.45 -0.85", diffuse="0.6 0.6 0.58", specular="0.2 0.2 0.2")
    sub(world, "light", name="fill", directional="true", pos="-2 2 3",
        dir="0.5 -0.4 -0.75", diffuse="0.2 0.22 0.25", castshadow="false")
    mjcf_workspace(world)

    element = world
    for body in BODIES:
        element = mjcf_body(element, body)
    sub(element, "site", name=EE_FRAME.mjcf_site, pos=fmt(*EE_FRAME.pos),
        quat=fmt(*quat_from_rpy(EE_FRAME.rpy)), size="0.008", rgba="0.1 0.8 0.2 1")
    return mujoco


def write_xml(root: ET.Element, path: Path) -> None:
    ET.indent(root, space="  ")
    text = ET.tostring(root, encoding="unicode")
    header = '<?xml version="1.0"?>\n<!-- Generated by scripts/build_models.py. Do not edit. -->\n'
    path.write_text(header + text + "\n", encoding="ascii", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for root, suffix in ((build_urdf(), "urdf"), (build_mjcf(), "xml")):
        path = args.output_dir / f"{MODEL_NAME}.{suffix}"
        write_xml(root, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
