"""Panda kinematics and separate collision models for empty and loaded motions."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
import yaml
from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

from tenkai import IKBuild, RRTBuild, build_ik, build_rrt, sdf
from tenkai.utils import detect_backend

type Floats = npt.NDArray[np.float64]
type Indices = npt.NDArray[np.int64]
type Mask = npt.NDArray[np.bool_]
type World = list[sdf.CollisionObject]

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/tamp"
URDF = ROOT / "assets/panda/panda.urdf"
GRASP = "panda_grasptarget"
HOME = np.array([0, -np.pi / 4, 0, -3 * np.pi / 4, 0, np.pi / 2, np.pi / 4])
RADIUS = 0.027
HEIGHT = 0.14
TABLE_Z = 0.20
Z = TABLE_Z + HEIGHT / 2


@dataclass
class Panda:
    ik: IKBuild
    free: RRTBuild
    carry: RRTBuild
    base: World
    low: World


def build(case: str) -> Panda:
    from tamp.scenes import drawer_room
    from tamp.search import build_search

    backend = detect_backend()
    if case != "single":
        build_search()
    profile = {
        "single": "basic",
        "multi": "basic",
        "dense": "dense",
        "random": "padded",
        "drawer": "padded",
    }[case]
    directory = OUTPUT / "build" / backend / profile
    directory.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(URDF.with_name("collision.yaml").read_text())
    parts = config["collision_spheres"]

    def fingers(offset: float) -> None:
        for name, sign in [("panda_leftfinger", 1), ("panda_rightfinger", -1)]:
            parts[name]["spheres"].extend(
                [0.0, sign * (y + offset - 0.065), z, 0.014]
                for y, z in [(0.049, 0.046), (0.054, 0.032), (0.055, 0.017)]
            )

    if profile != "basic":
        fingers(0.0)
        hand = parts["panda_hand"]["spheres"]
        hand.extend([x, s * 0.085, 0.032, 0.021] for x in [-0.009, 0.009] for s in (-1, 1))
        hand.extend([0.0, s * 0.078, -0.002, 0.025] for s in (-1, 1))
    if profile == "padded":
        parts["panda_link6"]["spheres"].append([0.04, 0.0, 0.0, 0.059])
        for link, pad in [("panda_link6", 0.009), ("panda_link7", 0.005), ("panda_hand", 0.004)]:
            for sphere in parts[link]["spheres"]:
                sphere[-1] += pad
    free, carry = directory / "free.yaml", directory / "carry.yaml"
    free.write_text(yaml.safe_dump(config))
    parts[GRASP] = {"spheres": [[float(x), 0.0, 0.0, 0.033] for x in np.linspace(-0.07, 0.07, 5)]}
    config["self_collision_pairs"].extend([GRASP, f"panda_link{i}"] for i in range(8))
    if profile != "basic":
        fingers(-0.013)
    carry.write_text(yaml.safe_dump(config))

    # The end spheres overhang the cylinder. Check its bottom separately during lift-off.
    if case == "drawer":
        base, low = drawer_room(), drawer_room(lowered=True)
    else:
        base = [sdf.Ground(), sdf.Box((0.54, 0, TABLE_Z - 0.025), (0.76, 1.0, 0.05))]
        low = [sdf.Ground(), sdf.Box((0.54, 0, TABLE_Z - 0.060), (0.76, 1.0, 0.05))]
    return Panda(
        build_ik(URDF, free, directory / "ik", link=GRASP, backend=backend),
        build_rrt(URDF, free, directory / "free", backend=backend),
        build_rrt(URDF, carry, directory / "carry", backend=backend),
        base,
        low,
    )


def cylinder(x: float, y: float) -> sdf.Cylinder:
    return sdf.Cylinder((x, y, Z), RADIUS, HEIGHT)


def grasp_poses(xy: Floats, yaw: Floats) -> Floats:
    rot = Rotation.from_euler("z", yaw[:, None]) * Rotation.from_euler("y", np.pi / 2)
    return np.column_stack((xy, np.full(len(yaw), Z), rot.as_quat()))


def adjacent(poses: Floats, yaw: Floats, height: float) -> tuple[Floats, Floats]:
    pre, lift = poses.copy(), poses.copy()
    pre[:, :2] -= 0.085 * np.column_stack((np.cos(yaw), np.sin(yaw)))
    lift[:, 2] += height
    return pre, lift


def first(solutions: list[npt.NDArray[np.float32]]) -> Floats:
    return np.array([s[0] if len(s) else [np.nan] * 7 for s in solutions], dtype=float)


@cache
def origins() -> Floats:
    transforms = []
    for joint in ET.parse(URDF).findall("joint"):
        if "finger" in joint.attrib["name"]:
            continue
        origin = joint.find("origin")
        assert origin is not None
        tf = np.eye(4)
        tf[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(origin.attrib["rpy"], sep=" ")
        ).as_matrix()
        tf[:3, 3] = np.fromstring(origin.attrib["xyz"], sep=" ")
        transforms.append(tf)
    return np.stack(transforms)


def tcp(q: Floats) -> Floats:
    rotation = np.tile(np.eye(4), (len(q), 1, 1))
    pose = np.eye(4)
    for k, tf in enumerate(origins()):
        pose = pose @ tf
        if k < 7:
            rotation[:, 0, 0] = rotation[:, 1, 1] = np.cos(q[:, k])
            rotation[:, 0, 1] = -np.sin(q[:, k])
            rotation[:, 1, 0] = np.sin(q[:, k])
            pose = pose @ rotation
    return pose


def dense(path: Floats) -> Floats:
    return np.vstack(
        [
            np.linspace(a, b, int(np.ceil(np.linalg.norm(a - b) / 0.005)) + 1)
            for a, b in zip(path, path[1:])
        ]
    )
