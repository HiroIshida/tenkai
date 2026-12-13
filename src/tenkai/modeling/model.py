"""Joint metadata and forward kinematics compiled from URDF."""

import math
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from typing import Literal, Self

from tenkai.dag import Dag
from tenkai.ids import JointId, NodeId
from tenkai.modeling.transform import PointNodes, Pose, Vector3, quaternion_product

type JointKind = Literal["revolute", "continuous", "prismatic"]


@dataclass(frozen=True)
class JointInfo:
    """A movable joint with its original URDF limits, before planner sampling policy."""

    name: str
    kind: JointKind
    lower: float
    upper: float


def _vector(element: ET.Element | None, attribute: str, default: str) -> Vector3:
    text = default
    if element is not None:
        text = element.get(attribute, default)

    values = [float(value) for value in text.split()]
    if len(values) != 3:
        raise ValueError("expected three vector components")
    return values[0], values[1], values[2]


def _joint_kind(value: str) -> Literal["fixed"] | JointKind:
    match value:
        case "fixed" | "revolute" | "continuous" | "prismatic":
            return value
    raise ValueError("unsupported joint type: " + value)


@dataclass(frozen=True)
class _Joint:
    name: str
    kind: Literal["fixed"] | JointKind
    parent: str
    child: str
    xyz: Vector3
    rpy: Vector3
    axis: Vector3
    lower: float
    upper: float


@dataclass
class _Robot:
    links: list[str]
    joints: list[_Joint]

    @classmethod
    def from_string(cls, source: str) -> Self:
        root = ET.fromstring(source)
        if root.tag != "robot":
            raise ValueError("expected a URDF robot")

        joints: list[_Joint] = []
        for element in root.findall("joint"):
            origin = element.find("origin")
            limit = element.find("limit")
            parent = element.find("parent")
            child = element.find("child")
            if parent is None or child is None:
                raise ValueError("joint requires parent and child")
            if element.find("mimic") is not None:
                raise ValueError("mimic is not supported")

            lower = upper = 0.0
            if limit is not None:
                lower = float(limit.get("lower", "0"))
                upper = float(limit.get("upper", "0"))

            joint = _Joint(
                name=element.attrib["name"],
                kind=_joint_kind(element.attrib["type"]),
                parent=parent.attrib["link"],
                child=child.attrib["link"],
                xyz=_vector(origin, "xyz", "0 0 0"),
                rpy=_vector(origin, "rpy", "0 0 0"),
                axis=_vector(element.find("axis"), "xyz", "1 0 0"),
                lower=lower,
                upper=upper,
            )
            joints.append(joint)

        links = [element.attrib["name"] for element in root.findall("link")]
        return cls(links, joints)

    def tree(self) -> tuple[int, list[list[tuple[int, int]]]]:
        if any(not name for name in self.links) or len(set(self.links)) != len(self.links):
            raise ValueError("empty or duplicate link name")

        link_indices = {name: i for i, name in enumerate(self.links)}
        outgoing: list[list[tuple[int, int]]] = [[] for _ in self.links]
        incoming: set[int] = set()
        joint_names: set[str] = set()
        for index, joint in enumerate(self.joints):
            if not joint.name or joint.name in joint_names:
                raise ValueError("empty or duplicate joint name")
            joint_names.add(joint.name)

            if joint.parent not in link_indices or joint.child not in link_indices:
                raise ValueError("joint references an unknown link: " + joint.name)
            parent = link_indices[joint.parent]
            child = link_indices[joint.child]
            if child in incoming:
                raise ValueError("multiple parent joints: " + joint.child)

            incoming.add(child)
            outgoing[parent].append((index, child))

        roots = set(range(len(self.links))) - incoming
        if len(roots) != 1:
            raise ValueError("expected one root link")
        return roots.pop(), outgoing


@dataclass
class KinematicModel:
    """FK expressions with movable joints in DAG input order and poses in link order."""

    dag: Dag
    joints: list[JointInfo]
    link_names: list[str]
    poses: list[Pose]
    joint_frames: dict[NodeId, tuple[Pose, PointNodes]] = field(default_factory=dict)

    @property
    def joint_names(self) -> list[str]:
        return [joint.name for joint in self.joints]

    @classmethod
    def from_urdf(cls, source: str) -> Self:
        """Parse URDF text and build root-relative poses as scalar expressions."""
        robot = _Robot.from_string(source)
        root, outgoing = robot.tree()
        dag = Dag()

        joints: list[JointInfo] = []
        inputs: list[NodeId | None] = []
        for joint in robot.joints:
            if joint.kind == "fixed":
                inputs.append(None)
            else:
                inputs.append(dag.input(JointId(len(joints))))
                joints.append(JointInfo(joint.name, joint.kind, joint.lower, joint.upper))

        pending = deque([(root, Pose.identity(dag))])
        link_names: list[str] = []
        poses: list[Pose] = []
        frames: dict[NodeId, tuple[Pose, PointNodes]] = {}
        while pending:
            parent, pose = pending.popleft()
            link_names.append(robot.links[parent])
            poses.append(pose)
            for index, child in outgoing[parent]:
                joint = robot.joints[index]
                world = _joint_origin(dag, pose, joint)
                input_id = inputs[index]
                if input_id is not None:
                    axis = _joint_axis(dag, joint)
                    frames[input_id] = world, axis
                    world = _move(dag, world, joint, input_id, axis)
                pending.append((child, world))

        if len(poses) != len(robot.links):
            raise ValueError("links contain a disconnected cycle")
        return cls(dag, joints, link_names, poses, frames)


def _joint_origin(dag: Dag, parent: Pose, joint: _Joint) -> Pose:
    if not all(math.isfinite(value) for value in (*joint.xyz, *joint.rpy)):
        raise ValueError("joint origin must be finite: " + joint.name)

    return parent.compose(dag, Pose.from_origin(dag, joint.xyz, joint.rpy))


def _joint_axis(dag: Dag, joint: _Joint) -> PointNodes:
    x, y, z = joint.axis
    xy_norm = math.hypot(x, y)
    norm = math.hypot(xy_norm, z)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("joint axis must be finite and nonzero: " + joint.name)
    ax, ay, az = [dag.constant(value / norm) for value in joint.axis]
    return ax, ay, az


def _move(dag: Dag, world: Pose, joint: _Joint, input_id: NodeId, axis: PointNodes) -> Pose:
    if joint.kind == "prismatic":
        px, py, pz = [dag.mul(value, input_id) for value in axis]
        translation = world.transform_point(dag, (px, py, pz))
        return Pose(translation, world.rotation)

    half = dag.constant(0.5)
    angle = dag.mul(input_id, half)
    sin = dag.sin(angle)
    cos = dag.cos(angle)
    qx, qy, qz = [dag.mul(value, sin) for value in axis]
    rotation = quaternion_product(dag, world.rotation, (qx, qy, qz, cos))
    return Pose(world.translation, rotation)
