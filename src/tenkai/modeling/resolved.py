"""Resolve collision geometry and control joints against a kinematic model."""

import math
from dataclasses import dataclass
from typing import Self, TypedDict

from tenkai.ids import JointId
from tenkai.modeling.collision import CollisionConfig, SelfCollisionRules, Sphere
from tenkai.modeling.model import KinematicModel


class ControlJoint(TypedDict):
    name: str
    index: int
    lower: float
    upper: float


@dataclass
class ResolvedModel:
    kin: KinematicModel
    spheres: list[Sphere]
    rules: SelfCollisionRules
    controls: list[ControlJoint]

    @classmethod
    def from_config(
        cls,
        kin: KinematicModel,
        config: CollisionConfig,
        controls: list[ControlJoint] | None = None,
    ) -> Self:
        spheres = config.resolve(kin)
        rules = config.resolve_rules(kin, spheres)
        if controls is None:
            controls = control_joints(kin, config.control_joint_names)
        return cls(kin, spheres, rules, controls)

    @classmethod
    def for_ik(
        cls,
        kin: KinematicModel,
        config: CollisionConfig,
        controls: list[ControlJoint],
        link: str,
    ) -> Self:
        if not controls or len({joint["index"] for joint in controls}) != len(controls):
            raise ValueError("IK requires nonempty, distinct control_joint_names")
        if link not in kin.link_names:
            raise ValueError(f"unknown IK target link: {link}")
        return cls.from_config(kin, config, controls)

    @property
    def control_indices(self) -> list[JointId]:
        return [JointId(joint["index"]) for joint in self.controls]


def control_joints(kin: KinematicModel, names: list[str]) -> list[ControlJoint]:
    bounds: list[ControlJoint] = []
    joint_indices = {joint.name: index for index, joint in enumerate(kin.joints)}
    for name in names:
        if name not in joint_indices:
            raise ValueError("control is not a movable joint: " + name)

        index = joint_indices[name]
        joint = kin.joints[index]
        if joint.kind == "continuous":
            lower, upper = -math.tau, math.tau
        else:
            lower, upper = joint.lower, joint.upper
        if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
            raise ValueError("invalid sampling bounds for " + name)

        bounds.append(ControlJoint(name=name, index=index, lower=lower, upper=upper))

    return bounds
