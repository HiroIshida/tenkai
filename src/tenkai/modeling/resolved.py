"""Resolve joint names and sampling bounds against the kinematic model."""

import math
from typing import TypedDict

from tenkai.modeling.model import KinematicModel


class ControlJoint(TypedDict):
    name: str
    index: int
    lower: float
    upper: float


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
