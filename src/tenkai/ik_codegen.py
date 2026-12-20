"""Compatibility entry points for inverse kinematics code generation."""

from tenkai.codegen.emitter import Options
from tenkai.codegen.ik import ik_sources as _ik_sources
from tenkai.codegen.ik import pose_jacobian as pose_jacobian
from tenkai.codegen.ik import step_expressions as step_expressions
from tenkai.modeling import KinematicModel
from tenkai.modeling.collision import CollisionConfig
from tenkai.modeling.resolved import ControlJoint, ResolvedModel


def ik_sources(
    kin: KinematicModel,
    link: str,
    joints: list[ControlJoint],
    config: CollisionConfig,
    options: Options,
) -> dict[str, str]:
    model = ResolvedModel.for_ik(kin, config, joints, link)
    return _ik_sources(model, link, options)
