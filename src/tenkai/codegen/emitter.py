"""Emit scalar expressions and batched kinematics kernels from a scheduled DAG."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import assert_never

from tenkai._paths import TEMPLATES
from tenkai.dag import (
    Binary,
    BinaryOp,
    Constant,
    Dag,
    Input,
    InverseSqrt,
    Optimization,
    Sign,
    Target,
    Trig,
)
from tenkai.ids import NodeId
from tenkai.modeling import KinematicModel, Sphere, center_expressions
from tenkai.scheduling import Store, schedule


@dataclass(frozen=True)
class Options:
    """Code generation settings.

    sphere_batch_size is the maximum number of robot spheres on one link
    tested by a collision leaf. It must be a positive integer and is fixed
    at compile time (default: 8).
    ground fixes whether every environment contains one Ground or none.
    """

    optimization: Optimization = "algebraic"
    live_budget: int | None = None
    sphere_batch_size: int = 8
    ground: bool = True

    def __post_init__(self) -> None:
        if self.optimization not in ("none", "basic", "algebraic"):
            raise ValueError("invalid optimization")
        if self.live_budget is not None and self.live_budget < 0:
            raise ValueError("live budget must be nonnegative")
        if self.sphere_batch_size <= 0:
            raise ValueError("sphere batch size must be a positive integer")


def generate_fk_kernel(kin: KinematicModel, link_index: int, options: Options = Options()) -> str:
    if not 0 <= link_index < len(kin.poses):
        raise ValueError("link index is out of range")

    pose = kin.poses[link_index]
    dag, outputs = kin.dag.optimize([*pose.translation, *pose.rotation], options.optimization)
    emitter = DagEmitter("tenkai_fk", dag, len(kin.joints), outputs, options)
    return emitter.source()


def generate_centers_kernel(
    kin: KinematicModel, spheres: Sequence[Sphere], options: Options = Options()
) -> str:
    dag, outputs = center_expressions(kin, spheres, options.optimization)
    emitter = DagEmitter("tenkai_centers", dag, len(kin.joints), outputs, options)
    return emitter.source()


class DagEmitter:
    def __init__(
        self,
        name: str,
        dag: Dag,
        dof: int,
        outputs: Sequence[NodeId],
        options: Options,
    ) -> None:
        self.name = name
        self.dag = dag
        self.dof = dof
        self.options = options
        self.schedule = schedule(dag, outputs, options.live_budget)

    def source(self) -> str:
        count = self.schedule.output_count

        def store(index: int, value: NodeId) -> str:
            return f"    output[batch * {count} + {index}] = v{value};\n"

        body = self.body(f"(configurations + batch * {self.dof})", store)
        return template(
            "kinematics_batch_kernel.cuh",
            (("NAME", self.name), ("BODY", body)),
        )

    def expression(self, index: NodeId, input_name: str) -> str:
        return node_expression(self.dag, index, input_name)

    def body(
        self,
        input_name: str,
        store: Callable[[int, NodeId], str],
        cached: set[NodeId] | None = None,
    ) -> str:
        source: list[str] = []

        for step in self.schedule.steps:
            if isinstance(step, Store):
                source.append(store(step.index, step.node))
                continue
            if cached is not None and step.node in cached:
                continue

            expression = self.expression(step.node, input_name)
            source.append(f"    const float v{step.node} = {expression};\n")

        return "".join(source)


def node_expression(dag: Dag, index: NodeId, input_name: str) -> str:
    node = dag.nodes[index]
    match node:
        case Constant(value):
            return number(value) + "f"
        case Input(joint):
            return f"{input_name}[{joint}]"
        case Target(component):
            return f"target[{component}]"
        case InverseSqrt(value):
            return f"__frsqrt_rn(v{value})"
        case Sign(value):
            return f"copysignf(1.0f, v{value})"
        case Trig(op, angle):
            return f"__{op.value}f(v{angle})"
        case Binary(op, a, b):
            operator = {BinaryOp.ADD: "+", BinaryOp.SUB: "-", BinaryOp.MUL: "*"}[op]
            return f"v{a} {operator} v{b}"
    assert_never(node)


def number(value: float) -> str:
    mantissa, exponent = format(value, ".17e").split("e")
    return mantissa + "e" + str(int(exponent))


def template(name: str, replacements: Sequence[tuple[str, str | int]] = ()) -> str:
    source = (TEMPLATES / name).read_text()
    for key, value in replacements:
        # clang-format splits @KEY@ tokens; identifiers and block comments stay intact.
        marker = "TPL_" + key
        source = source.replace("/* " + marker + " */", str(value))
        source = source.replace(marker, str(value))

    return source
