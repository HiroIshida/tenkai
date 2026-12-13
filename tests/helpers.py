"""Execution mechanics shared by the compiler tests."""

import json
import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

from tenkai.build import Backend, target_arch
from tenkai.dag import (
    Binary,
    BinaryOp,
    Constant,
    Dag,
    Input,
    InverseSqrt,
    Node,
    Sign,
    Target,
    Trig,
    TrigOp,
)
from tenkai.modeling import KinematicModel, Sphere
from tenkai.scheduling import Evaluate, Schedule, Store


@dataclass
class FakeCompiler:
    calls: list[list[str]] = field(default_factory=list)
    fail: bool = False
    version: str = "version 1"

    def command(self, backend: Backend, arch: str | None) -> tuple[list[str], str]:
        return ["fake-" + backend, "-arch=" + target_arch(backend, arch)], self.version

    def run(
        self, command: list[str], *, cwd: Path, stdout: TextIO, stderr: int
    ) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(command.copy())
        library = cwd / command[command.index("-o") + 1]
        if self.fail:
            library.write_bytes(b"incomplete library")
            stdout.write("fake compiler error\n")
            return subprocess.CompletedProcess(command, 1)

        library.write_bytes(b"compiled library")
        return subprocess.CompletedProcess(command, 0)


def evaluate_node(
    node: Node, inputs: Sequence[float], values: dict[int, float], target: Sequence[float]
) -> float:
    match node:
        case Constant(value):
            return value
        case Input(index):
            return inputs[index]
        case Target(component):
            return target[component]
        case InverseSqrt(value):
            return 1 / math.sqrt(values[value])
        case Sign(value):
            return math.copysign(1, values[value])
        case Trig(op, angle):
            if op == TrigOp.SIN:
                return math.sin(values[angle])
            return math.cos(values[angle])
        case Binary(op, a, b):
            if op == BinaryOp.ADD:
                return values[a] + values[b]
            if op == BinaryOp.SUB:
                return values[a] - values[b]
            return values[a] * values[b]
    raise AssertionError("unknown node")


def evaluate(dag: Dag, inputs: Sequence[float], target: Sequence[float] = ()) -> dict[int, float]:
    values: dict[int, float] = {}
    for index, node in enumerate(dag.nodes):
        values[index] = evaluate_node(node, inputs, values, target)
    return values


def execute(
    dag: Dag, order: Schedule, inputs: Sequence[float], target: Sequence[float] = ()
) -> list[float]:
    values: dict[int, float] = {}
    outputs = []
    for step in order.steps:
        if isinstance(step, Evaluate):
            assert step.node not in values
            values[step.node] = evaluate_node(dag.nodes[step.node], inputs, values, target)
        elif isinstance(step, Store):
            assert step.index == len(outputs)
            outputs.append(values[step.node])
    assert len(outputs) == order.output_count
    return outputs


@dataclass
class FetchCollisionCase:
    name: str
    joints: list[float]
    spheres: list[list[float]]
    collision: bool


def fetch_collision_cases(
    kin: KinematicModel, spheres: Sequence[Sphere]
) -> list[FetchCollisionCase]:
    reference = json.loads((Path(__file__).parent / "fixtures/fetch_vamp.json").read_text())
    indices = [
        i
        for link in dict.fromkeys(reference["sphere_links"])
        for i, sphere in enumerate(spheres)
        if kin.link_names[sphere.link_index] == link
    ]
    assert [kin.link_names[spheres[i].link_index] for i in indices] == reference["sphere_links"]

    cases: list[FetchCollisionCase] = []
    for record in reference["cases"]:
        joints = [0.0] * len(kin.joints)
        positions = dict(zip(reference["joint_names"], record["configuration"], strict=True))
        positions.update(reference["fixed_joint_positions"])
        for name, value in positions.items():
            joints[kin.joint_names.index(name)] = value

        expected = [[0.0] * 4 for _ in spheres]
        for i, sphere in zip(indices, record["spheres"], strict=True):
            expected[i] = sphere
        cases.append(FetchCollisionCase(record["name"], joints, expected, record["self_collision"]))
    return cases
