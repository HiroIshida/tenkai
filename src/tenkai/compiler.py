"""Compile a robot model into CUDA source files."""

import json
import math
import time
from collections.abc import Set
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, TypedDict

from tenkai.build import Compilation, CompileOptions, compile_library
from tenkai.cuda import (
    Options,
    collision_bindings,
    generate_centers_kernel,
    generate_collision_function,
    generate_collision_kernel,
    generate_fk_kernel,
    generate_rrt_sources,
)
from tenkai.dag import Optimization
from tenkai.modeling import KinematicModel, read_config
from tenkai.sdf import SpecializationType, geometry_type_mask

type Target = Literal["collision", "rrt"]


class ControlJoint(TypedDict):
    name: str
    index: int
    lower: float
    upper: float


class ModelMetadata(TypedDict):
    input_joint_names: list[str]
    control_joints: list[ControlJoint]
    sphere_count: int
    scalar: str
    math: Literal["f32-sfu"]
    optimization: Optimization
    live_budget: int | None
    sphere_batch_size: int
    ground: bool
    self_collision_pair_count: int
    external_sphere_count: int


@dataclass
class Generation:
    model: ModelMetadata
    timings: dict[str, float]


def compile_model(
    target: Target,
    urdf: str | Path,
    spheres: str | Path,
    output: str | Path,
    options: Options,
    compile_options: CompileOptions,
    *,
    cache: bool,
    specialize_types: Set[SpecializationType] | None = None,
) -> tuple[Compilation, ModelMetadata, dict[str, float]]:
    begin = time.perf_counter()
    with TemporaryDirectory(prefix="tenkai-sources-") as temporary:
        generated = Path(temporary)
        generation = generate(
            Path(urdf),
            Path(spheres),
            generated,
            options,
            target=target,
            specialize_types=specialize_types,
        )
        if target == "rrt" and not generation.model["control_joints"]:
            raise ValueError("RRT requires at least one control_joint_names entry")
        compiled = compile_library(
            generated,
            f"{target}/bindings.cu",
            Path(output).resolve() / f"lib{target}.so",
            options=compile_options,
            cache=cache,
        )
    timings = {
        "codegen": generation.timings["total"],
        compiled.compiler_name: compiled.seconds,
        "total": time.perf_counter() - begin,
    }
    return compiled, generation.model, timings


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


def generate(
    urdf_path: Path,
    yaml_path: Path,
    output: Path,
    options: Options = Options(),
    all_kernels: bool = False,
    *,
    target: Target = "rrt",
    specialize_types: Set[SpecializationType] | None = None,
) -> Generation:
    """Write generated sources and model.json to output."""
    geometry_type_mask(specialize_types)
    total = time.perf_counter()
    start = total
    timings: dict[str, float] = {}

    kin = KinematicModel.from_urdf(urdf_path.read_text())
    timings["kinematics"] = time.perf_counter() - start

    start = time.perf_counter()
    source = yaml_path.read_text()
    config = read_config(source)
    spheres = config.resolve(kin)
    rules = config.resolve_rules(kin, spheres)
    bounds = control_joints(kin, config.control_joint_names)
    controls = [joint["index"] for joint in bounds]
    timings["spheres_and_controls"] = time.perf_counter() - start

    files: dict[str, str] = {}
    start = time.perf_counter()
    files["collision.cuh"] = generate_collision_kernel(kin, spheres, options, rules=rules)
    if target == "collision":
        files.update(collision_bindings(kin))
    timings["collision_codegen"] = time.perf_counter() - start

    start = time.perf_counter()
    if target == "rrt" and controls:
        files.update(
            generate_rrt_sources(
                kin, spheres, controls, options, rules=rules, specialize_types=specialize_types
            )
        )
    timings["rrt_codegen"] = time.perf_counter() - start

    if all_kernels:
        start = time.perf_counter()
        files["fk.cuh"] = generate_fk_kernel(kin, len(kin.poses) - 1, options)
        files["centers.cuh"] = generate_centers_kernel(kin, spheres, options)
        files["collision_function.cuh"] = generate_collision_function(
            kin, spheres, options, rules=rules
        )
        timings["auxiliary_codegen"] = time.perf_counter() - start

    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    for name, contents in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)

    model = ModelMetadata(
        input_joint_names=kin.joint_names,
        control_joints=bounds,
        sphere_count=len(spheres),
        scalar="float",
        math="f32-sfu",
        optimization=options.optimization,
        live_budget=options.live_budget,
        sphere_batch_size=options.sphere_batch_size,
        ground=options.ground,
        self_collision_pair_count=len(rules.self_pairs),
        external_sphere_count=sum(s.link_index not in rules.self_only_links for s in spheres),
    )
    (output / "model.json").write_text(json.dumps(model, indent=2, sort_keys=True, allow_nan=False))

    timings["write_outputs"] = time.perf_counter() - start
    timings["total"] = time.perf_counter() - total
    return Generation(model, timings)
