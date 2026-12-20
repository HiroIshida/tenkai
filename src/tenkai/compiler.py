"""Compile a robot model into CUDA source files."""

import json
import time
from collections.abc import Set
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, TypedDict

from tenkai.build import Compilation, CompileOptions, compile_library
from tenkai.codegen.collision import (
    collision_bindings,
    generate_collision_function,
    generate_collision_kernel,
)
from tenkai.codegen.emitter import Options, generate_centers_kernel, generate_fk_kernel
from tenkai.codegen.rrt import generate_rrt_sources
from tenkai.dag import Optimization
from tenkai.modeling import KinematicModel, read_config
from tenkai.modeling.collision import CollisionConfig
from tenkai.modeling.resolved import ControlJoint as ControlJoint
from tenkai.modeling.resolved import ResolvedModel
from tenkai.modeling.resolved import control_joints as control_joints
from tenkai.sdf import SpecializationType, geometry_type_mask

type Target = Literal["collision", "rrt"]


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
    kin, config, parsed = read_inputs(urdf_path, yaml_path)
    model = ResolvedModel.from_config(kin, config)
    spheres, rules = model.spheres, model.rules
    timings = {
        "kinematics": parsed - total,
        "spheres_and_controls": time.perf_counter() - parsed,
    }

    files: dict[str, str] = {}
    start = time.perf_counter()
    files["collision.cuh"] = generate_collision_kernel(kin, spheres, options, rules=rules)
    if target == "collision":
        files.update(collision_bindings(kin))
    timings["collision_codegen"] = time.perf_counter() - start

    start = time.perf_counter()
    if target == "rrt" and model.controls:
        files.update(
            generate_rrt_sources(
                kin,
                spheres,
                model.control_indices,
                options,
                rules=rules,
                specialize_types=specialize_types,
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
    metadata = ModelMetadata(
        input_joint_names=kin.joint_names,
        control_joints=model.controls,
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
    files["model.json"] = json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False)
    write_sources(output, files)

    timings["write_outputs"] = time.perf_counter() - start
    timings["total"] = time.perf_counter() - total
    return Generation(metadata, timings)


def read_inputs(urdf: Path, yaml: Path) -> tuple[KinematicModel, CollisionConfig, float]:
    """Return both inputs and the timestamp separating their parsing times."""
    kin = KinematicModel.from_urdf(urdf.read_text())
    parsed = time.perf_counter()
    return kin, read_config(yaml.read_text()), parsed


def write_sources(output: Path, files: dict[str, str]) -> None:
    for name, contents in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
