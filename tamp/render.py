"""Replay a saved plan as an MP4 using an offscreen EGL context."""

import argparse
import math
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import cast

import imageio_ffmpeg  # type: ignore[import-untyped]
import moderngl as gl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tamp.geometry import models, unit
from tamp.motion import frames, motions
from tamp.panda import OUTPUT, Floats
from tamp.plan import Plan

SHADERS = Path(__file__).with_name("shaders")
MESHES = Path.home() / ".cache/skrobot/franka_description/meshes/visual"
SIZE = (1280, 720)
FPS = 30


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "plan", type=Path, nargs="?", default=Path(__file__).parent / "examples/single.npz"
    )
    parser.add_argument("--meshes", type=Path, default=MESHES, help="Franka visual DAE directory")
    parser.add_argument("--device", type=int, default=0, help="EGL device index")
    parser.add_argument("--fixed", action="store_true", help="Static camera without captions")
    args = parser.parse_args()
    if not (args.meshes / "link0.dae").is_file():
        parser.error(f"Missing Panda meshes in {args.meshes}. Pass --meshes PATH.")
    plan = Plan.load(args.plan)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    filename = OUTPUT / (args.plan.stem + ("-fixed" if args.fixed else "") + ".mp4")
    # ModernGL stubs type each individual EGL setting as a dictionary.
    context = gl.create_standalone_context(backend="egl", require=430, device_index=args.device)  # type: ignore[arg-type]
    try:
        draw = renderer(context, plan, args.meshes, args.fixed)
        with closing(
            imageio_ffmpeg.write_frames(
                str(filename),
                SIZE,
                fps=FPS,
                codec="libx264",
                macro_block_size=1,
                quality=9,
                output_params=["-movflags", "+faststart"],
            )
        ) as video:
            next(video)
            for i, world in enumerate(frames(plan, FPS)):
                video.send(draw(i / FPS, world).tobytes())
    finally:
        context.release()
    print(filename)


def renderer(
    context: gl.Context, plan: Plan, assets: Path, fixed: bool
) -> Callable[[float, Floats], Image.Image]:
    side = 6
    tileres = 768
    table = 12 + len(plan.start)
    ends = np.cumsum([m.seconds for m in motions(plan)])
    vs = (SHADERS / "world.vert").read_text().replace("TRANSFORMS", str(table + 1))
    fs = (SHADERS / "world.frag").read_text()
    screen = (SHADERS / "screen.vert").read_text()
    shade = (
        (SHADERS / "shade.frag")
        .read_text()
        .replace("SIDENUM", str(side))
        .replace("TABLE_IDX", str(table))
    )
    pg = context.program(vertex_shader=vs, fragment_shader=fs)
    shadow_pg = context.program(vertex_shader=vs, fragment_shader="#version 430\nvoid main(){}")
    shade_pg = context.program(vertex_shader=screen, fragment_shader=shade)
    data = context.buffer(models(plan, assets).tobytes())
    vao = context.vertex_array(pg, [(data, "3f 3f 3f 1f", "xyz", "normal", "albedo", "index_m")])
    vao_sh = context.vertex_array(shadow_pg, [(data, "3f 24x 1f", "xyz", "index_m")])
    screenvao = context.vertex_array(shade_pg, [])
    coords = context.texture(SIZE, 4, dtype="f4")
    normals = context.texture(SIZE, 4, dtype="f2")
    colors = context.texture(SIZE, 4)
    fb = context.framebuffer([coords, normals, colors], context.depth_renderbuffer(SIZE))
    atlas = context.depth_texture((tileres * side, tileres * side))
    atlas.compare_func = "<="
    shadows = context.framebuffer(depth_attachment=atlas)
    out = context.simple_framebuffer(SIZE, components=4)
    lv = lights(side)
    upload(shade_pg, "light", lv)
    for i, (tex, name) in enumerate(
        zip(
            (atlas, coords, normals, colors), ("shadow", "coords", "normals", "colors"), strict=True
        )
    ):
        tex.use(location=i)
        shade_pg[name] = i

    def frame(t: float, world: Floats) -> Image.Image:
        vp, eye = camera(t, plan, ends, fixed)
        context.enable(gl.DEPTH_TEST)
        shadows.use()
        shadows.clear()
        upload(shadow_pg, "world", world)
        for i, mat in enumerate(lv):
            context.viewport = (i % side * tileres, i // side * tileres, tileres, tileres)
            upload(shadow_pg, "vp", mat)
            vao_sh.render()
        fb.use()
        fb.clear()
        upload(pg, "vp", vp)
        upload(pg, "world", world)
        vao.render()
        out.use()
        context.disable(gl.DEPTH_TEST)
        shade_pg["eye"] = tuple(eye)
        step = int(np.searchsorted(ends[8::8], t))
        moves = len(plan.steps) // 2
        moving = plan.drawer is None and step < moves
        if moving:
            shade_pg["placement"] = tuple(plan.xy[plan.steps[2 * step + 1]])
        shade_pg["target"] = float(moving)
        screenvao.render(vertices=3)
        img = Image.frombytes("RGB", SIZE, out.read(components=3), "raw", "RGB", 0, -1)
        if not fixed and plan.drawer is None:
            annotate(img, step, moves)
        return img

    return frame


def annotate(image: Image.Image, step: int, moves: int) -> None:
    label = f"Move cylinder   {step + 1} / {moves}" if step < moves else "Lift target   +95 mm"
    pen = ImageDraw.Draw(image, "RGBA")
    pen.rounded_rectangle((940, 32, 1248, 122), 12, (14, 31, 46, 232))
    pen.text(
        (962, 48), "TENKAI    /    PANDA", font=ImageFont.load_default(size=16), fill="#bdccd5"
    )
    pen.text(
        (962, 76),
        label,
        font=ImageFont.load_default(size=25),
        fill="#ff863c" if step < moves else "#21d4bb",
    )


def upload(program: gl.Program, name: str, mats: Floats) -> None:
    cast(gl.Uniform, program[name]).write(np.asarray(mats.swapaxes(-1, -2), dtype="f4").tobytes())


def ease5(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 + s * (6 * s - 15))


def viewmat(center: Floats, direction: Floats, dist: float) -> Floats:
    d = unit(np.array(direction))
    right = unit(np.cross([0, 0, 1], d))
    aa = np.eye(4)
    aa[:3, :3] = np.stack([right, np.cross(d, right), d])
    aa[:3, 3] = -aa[:3, :3] @ center - [0, 0, dist]
    return aa


def camera(time: float, plan: Plan, ends: Floats, fixed: bool) -> tuple[Floats, Floats]:
    if plan.drawer is not None:
        center = np.array([0.50, 0, 0.32])
        yaw, el = np.deg2rad([-49, 35])
        width, dist = 2.32, 3.2
    elif fixed:
        center = np.array([0.333, 0.018, 0.297])
        yaw, el = np.deg2rad([22, 42])
        width, dist = 2.11, 3.18
    elif len(plan.start) == 5:
        zoom = ease5((time - 0.7) / 4.1)
        end = ease5((time - 8.3) / 4.9)
        center = (
            np.array([0.31, 0.02, 0.355])
            + np.array([0.066, 0.12, -0.039]) * zoom
            + np.array([0.060, -0.004, -0.004]) * end
        )
        yaw = np.deg2rad(26 - 6 * zoom - 6 * end)
        el = np.deg2rad(32 + 10 * zoom - 20 * end)
        width = 1.79 - 0.92 * zoom - 0.22 * end
        dist = 2.35 - zoom * 0.93 - 0.21 * end
    else:
        length = ends[-1]
        target = plan.start[-1]
        start = ends[-6]
        into = ease5((time - 1.1) / 5.3)
        turn = ease5((time - length * 0.31) / (length * 0.43))
        end = ease5((time - start + 1.30) / (ends[-2] - start + 1.0))
        center = (
            np.array([0.36, 0.01, 0.303]) + np.array([0.122, 0.0 - 0.022 * turn, -0.074]) * into
        )
        center = center * (1 - end) + np.array([target[0] - 0.076, target[1], 0.311]) * end
        yaw = np.deg2rad(21 + 11 * into - 20 * turn - 2 * end)
        el = np.deg2rad(43 + 11 * into - 11 * end)
        width = 2.24 + 0.08 * into - 1.55 * end
        dist = 2.94 - 0.08 * into - 1.42 * end
    d = np.array([np.sin(yaw) * np.cos(el), -np.cos(yaw) * np.cos(el), np.sin(el)])
    V = viewmat(center, d, dist)
    P = np.zeros((4, 4))
    P[0, 0] = 2 * dist / width
    P[1, 1] = P[0, 0] * 16.0 / 9
    P[2, :] = [0, 0, -1.004, -0.1002]
    P[3, 2] = -1
    return P @ V, center + d * dist


def lights(side: int) -> Floats:
    mats = []
    for i in range(side**2):
        # Two broad windows and the surrounding diffuse sky.
        ang = i * 2.39996323
        if i < side**2 // 2:
            r = math.sqrt((i + 0.5) / (side**2 // 2)) * 0.32
            d = unit(np.array([-0.32, -0.56, 1.0]) + r * np.array([np.cos(ang), np.sin(ang), 0]))
        else:
            z = (i - side**2 // 2 + 0.5) / (side**2 - side**2 // 2)
            d = np.array([np.sqrt(1 - z * z) * np.cos(ang), np.sqrt(1 - z * z) * np.sin(ang), z])
        mats.append(
            np.diag([1 / 0.96, 1 / 0.96, -1.0 / 1.8, 1.0])
            @ viewmat(np.array([0.29, 0, 0.32]), d, 0.0)
        )
    return np.array(mats)


if __name__ == "__main__":
    main()
