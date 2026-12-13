"""Visual meshes for the Panda, cylinders and work surfaces."""

from pathlib import Path

import collada  # type: ignore[import-untyped]
import numpy as np
import numpy.typing as npt

from tamp import scenes
from tamp.panda import HEIGHT, RADIUS, Floats
from tamp.plan import Plan
from tenkai import sdf


def models(plan: Plan, assets: Path) -> npt.NDArray[np.float32]:
    data: list[npt.NDArray[np.float32]] = []
    tray = 11 + len(plan.start)
    table = tray + 1

    def mesh(coords: Floats, norms: Floats, color: str, obj: int) -> None:
        pts = coords.reshape(-1, 3)
        n = norms.reshape(-1, 3)
        rgb = np.frombuffer(bytes.fromhex(color), np.uint8).astype(float) / 255
        data.append(np.column_stack([pts, n, np.tile(np.r_[rgb, obj], (len(pts), 1))]).astype("f4"))

    for i, link in enumerate([f"link{k}" for k in range(8)] + ["hand", "finger", "finger"]):
        dae = collada.Collada(str(assets / (link + ".dae")))
        for geom in dae.scene.objects("geometry"):
            for pr in geom.primitives():
                if not hasattr(pr, "vertex_index") or pr.vertex_index.shape[1] != 3:
                    if not hasattr(pr, "triangleset"):
                        continue
                    pr = pr.triangleset()
                c = pr.material.effect.diffuse[:3]
                mat = (
                    "ebf0f4"
                    if c[0] > 0.96
                    else "bcc9d1"
                    if c[0] > 0.85
                    else "202a37"
                    if max(c) < 0.35
                    else "1788b4"
                )
                mesh(pr.vertex[pr.vertex_index], pr.normal[pr.normal_index], mat, i)

    def surface(x: Floats, n: Floats, c: str, idx: int) -> None:
        f = np.arange(x.shape[0] * x.shape[1]).reshape(x.shape[:2])
        tri = np.stack(
            [f[:-1, :-1], f[1:, :-1], f[1:, 1:], f[1:, 1:], f[:-1, 1:], f[:-1, :-1]], axis=-1
        )
        mesh(x.reshape(-1, 3)[tri], n.reshape(-1, 3)[tri], c, idx)

    def cylinder(
        radius: float,
        height: float,
        c: str,
        obj: int,
        center: sdf.Vector3 = (0, 0, 0),
        bevel: float = 0.0016,
    ) -> None:
        ang = np.linspace(0, 2 * np.pi, 121)
        xy = np.column_stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)])
        z = np.array([0, 0, 1])
        rings = [(0.0, -height / 2, 0.0, -1.0)]
        for sign in [-1.0, 1.0]:
            for w in np.linspace(min(0, sign * np.pi / 2), max(0, sign * np.pi / 2), 7):
                rings.append(
                    (
                        radius - bevel + bevel * np.cos(w),
                        sign * (height / 2 - bevel) + bevel * np.sin(w),
                        np.cos(w),
                        np.sin(w),
                    )
                )
        rings.append((0.0, height / 2, 0.0, 1.0))
        x = np.stack([xy * r + z * h + center for r, h, a, b in rings])
        nr = np.stack([xy * a + z * b for r, h, a, b in rings])
        surface(x, nr, c, obj)

    def box(o: sdf.Vector3, sz: sdf.Vector3, c: str, bv: float, obj: int = table) -> None:
        half = np.asarray(sz) / 2
        core = half - bv
        for i in range(3):
            for s in (1, -1):

                def span(j: int) -> Floats:
                    return np.concatenate(
                        [np.linspace(-half[j], -core[j], 8), np.linspace(core[j], half[j], 8)]
                    )

                a, b = (i + 1) % 3, (i + 2) % 3
                x, y = np.meshgrid(span(a), span(b))
                pts = np.zeros((*x.shape, 3))
                pts[:, :, i] = half[i] * s
                pts[:, :, a] = x
                pts[:, :, b] = y
                cp = pts.clip(-core, core)
                n = unit(pts - cp)
                surface(o + cp + bv * n, n, c, obj)

    for i in range(len(plan.start)):
        color = "00bea4" if i == len(plan.start) - 1 else "ff7c2c" if i in plan.steps else "96a5bc"
        cylinder(RADIUS, HEIGHT, color, i + 11, bevel=0.0015)
    if plan.drawer is not None:
        for center, size in scenes.cabinet():
            box(center, size, "967554", 0.004)
        for center, size in scenes.drawer(0.0):
            box(center, size, "dbad7b", 0.003, tray)
    else:
        box((0.54, 0, 0.175), (0.76, 1, 0.05), "3b5167", 0.005)
        box((0.54, 0, 0.149), (0.74, 0.98, 0.008), "233347", 0.003)
        for x in [0.207, 0.873]:
            for y in [-0.453, 0.453]:
                cylinder(0.024, 0.15, "566376", table, (x, y, 0.075))
                cylinder(0.027, 0.016, "202733", table, (x, y, 0.008))
    box((0.0, 0.0, -0.04), (36, 36, 0.08), "d2dce4", 0.002)
    return np.concatenate(data)


def unit(v: Floats) -> Floats:
    return np.asarray(v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1.0e-10))
