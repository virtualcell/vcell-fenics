"""SPIKE: a prescribed outward normal front on a toothed (star) cell — the kind of front that folds at concave corners
(ADR 016 decision 6; the moving_bleb spike). python star.py H DT T_FINAL OUT.json [--entropy]

A species diffuses in the cell and in the medium (so the run takes the moving partition); the membrane moves at
speed 0.5 along its outward normal. Records the largest turning angle, the stop and its time.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from dolfinx import fem

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from run import CFL, install_tension, shape  # noqa: E402

from vcell_fenics.backend.multi_compartment import integrate_multi_compartment, realize_multi_compartment  # noqa: E402
from vcell_fenics.core.surface_remap_mesh import ordered_membrane_loop  # noqa: E402
from vcell_fenics.formalism import load_dict  # noqa: E402
from vcell_fenics.formalism.geometry_schema import GeometryDescription, SubVolume, SurfaceClass  # noqa: E402


def main() -> None:
    h, dt, t_final, out = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    entropy = "--entropy" in sys.argv
    install_tension(0.0, entropy=entropy, akima_slide="--akima-slide" in sys.argv)
    geometry_d = GeometryDescription(
        name="star",
        dim=2,
        extent=(4.0, 4.0, 1.0),
        origin=(-2.0, -2.0, 0.0),
        subvolumes=(
            SubVolume(
                name="cell",
                type="analytic",
                expression="(geom.x[0]**2 + geom.x[1]**2)**0.5 < 0.8 + 0.15 * cos(7 * atan2(geom.x[1], geom.x[0]))",
            ),
            SubVolume(name="ec", type="analytic", expression="1.0"),
        ),
        surfaces=(SurfaceClass(name="pm", inside="cell", outside="ec"),),
    )
    raw = {
        "math_description": {
            "geometry": "star",
            "subdomains": [
                {"name": "ec", "kind": "volume"},
                {"name": "cell", "kind": "volume"},
                {"name": "pm", "kind": "surface", "motion": {"kind": "prescribed", "velocity": "0.5 * geom.normal"}},
            ],
            "variables": [{"name": "a", "subdomain": "cell"}, {"name": "b", "subdomain": "ec"}],
            "equations": [
                {
                    "template": "bulk_radv_diff", "variable": "a", "subdomain": "cell",
                    "temporality": "time_dependent", "terms": {"diffusion": "1"}, "initial_condition": "1",
                },
                {
                    "template": "bulk_radv_diff", "variable": "b", "subdomain": "ec",
                    "temporality": "time_dependent", "terms": {"diffusion": "1"}, "initial_condition": "1",
                },
            ],
            "boundary_conditions": [],
        }
    }
    geometry = realize_multi_compartment(geometry_d, h=h)
    V = fem.functionspace(geometry.membranes["pm"].mesh, ("Lagrange", 1))
    n = round(t_final / dt)
    ends = [t_final * k / n for k in range(1, n + 1)]
    rows: list[dict[str, float]] = []
    t0 = time.time()

    def on_output(t: float, fields: dict[str, fem.Function]) -> None:
        pts, _ = ordered_membrane_loop(V)
        row = {"t": t, "area": geometry.sizes["cell"]} | shape(pts)
        row["cfl"] = max(CFL[-2:]) if CFL else 0.0
        rows.append(row)

    outcome, detail = "completed", ""
    try:
        integrate_multi_compartment(
            load_dict(raw), geometry, t_final=t_final, stride_ends=ends, output_times=[0.0, *ends],
            on_output=on_output, motion_membrane="pm",
        )
    except Exception as error:
        outcome, detail = type(error).__name__, str(error)[:300]
    result = {"h": h, "dt": dt, "entropy": entropy, "outcome": outcome, "detail": detail,
              "t_last": rows[-1]["t"] if rows else 0.0, "wall": time.time() - t0, "rows": rows}
    Path(out).write_text(json.dumps(result))
    print(json.dumps({k: result[k] for k in ("h", "dt", "entropy", "outcome", "t_last", "wall")}), flush=True)
    print(detail)


if __name__ == "__main__":
    main()
