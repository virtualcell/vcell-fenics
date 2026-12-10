"""SPIKE: E4 through the CLI (with the runner's remeshing), in a box long enough to travel in.

python runcli.py CASE H DT T_FINAL OUTDIR [--tension gamma]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from run import E4, install_tension  # noqa: E402

GEOMETRY = """geometry_description:
  name: disk_in_medium
  dim: 2
  extent: [12.0, 4.0, 1.0]
  origin: [-2.0, -2.0, 0.0]
  subvolumes:
    - { name: cell, type: analytic, expression: "geom.x[0]**2 + geom.x[1]**2 < 1.0" }
    - { name: ec, type: analytic, expression: "1.0" }
  surfaces:
    - { name: cell_ec_membrane, inside: cell, outside: ec }
"""


def main() -> None:
    case, h, dt, t_final, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5])
    if "--tension" in sys.argv:
        install_tension(float(sys.argv[sys.argv.index("--tension") + 1]))
    out.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in E4.read_text().splitlines() if line.strip()]
    record = next(r for r in records if r["case"] == case)
    (out / "math.json").write_text(json.dumps(record["fenics"]))
    (out / "geom.yaml").write_text(GEOMETRY)
    from vcell_fenics.cli import main as cli

    t0 = time.time()
    code = cli(
        [
            "--math", str(out / "math.json"), "--geometry", str(out / "geom.yaml"),
            "--h", h, "--dt", dt, "--t-final", t_final, "--output-dt", "0.25", "--out", str(out / "out"),
        ]
    )
    print(json.dumps({"case": case, "h": h, "dt": dt, "exit": code, "wall": time.time() - t0}), flush=True)


if __name__ == "__main__":
    main()
