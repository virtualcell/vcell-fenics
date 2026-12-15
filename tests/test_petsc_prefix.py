"""Every solver's PETSc options prefix is unique for the life of the process (`linear_solvers.unique_prefix`).

The prefixes were once built from Python's `id()` of an object, which CPython reuses once the object is collected,
so a solver built later could share a dead one's prefix in PETSc's process-global options database (2026-12-14).
"""

from __future__ import annotations

import gc
import re
from pathlib import Path

from vcell_fenics.backend.linear_solvers import unique_prefix


def test_a_prefix_is_never_repeated_even_after_collection() -> None:
    seen = set()
    for _ in range(1000):
        holder = object()
        seen.add(unique_prefix("probe"))
        del holder
        gc.collect()
    assert len(seen) == 1000


def test_a_prefix_is_a_valid_petsc_prefix() -> None:
    prefix = unique_prefix("partition_motion")
    assert re.fullmatch(r"vcellfenics_partition_motion_\d+_", prefix)


def test_no_solver_prefix_is_built_from_an_object_id() -> None:
    source = Path(__file__).resolve().parents[1] / "src" / "vcell_fenics"
    offenders = [
        f"{path.relative_to(source)}:{number}"
        for path in source.rglob("*.py")
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if "options_prefix" in line and "id(" in line
    ]
    assert not offenders, offenders
