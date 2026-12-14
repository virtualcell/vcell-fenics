"""The runner's strides: the fewest equal strides no longer than ``dt`` on every output interval (ADR 030)."""

from __future__ import annotations

from itertools import pairwise

import pytest

from vcell_fenics.runner import RunOptions, _stride_ends


def _options(dt: float, output_times: tuple[float, ...]) -> RunOptions:
    return RunOptions(
        h=0.1,
        dt=dt,
        t_final=output_times[-1],
        output_times=output_times,
        fe_degree=1,
        time_integration="method_of_lines",
    )


@pytest.mark.parametrize(
    ("dt", "interval", "count"),
    [
        (0.1, 0.25, 3),  # a `round` once gave 2 strides of 0.125, longer than dt
        (0.17, 0.25, 2),  # a `round` once gave 1 stride of 0.25
        (0.05, 0.25, 5),  # dt divides the interval: no extra stride from round-off
        (0.01, 0.1, 10),
        (0.3, 0.25, 1),  # dt longer than the interval: one stride
    ],
)
def test_no_stride_is_longer_than_dt(dt: float, interval: float, count: int) -> None:
    times = tuple(interval * k for k in range(5))
    ends = _stride_ends(_options(dt, times))
    lengths = [b - a for a, b in pairwise([0.0, *ends])]
    assert len(ends) == 4 * count
    assert max(lengths) <= dt * (1 + 1e-12) or count == 1
    for t_out in times[1:]:  # every output time is a stride end, exactly
        assert t_out in ends
