"""Turn a VCell document's analytic geometry into a segmented image of the same shapes (ADR 025's tests).

`rasterize` swaps every ``Type="Analytical"`` ``<SubVolume>`` of a SimulationTask or a ``.vcml`` for an image
subvolume, the image labelling each pixel by a caller's function of the pixel's position: the "rasterized twin" of
an analytic geometry, or a deliberately misshapen cell (a pocket, two pieces, a cut by the image edge).

VCell's image lattice is vertex-centred (`backend/labels.py`): pixel ``i`` of ``n`` sits at
``origin + i·extent / (n − 1)``, the first and last on the box's sides, so the pixel spacing is
``extent / (n − 1)``. Sampling at cell centres instead would stretch the image by about ``1/n``."""

from __future__ import annotations

import re
import zlib
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vcell_fenics.formalism.geometry_schema import (
    GeometryDescription,
    GeometryImage,
    PixelClass,
    SubVolume,
    SurfaceClass,
)

Labeller = Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.integer[Any]]]
Region = Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.bool_]]

_SUBVOLUME = re.compile(
    r'(?P<indent>[ \t]*)<SubVolume Name="(?P<name>[^"]+)" Handle="(?P<handle>\d+)" Type="Analytical"[^>]*>\s*'
    r"<AnalyticExpression>.*?</AnalyticExpression>\s*</SubVolume>\n?",
    re.DOTALL,
)
_EXTENT = re.compile(r'<Extent X="([^"]+)" Y="([^"]+)"')
_ORIGIN = re.compile(r'<Origin X="([^"]+)" Y="([^"]+)"')


Labeller3D = Callable[[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]], NDArray[np.integer[Any]]]
_EXTENT_Z = re.compile(r'<Extent X="[^"]+" Y="[^"]+" Z="([^"]+)"')
_ORIGIN_Z = re.compile(r'<Origin X="[^"]+" Y="[^"]+" Z="([^"]+)"')


def rasterize(
    text: str, labels: Labeller, n: int, pixel_value: dict[str, int], *, labels_3d: Labeller3D | None = None
) -> str:
    """``text`` with its analytic subvolumes replaced by an ``n × n`` image: ``labels(x, y)`` gives each pixel's
    value at its lattice point, and ``pixel_value`` maps each subvolume's name to its value. A 3D geometry gets an
    ``n × n × n`` stack, labelled by ``labels_3d(x, y, z)`` when given, else by ``labels(x, y)`` on every slice."""

    extent = _EXTENT.search(text)
    origin = _ORIGIN.search(text)
    assert extent is not None and origin is not None
    lx, ly = float(extent.group(1)), float(extent.group(2))
    ox, oy = float(origin.group(1)), float(origin.group(2))
    xc, yc = np.linspace(ox, ox + lx, n), np.linspace(oy, oy + ly, n)
    nz = 1
    if 'Dimension="3"' in text:
        nz = n
    if nz > 1 and labels_3d is not None:
        extent_z, origin_z = _EXTENT_Z.search(text), _ORIGIN_Z.search(text)
        assert extent_z is not None and origin_z is not None
        lz, oz = float(extent_z.group(1)), float(origin_z.group(1))
        zc = np.linspace(oz, oz + lz, n)
        zz3, yy3, xx3 = np.meshgrid(zc, yc, xc, indexing="ij")  # (nz, ny, nx): x fastest, as VCell stores it
        values = np.asarray(labels_3d(xx3, yy3, zz3), dtype=np.uint8)
    else:
        yy, xx = np.meshgrid(yc, xc, indexing="ij")  # (ny, nx): x fastest, as VCell stores it
        values = np.broadcast_to(np.asarray(labels(xx, yy), dtype=np.uint8), (nz, n, n))
    data = zlib.compress(np.ascontiguousarray(values).tobytes())
    matches = list(_SUBVOLUME.finditer(text))
    assert matches, "no analytic subvolumes to rasterize"
    indent = matches[0].group("indent")
    classes = "".join(f'<PixelClass Name="{name}" ImagePixelValue="{v}" />' for name, v in pixel_value.items())
    image = (
        f'{indent}<Image Name="seg"><ImageData X="{n}" Y="{n}" Z="{nz}" CompressedSize="{len(data)}">'
        f"{data.hex().upper()}</ImageData>{classes}</Image>\n"
    )
    subvolumes = "".join(
        f'{indent}<SubVolume Name="{m.group("name")}" Handle="{m.group("handle")}" Type="Image" '
        f'ImagePixelValue="{pixel_value[m.group("name")]}" />\n'
        for m in matches
    )
    start, end = matches[0].start(), matches[-1].end()
    between = text[start:end]
    for m in matches:
        between = between.replace(m.group(0), "", 1)
    return text[:start] + image + subvolumes + between + text[end:]


def disk(cx: float, cy: float, r: float) -> Region:
    return lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 < r * r


def labelled(region: Region, inside: int, outside: int) -> Labeller:
    """The labels of a two-subvolume image: ``inside`` where ``region`` holds, ``outside`` elsewhere."""

    return lambda x, y: np.where(region(x, y), inside, outside)


def image_description(
    name: str,
    extent: tuple[float, float],
    origin: tuple[float, float],
    labels: Labeller,
    n: int,
    subvolumes: tuple[str, ...],
    surfaces: tuple[SurfaceClass, ...],
) -> GeometryDescription:
    """A native 2D image geometry: an ``n × n`` image over the box, ``labels(x, y)`` at each lattice point giving
    ``k + 1`` for ``subvolumes[k]``."""

    lx, ly = extent
    ox, oy = origin
    xc, yc = np.linspace(ox, ox + lx, n), np.linspace(oy, oy + ly, n)
    yy, xx = np.meshgrid(yc, xc, indexing="ij")
    values = np.asarray(labels(xx, yy), dtype=np.uint8)
    return GeometryDescription(
        name=name,
        dim=2,
        extent=(lx, ly, 1.0),
        origin=(ox, oy, 0.0),
        subvolumes=tuple(SubVolume(s, "image", pixel_value=k + 1) for k, s in enumerate(subvolumes)),
        surfaces=surfaces,
        image=GeometryImage.from_voxels("seg", values, tuple(PixelClass(s, k + 1) for k, s in enumerate(subvolumes))),
    )
