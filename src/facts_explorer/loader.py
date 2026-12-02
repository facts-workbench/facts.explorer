"""Turns a catalog Series into percentiles. Every view calls load_quantiles, so the numbers come from one place."""
from contextlib import ExitStack
from functools import lru_cache

import numpy as np
import xarray as xr

from .catalog import Series

QUANTILES = (5, 17, 50, 83, 95)
UNIT_FACTOR = {"mm": 1.0, "cm": 0.1, "m": 0.001}  # multiply stored mm by this; the loader itself returns mm
VARIABLE = "sea_level_change"
DIMS = ("samples", "years", "locations")


_UNREADABLE = (OSError, ValueError, RuntimeError)  # what xarray/netCDF4 raise for empty, garbage or damaged files


class DataError(Exception):
    """A file does not look like FACTS output, or the files of one series do not fit together."""


def _open(path) -> xr.Dataset:
    try:
        return xr.open_dataset(path)
    except _UNREADABLE as err:
        raise DataError(f"{path.name}: cannot be read ({err})") from err


def _read_year(path, ds, i, read, back) -> np.ndarray:
    """Samples x locations of year slice i, in the requested location order, as float64."""
    try:
        part = ds[VARIABLE].isel(years=i, locations=read).transpose("samples", "locations").values
    except _UNREADABLE as err:
        raise DataError(f"{path.name}: cannot be read ({err})") from err
    return part[:, back].astype(np.float64)


def _stamp(series: Series) -> tuple[tuple[int, int], ...]:
    """(modification time, size) of each file. It is part of the cache keys, so a file rewritten in place is read again."""
    stamp = []
    for path in series.files:
        try:
            info = path.stat()
        except OSError as err:
            raise DataError(f"{path.name}: cannot be read ({err})") from err
        stamp.append((info.st_mtime_ns, info.st_size))
    return tuple(stamp)


def _need_years(path, ds) -> None:
    if "years" not in ds.variables:  # a bare dimension would read as 0, 1, ...
        raise DataError(f"{path.name}: no 'years' coordinate")


def series_years(series: Series) -> list[int]:
    """The years of the series' first file, cached like load_quantiles: they always belong to the file as it is now."""
    return list(_years(series, _stamp(series)))


@lru_cache(maxsize=1024)  # a run holds hundreds of series, and the Lines slider reads the years of all of them
def _years(series: Series, stamp) -> tuple[int, ...]:  # `stamp` only keys the cache
    path = series.files[0]
    with _open(path) as ds:
        _need_years(path, ds)
        return tuple(int(y) for y in ds["years"].values)


def _check(files, dss) -> None:
    for path, ds in zip(files, dss):
        if VARIABLE not in ds.data_vars:
            raise DataError(f"{path.name}: no variable {VARIABLE!r}")
        da = ds[VARIABLE]
        if set(da.dims) != set(DIMS):
            raise DataError(f"{path.name}: {VARIABLE} has dims {da.dims}, expected {DIMS}")
        _need_years(path, ds)
        units = da.attrs.get("units")
        if units is not None and units != "mm":
            raise DataError(f"{path.name}: units are {units!r}, expected 'mm'")
    first = dss[0]
    for path, ds in zip(files[1:], dss[1:]):
        for dim in DIMS:
            if ds.sizes[dim] != first.sizes[dim]:
                raise DataError(f"{files[0].name} and {path.name} differ in {dim}: {first.sizes[dim]} vs {ds.sizes[dim]}")
        if not np.array_equal(ds["years"].values, first["years"].values):
            raise DataError(f"{files[0].name} and {path.name} cover different years")


def _positions(path, ds, ids) -> np.ndarray:
    """Index of each requested location id inside this file, so files are summed by id, not by position."""
    where = {int(v): i for i, v in enumerate(ds["locations"].values)}
    try:
        return np.array([where[i] for i in ids], dtype=int)
    except KeyError as missing:
        raise DataError(f"{path.name}: location {missing.args[0]} is not in the file") from None


def load_quantiles(series: Series, location_ids: tuple[int, ...] | None = None) -> xr.DataArray:
    """Percentiles (QUANTILES) of the series, in mm, dims (quantile, years, locations).

    Files are summed sample by sample before the percentiles are taken. `location_ids=None` means every
    location, in the first file's order; otherwise the ids come back in the order given and an id missing
    from any file raises DataError. NaN stays NaN. One year slice per file is in memory at a time.

    Results are cached in memory, by series, locations and the modification time and size of each file: a file
    rewritten in place is read again. The returned array is shared and read-only, so never modify it in place
    (unit conversion must build a new array). A file that cannot be read raises DataError naming it.
    """
    return _load(series, location_ids, _stamp(series))


@lru_cache(maxsize=64)
def _load(series: Series, location_ids: tuple[int, ...] | None, stamp) -> xr.DataArray:  # `stamp` only keys the cache
    with ExitStack() as stack:
        dss = [stack.enter_context(_open(p)) for p in series.files]
        _check(series.files, dss)
        ids = tuple(int(v) for v in dss[0]["locations"].values) if location_ids is None else tuple(location_ids)
        years = [int(y) for y in dss[0]["years"].values]
        reads = []  # per file: (locations to read, how to put them in requested order)
        for path, ds in zip(series.files, dss):
            read, back = np.unique(_positions(path, ds, ids), return_inverse=True)  # netCDF wants sorted, unique
            reads.append((slice(None) if len(read) == ds.sizes["locations"] else read, back))
        out = np.empty((len(QUANTILES), len(years), len(ids)))
        for i in range(len(years)):
            total = 0.0
            for path, ds, (read, back) in zip(series.files, dss, reads):
                total = total + _read_year(path, ds, i, read, back)
            out[:, i, :] = np.percentile(total, QUANTILES, axis=0)
    out.flags.writeable = False  # cached and shared: an in-place edit must raise, not corrupt every later view
    return xr.DataArray(out, dims=("quantile", "years", "locations"), attrs={"units": "mm"},
                        coords={"quantile": list(QUANTILES), "years": years, "locations": list(ids)})
