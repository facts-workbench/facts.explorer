import os
import numpy as np, xarray as xr, pytest
from pathlib import Path
from facts_explorer import loader
from facts_explorer.catalog import Series
from facts_explorer.loader import load_quantiles, series_years, DataError

def _write(path, samples, years=(2020, 2030), locs=(1, 2), units="mm"):
    arr = np.broadcast_to(np.asarray(samples, float)[:, None, None], (len(samples), len(years), len(locs))).copy()
    xr.Dataset({"sea_level_change": (("samples", "years", "locations"), arr.astype("float32"), {"units": units}),
                "lat": ("locations", np.zeros(len(locs))), "lon": ("locations", np.zeros(len(locs)))},
               coords={"samples": np.arange(len(samples)), "years": list(years), "locations": list(locs)}).to_netcdf(path)
    return path

def _s(*files):
    return Series("e", "wf", "AIS", "m", "local", tuple(files))

def test_percentiles_exact(tmp_path):
    q = load_quantiles(_s(_write(tmp_path / "a.nc", np.arange(101))))
    assert q.sel(years=2030, locations=1).values.tolist() == [5, 17, 50, 83, 95]

def test_sum_at_sample_level_not_sum_of_percentiles(tmp_path):
    a = _write(tmp_path / "a.nc", np.arange(101)); b = _write(tmp_path / "b.nc", np.arange(101)[::-1])
    q = load_quantiles(_s(a, b))
    assert q.sel(quantile=5, years=2020, locations=1).item() == pytest.approx(100.0)

def test_location_subset(tmp_path):
    q = load_quantiles(_s(_write(tmp_path / "a.nc", np.arange(101))), (2,))
    assert q.locations.values.tolist() == [2]

def test_location_subset_keeps_requested_order(tmp_path):
    q = load_quantiles(_s(_write(tmp_path / "a.nc", np.arange(101), locs=(1, 2, 3))), (3, 1))
    assert q.locations.values.tolist() == [3, 1]

def _write_offsets(path, locs, offsets):
    """Samples 0..100 plus a per-location offset, so each location has its own values."""
    arr = np.arange(101.0)[:, None, None] + np.asarray(offsets, float)[None, None, :]
    xr.Dataset({"sea_level_change": (("samples", "years", "locations"), np.repeat(arr, 2, axis=1), {"units": "mm"})},
               coords={"years": [2020, 2030], "locations": list(locs)}).to_netcdf(path)
    return path

def test_subset_values_follow_requested_ids(tmp_path):
    q = load_quantiles(_s(_write_offsets(tmp_path / "a.nc", (1, 2, 3), (0, 1000, 2000))), (3, 1))
    assert q.sel(quantile=50, years=2020).values.tolist() == [2050, 50]

def test_files_are_summed_by_location_id_not_position(tmp_path):
    a = _write_offsets(tmp_path / "a.nc", (1, 2), (0, 1000)); b = _write_offsets(tmp_path / "b.nc", (2, 1), (10, 20))
    q = load_quantiles(_s(a, b))
    assert q.sel(quantile=50, years=2020).values.tolist() == [50 + 50 + 20, 50 + 50 + 1000 + 10]

def test_requested_location_missing_raises_with_file_and_id(tmp_path):
    with pytest.raises(DataError, match="a.nc.*99"):
        load_quantiles(_s(_write(tmp_path / "a.nc", np.arange(101))), (1, 99))

def test_missing_variable_raises_with_file_name(tmp_path):
    p = tmp_path / "v.nc"
    xr.Dataset({"other": (("samples",), np.arange(3.0))}).to_netcdf(p)
    with pytest.raises(DataError, match="v.nc.*sea_level_change"):
        load_quantiles(_s(p))

def test_nan_location_gives_nan_not_zero(tmp_path):
    p = tmp_path / "n.nc"; _write(p, np.arange(101))
    ds = xr.load_dataset(p); ds["sea_level_change"][:, :, 1] = np.nan; p.unlink(); ds.to_netcdf(p)
    q = load_quantiles(_s(p))
    assert np.isnan(q.sel(locations=2).values).all() and not np.isnan(q.sel(locations=1).values).any()

def test_wrong_units_raises_with_file_name(tmp_path):
    with pytest.raises(DataError, match="m.nc.*mm"):
        load_quantiles(_s(_write(tmp_path / "m.nc", np.arange(101), units="m")))

def test_mismatched_shapes_raise_with_file_names(tmp_path):
    a = _write(tmp_path / "a.nc", np.arange(101)); b = _write(tmp_path / "b.nc", np.arange(50))
    with pytest.raises(DataError, match="a.nc.*b.nc"):
        load_quantiles(_s(a, b))

def test_series_years(tmp_path):
    assert series_years(_s(_write(tmp_path / "a.nc", np.arange(5)))) == [2020, 2030]


def _write_grid(path, years=(2020, 2030, 2040), locs=(1, 2)):
    """value = sample + 1000 * year index + 100000 * location index, so every cell of the output is distinct."""
    s, y, l = np.meshgrid(np.arange(101.0), np.arange(len(years)), np.arange(len(locs)), indexing="ij")
    xr.Dataset({"sea_level_change": (("samples", "years", "locations"), s + 1000 * y + 100000 * l, {"units": "mm"})},
               coords={"years": list(years), "locations": list(locs)}).to_netcdf(path)
    return path

def test_each_year_and_location_gets_its_own_values(tmp_path):
    q = load_quantiles(_s(_write_grid(tmp_path / "g.nc")))
    assert q.sel(quantile=50).values.tolist() == [[50, 100050], [1050, 101050], [2050, 102050]]
    assert q.sel(quantile=5).values.tolist() == [[5, 100005], [1005, 101005], [2005, 102005]]

def test_two_files_summed_per_year(tmp_path):
    a = _write_grid(tmp_path / "a.nc"); b = _write_grid(tmp_path / "b.nc")
    q = load_quantiles(_s(a, b))
    assert q.sel(quantile=50).values.tolist() == [[100, 200100], [2100, 202100], [4100, 204100]]

@pytest.mark.parametrize("content", [b"", b"this is not a netcdf file"])
def test_unreadable_file_raises_with_file_name(tmp_path, content):
    bad = tmp_path / "bad.nc"; bad.write_bytes(content)
    with pytest.raises(DataError, match="bad.nc.*cannot be read") as err:
        load_quantiles(_s(bad))
    assert err.value.__cause__ is not None
    with pytest.raises(DataError, match="bad.nc.*cannot be read"):
        series_years(_s(bad))

def test_unreadable_second_file_is_named(tmp_path):
    good = _write(tmp_path / "good.nc", np.arange(101)); bad = tmp_path / "bad.nc"; bad.write_bytes(b"")
    with pytest.raises(DataError, match="bad.nc.*cannot be read"):
        load_quantiles(_s(good, bad))

def test_wrong_dims_raises_with_file_name(tmp_path):
    p = tmp_path / "w.nc"
    xr.Dataset({"sea_level_change": (("samples", "years"), np.zeros((3, 2)))}).to_netcdf(p)
    with pytest.raises(DataError, match="w.nc.*dims"):
        load_quantiles(_s(p))

def test_different_years_raise_with_file_names(tmp_path):
    a = _write(tmp_path / "a.nc", np.arange(101)); b = _write(tmp_path / "b.nc", np.arange(101), years=(2020, 2040))
    with pytest.raises(DataError, match="a.nc.*b.nc.*different years"):
        load_quantiles(_s(a, b))

def test_result_is_read_only(tmp_path):
    q = load_quantiles(_s(_write(tmp_path / "a.nc", np.arange(101))))
    with pytest.raises(ValueError):
        q *= 2
    with pytest.raises(ValueError):
        q.values[0, 0, 0] = 0

def test_read_error_during_year_slice_names_the_file(tmp_path, monkeypatch):
    p = _write(tmp_path / "r.nc", np.arange(101))  # a real damaged file already fails on open, so simulate a disk error mid-read
    def boom(self, *args, **kwargs): raise OSError("disk went away")
    monkeypatch.setattr(xr.DataArray, "isel", boom)
    with pytest.raises(DataError, match="r.nc.*cannot be read.*disk went away"):
        load_quantiles(_s(p))

@pytest.mark.parametrize("name, ds", [
    ("dim_only.nc", xr.Dataset({"sea_level_change": (("samples", "years", "locations"), np.zeros((3, 2, 1)))})),
    ("no_years.nc", xr.Dataset({"other": (("samples",), np.arange(3.0))})),
])
def test_series_years_without_a_years_coordinate_raises_with_file_name(tmp_path, name, ds):
    """A years dimension with no coordinate would read as 0, 1, ...; a file without years at all would be a KeyError."""
    ds.to_netcdf(tmp_path / name)
    with pytest.raises(DataError, match=f"{name}.*years"):
        series_years(_s(tmp_path / name))


def test_load_quantiles_without_a_years_coordinate_raises_with_file_name(tmp_path):
    """A bare years dimension would read as 0, 1, ... in Lines and Map."""
    p = tmp_path / "bare.nc"
    xr.Dataset({"sea_level_change": (("samples", "years", "locations"), np.zeros((3, 2, 1)), {"units": "mm"})},
               coords={"locations": [1]}).to_netcdf(p)
    with pytest.raises(DataError, match="bare.nc.*no 'years' coordinate"):
        load_quantiles(_s(p))
    ok = _write(tmp_path / "ok.nc", np.arange(101))  # the same check on the second file of a series
    with pytest.raises(DataError, match="bare.nc.*no 'years' coordinate"):
        load_quantiles(_s(ok, p))


def _rewrite(path, writer):
    """Run `writer` (which rewrites `path`), then move the modification time on by a second: a coarse file system clock
    could otherwise give the new file the old time."""
    before = path.stat()
    writer()
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 10**9))


def test_a_file_rewritten_at_the_same_path_is_read_again(tmp_path):
    p = _write(tmp_path / "a.nc", np.arange(101))
    series = _s(p)
    assert load_quantiles(series).sel(quantile=50, years=2020, locations=1).item() == 50
    _rewrite(p, lambda: _write(p, np.arange(101) + 1000))
    fresh = load_quantiles(series)
    assert fresh.sel(quantile=50, years=2020, locations=1).item() == 1050
    with pytest.raises(ValueError):  # the fresh result is shared and read-only as well
        fresh.values[0, 0, 0] = 0


def test_a_rewrite_that_changes_the_years_gives_matching_years_and_percentiles(tmp_path):
    p = _write(tmp_path / "a.nc", np.arange(101))
    series = _s(p)
    assert series_years(series) == [2020, 2030] and load_quantiles(series).years.values.tolist() == [2020, 2030]
    _rewrite(p, lambda: _write(p, np.arange(101), years=(2020, 2030, 2040)))
    assert series_years(series) == [2020, 2030, 2040]
    assert load_quantiles(series).sel(years=2040, quantile=50, locations=1).item() == 50  # no KeyError


def test_an_unchanged_file_is_read_once_for_years_and_for_percentiles(tmp_path, monkeypatch):
    series = _s(_write(tmp_path / "a.nc", np.arange(101)))
    opened, real = [], loader._open
    monkeypatch.setattr(loader, "_open", lambda path: opened.append(path) or real(path))
    series_years(series); series_years(series)
    assert len(opened) == 1
    opened.clear()
    first = load_quantiles(series, (1,))
    assert load_quantiles(series, (1,)) is first and load_quantiles(series, location_ids=(1,)) is first and len(opened) == 1
    series_years(series).append(0)  # the cached years cannot be changed by a caller
    assert series_years(series) == [2020, 2030]


def test_a_missing_file_raises_with_its_name(tmp_path):
    for read in (load_quantiles, series_years):
        with pytest.raises(DataError, match="gone.nc.*cannot be read"):
            read(_s(tmp_path / "gone.nc"))
