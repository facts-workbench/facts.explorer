import json
import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import vl_convert
import xarray as xr
from streamlit.testing.v1 import AppTest

from facts_explorer import ui
from facts_explorer.charts import MAP_HEIGHT, MAP_WIDTH, map_chart, mercator_view
from facts_explorer.colors import continuous_range
from facts_explorer.export import pdf_bytes
from facts_explorer.frames import color_domain, map_export, map_extent, map_frame
from facts_explorer.loader import load_quantiles
from facts_explorer.readers import read_run
from tests.synthetic import make_run
from tests.test_bars import _drop_last_station

APP = str(Path(__file__).parents[1] / "src" / "facts_explorer" / "app.py")
COLUMNS = ["location_id", "name", "lat", "lon", "year", "value", "p17", "p83", "units"]
EXPORT_COLUMNS = ["experiment", "workflow", "component", "location_id", "name", "lat", "lon", "year", "value", "p17", "p83",
                  "quantile", "units"]


def test_map_frame_all_years_one_quantile(tmp_path):
    f, _ = map_frame(read_run(make_run(tmp_path)), "ssp585", "wf4", "total", 50, "mm")
    assert sorted(f.year.unique())[0] == 2020 and f.year.max() == 2150 and f.location_id.nunique() == 4


def test_map_frame_drops_nan_and_reports_it(tmp_path):
    f, msgs = map_frame(read_run(make_run(tmp_path, nan_station=True)), "ssp585", "wf4", "total", 50, "mm")
    assert 9004 not in set(f.location_id) and "9004" in msgs[0]


def test_color_domain_fixed_over_years_and_sign():
    f = pd.DataFrame({"year": [2030, 2100], "value": [5.0, 300.0]})
    assert color_domain(f) == (0.0, 300.0, "seq")
    g = pd.DataFrame({"year": [2030, 2100], "value": [-50.0, 20.0]})
    assert color_domain(g) == (-50.0, 50.0, "div")


def test_extent_padding():
    f = pd.DataFrame({"lon": [70.0, 80.0], "lat": [10.0, 20.0]})
    assert map_extent(f) == (68.0, 8.0, 82.0, 22.0)


def test_map_chart_offline_and_pdf_with_many_points():
    n = 9000
    f = pd.DataFrame({"location_id": range(n), "name": "x", "lat": np.linspace(-60, 60, n), "lon": np.linspace(-170, 170, n),
                      "year": 2100, "value": np.linspace(0, 1, n), "p17": 0.0, "p83": 1.0, "units": "mm"})
    ch = map_chart(f, (0.0, 1.0, "seq"), map_extent(f))
    spec = json.dumps(ch.to_dict())
    assert '"url"' not in spec and pdf_bytes(ch)[:4] == b"%PDF"


# ---- the frame ----

def test_map_extent_has_two_degrees_at_least_and_stays_on_the_globe():
    one = pd.DataFrame({"lon": [75.0], "lat": [10.0]})
    assert map_extent(one) == (73.0, 8.0, 77.0, 12.0)
    wide = pd.DataFrame({"lon": [-170.0, 170.0], "lat": [-89.0, 88.0]})
    assert map_extent(wide) == (-180.0, -90.0, 180.0, 90.0)
    big = pd.DataFrame({"lon": [0.0, 100.0], "lat": [0.0, 50.0]})
    assert map_extent(big) == (-10.0, -5.0, 110.0, 55.0)  # 10 % of the span, where that is over two degrees


def test_map_extent_reads_longitudes_from_0_to_360_like_the_same_places_from_minus_180_to_180():
    east = pd.DataFrame({"lon": [235.0, 240.0, 245.0], "lat": [33.0, 40.0, 45.0]})  # a US west coast, in 0..360
    west = east.assign(lon=east["lon"] - 360)
    assert map_extent(east) == pytest.approx(map_extent(west)) and map_extent(west)[0] < map_extent(west)[2]
    assert mercator_view(map_extent(east), MAP_WIDTH, MAP_HEIGHT)["scale"] > 0
    grid = pd.DataFrame({"lon": np.arange(0.0, 360.0, 10.0), "lat": 0.0})  # a global grid keeps all its dots in view
    assert map_extent(grid)[0] == -180.0 and map_extent(grid)[2] == 180.0
    assert east["lon"].tolist() == [235.0, 240.0, 245.0]  # the frame itself is left alone: tooltip and Excel keep the file's


def test_dots_at_longitudes_from_0_to_360_are_drawn_where_the_same_places_at_minus_180_to_180_are():
    dots = []
    for lons in ([235.0, 240.0, 245.0], [-125.0, -120.0, -115.0]):
        f = pd.DataFrame({"location_id": [1, 2, 3], "name": list("abc"), "lat": [33.0, 40.0, 45.0], "lon": lons, "year": 2100,
                          "value": [1.0, 2.0, 3.0], "p17": 0.0, "p83": 1.0, "units": "mm"})
        svg = vl_convert.vegalite_to_svg(map_chart(f, (0.0, 3.0, "seq"), map_extent(f)).to_json())
        dots.append([float(v) for xy in re.findall(
            r'aria-roledescription="circle" transform="translate\(([\d.]+),([\d.]+)\)', svg) for v in xy])  # x, y of each dot
    assert len(dots[0]) == 6 and dots[0] == pytest.approx(dots[1])
    assert all(0 < x < MAP_WIDTH and 0 < y < MAP_HEIGHT for x, y in zip(dots[0][::2], dots[0][1::2]))


def test_map_frame_columns_values_and_units(tmp_path):
    cat = read_run(make_run(tmp_path))
    args = (cat, "ssp585", "wf4", "AIS")
    f, msgs = map_frame(*args, 83, "mm")
    assert list(f.columns) == COLUMNS and not msgs and set(f.units) == {"mm"} and len(f) == 4 * 14
    row = f[(f.location_id == 9002) & (f.year == 2050)].iloc[0]
    expected = load_quantiles(cat.find("ssp585", "wf4", "AIS", "local"), (9002,)).sel(years=2050).isel(locations=0).values
    assert [row["name"], row.lat, row.lon] == ["Station_B", 15.0, 75.0]
    assert [row.p17, row.value, row.p83] == pytest.approx([expected[1], expected[3], expected[3]])
    cm, m = (map_frame(*args, 83, u)[0] for u in ("cm", "m"))
    assert cm.value.iloc[0] == pytest.approx(f.value.iloc[0] / 10) and m.p83.iloc[0] == pytest.approx(f.p83.iloc[0] / 1000)
    assert set(m.units) == {"m"}
    lo, hi = (map_frame(*args, q, "mm")[0] for q in (5, 95))
    later = f.year > 2020  # every sample is 0 in 2020
    assert (lo.value[later] < hi.value[later]).all() and (lo.value <= hi.value).all()


def test_map_export_spells_out_the_selection_in_every_row(tmp_path):
    f, _ = map_frame(read_run(make_run(tmp_path)), "ssp585", "wf4", "AIS", 83, "mm")
    sheet = map_export(f, "ssp585", "wf4", "AIS", 83)
    assert list(sheet.columns) == EXPORT_COLUMNS and len(sheet) == len(f)
    assert [set(sheet[col]) for col in ("experiment", "workflow", "component", "quantile", "units")] == [
        {"ssp585"}, {"wf4"}, {"AIS"}, {83}, {"mm"}]
    assert sheet[COLUMNS[:-1]].equals(f[COLUMNS[:-1]])  # the numbers are the frame's
    assert list(f.columns) == COLUMNS  # the frame, which the chart gets, stays as it was


def test_map_frame_leaves_the_cached_loader_result_alone(tmp_path):
    cat = read_run(make_run(tmp_path))
    series = cat.find("ssp585", "wf4", "total", "local")
    before = load_quantiles(series).values.copy()
    map_frame(cat, "ssp585", "wf4", "total", 50, "m")
    assert np.array_equal(load_quantiles(series).values, before)


def _blank_stations(path, n):
    """Make the first n stations of a file all NaN."""
    with xr.open_dataset(path) as ds:
        out = ds.load()
    out["sea_level_change"][{"locations": slice(0, n)}] = np.nan
    out.to_netcdf(path)


def test_map_frame_lists_at_most_ten_nan_locations_then_counts_the_rest(tmp_path):
    cat = read_run(make_run(tmp_path, n_stations=14))
    _blank_stations(cat.find("ssp585", "wf4", "total", "local").files[0], 12)
    f, msgs = map_frame(cat, "ssp585", "wf4", "total", 50, "mm")
    names = [f"Station_{c} ({9001 + k})" for k, c in enumerate("ABCDEFGHIJ")]
    assert msgs == ["No data for 12 locations: " + ", ".join(names) + ", and 2 more"]
    assert sorted(f.location_id.unique()) == [9013, 9014]


def test_map_frame_names_a_single_nan_location_in_the_singular(tmp_path):
    _, msgs = map_frame(read_run(make_run(tmp_path, nan_station=True)), "ssp585", "wf4", "total", 50, "mm")
    assert msgs == ["No data for 1 location: Station_D (9004)"]


def test_map_frame_station_the_file_lacks_is_listed_as_no_data(tmp_path):
    cat = read_run(make_run(tmp_path))
    _drop_last_station(cat.find("ssp585", "wf4", "total", "local").files[0])
    f, msgs = map_frame(cat, "ssp585", "wf4", "total", 50, "mm")
    assert msgs == ["No data for 1 location: Station_D (9004)"] and sorted(f.location_id.unique()) == [9001, 9002, 9003]


def test_map_frame_location_without_coordinates_is_left_out_and_listed(tmp_path):
    cat = read_run(make_run(tmp_path))
    here = cat.locations["ssp585"]
    cat.locations["ssp585"] = [replace(loc, lat=math.nan) if loc.id == 9002 else loc for loc in here[:3]]  # 9004 is unknown
    f, msgs = map_frame(cat, "ssp585", "wf4", "total", 50, "mm")
    assert msgs == ["No coordinates for 2 locations: Station_B (9002), 9004"]
    assert sorted(f.location_id.unique()) == [9001, 9003] and np.isfinite(f[["lat", "lon", "value"]]).all().all()


def test_map_frame_series_missing_or_unreadable_is_an_empty_frame_with_a_message(tmp_path):
    root = make_run(tmp_path)
    cat = read_run(root)
    f, msgs = map_frame(cat, "ssp585", "wf4", "nope", 50, "mm")
    assert f.empty and list(f.columns) == COLUMNS and len(msgs) == 1 and "nope" in msgs[0] and "wf4" in msgs[0]
    bad = cat.find("ssp585", "wf4", "total", "local").files[0]
    bad.write_bytes(bytes(range(16)))
    f, msgs = map_frame(cat, "ssp585", "wf4", "total", 50, "mm")
    assert f.empty and list(f.columns) == COLUMNS and len(msgs) == 1 and bad.name in msgs[0]


# ---- the chart ----

def test_mercator_view_numbers():
    box = mercator_view((-10.0, -10.0, 10.0, 10.0), 760, 480)  # taller than wide on screen: height decides
    y = math.asinh(math.tan(math.radians(10)))
    assert box["center"] == pytest.approx([0.0, 0.0], abs=1e-9) and box["scale"] == pytest.approx(480 / (2 * y))
    flat = mercator_view((0.0, -1.0, 100.0, 1.0), 760, 480)  # wide: width decides
    assert flat["scale"] == pytest.approx(760 / math.radians(100)) and flat["center"] == pytest.approx([50.0, 0.0], abs=1e-9)
    north = mercator_view((0.0, 0.0, 10.0, 60.0), 760, 480)
    mid = math.degrees(math.atan(math.sinh(math.asinh(math.tan(math.radians(60))) / 2)))
    assert north["center"][0] == 5.0 and north["center"][1] == pytest.approx(mid) and 35 < mid < 36  # not 30: Mercator stretches the north
    assert north["scale"] == pytest.approx(480 / math.asinh(math.tan(math.radians(60))))


def test_mercator_view_stays_finite_at_the_poles():
    view = mercator_view((-180.0, -90.0, 180.0, 90.0), 760, 480)
    assert math.isfinite(view["scale"]) and view["scale"] > 0 and view["center"] == pytest.approx([0.0, 0.0], abs=1e-9)


def _points(n=3, units="mm", value=(10.0, 20.0, 30.0)):
    return pd.DataFrame({"location_id": [9001 + k for k in range(n)], "name": [f"S{k}" for k in range(n)],
                         "lat": [10.0, 15.0, 20.0][:n], "lon": [70.0, 75.0, 85.0][:n], "year": 2100,
                         "value": list(value)[:n], "p17": 5.0, "p83": 40.0, "units": units})


def test_map_chart_layers_projection_and_fixed_size():
    f = _points()
    extent = map_extent(f)
    spec = map_chart(f, (0.0, 30.0, "seq"), extent).to_dict()
    pan, ocean, land, dots = spec["layer"]
    assert (spec["width"], spec["height"]) == (MAP_WIDTH, MAP_HEIGHT) == (760, 480)
    view = mercator_view(extent, MAP_WIDTH, MAP_HEIGHT)
    proj = spec["projection"]  # no `fit`: Streamlit ignores it
    # the live size of the chart, so Streamlit's full-screen view fills with map; shapes are cut to the view before drawing
    assert proj["type"] == "mercator" and proj["translate"] == {"expr": "[width / 2, height / 2]"}
    assert proj["clipExtent"] == {"expr": "[[0, 0], [width, height]]"}
    assert "width" in proj["scale"]["expr"] and "height" in proj["scale"]["expr"]  # fits both ways: every dot stays in view
    # the projection follows the scales of an invisible layer, which Vega-Lite pans (drag) and zooms (wheel) for us; their
    # pixel ranges follow the live size, so a drag moves the map exactly as far as the pointer at any size
    assert all("width" in r["expr"] for r in pan["encoding"]["x"]["scale"]["range"])
    assert all("height" in r["expr"] for r in pan["encoding"]["y"]["scale"]["range"])
    assert "domain('x')" in proj["scale"]["expr"] and "domain('y')" in proj["center"]["expr"]
    assert pan["mark"]["opacity"] == 0 and pan["encoding"]["x"]["axis"] is None and pan["encoding"]["y"]["axis"] is None
    x, y = pan["encoding"]["x"]["scale"]["domain"], pan["encoding"]["y"]["scale"]["domain"]  # degrees, Mercator units
    assert MAP_WIDTH / math.radians(x[1] - x[0]) == pytest.approx(view["scale"])  # it starts on the fitted view
    assert (y[1] - y[0]) * view["scale"] == pytest.approx(MAP_HEIGHT)
    assert [(x[0] + x[1]) / 2, math.degrees(math.atan(math.sinh((y[0] + y[1]) / 2)))] == pytest.approx(view["center"])
    assert ocean["data"] == {"sphere": True} and ocean["mark"]["type"] == "geoshape"  # the sea, as in the NASA tool
    assert land["mark"]["type"] == "geoshape" and land["mark"]["clip"] is True
    assert land["data"]["format"] == {"type": "topojson", "feature": "land"}
    assert list(json.loads(land["data"]["values"])["objects"]) == ["land"]  # the bundled file, inline as text
    assert dots["mark"]["type"] == "circle"
    params = {p["name"]: p for p in spec["params"]}  # Altair lifts them up from their layers
    station, zoom = params["station"], params["pan"]  # a click picks a location (its full projection opens under the map)
    assert station["select"]["fields"] == ["location_id"] and station["select"]["on"] == "click"
    assert zoom["select"]["type"] == "interval" and zoom["bind"] == "scales" and zoom["select"]["zoom"] == "wheel!"
    assert dots["encoding"]["color"]["legend"]["orient"] == "bottom-right"  # inside the map, as in the NASA tool
    assert dots["encoding"]["color"]["legend"]["labelColor"] == dots["encoding"]["color"]["legend"]["titleColor"] == "black"
    assert dots["encoding"]["longitude"]["field"] == "lon" and dots["encoding"]["latitude"]["field"] == "lat"
    assert '"url"' not in json.dumps(spec) and len(spec["datasets"][dots["data"]["name"]]) == 3


# The theme the Streamlit 1.64 frontend merges into every spec (streamlit/static/static/js/styled-components.*.js, function zue,
# which sets config.autosize to fit + padding; ArrowVegaLiteChart.*.js adds padding.bottom = 20). The spec's own config wins.
STREAMLIT_THEME = {"autosize": {"type": "fit", "contains": "padding"}, "view": {"stroke": "transparent", "strokeWidth": 0},
                   "title": {"align": "left", "anchor": "start", "orient": "top", "offset": 26, "fontSize": 16},
                   "legend": {"titlePadding": 8, "labelPadding": 8, "padding": 8}}


def _plot_areas(spec: dict) -> set[tuple[str, str]]:
    """Width and height of the plot area (the clip rectangles) when the spec is drawn with the Streamlit theme."""
    themed = {**spec, "config": {**STREAMLIT_THEME, **spec.get("config", {})}, "padding": {"bottom": 20}}
    svg = vl_convert.vegalite_to_svg(json.dumps(themed))
    return set(re.findall(r'<clipPath[^>]*><rect[^>]*width="([\d.]+)"[^>]*height="([\d.]+)"', svg))


def test_map_plot_area_stays_760_by_480_under_the_streamlit_theme():
    f = _points()
    spec = map_chart(f, (0.0, 30.0, "seq"), map_extent(f), title="ssp126, wf1e, total, 2100 (mm)").to_dict()
    assert spec["autosize"] == {"type": "pad", "contains": "content"}  # overrides the theme's autosize "fit"
    assert _plot_areas(spec) == {("760", "480")}
    unpinned = {k: v for k, v in spec.items() if k != "autosize"}
    assert _plot_areas(unpinned) not in ({("760", "480")}, set())  # the theme's "fit" squeezes the title and legend into 760 x 480


def test_map_chart_dots_shrink_when_there_are_many():
    few = map_chart(_points(), (0.0, 30.0, "seq"), (68, 8, 87, 22)).to_dict()["layer"][-1]["mark"]["size"]
    n = 5000
    many = pd.DataFrame({"location_id": range(n), "name": "x", "lat": np.linspace(0, 10, n), "lon": np.linspace(0, 10, n),
                         "year": 2100, "value": 1.0, "p17": 0.0, "p83": 1.0, "units": "mm"})
    assert map_chart(many, (0.0, 1.0, "seq"), map_extent(many)).to_dict()["layer"][-1]["mark"]["size"] < few


@pytest.mark.parametrize("domain, kind", [((0.0, 30.0), "seq"), ((-40.0, 40.0), "div")])
def test_map_chart_colour_scale_is_the_ipcc_one_over_the_given_domain(domain, kind):
    color = map_chart(_points(), (*domain, kind), (68, 8, 87, 22), 95).to_dict()["layer"][-1]["encoding"]["color"]
    assert color["field"] == "value" and color["type"] == "quantitative"
    assert color["scale"] == {"domain": list(domain), "range": continuous_range(kind)}
    assert color["legend"]["title"] == "95th percentile sea-level change (mm)"


def test_map_chart_median_legend_title_and_tooltip():
    enc = map_chart(_points(units="mm"), (0.0, 30.0, "seq"), (68, 8, 87, 22)).to_dict()["layer"][-1]["encoding"]
    assert enc["color"]["legend"]["title"] == "Median sea-level change (mm)"
    tips = {t["title"]: t for t in enc["tooltip"]}
    assert list(tips) == ["Location", "ID", "Latitude", "Longitude", "Median (mm)", "17th percentile (mm)", "83rd percentile (mm)"]
    assert [tips[t]["field"] for t in tips] == ["name", "location_id", "lat", "lon", "value", "p17", "p83"]
    assert [tips[t]["format"] for t in list(tips)[1:]] == ["d", ".2f", ".2f", ".1f", ".1f", ".1f"]
    metres = map_chart(_points(units="m"), (0.0, 30.0, "seq"), (68, 8, 87, 22), 17).to_dict()["layer"][-1]["encoding"]
    assert metres["tooltip"][4]["title"] == "17th percentile (m)" and metres["tooltip"][4]["format"] == ".3f"
    assert metres["color"]["legend"]["title"] == "17th percentile sea-level change (m)"


def test_the_starting_view_puts_the_middle_of_the_extent_in_the_middle_of_the_map():
    f = _points(n=1)  # one dot: the extent is centred on it
    svg = vl_convert.vegalite_to_svg(map_chart(f, (0.0, 30.0, "seq"), map_extent(f)).to_json())
    ((x, y),) = re.findall(r'aria-roledescription="circle" transform="translate\(([\d.]+),([\d.]+)\)', svg)
    # within a pixel: the fitted centre is the middle of the Mercator span of the padded extent, not the dot's own latitude
    assert (float(x), float(y)) == pytest.approx((MAP_WIDTH / 2, MAP_HEIGHT / 2), abs=1)


def test_full_screen_fills_the_bigger_view_with_the_same_map():
    f = _points(n=1)
    spec = map_chart(f, (0.0, 30.0, "seq"), map_extent(f)).to_dict()
    spec["width"], spec["height"] = 2 * MAP_WIDTH, 2 * MAP_HEIGHT  # what Streamlit's full screen does to the view
    svg = vl_convert.vegalite_to_svg(json.dumps(spec))
    ((x, y),) = re.findall(r'aria-roledescription="circle" transform="translate\(([\d.]+),([\d.]+)\)', svg)
    assert (float(x), float(y)) == pytest.approx((MAP_WIDTH, MAP_HEIGHT), abs=2)  # still the middle of the (bigger) map
    assert _plot_areas(spec) == {(str(2 * MAP_WIDTH), str(2 * MAP_HEIGHT))}


def _dot(spec: dict) -> tuple[float, float]:
    svg = vl_convert.vegalite_to_svg(json.dumps(spec))
    ((x, y),) = re.findall(r'aria-roledescription="circle" transform="translate\(([\d.]+),([\d.]+)\)', svg)
    return float(x), float(y)


def test_a_wide_view_fits_the_extent_and_a_pan_moves_the_map_as_far_as_the_pointer():
    f = _points(n=1)
    spec = map_chart(f, (0.0, 30.0, "seq"), map_extent(f)).to_dict()
    spec["width"] = 3 * MAP_WIDTH  # a page column (or a screen) much wider than the map's shape
    assert _dot(spec) == pytest.approx((1.5 * MAP_WIDTH, MAP_HEIGHT / 2), abs=1)  # the whole extent, in the middle
    # A drag of N pixels shifts the invisible scales' domains by N / (their pixels per unit). Read those off a render
    # with the invisible layer shown (its two points sit at the domain corners), then shift: the dot must move N pixels.
    pan = spec["layer"][0]
    x, y = pan["encoding"]["x"]["scale"]["domain"], pan["encoding"]["y"]["scale"]["domain"]
    shown = {**spec, "layer": [{**pan, "mark": {**pan["mark"], "opacity": 1}}, *spec["layer"][1:]]}
    svg = vl_convert.vegalite_to_svg(json.dumps(shown))
    corners = sorted((float(a), float(b)) for a, b in re.findall(
        r'aria-roledescription="point" transform="translate\(([-+\d.eE]+),([-+\d.eE]+)\)', svg))  # Linux: -2.8e-14
    (x0, y0), (x1, y1) = corners
    per_degree, per_unit = (x1 - x0) / (x[1] - x[0]), (y0 - y1) / (y[1] - y[0])
    pan["encoding"]["x"]["scale"]["domain"] = [v + 100 / per_degree for v in x]  # drag 100 px left
    pan["encoding"]["y"]["scale"]["domain"] = [v + 50 / per_unit for v in y]  # and 50 px down
    assert _dot(spec) == pytest.approx((1.5 * MAP_WIDTH - 100, MAP_HEIGHT / 2 + 50), abs=1)


@pytest.mark.parametrize("position, orient", [("Bottom right", "bottom-right"), ("Top left", "top-left"), ("Top right", "top-right")])
def test_legend_position_and_size(position, orient):
    small = map_chart(_points(), (0.0, 30.0, "seq"), (68, 8, 87, 22), legend_position=position, legend_size="Small")
    large = map_chart(_points(), (0.0, 30.0, "seq"), (68, 8, 87, 22), legend_position=position, legend_size="Large")
    legend = small.to_dict()["layer"][-1]["encoding"]["color"]["legend"]
    assert (legend["orient"], legend["direction"]) == (orient, "horizontal")
    big = large.to_dict()["layer"][-1]["encoding"]["color"]["legend"]
    assert big["gradientLength"] > legend["gradientLength"] and big["labelFontSize"] > legend["labelFontSize"]
    assert big["titleFontSize"] > legend["titleFontSize"] and big["gradientThickness"] > legend["gradientThickness"]
    assert big["titleLimit"] == 0  # a large title is never cut short ("Median sea-level change (..." )


def test_map_chart_title_goes_to_the_pdf():
    spec = map_chart(_points(), (0.0, 30.0, "seq"), (68, 8, 87, 22), title="ssp585, wf4, total, 2100 (mm)").to_dict()
    assert spec["title"] == "ssp585, wf4, total, 2100 (mm)"


# ---- the page ----

def _open(root):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["run_folder"] = str(root)
    at.run()
    return at.switch_page("views/map.py").run()


def _box(at, label):
    return next(b for b in at.selectbox if b.label == label)


def _slider(at):
    return next(s for s in at.select_slider if s.label == "Decade")


def _chart(at):
    """The chart's spec and the rows of its dots: Streamlit moves the inline data of a spec into an Arrow dataset."""
    proto = at.get("vega_lite_chart")[0].proto
    spec = json.loads(proto.spec)
    (dataset,) = [d for d in proto.datasets if d.name == spec["layer"][-1]["data"]["name"]]
    return spec, pa.ipc.open_stream(dataset.data.data).read_all().to_pylist()


@pytest.mark.usefixtures("private_config")
def test_map_page_defaults(tmp_path):
    at = _open(make_run(tmp_path))
    assert not at.exception and not at.warning
    assert [(_box(at, l).label, _box(at, l).value) for l in ("Scenario", "Workflow", "Component", "Show")] == [
        ("Scenario", "ssp126"), ("Workflow", "wf1e"), ("Component", "total"), ("Show", "Median (50th)")]
    assert _box(at, "Scenario").options == ["SSP1-2.6", "SSP5-8.5"]
    assert _box(at, "Workflow").options[0] == "wf1e - emulandice AIS+GrIS, emulandice glaciers (to 2100)"
    assert _box(at, "Component").options[:2] == ["Total", "AIS (Antarctic Ice Sheet)"]
    assert not at.subheader  # no location picked yet
    assert any("scroll" in c.value.lower() and "drag" in c.value.lower() for c in at.caption)  # how to zoom and pan
    assert _box(at, "Show").options == ["5th percentile", "17th percentile", "Median (50th)", "83rd percentile", "95th percentile"]
    assert _slider(at).options == [str(y) for y in range(2020, 2101, 10)] and _slider(at).value == 2100
    assert any("local" in c.value.lower() for c in at.caption)
    spec, rows = _chart(at)
    assert len(at.get("vega_lite_chart")) == 1 and [l["mark"]["type"] for l in spec["layer"]] == ["point", "geoshape", "geoshape", "circle"]
    assert (spec["width"], spec["height"]) == (MAP_WIDTH, MAP_HEIGHT) and '"url"' not in json.dumps(spec)
    assert spec["autosize"] == {"type": "pad", "contains": "content"}  # survives Streamlit's spec handling
    assert {r["year"] for r in rows} == {2100} and {r["location_id"] for r in rows} == {9001, 9002, 9003, 9004}
    assert [b.label for b in at.download_button] == ["Excel", "Python"]


def _click(at, location_id):
    """What a click on a dot leaves in the chart's state."""
    at.session_state["map.chart"] = {"selection": {"station": [{"location_id": location_id}]}}
    return at.run()


@pytest.mark.usefixtures("private_config")
def test_clicking_a_dot_opens_its_full_projection(tmp_path):
    at = _click(_open(make_run(tmp_path)), 9002)
    assert not at.exception and [h.value for h in at.subheader] == ["Station_B (9002)"]
    charts = at.get("vega_lite_chart")
    assert len(charts) == 2  # the map, then the projection of every sidebar scenario
    spec = json.loads(charts[1].proto.spec)
    rows = [r for d in charts[1].proto.datasets for r in pa.ipc.open_stream(d.data.data).read_all().to_pylist()]
    assert {r["scenario"] for r in rows} == {"SSP1-2.6", "SSP5-8.5"} and {r["location_id"] for r in rows} == {9002}
    assert {r["line"] for r in rows} == {"SSP1-2.6", "SSP5-8.5"} and {r["component"] for r in rows} == {"total"}
    assert spec["title"] == "Projected sea-level change at Station_B (9002), wf1e, total"
    table = next(m.value for m in at.markdown if m.value.startswith("<table>"))  # the component table of the decade
    assert "<th>SSP1-2.6</th>" in table and "<code>AIS</code>" in table and "<code>vlm</code>" in table
    _slider(at).set_value(2050).run()
    assert not at.exception and [h.value for h in at.subheader] == ["Station_B (9002)"]  # kept while the decade moves
    assert any("2050" in m.value for m in at.markdown if not m.value.startswith("<table>"))
    at.button(key="map.close").click().run()  # the NASA popup's close: the chart still holds the old click, which stays shut
    assert not at.exception and not at.subheader
    at.run()
    assert not at.subheader
    _click(at, 9003)
    assert [h.value for h in at.subheader] == ["Station_C (9003)"]


@pytest.mark.usefixtures("private_config")
def test_a_click_on_the_land_or_sea_picks_nothing_and_keeps_the_pick(tmp_path):
    at = _open(make_run(tmp_path))
    at.session_state["map.chart"] = {"selection": {"station": [{"_vgsid_": 3}]}}  # a click beside the dots
    at.run()
    assert not at.exception and not at.subheader
    _click(at, 9002)
    at.session_state["map.chart"] = {"selection": {"station": [{}]}}
    at.run()
    assert not at.exception and [h.value for h in at.subheader] == ["Station_B (9002)"]


@pytest.mark.usefixtures("private_config")
def test_a_picked_location_the_scenario_lacks_shows_no_projection(tmp_path):
    at = _click(_open(make_run(tmp_path, stations_per_experiment={"ssp126": 3, "ssp585": 4})), 9004)
    assert not at.exception and not at.subheader and len(at.get("vega_lite_chart")) == 1


@pytest.mark.usefixtures("private_config")
def test_legend_controls_move_and_resize_the_legend(tmp_path):
    at = _open(make_run(tmp_path))
    legend = lambda: _chart(at)[0]["layer"][-1]["encoding"]["color"]["legend"]
    assert _box(at, "Legend position").value == "Bottom right" and legend()["orient"] == "bottom-right"
    size = lambda: next(s for s in at.select_slider if s.label == "Legend size")
    assert size().value == "Medium" and size().options == ["Small", "Medium", "Large"]
    medium = legend()["gradientLength"]
    _box(at, "Legend position").set_value("Top left").run()
    size().set_value("Large").run()
    assert not at.exception and legend()["orient"] == "top-left" and legend()["gradientLength"] > medium
    _slider(at).set_value(2050).run()
    assert legend()["orient"] == "top-left"  # kept while the decade moves


@pytest.mark.usefixtures("private_config")
def test_european_stations_are_mapped_where_they_are(tmp_path):
    europe = [(1, "BREST", 48.38, -4.49), (78, "STOCKHOLM", 59.32, 18.08), (39, "VENEZIA", 45.42, 12.33),
              (52, "CASCAIS", 38.68, -9.42)]  # PSMSL IDs and places, as in FACTS's input_files/location.lst
    at = _open(make_run(tmp_path, locations=europe))
    spec, rows = _chart(at)
    assert not at.exception and {r["name"] for r in rows} == {"BREST", "STOCKHOLM", "VENEZIA", "CASCAIS"}
    x = spec["layer"][0]["encoding"]["x"]["scale"]["domain"]  # the view (longitudes) is fitted to Europe
    assert x[0] < -9.42 and x[1] > 18.08


@pytest.mark.usefixtures("private_config")
def test_decade_slider_moves_the_dots_but_keeps_the_colour_domain(tmp_path):
    at = _open(make_run(tmp_path))
    spec_2100, rows_2100 = _chart(at)
    top = max(r["value"] for r in rows_2100)
    assert spec_2100["layer"][-1]["encoding"]["color"]["scale"]["domain"] == [0.0, pytest.approx(top)]
    _slider(at).set_value(2050).run()
    spec_2050, rows_2050 = _chart(at)
    assert not at.exception and {r["year"] for r in rows_2050} == {2050}
    assert max(r["value"] for r in rows_2050) < top / 2
    assert spec_2050["layer"][-1]["encoding"]["color"] == spec_2100["layer"][-1]["encoding"]["color"]
    assert spec_2050["projection"] == spec_2100["projection"]  # the view does not move either


@pytest.mark.usefixtures("private_config")
def test_decade_is_kept_while_offered_and_falls_back_to_2100(tmp_path):
    at = _open(make_run(tmp_path))
    _slider(at).set_value(2050).run()
    _box(at, "Workflow").set_value("wf4").run()
    assert not at.exception and _slider(at).value == 2050 and _slider(at).options[-1] == "2150"
    _slider(at).set_value(2150).run()
    _box(at, "Workflow").set_value("wf1e").run()
    assert not at.exception and _slider(at).value == 2100


@pytest.mark.usefixtures("private_config")
def test_decade_defaults_to_2100_even_when_the_series_runs_on(tmp_path):
    at = _open(make_run(tmp_path, workflows=("wf4",)))
    assert not at.exception and _slider(at).options[-1] == "2150" and _slider(at).value == 2100
    assert {r["year"] for r in _chart(at)[1]} == {2100}


@pytest.mark.usefixtures("private_config")
def test_controls_change_the_dots(tmp_path):
    at = _open(make_run(tmp_path))
    median = {r["location_id"]: r["value"] for r in _chart(at)[1]}
    _box(at, "Show").set_value("95th percentile").run()
    assert all(r["value"] > median[r["location_id"]] for r in _chart(at)[1])
    _box(at, "Scenario").set_value("ssp585").run()
    total = {r["location_id"]: r["value"] for r in _chart(at)[1]}
    assert not at.exception and all(total[i] > median[i] for i in total)  # SSP5-8.5 rises more than SSP1-2.6
    _box(at, "Component").set_value("AIS").run()
    assert not at.exception and all(r["value"] < total[r["location_id"]] for r in _chart(at)[1])
    at.sidebar.selectbox(key="units").set_value("m").run()
    assert not at.exception and max(r["value"] for r in _chart(at)[1]) < 1
    assert _chart(at)[0]["layer"][-1]["encoding"]["color"]["legend"]["title"].endswith("(m)")


@pytest.mark.usefixtures("private_config")
def test_a_nan_station_is_not_a_dot_and_is_named_in_a_caption(tmp_path):
    at = _open(make_run(tmp_path, nan_station=True))
    assert not at.exception and not at.warning
    rows = _chart(at)[1]
    assert len(rows) == 3 and 9004 not in {r["location_id"] for r in rows}
    assert "No data for 1 location: Station_D (9004)" in [c.value for c in at.caption]


@pytest.mark.usefixtures("private_config")
def test_unreadable_file_warns_with_the_file_name_and_draws_nothing(tmp_path):
    root = make_run(tmp_path)
    bad = root / "coupling.ssp126" / "output" / "coupling.ssp126.total.workflow.wf1e.local.nc"
    bad.write_bytes(bytes(range(16)))
    at = _open(root)
    assert not at.exception and not at.get("vega_lite_chart") and not at.download_button
    assert len(at.warning) == 1 and bad.name in at.warning[0].value
    _box(at, "Scenario").set_value("ssp585").run()  # no stale chart in either direction
    assert not at.exception and not at.warning and len(at.get("vega_lite_chart")) == 1
    _box(at, "Scenario").set_value("ssp126").run()
    assert len(at.warning) == 1 and not at.get("vega_lite_chart")


@pytest.mark.usefixtures("private_config")
def test_every_station_nan_says_so_instead_of_an_empty_map(tmp_path):
    root = make_run(tmp_path)
    for p in (root / "coupling.ssp126" / "output").glob("*wf1e.local.nc"):
        _blank_stations(p, 4)
    at = _open(root)
    assert not at.exception and not at.get("vega_lite_chart")
    assert any("No data for 4 locations" in w.value for w in at.warning) and any("Nothing to map" in i.value for i in at.info)


@pytest.mark.usefixtures("private_config")
def test_scenario_with_no_local_series_says_so(tmp_path):
    root = make_run(tmp_path)
    for p in (root / "coupling.ssp585" / "output").glob("*local*.nc"):
        p.unlink()
    at = _open(root)
    _box(at, "Scenario").set_value("ssp585").run()
    assert not at.exception and not at.get("vega_lite_chart")
    assert [i.value for i in at.info] == ["ssp585 has no local series, so there are no locations to map."]
    _box(at, "Scenario").set_value("ssp126").run()
    assert len(at.get("vega_lite_chart")) == 1 and not at.info


@pytest.mark.usefixtures("private_config")
def test_no_run_folder_says_so(tmp_path):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at = at.switch_page("views/map.py").run()
    assert not at.exception and any("run folder" in i.value for i in at.info)


@pytest.mark.usefixtures("private_config")
def test_a_single_year_has_no_slider_and_still_draws(tmp_path):
    root = make_run(tmp_path, experiments=("ssp585",))
    for p in (root / "coupling.ssp585" / "output").glob("*local*.nc"):
        with xr.open_dataset(p) as ds:
            one = ds.isel(years=[-1]).load()
        one.to_netcdf(p)
    at = _open(root)
    assert not at.exception and "Decade" not in [s.label for s in at.select_slider] and {r["year"] for r in _chart(at)[1]} == {2100}


@pytest.mark.usefixtures("private_config")
def test_exports_hold_every_decade_and_every_control_changes_the_pdf(tmp_path, monkeypatch):
    seen, real = [], ui.export_buttons
    monkeypatch.setattr(ui, "export_buttons", lambda page, frame, chart, parts, settings: seen.append((page, frame, parts)) or real(page, frame, chart, parts, settings))
    at = _open(make_run(tmp_path))
    page, frame, _ = seen[-1]
    assert page == "map" and list(frame.columns) == EXPORT_COLUMNS and sorted(frame.year.unique()) == list(range(2020, 2101, 10))
    assert len(frame) == 4 * 9 and set(frame.units) == {"mm"}
    labels = lambda: [b.label for b in at.download_button]
    changes = {
        "the scenario": lambda: _box(at, "Scenario").set_value("ssp585"),
        "the workflow": lambda: _box(at, "Workflow").set_value("wf4"),
        "the component": lambda: _box(at, "Component").set_value("AIS"),
        "the quantile": lambda: _box(at, "Show").set_value("95th percentile"),
        "the decade": lambda: _slider(at).set_value(2050),
        "the units": lambda: at.sidebar.selectbox(key="units").set_value("cm"),
    }
    for what, change in changes.items():
        at.button(key="map.prepare_pdf").click().run()
        assert labels() == ["Excel", "Python", "Download PDF"], what
        change().run()
        assert not at.exception and labels() == ["Excel", "Python"], what
    assert set(seen[-1][1].units) == {"cm"}
