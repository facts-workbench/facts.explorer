import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import xarray as xr
from streamlit.testing.v1 import AppTest

from facts_explorer import frames, ui
from facts_explorer.charts import bars_chart
from facts_explorer.export import pdf_bytes
from facts_explorer.frames import bars_frame, component_union, scenario_names, series_year_options, table_frame
from facts_explorer.loader import load_quantiles
from facts_explorer.readers import read_run
from tests.synthetic import make_run

APP = str(Path(__file__).parents[1] / "src" / "facts_explorer" / "app.py")
COLUMNS = ["location_id", "location_name", "lat", "lon", "experiment", "scenario", "workflow", "component", "scale", "year",
           "value", "p17", "p83", "quantile", "units"]
COLORS = {"ssp126": "#173c66", "ssp585": "#951b1e"}


def _edit_lst(root, experiment, old, new):
    lst = root / f"coupling.{experiment}" / "location.lst"
    lst.write_text(lst.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")


def _drop_last_station(path):
    """Rewrite one component file without its last station (9004), as a real run can leave it."""
    with xr.open_dataset(path) as ds:
        short = ds.isel(locations=slice(0, -1)).load()
    short.to_netcdf(path)


def test_bars_frame_groups(tmp_path):
    cat = read_run(make_run(tmp_path))
    f, msgs = bars_frame(cat, ["ssp126", "ssp585"], "wf4", "total", "local", [9001, 9002], 2100, 50, "mm")
    assert len(f) == 4 and not msgs
    a = f.set_index(["location_id", "experiment"]).value
    assert a[(9001, "ssp585")] > a[(9001, "ssp126")]


def test_bars_quantile_choice(tmp_path):
    cat = read_run(make_run(tmp_path))
    lo, _ = bars_frame(cat, ["ssp585"], "wf4", "total", "local", [9001], 2100, 5, "mm")
    hi, _ = bars_frame(cat, ["ssp585"], "wf4", "total", "local", [9001], 2100, 95, "mm")
    assert lo.value.iloc[0] < hi.value.iloc[0]


def test_bars_missing_year_message(tmp_path):
    f, msgs = bars_frame(read_run(make_run(tmp_path)), ["ssp585"], "wf1e", "total", "local", [9001], 2150, 50, "mm")
    assert f.empty and msgs == ["wf1e: no data for 2150"]


def test_bars_chart_pdf(tmp_path):
    cat = read_run(make_run(tmp_path))
    f, _ = bars_frame(cat, ["ssp126", "ssp585"], "wf4", "total", "local", [9001, 9002, 9003], 2100, 50, "mm")
    assert pdf_bytes(bars_chart(f, {"ssp126": "#173c66", "ssp585": "#951b1e"}, (0, 1000)))[:4] == b"%PDF"


def test_bars_frame_spells_out_the_selection_in_every_row(tmp_path):
    cat = read_run(make_run(tmp_path))
    f, _ = bars_frame(cat, ["ssp126", "ssp585"], "wf4", "AIS", "local", [9002, 9001], 2050, 83, "cm")
    selection = {"workflow": "wf4", "component": "AIS", "scale": "local", "year": 2050, "quantile": 83, "units": "cm"}
    assert {col: set(f[col]) for col in selection} == {col: {value} for col, value in selection.items()}
    g, _ = bars_frame(cat, ["ssp585"], "wf1e", "total", "global", [9001], 2100, 50, "mm")
    assert [set(g[col]) for col in ("scale", "location_id", "location_name", "year")] == [{"global"}, {-1}, {"Global mean"}, {2100}]


def test_bars_frame_columns_values_and_row_order(tmp_path):
    cat = read_run(make_run(tmp_path))
    f, _ = bars_frame(cat, ["ssp126", "ssp585"], "wf4", "AIS", "local", [9002, 9001], 2050, 83, "mm")
    assert list(f.columns) == COLUMNS and set(f.units) == {"mm"} and set(f["quantile"]) == {83}
    assert f[["location_id", "location_name", "experiment", "scenario"]].values.tolist() == [
        [9002, "Station_B", "ssp126", "SSP1-2.6"], [9002, "Station_B", "ssp585", "SSP5-8.5"],
        [9001, "Station_A", "ssp126", "SSP1-2.6"], [9001, "Station_A", "ssp585", "SSP5-8.5"]]
    row = f[(f.location_id == 9001) & (f.experiment == "ssp585")].iloc[0]
    expected = load_quantiles(cat.find("ssp585", "wf4", "AIS", "local"), (9001,)).sel(years=2050).isel(locations=0).values
    assert [row.p17, row.value, row.p83] == pytest.approx([expected[1], expected[3], expected[3]])
    coords = {loc.id: (loc.lat, loc.lon) for loc in cat.locations["ssp126"]}  # for the Bokeh dashboard's hover
    assert [tuple(r) for r in f[["lat", "lon"]].values] == [coords[9002]] * 2 + [coords[9001]] * 2


def test_bars_frame_units(tmp_path):
    cat = read_run(make_run(tmp_path))
    args = (cat, ["ssp585"], "wf4", "total", "local", [9001], 2100, 50)
    mm, cm, m = (bars_frame(*args, u)[0] for u in ("mm", "cm", "m"))
    assert cm.value.iloc[0] == pytest.approx(mm.value.iloc[0] / 10) and m.value.iloc[0] == pytest.approx(mm.value.iloc[0] / 1000)
    assert (cm.p17.iloc[0], m.p83.iloc[0]) == pytest.approx((mm.p17.iloc[0] / 10, mm.p83.iloc[0] / 1000)) and set(m.units) == {"m"}


def test_bars_frame_leaves_the_cached_loader_result_alone(tmp_path):
    cat = read_run(make_run(tmp_path))
    series = cat.find("ssp585", "wf4", "total", "local")
    before = load_quantiles(series, (9001, 9002)).values.copy()
    bars_frame(cat, ["ssp585"], "wf4", "total", "local", [9001, 9002], 2100, 50, "m")
    assert np.array_equal(load_quantiles(series, (9001, 9002)).values, before)


def test_bars_frame_loads_each_series_once_for_all_locations(tmp_path, monkeypatch):
    calls, real = [], frames.load_quantiles
    monkeypatch.setattr(frames, "load_quantiles", lambda series, ids=None: calls.append((series.experiment, ids)) or real(series, ids))
    cat = read_run(make_run(tmp_path))
    f, _ = bars_frame(cat, ["ssp126", "ssp585"], "wf4", "total", "local", [9001, 9002, 9003], 2100, 50, "mm")
    assert len(f) == 6 and calls == [("ssp126", (9001, 9002, 9003)), ("ssp585", (9001, 9002, 9003))]


def test_station_absent_from_a_run_is_skipped_with_a_message_and_the_rest_is_drawn(tmp_path):
    cat = read_run(make_run(tmp_path, stations_per_experiment={"ssp126": 3}))
    f, msgs = bars_frame(cat, ["ssp126", "ssp585"], "wf1e", "total", "local", [9003, 9004], 2100, 50, "mm")
    assert msgs == ["SSP1-2.6: Station_D not in this run"]
    assert f[["location_id", "experiment"]].values.tolist() == [[9003, "ssp126"], [9003, "ssp585"], [9004, "ssp585"]]


def test_station_absent_from_a_run_wins_over_a_year_it_lacks(tmp_path):
    cat = read_run(make_run(tmp_path, stations_per_experiment={"ssp126": 3}))
    f, msgs = bars_frame(cat, ["ssp126", "ssp585"], "wf1e", "total", "local", [9004], 2150, 50, "mm")
    assert f.empty and msgs == ["SSP1-2.6: Station_D not in this run", "wf1e: no data for 2150"]


def test_all_nan_station_is_no_bar_never_zero(tmp_path):
    cat = read_run(make_run(tmp_path, nan_station=True))
    f, msgs = bars_frame(cat, ["ssp126", "ssp585"], "wf1e", "total", "local", [9003, 9004], 2100, 50, "mm")
    assert f.location_id.unique().tolist() == [9003] and f.value.notna().all() and (f.value > 0).all()
    assert msgs == ["SSP1-2.6: Station_D has no data", "SSP5-8.5: Station_D has no data"]


def test_global_scale_is_one_group_whatever_ids_are_passed(tmp_path):
    cat = read_run(make_run(tmp_path))
    f, msgs = bars_frame(cat, ["ssp126", "ssp585"], "wf4", "total", "global", [9001, 9002], 2100, 50, "mm")
    assert not msgs and f[["location_id", "location_name", "experiment"]].values.tolist() == [
        [-1, "Global mean", "ssp126"], [-1, "Global mean", "ssp585"]]
    assert f.lat.isna().all() and f.lon.isna().all()
    expected = load_quantiles(cat.find("ssp585", "wf4", "total", "global"), (-1,)).sel(years=2100, quantile=50).item()
    assert f[f.experiment == "ssp585"].value.iloc[0] == pytest.approx(expected)


def test_component_that_a_scenario_lacks_at_this_scale_says_so_once(tmp_path):
    f, msgs = bars_frame(read_run(make_run(tmp_path)), ["ssp126", "ssp585"], "wf1e", "vlm", "global", [], 2100, 50, "mm")
    assert f.empty and msgs == ["SSP1-2.6: vlm is not available at global scale",
                                "SSP5-8.5: vlm is not available at global scale"]


def test_unreadable_file_skips_that_scenarios_bars_and_names_the_file_once(tmp_path):
    cat = read_run(make_run(tmp_path))
    cat.find("ssp585", "wf1e", "total", "local").files[0].write_bytes(bytes(range(16)))
    f, msgs = bars_frame(cat, ["ssp126", "ssp585"], "wf1e", "total", "local", [9001, 9002], 2100, 50, "mm")
    assert f.experiment.unique().tolist() == ["ssp126"] and len(f) == 2
    assert len(msgs) == 1 and "total.workflow.wf1e.local.nc" in msgs[0]


def test_station_missing_from_one_file_blanks_only_its_own_bar(tmp_path):
    root = make_run(tmp_path)
    cat = read_run(root)
    broken = cat.find("ssp585", "wf1e", "AIS", "local").files[0]
    _drop_last_station(broken)
    f, msgs = bars_frame(cat, ["ssp126", "ssp585"], "wf1e", "AIS", "local", [9003, 9004], 2100, 50, "mm")
    assert f[["location_id", "experiment"]].values.tolist() == [[9003, "ssp126"], [9003, "ssp585"], [9004, "ssp126"]]
    assert len(msgs) == 1 and broken.name in msgs[0] and "9004 is not in the file" in msgs[0]


def test_same_status_precedence_as_the_table(tmp_path):
    """One cell, two pages: the bar for a location exists exactly when the Table cell is "ok"."""
    cat = read_run(make_run(tmp_path, stations_per_experiment={"ssp126": 3}))
    cat.find("ssp585", "wf1e", "GrIS", "local").files[0].write_bytes(bytes(range(16)))
    for component in ("total", "GrIS", "vlm"):
        for year in (2100, 2150):
            t = table_frame(cat, ["ssp126", "ssp585"], "wf1e", "local", 9004, year, "mm")
            ok = set(t[(t.component == component) & (t.status == "ok")].experiment)
            f, _ = bars_frame(cat, ["ssp126", "ssp585"], "wf1e", component, "local", [9004], year, 50, "mm")
            assert set(f.experiment) == ok, (component, year)


def test_experiments_with_the_same_scenario_label_keep_unique_scenarios(tmp_path):
    cat = read_run(make_run(tmp_path, experiments=("ssp126", "ssp585", "ssp585.io"), workflows=("wf1e",)))
    f, _ = bars_frame(cat, ["ssp126", "ssp585", "ssp585.io"], "wf1e", "total", "local", [9001], 2100, 50, "mm")
    assert f.scenario.tolist() == ["SSP1-2.6", "ssp585", "ssp585.io"]
    assert scenario_names(["ssp126", "ssp585"]) == {"ssp126": "SSP1-2.6", "ssp585": "SSP5-8.5"}


def test_two_ids_with_one_name_stay_two_groups(tmp_path):
    root = make_run(tmp_path)
    for experiment in ("ssp126", "ssp585"):
        _edit_lst(root, experiment, "Station_B", "Station_A")
    f, _ = bars_frame(read_run(root), ["ssp126", "ssp585"], "wf1e", "total", "local", [9001, 9002, 9003], 2100, 50, "mm")
    assert f.drop_duplicates("location_id").location_name.tolist() == ["Station_A (9001)", "Station_A (9002)", "Station_C"]


def test_component_union_and_series_year_options(tmp_path):
    cat = read_run(make_run(tmp_path))
    assert component_union(cat, ["ssp126", "ssp585"], "wf1e", ("global",)) == [
        "total", "AIS", "GrIS", "glaciers", "sterodynamics", "landwaterstorage"]
    assert component_union(cat, ["ssp126"], "wf1e", ("global", "local"))[-1] == "vlm"
    series = [cat.find(e, "wf1e", "total", "global") for e in ("ssp126", "ssp585")]
    years, problems = series_year_options(series)
    assert years == list(range(2020, 2101, 10)) and problems == []
    series[1].files[0].write_bytes(bytes(range(16)))
    years, problems = series_year_options(series)
    assert years == list(range(2020, 2101, 10)) and len(problems) == 1 and "total.workflow.wf1e.global.nc" in problems[0]


def _spec(chart):
    return chart.to_dict()


def test_bars_chart_spec(tmp_path):
    cat = read_run(make_run(tmp_path))
    f, _ = bars_frame(cat, ["ssp126", "ssp585"], "wf4", "total", "local", [9003, 9001], 2100, 95, "m")
    spec = _spec(bars_chart(f, COLORS, (-0.5, 2.0), "RSL Projections at 2100"))
    assert '"url"' not in json.dumps(spec) and spec["mark"]["type"] == "bar" and spec["title"] == "RSL Projections at 2100"
    assert spec["height"] == 520 and spec["mark"]["clip"] is True
    enc = spec["encoding"]
    assert enc["x"]["field"] == "location_name" and enc["x"]["sort"] == ["Station_C", "Station_A"]
    assert enc["x"]["title"] == "Tide Gauge"
    assert enc["x"]["scale"]["paddingInner"] == pytest.approx(0.7)  # Bokeh: each bar 0.15 of the gauge spacing, 2 bars
    assert enc["xOffset"]["field"] == "scenario" and enc["xOffset"]["sort"] == ["SSP1-2.6", "SSP5-8.5"]
    assert enc["y"]["field"] == "value" and enc["y"]["title"] == "RSL Change (m)"
    assert enc["y"]["scale"]["domain"] == [-0.5, 2.0]
    assert enc["color"]["field"] == "scenario" and enc["color"]["legend"]["orient"] == "right"
    assert enc["color"]["scale"] == {"domain": ["SSP1-2.6", "SSP5-8.5"], "range": ["#173c66", "#951b1e"]}
    tips = {t["title"]: t for t in enc["tooltip"]}
    assert list(tips) == ["Location", "Scenario", "Value (m)", "Lat", "Lon"]  # the Bokeh dashboard's hover
    assert tips["Value (m)"]["format"] == ".3f" and tips["Lat"]["format"] == ".3f" and tips["Lon"]["field"] == "lon"
    assert len(spec["datasets"][spec["data"]["name"]]) == len(f) == 4


def test_bars_chart_digits_and_no_coordinates_for_the_global_mean(tmp_path):
    cat = read_run(make_run(tmp_path))
    f, _ = bars_frame(cat, ["ssp585"], "wf4", "total", "global", [], 2100, 50, "mm")
    enc = _spec(bars_chart(f, COLORS, (0, 1000)))["encoding"]
    assert enc["y"]["title"] == "RSL Change (mm)"
    assert [t["title"] for t in enc["tooltip"]] == ["Location", "Scenario", "Value (mm)"] and enc["tooltip"][2]["format"] == ".1f"


def test_bars_chart_only_lists_the_scenarios_that_have_bars(tmp_path):
    cat = read_run(make_run(tmp_path, stations_per_experiment={"ssp126": 3}))
    f, _ = bars_frame(cat, ["ssp126", "ssp585"], "wf1e", "total", "local", [9004], 2100, 50, "mm")
    enc = _spec(bars_chart(f, COLORS, (0, 1000)))["encoding"]
    assert enc["color"]["scale"]["domain"] == ["SSP5-8.5"] and enc["color"]["scale"]["range"] == ["#951b1e"]


# ---- the page ----

def _open(root, pick_all=True):
    """The Bars page. Like the Bokeh dashboard it starts with no location; with `pick_all` every station of the sidebar's
    Station list is then ticked."""
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["run_folder"] = str(root)
    at.run()
    at.switch_page("views/bars.py").run()
    if pick_all:
        _multi(at, "Locations").set_value(_multi(at, "Locations").options).run()
    return at


def _box(at, label):
    return next(b for b in at.selectbox if b.label == label)


def _multi(at, label):
    return next(m for m in at.multiselect if m.label == label)


def _y(at):
    return next(s for s in at.slider if s.label == "Y range")


def _data(at):
    """The chart's spec and its rows: Streamlit moves the inline data of a spec into an Arrow dataset next to it."""
    proto = at.get("vega_lite_chart")[0].proto
    spec = json.loads(proto.spec)
    (dataset,) = [d for d in proto.datasets if d.name == spec["data"]["name"]]
    return spec, pa.ipc.open_stream(dataset.data.data).read_all().to_pylist()


@pytest.mark.usefixtures("private_config")
def test_bars_page_defaults_like_the_bokeh_dashboard(tmp_path):
    at = _open(make_run(tmp_path), pick_all=False)
    assert not at.exception and not at.warning
    assert [(l, _box(at, l).value) for l in ("Workflow", "Component", "Scale", "Year", "Quantile")] == [
        ("Workflow", "wf1e"), ("Component", "total"), ("Scale", "local"), ("Year", 2100), ("Quantile", "Median (50th)")]
    assert _box(at, "Workflow").options[0] == "wf1e - emulandice AIS+GrIS, emulandice glaciers (to 2100)"
    assert _box(at, "Quantile").options == ["5th percentile", "17th percentile", "Median (50th)", "83rd percentile",
                                            "95th percentile"]
    assert _box(at, "Scale").options == ["Local RSL", "Global Mean SL"]
    assert _box(at, "Component").options == ["total", "AIS", "GrIS", "glaciers", "sterodynamics", "landwaterstorage", "vlm"]
    assert [m.label for m in at.main.multiselect] == ["Locations"]  # the scenarios are the sidebar's
    assert _multi(at, "Locations").options == ["Station_A (9001)", "Station_B (9002)", "Station_C (9003)", "Station_D (9004)"]
    assert _multi(at, "Locations").value == []  # like Bokeh: no bars until locations are picked
    assert not at.get("vega_lite_chart") and any("at least one location" in i.value for i in at.info)
    _multi(at, "Locations").set_value(["Station_C (9003)", "Station_A (9001)"]).run()
    spec, rows = _data(at)
    assert not at.exception and spec["mark"]["type"] == "bar" and len(rows) == 4
    assert spec["title"] == "RSL Projections at 2100 - SSP Comparison per Tide Gauge (wf1e, total, local, Median (50th), mm)"
    assert spec["encoding"]["x"]["sort"] == ["Station_C", "Station_A"]  # in the order picked
    assert [b.label for b in at.download_button] == ["Excel", "Python"]


@pytest.mark.usefixtures("private_config")
def test_locations_come_from_the_sidebar_station_list_and_a_missing_bar_says_so(tmp_path):
    at = _open(make_run(tmp_path, stations_per_experiment={"ssp126": 3, "ssp585": 4}))
    assert _multi(at, "Locations").options == ["Station_A (9001)", "Station_B (9002)", "Station_C (9003)"]  # ssp126's list
    next(b for b in at.sidebar.selectbox if b.label == "Station list").set_value("ssp585").run()
    assert _multi(at, "Locations").value == ["Station_A (9001)", "Station_B (9002)", "Station_C (9003)"]  # still picked
    _multi(at, "Locations").set_value(["Station_D (9004)"]).run()
    assert not at.exception and [w.value for w in at.warning] == ["SSP1-2.6: Station_D not in this run"]
    assert len(_data(at)[1]) == 1


@pytest.mark.usefixtures("private_config")
def test_global_scale_has_no_location_picker_and_one_group(tmp_path):
    at = _open(make_run(tmp_path))
    _multi(at, "Locations").set_value(["Station_B (9002)"]).run()
    _box(at, "Scale").set_value("global").run()
    assert not at.exception and not at.warning
    assert "Locations" not in [m.label for m in at.multiselect]
    _, rows = _data(at)
    assert {r["location_name"] for r in rows} == {"Global mean"} and len(rows) == 2
    _box(at, "Scale").set_value("local").run()
    assert _multi(at, "Locations").value == ["Station_B (9002)"]  # kept while the picker was away
    _box(at, "Scale").set_value("global").run()
    _box(at, "Component").set_value("sterodynamics").run()
    assert not at.exception and "vlm" not in _box(at, "Component").options


@pytest.mark.usefixtures("private_config")
def test_quantile_and_units_change_the_chart(tmp_path):
    at = _open(make_run(tmp_path))
    median = {r["experiment"] + str(r["location_id"]): r["value"] for r in _data(at)[1]}
    _box(at, "Quantile").set_value("95th percentile").run()
    spec, rows = _data(at)
    assert not at.exception and spec["title"].endswith("(wf1e, total, local, 95th percentile, mm)")
    assert all(r["value"] > median[r["experiment"] + str(r["location_id"])] for r in rows) and {r["quantile"] for r in rows} == {95}
    at.sidebar.selectbox(key="units").set_value("m").run()
    spec, rows = _data(at)
    assert spec["encoding"]["y"]["title"] == "RSL Change (m)" and set(r["units"] for r in rows) == {"m"}
    assert spec["encoding"]["tooltip"][2]["format"] == ".3f"


@pytest.mark.usefixtures("private_config")
def test_y_range_slider_starts_at_zero_and_drives_the_axis(tmp_path):
    at = _open(make_run(tmp_path))
    top = max(r["value"] for r in _data(at)[1])
    assert _y(at).value == pytest.approx((0, top * 1.05))  # like Bokeh: from 0 to just above the highest bar
    assert (_y(at).min, _y(at).max) == (-500, 4000)  # the Bokeh dashboard's slider limits, in mm
    _y(at).set_value((0.0, 300.0)).run()
    assert not at.exception and _data(at)[0]["encoding"]["y"]["scale"]["domain"] == [0, 300]
    at.sidebar.selectbox(key="units").set_value("cm").run()
    assert _y(at).value == pytest.approx((0, top * 1.05 / 10))  # starts over in the new units


@pytest.mark.usefixtures("private_config")
def test_year_follows_the_workflow_and_survives_while_offered(tmp_path):
    at = _open(make_run(tmp_path))
    assert _box(at, "Year").options[-1] == "2100"
    _box(at, "Workflow").set_value("wf4").run()
    assert not at.exception and _box(at, "Year").options[-1] == "2150" and _box(at, "Year").value == 2100
    _box(at, "Year").set_value(2150).run()
    assert {r["scenario"] for r in _data(at)[1]} == {"SSP1-2.6", "SSP5-8.5"}
    _box(at, "Workflow").set_value("wf1e").run()  # 2150 is not offered by wf1e: back to the default year
    assert _box(at, "Year").value == 2100
    _box(at, "Year").set_value(2050).run()
    _box(at, "Workflow").set_value("wf4").run()
    assert _box(at, "Year").value == 2050


@pytest.mark.usefixtures("private_config")
def test_deselecting_scenarios_or_locations_changes_the_bars_and_none_says_so(tmp_path):
    at = _open(make_run(tmp_path))
    _multi(at, "Scenarios").set_value(["ssp585"]).run()
    assert not at.exception and {r["scenario"] for r in _data(at)[1]} == {"SSP5-8.5"}
    _multi(at, "Locations").set_value(["Station_B (9002)"]).run()
    assert len(_data(at)[1]) == 1
    _multi(at, "Locations").set_value([]).run()
    assert not at.exception and not at.get("vega_lite_chart") and any("at least one location" in i.value for i in at.info)
    _multi(at, "Scenarios").set_value([]).run()
    assert not at.exception and any("at least one scenario" in i.value for i in at.info)


@pytest.mark.usefixtures("private_config")
def test_component_missing_at_a_scale_is_not_offered_there(tmp_path):
    at = _open(make_run(tmp_path))
    _box(at, "Component").set_value("vlm").run()
    assert _box(at, "Component").value == "vlm"
    _box(at, "Scale").set_value("global").run()
    assert not at.exception and _box(at, "Component").value == "total" and "vlm" not in _box(at, "Component").options


@pytest.mark.usefixtures("private_config")
def test_conflicting_ids_use_the_shared_banner_on_both_pages(tmp_path, monkeypatch):
    seen, real = [], ui.conflict_warning
    monkeypatch.setattr(ui, "conflict_warning", lambda conflicts: seen.append(list(conflicts)) or real(conflicts))
    root = make_run(tmp_path)
    _edit_lst(root, "ssp126", "Station_A", "Elsewhere")
    message = "ID 9001: 'Elsewhere' in ssp126 vs 'Station_A' in ssp585"
    at = _open(root)
    assert not at.exception and seen[-1] == [message]
    assert [w.value for w in at.warning] == ["1 location ID differs between the selected runs"]
    assert [t.value for t in at.expander[0].text] == [message]
    seen.clear()
    at.switch_page("views/table.py").run()
    assert not at.exception and seen[-1] == [message]
    assert [w.value for w in at.warning] == ["1 location ID differs between the selected runs"]
    _edit_lst(root, "ssp126", "Station_B", "Other_B")
    seen.clear()
    at = _open(root)
    assert [w.value for w in at.warning] == ["2 location IDs differ between the selected runs"] and len(seen[-1]) == 2
    _multi(at, "Scenarios").set_value(["ssp585"]).run()
    assert not at.warning and not at.expander and seen[-1] == []


@pytest.mark.usefixtures("private_config")
def test_unreadable_file_shows_one_warning_and_the_other_scenario_stays(tmp_path):
    root = make_run(tmp_path)
    bad = root / "coupling.ssp585" / "output" / "coupling.ssp585.total.workflow.wf1e.local.nc"
    bad.write_bytes(bytes(range(16)))
    at = _open(root)
    assert not at.exception
    assert len(at.warning) == 1 and bad.name in at.warning[0].value
    assert {r["scenario"] for r in _data(at)[1]} == {"SSP1-2.6"}


@pytest.mark.usefixtures("private_config")
def test_station_missing_from_one_component_file_warns_and_keeps_the_other_bars(tmp_path):
    root = make_run(tmp_path)
    broken = read_run(root).find("ssp585", "wf1e", "AIS", "local").files[0]
    _drop_last_station(broken)
    at = _open(root)
    _box(at, "Component").set_value("AIS").run()
    assert not at.exception
    assert len(at.warning) == 1 and broken.name in at.warning[0].value and "9004 is not in the file" in at.warning[0].value
    rows = _data(at)[1]
    assert len(rows) == 7 and not any(r["experiment"] == "ssp585" and r["location_id"] == 9004 for r in rows)


@pytest.mark.usefixtures("private_config")
def test_every_series_unreadable_says_so_instead_of_crashing(tmp_path):
    root = make_run(tmp_path)
    for exp in ("ssp126", "ssp585"):
        (root / f"coupling.{exp}" / "output" / f"coupling.{exp}.total.workflow.wf1e.local.nc").write_bytes(bytes(range(16)))
    at = _open(root, pick_all=False)  # it stops before the Locations box
    assert not at.exception and len(at.warning) == 2 and not at.get("vega_lite_chart")
    assert any("No years to show" in i.value for i in at.info)


@pytest.mark.usefixtures("private_config")
def test_exports_hold_the_bars_frame_and_every_control_changes_the_pdf(tmp_path, monkeypatch):
    seen, real = [], ui.export_buttons
    monkeypatch.setattr(ui, "export_buttons", lambda page, frame, chart, parts, settings: seen.append((page, frame, parts)) or real(page, frame, chart, parts, settings))
    at = _open(make_run(tmp_path))
    page, frame, _ = seen[-1]
    assert page == "bars" and list(frame.columns) == COLUMNS and len(frame) == 8 and set(frame.units) == {"mm"}
    labels = lambda: [b.label for b in at.download_button]
    changes = {
        "the scenarios": lambda: _multi(at, "Scenarios").set_value(["ssp585"]),
        "the workflow": lambda: _box(at, "Workflow").set_value("wf4"),
        "the component": lambda: _box(at, "Component").set_value("AIS"),
        "the scale": lambda: _box(at, "Scale").set_value("global"),
        "the year": lambda: _box(at, "Year").set_value(2050),
        "the quantile": lambda: _box(at, "Quantile").set_value("95th percentile"),
        "a y bound": lambda: _y(at).set_value((0.0, 300.0)),
    }
    for what, change in changes.items():
        at.button(key="bars.prepare_pdf").click().run()
        assert labels() == ["Excel", "Python", "Download PDF"], what
        change().run()
        assert not at.exception and labels() == ["Excel", "Python"], what
    at = _open(make_run(tmp_path / "again"))
    at.button(key="bars.prepare_pdf").click().run()
    _multi(at, "Locations").set_value(["Station_A (9001)", "Station_B (9002)"]).run()
    assert not at.exception and labels() == ["Excel", "Python"], "the locations"
    at.button(key="bars.prepare_pdf").click().run()
    assert labels() == ["Excel", "Python", "Download PDF"]
    at.sidebar.selectbox(key="units").set_value("cm").run()
    assert labels() == ["Excel", "Python"] and set(seen[-1][1].units) == {"cm"}


@pytest.mark.usefixtures("private_config")
def test_changing_run_folder_does_not_carry_old_choices(tmp_path):
    at = _open(make_run(tmp_path / "a"))
    _box(at, "Workflow").set_value("wf4").run()
    _box(at, "Scale").set_value("global").run()
    other = make_run(tmp_path / "b", experiments=("rco.LL.nz",), workflows=("wf1e", "wf2e"), n_stations=2)
    at.text_input(key="run_folder").set_value(str(other)).run()
    assert not at.exception
    assert _multi(at, "Scenarios").value == ["rco.LL.nz"] and _box(at, "Workflow").value == "wf1e" and _box(at, "Scale").value == "local"
    assert _multi(at, "Locations").value == []
    _multi(at, "Locations").set_value(_multi(at, "Locations").options).run()
    assert {r["scenario"] for r in _data(at)[1]} == {"rco.LL.nz"}
