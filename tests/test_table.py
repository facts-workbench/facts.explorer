import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from streamlit.testing.v1 import AppTest

from facts_explorer import ui
from facts_explorer.charts import table_chart
from facts_explorer.export import pdf_bytes
from facts_explorer.frames import table_display, table_frame
from facts_explorer.loader import load_quantiles
from facts_explorer.locations import haversine_km, location_conflicts, location_label, union_locations
from facts_explorer.readers import read_run
from tests.synthetic import make_run

APP = str(Path(__file__).parents[1] / "src" / "facts_explorer" / "app.py")
COLUMNS = ["experiment", "workflow", "component", "scale", "location_id", "location_name", "year",
           "p5", "p17", "p50", "p83", "p95", "units", "status"]


def _edit_lst(root, experiment, old, new):
    lst = root / f"coupling.{experiment}" / "location.lst"
    lst.write_text(lst.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")


def test_table_cells(tmp_path):
    cat = read_run(make_run(tmp_path))
    f = table_frame(cat, ["ssp126", "ssp585"], "wf4", "global", -1, 2100, "mm")
    tot = f[(f.component == "total") & (f.experiment == "ssp585")].iloc[0]
    assert tot.status == "ok" and tot.p17 < tot.p50 < tot.p83
    d = table_display(f)
    assert list(d.columns) == ["SSP1-2.6", "SSP5-8.5"] and "(" in d.loc["total", "SSP5-8.5"]


def test_table_frame_columns_rows_and_cell_text(tmp_path):
    cat = read_run(make_run(tmp_path))
    f = table_frame(cat, ["ssp126", "ssp585"], "wf4", "local", 9001, 2100, "mm")
    assert list(f.columns) == COLUMNS and set(f.units) == {"mm"}
    assert f.component.unique().tolist() == ["total", "AIS", "GrIS", "glaciers", "sterodynamics", "landwaterstorage", "vlm"]
    assert f.experiment.tolist()[:2] == ["ssp126", "ssp585"]
    row = f[(f.component == "AIS") & (f.experiment == "ssp126")].iloc[0]
    expected = load_quantiles(cat.find("ssp126", "wf4", "AIS", "local"), (9001,)).sel(years=2100).isel(locations=0).values
    assert [row.p5, row.p17, row.p50, row.p83, row.p95] == pytest.approx(list(expected))
    d = table_display(f)
    assert d.loc["AIS", "SSP1-2.6"] == f"{row.p50:.1f}\n({row.p17:.1f}, {row.p83:.1f})\n[{row.p5:.1f}, {row.p95:.1f}]"
    assert list(d.index) == f.component.unique().tolist()


def test_table_frame_spells_out_the_selection_in_every_row(tmp_path):
    cat = read_run(make_run(tmp_path))
    local = table_frame(cat, ["ssp126", "ssp585"], "wf4", "local", 9002, 2050, "cm")
    selection = {"workflow": "wf4", "scale": "local", "location_id": 9002, "location_name": "Station_B", "year": 2050,
                 "units": "cm"}
    assert {col: set(local[col]) for col in selection} == {col: {value} for col, value in selection.items()}
    vlm = table_frame(cat, ["ssp585"], "wf1e", "global", -1, 2100, "mm")  # a "not available" row carries it as well
    assert set(vlm.status) == {"ok", "not available"}
    assert [set(vlm[col]) for col in ("scale", "location_id", "location_name", "year")] == [
        {"global"}, {-1}, {"Global mean"}, {2100}]


def test_table_frame_units_and_digits(tmp_path):
    cat = read_run(make_run(tmp_path))
    mm = table_frame(cat, ["ssp585"], "wf4", "global", -1, 2100, "mm")
    cm = table_frame(cat, ["ssp585"], "wf4", "global", -1, 2100, "cm")
    m = table_frame(cat, ["ssp585"], "wf4", "global", -1, 2100, "m")
    ok = mm.status == "ok"
    assert cm.p50[ok].to_numpy() == pytest.approx(mm.p50[ok].to_numpy() / 10)
    assert m.p50[ok].to_numpy() == pytest.approx(mm.p50[ok].to_numpy() / 1000) and set(m.units) == {"m"}
    decimals = lambda f: len(table_display(f).loc["total", "SSP5-8.5"].split("\n")[0].split(".")[1])
    assert (decimals(mm), decimals(cm), decimals(m)) == (1, 2, 4)  # the Bokeh dashboard's 0.1 mm in every unit


def test_table_frame_leaves_the_cached_loader_result_alone(tmp_path):
    cat = read_run(make_run(tmp_path))
    series = cat.find("ssp585", "wf4", "total", "global")
    before = load_quantiles(series, (-1,)).values.copy()
    table_frame(cat, ["ssp585"], "wf4", "global", -1, 2100, "m")
    assert np.array_equal(load_quantiles(series, (-1,)).values, before)


def test_table_frame_year_missing_for_the_short_series(tmp_path):
    """wf1e: total, AIS, GrIS and glaciers end in 2100; sterodynamics and land water run to 2150; vlm has no global file."""
    cat = read_run(make_run(tmp_path))
    f = table_frame(cat, ["ssp585"], "wf1e", "global", -1, 2150, "mm")
    status = dict(zip(f.component, f.status))
    assert status == {"total": "no data for this year", "AIS": "no data for this year", "GrIS": "no data for this year",
                      "glaciers": "no data for this year", "sterodynamics": "ok", "landwaterstorage": "ok",
                      "vlm": "not available"}
    assert f[f.status != "ok"][["p5", "p17", "p50", "p83", "p95"]].isna().all().all()


def test_vlm_global_not_available(tmp_path):
    f = table_frame(read_run(make_run(tmp_path)), ["ssp585"], "wf1e", "global", -1, 2100, "mm")
    assert f[f.component == "vlm"].status.iloc[0] == "not available"
    assert table_display(f).loc["vlm", "SSP5-8.5"] == "not available"


def test_station_absent_from_files_is_not_in_this_run(tmp_path):
    root = make_run(tmp_path, stations_per_experiment={"ssp126": 3})
    f = table_frame(read_run(root), ["ssp126", "ssp585"], "wf1e", "local", 9004, 2100, "mm")
    assert set(f[f.experiment == "ssp126"].status) == {"not in this run"}
    assert set(f[f.experiment == "ssp585"].status) == {"ok"}


def test_station_missing_from_location_lst_keeps_data(tmp_path):
    root = make_run(tmp_path)
    lst = root / "coupling.ssp126" / "location.lst"
    lst.write_text("".join(l + "\n" for l in lst.read_text(encoding="utf-8").splitlines()[:3]), encoding="utf-8")
    cat = read_run(root)
    assert [l.name for l in cat.locations["ssp126"]][-1] == "9004"
    f = table_frame(cat, ["ssp126"], "wf1e", "local", 9004, 2100, "mm")
    assert set(f.status) == {"ok"}


def test_all_nan_station_is_no_data_never_zero(tmp_path):
    cat = read_run(make_run(tmp_path, nan_station=True))
    f = table_frame(cat, ["ssp585"], "wf1e", "local", 9004, 2100, "mm")
    assert set(f.status) == {"no data"} and f[["p5", "p17", "p50", "p83", "p95"]].isna().all().all()
    assert set(table_display(f)["SSP5-8.5"]) == {"no data"}


def test_unreadable_file_is_no_data_and_the_error_is_kept_once(tmp_path):
    root = make_run(tmp_path)
    cat = read_run(root)
    cat.find("ssp585", "wf1e", "total", "global").files[0].write_bytes(bytes(range(16)))
    f = table_frame(cat, ["ssp126", "ssp585"], "wf1e", "global", -1, 2100, "mm")
    assert f[(f.component == "total") & (f.experiment == "ssp585")].status.iloc[0] == "no data"
    assert f[(f.component == "total") & (f.experiment == "ssp126")].status.iloc[0] == "ok"
    assert f[(f.component == "AIS") & (f.experiment == "ssp585")].status.iloc[0] == "ok"
    assert len(f.attrs["errors"]) == 1 and "total.workflow.wf1e.global.nc" in f.attrs["errors"][0]
    assert table_frame(cat, ["ssp126"], "wf1e", "global", -1, 2100, "mm").attrs["errors"] == []


def _drop_last_station(path):
    """Rewrite one component file without its last station (9004), as a real run can leave it."""
    with xr.open_dataset(path) as ds:
        short = ds.isel(locations=slice(0, -1)).load()
    short.to_netcdf(path)


def test_station_missing_from_one_component_file_is_no_data_for_that_cell_only(tmp_path):
    root = make_run(tmp_path)
    cat = read_run(root)
    broken = cat.find("ssp585", "wf1e", "AIS", "local").files[0]
    _drop_last_station(broken)
    assert 9004 in [loc.id for loc in cat.locations["ssp585"]]
    f = table_frame(cat, ["ssp126", "ssp585"], "wf1e", "local", 9004, 2100, "mm")
    bad = f[(f.component == "AIS") & (f.experiment == "ssp585")].iloc[0]
    assert bad.status == "no data" and bad[["p5", "p17", "p50", "p83", "p95"]].isna().all()
    assert set(f.status[~((f.component == "AIS") & (f.experiment == "ssp585"))]) == {"ok"}
    assert len(f.attrs["errors"]) == 1 and broken.name in f.attrs["errors"][0] and "9004 is not in the file" in f.attrs["errors"][0]


def test_experiments_with_the_same_scenario_label_keep_unique_columns(tmp_path):
    cat = read_run(make_run(tmp_path, experiments=("ssp126", "ssp585", "ssp585.io"), workflows=("wf1e",)))
    f = table_frame(cat, ["ssp126", "ssp585", "ssp585.io"], "wf1e", "global", -1, 2100, "mm")
    d = table_display(f)
    assert list(d.columns) == ["SSP1-2.6", "ssp585", "ssp585.io"] and d.columns.is_unique
    assert "(" in d.loc["total", "ssp585"] and "(" in d.loc["total", "ssp585.io"]
    assert d.loc["total", "ssp585"] != d.loc["total", "ssp585.io"]


def test_union_locations_by_id_first_seen_name_sorted_by_name(tmp_path):
    root = make_run(tmp_path, stations_per_experiment={"ssp126": 2, "ssp585": 4})
    _edit_lst(root, "ssp585", "Station_A", "Zed")
    cat = read_run(root)
    assert [(l.id, l.name) for l in union_locations(cat, ["ssp126", "ssp585"])] == [
        (9001, "Station_A"), (9002, "Station_B"), (9003, "Station_C"), (9004, "Station_D")]
    assert [(l.id, l.name) for l in union_locations(cat, ["ssp585", "ssp126"])] == [
        (9002, "Station_B"), (9003, "Station_C"), (9004, "Station_D"), (9001, "Zed")]
    assert union_locations(cat, []) == []


def test_conflicting_id_is_reported(tmp_path):
    root = make_run(tmp_path)
    lst = root / "coupling.ssp126" / "location.lst"
    lst.write_text(lst.read_text(encoding="utf-8").replace("Station_A", "Elsewhere"), encoding="utf-8")
    msgs = location_conflicts(read_run(root), ["ssp126", "ssp585"])
    assert len(msgs) == 1 and "9001" in msgs[0] and "Elsewhere" in msgs[0]
    assert msgs == ["ID 9001: 'Elsewhere' in ssp126 vs 'Station_A' in ssp585"]
    assert location_conflicts(read_run(root), ["ssp126"]) == []


def test_matching_ids_with_the_same_name_and_place_are_no_conflict(tmp_path):
    assert location_conflicts(read_run(make_run(tmp_path)), ["ssp126", "ssp585"]) == []


def test_same_name_but_coordinates_over_one_km_apart_is_a_conflict(tmp_path):
    near, far = make_run(tmp_path / "near"), make_run(tmp_path / "far")
    _edit_lst(near, "ssp126", "\t10.0\t70.0", "\t10.005\t70.0")  # 0.56 km
    _edit_lst(far, "ssp126", "\t10.0\t70.0", "\t10.5\t70.0")  # 55.6 km
    assert location_conflicts(read_run(near), ["ssp126", "ssp585"]) == []
    assert location_conflicts(read_run(far), ["ssp126", "ssp585"]) == [
        "ID 9001: 'Station_A' in ssp126 vs 'Station_A' in ssp585 (55.6 km apart)"]


def test_one_message_per_conflicting_id(tmp_path):
    root = make_run(tmp_path, experiments=("ssp126", "ssp245", "ssp585"))
    _edit_lst(root, "ssp245", "Station_A", "Other_A")
    _edit_lst(root, "ssp585", "Station_A", "Third_A")
    _edit_lst(root, "ssp585", "Station_B", "Third_B")
    msgs = location_conflicts(read_run(root), ["ssp126", "ssp245", "ssp585"])
    assert msgs == ["ID 9001: 'Station_A' in ssp126 vs 'Other_A' in ssp245",
                    "ID 9002: 'Station_B' in ssp126 vs 'Third_B' in ssp585"]


def test_haversine():
    assert haversine_km(0, 0, 0, 1) == pytest.approx(111.19, abs=0.1)
    assert haversine_km(10, 70, 10, 70) == 0
    assert haversine_km(0, 0, 0, 180) == pytest.approx(20015.1, abs=1)  # antipodal, no domain error


def test_nan_coordinates_are_not_comparable(tmp_path):
    assert np.isnan(haversine_km(float("nan"), 70, 10, 70)) and np.isnan(haversine_km(10, 70, 10, float("nan")))
    root = make_run(tmp_path)
    _edit_lst(root, "ssp126", "\t10.0\t70.0", "\tnan\t70.0")
    assert location_conflicts(read_run(root), ["ssp126", "ssp585"]) == []
    assert location_conflicts(read_run(root), ["ssp585", "ssp126"]) == []
    _edit_lst(root, "ssp126", "Station_A", "Elsewhere")  # the names are still compared
    assert location_conflicts(read_run(root), ["ssp126", "ssp585"]) == ["ID 9001: 'Elsewhere' in ssp126 vs 'Station_A' in ssp585"]


def test_location_label_is_the_name_with_the_id_unless_the_name_is_the_id(tmp_path):
    cat = read_run(make_run(tmp_path))
    assert location_label(cat.locations["ssp126"][0]) == "Station_A (9001)"
    assert location_label(type(cat.locations["ssp126"][0])(9004, "9004", 5.0, 80.0)) == "9004"


def test_table_chart_inline_data_and_pdf(tmp_path):
    cat = read_run(make_run(tmp_path))
    display = table_display(table_frame(cat, ["ssp126", "ssp585"], "wf1e", "global", -1, 2100, "mm"))
    chart = table_chart(display, "wf1e, global, 2100 (mm)")
    spec = chart.to_dict()
    assert '"url"' not in json.dumps(spec) and spec["mark"]["type"] == "text" and spec["title"] == "wf1e, global, 2100 (mm)"
    cells = {(row["component"], row["scenario"]): row["text"] for row in spec["datasets"][spec["data"]["name"]]}
    assert cells[("total", "SSP5-8.5")] == display.loc["total", "SSP5-8.5"] and cells[("vlm", "SSP1-2.6")] == "not available"
    assert len(cells) == display.size
    assert spec["encoding"]["y"]["sort"] == display.index.tolist() and spec["encoding"]["x"]["sort"] == display.columns.tolist()
    assert pdf_bytes(chart)[:4] == b"%PDF"


def _open(root):
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["run_folder"] = str(root)
    at.run()
    return at.switch_page("views/table.py").run()


def _box(at, label):
    return next(b for b in at.selectbox if b.label == label)


def _table(at):
    """The page's HTML table as a DataFrame of cell texts (line breaks back to newlines); None when there is none."""
    html = next((m.value for m in at.markdown if m.value.startswith("<table>")), None)
    if html is None:
        return None
    clean = lambda c: re.sub(r"</?(b|code)>", "", c).replace("<br>", "\n")
    head, *body = [[clean(c) for c in re.findall(r"<t[hd]>(.*?)</t[hd]>", row)] for row in re.findall(r"<tr>(.*?)</tr>", html)]
    return pd.DataFrame([r[1:] for r in body], index=[r[0] for r in body], columns=head[1:])


def _scenarios(at):
    return next(m for m in at.sidebar.multiselect if m.label == "Scenarios")


@pytest.mark.usefixtures("private_config")
def test_table_page_defaults(tmp_path):
    at = _open(make_run(tmp_path))
    assert not at.exception and not at.warning
    assert not at.main.multiselect and _scenarios(at).value == ["ssp126", "ssp585"]  # the scenarios come from the sidebar
    assert [(_box(at, l).label, _box(at, l).value) for l in ("Workflow", "Scale", "Location", "Year")] == [
        ("Workflow", "wf1e"), ("Scale", "global"), ("Location", "Global mean"), ("Year", 2100)]
    assert _box(at, "Scale").options == ["Global Mean SL", "Local RSL"] and _box(at, "Location").options == ["Global mean"]
    assert _box(at, "Workflow").options[0] == "wf1e - emulandice AIS+GrIS, emulandice glaciers (to 2100)"  # Bokeh's labels
    table = _table(at)
    assert list(table.columns) == ["SSP1-2.6", "SSP5-8.5"] and table.index.tolist()[0] == "total" and len(table) == 7
    assert table.loc["vlm", "SSP5-8.5"] == "not available" and "(" in table.loc["total", "SSP5-8.5"]
    assert "Each cell: median, (17th, 83rd) and [5th, 95th] percentile, in mm (1 decimals, as in the Bokeh dashboard)." in [
        c.value for c in at.caption]
    assert table.loc["total", "SSP5-8.5"].count("\n") == 2  # three lines: median, (17th, 83rd), [5th, 95th]
    assert [b.label for b in at.download_button] == ["Excel", "Python"]


@pytest.mark.usefixtures("private_config")
def test_table_page_local_scale_lists_the_sidebar_station_list(tmp_path):
    at = _open(make_run(tmp_path, stations_per_experiment={"ssp126": 3, "ssp585": 4}))
    _box(at, "Scale").set_value("local").run()
    assert not at.exception
    assert _box(at, "Location").options == ["Station_A (9001)", "Station_B (9002)", "Station_C (9003)"]  # ssp126's list
    next(b for b in at.sidebar.selectbox if b.label == "Station list").set_value("ssp585").run()
    assert len(_box(at, "Location").options) == 4
    _box(at, "Location").set_value("Station_D (9004)").run()
    table = _table(at)
    assert set(table["SSP1-2.6"]) == {"not in this run"} and "(" in table.loc["vlm", "SSP5-8.5"]


@pytest.mark.usefixtures("private_config")
def test_units_change_the_numbers_and_the_caption(tmp_path):
    at = _open(make_run(tmp_path))
    mm = _table(at).loc["total", "SSP5-8.5"]
    at.sidebar.selectbox(key="units").set_value("m").run()
    assert not at.exception and _table(at).loc["total", "SSP5-8.5"] != mm
    assert any("in m (4 decimals" in c.value for c in at.caption)
    assert len(_table(at).loc["total", "SSP5-8.5"].split("\n")[0].split(".")[1]) == 4


@pytest.mark.usefixtures("private_config")
def test_year_beyond_a_series_says_so_and_the_year_survives_a_workflow_change(tmp_path):
    at = _open(make_run(tmp_path))
    assert _box(at, "Year").options[-1] == "2100"
    _box(at, "Workflow").set_value("wf4").run()
    assert not at.exception and _box(at, "Year").options[-1] == "2150" and _box(at, "Year").value == 2100
    _box(at, "Year").set_value(2150).run()
    _box(at, "Workflow").set_value("wf1e").run()  # 2150 is not offered by wf1e: back to the default year
    assert _box(at, "Year").value == 2100
    _box(at, "Year").set_value(2050).run()
    _box(at, "Workflow").set_value("wf4").run()
    assert _box(at, "Year").value == 2050


@pytest.mark.usefixtures("private_config")
def test_deselecting_scenarios_changes_the_columns_and_none_says_so(tmp_path):
    at = _open(make_run(tmp_path))
    _scenarios(at).set_value(["ssp585"]).run()
    assert not at.exception and list(_table(at).columns) == ["SSP5-8.5"]
    _scenarios(at).set_value([]).run()
    assert not at.exception and _table(at) is None and any("at least one scenario" in i.value for i in at.info)


@pytest.mark.usefixtures("private_config")
def test_sidebar_components_choose_the_rows(tmp_path):
    at = _open(make_run(tmp_path))
    next(m for m in at.sidebar.multiselect if m.label == "Components").set_value(["GrIS", "total"]).run()
    assert not at.exception and list(_table(at).index) == ["total", "GrIS"]  # component order, not click order


@pytest.mark.usefixtures("private_config")
def test_conflicting_ids_are_one_warning_with_the_messages_in_an_expander(tmp_path):
    root = make_run(tmp_path)
    _edit_lst(root, "ssp126", "Station_A", "Elsewhere")
    at = _open(root)
    assert not at.exception and [w.value for w in at.warning] == ["1 location ID differs between the selected runs"]
    assert [t.value for t in at.expander[0].text] == ["ID 9001: 'Elsewhere' in ssp126 vs 'Station_A' in ssp585"]
    _edit_lst(root, "ssp126", "Station_B", "Other_B")
    at = _open(root)
    assert [w.value for w in at.warning] == ["2 location IDs differ between the selected runs"]
    assert [t.value for t in at.expander[0].text] == ["ID 9001: 'Elsewhere' in ssp126 vs 'Station_A' in ssp585",
                                                      "ID 9002: 'Other_B' in ssp126 vs 'Station_B' in ssp585"]
    _scenarios(at).set_value(["ssp585"]).run()
    assert not at.warning and not at.expander


@pytest.mark.usefixtures("private_config")
def test_unreadable_file_shows_one_warning_and_no_data_cell(tmp_path):
    root = make_run(tmp_path)
    (root / "coupling.ssp585" / "output" / "coupling.ssp585.total.workflow.wf1e.global.nc").write_bytes(bytes(range(16)))
    at = _open(root)
    assert not at.exception
    assert len(at.warning) == 1 and "total.workflow.wf1e.global.nc" in at.warning[0].value
    table = _table(at)
    assert table.loc["total", "SSP5-8.5"] == "no data" and "(" in table.loc["total", "SSP1-2.6"]
    assert "(" in table.loc["AIS", "SSP5-8.5"]


@pytest.mark.usefixtures("private_config")
def test_station_missing_from_one_component_file_shows_one_warning_and_a_no_data_cell(tmp_path):
    root = make_run(tmp_path)
    broken = read_run(root).find("ssp585", "wf1e", "AIS", "local").files[0]
    _drop_last_station(broken)
    at = _open(root)
    _box(at, "Scale").set_value("local").run()
    _box(at, "Location").set_value("Station_D (9004)").run()
    assert not at.exception
    assert len(at.warning) == 1 and broken.name in at.warning[0].value and "9004 is not in the file" in at.warning[0].value
    table = _table(at)
    assert table.loc["AIS", "SSP5-8.5"] == "no data" and "(" in table.loc["AIS", "SSP1-2.6"]
    assert "(" in table.loc["total", "SSP5-8.5"] and "(" in table.loc["GrIS", "SSP5-8.5"]


@pytest.mark.usefixtures("private_config")
def test_every_total_unreadable_says_so_instead_of_crashing(tmp_path):
    root = make_run(tmp_path)
    for exp in ("ssp126", "ssp585"):
        (root / f"coupling.{exp}" / "output" / f"coupling.{exp}.total.workflow.wf1e.global.nc").write_bytes(bytes(range(16)))
    at = _open(root)
    assert not at.exception and len(at.warning) == 2 and _table(at) is None
    assert any("No years to show" in i.value for i in at.info)


@pytest.mark.usefixtures("private_config")
def test_exports_hold_the_long_frame_and_every_control_changes_the_pdf(tmp_path, monkeypatch):
    seen, real = [], ui.export_buttons
    monkeypatch.setattr(ui, "export_buttons", lambda page, frame, chart, parts, settings: seen.append((page, frame, parts)) or real(page, frame, chart, parts, settings))
    at = _open(make_run(tmp_path))
    page, frame, _ = seen[-1]
    assert page == "table" and list(frame.columns) == COLUMNS and len(frame) == 14 and set(frame.units) == {"mm"}
    labels = lambda: [b.label for b in at.download_button]
    changes = {
        "the scenarios": lambda: _scenarios(at).set_value(["ssp585"]),
        "the workflow": lambda: _box(at, "Workflow").set_value("wf4"),
        "the scale": lambda: _box(at, "Scale").set_value("local"),
        "the location": lambda: _box(at, "Location").set_value("Station_B (9002)"),
        "the year": lambda: _box(at, "Year").set_value(2050),
    }
    for what, change in changes.items():
        at.button(key="table.prepare_pdf").click().run()
        assert labels() == ["Excel", "Python", "Download PDF"], what
        change().run()
        assert not at.exception and labels() == ["Excel", "Python"], what
    at.button(key="table.prepare_pdf").click().run()
    assert labels() == ["Excel", "Python", "Download PDF"]
    at.sidebar.selectbox(key="units").set_value("cm").run()
    assert labels() == ["Excel", "Python"] and set(seen[-1][1].units) == {"cm"}


@pytest.mark.usefixtures("private_config")
def test_changing_run_folder_does_not_carry_old_choices(tmp_path):
    at = _open(make_run(tmp_path / "a"))
    _box(at, "Workflow").set_value("wf4").run()
    _box(at, "Scale").set_value("local").run()
    other = make_run(tmp_path / "b", experiments=("rco.LL.nz",), workflows=("wf1e", "wf2e"), n_stations=2)
    at.text_input(key="run_folder").set_value(str(other)).run()
    assert not at.exception
    assert _scenarios(at).value == ["rco.LL.nz"] and _box(at, "Workflow").value == "wf1e" and _box(at, "Scale").value == "global"
    assert list(_table(at).columns) == ["rco.LL.nz"]
