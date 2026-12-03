import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from streamlit.testing.v1 import AppTest

from facts_explorer import export, readers, ui
from facts_explorer.charts import lines_chart
from facts_explorer.frames import Slot, default_y_range, lines_frame
from facts_explorer.loader import load_quantiles
from facts_explorer.readers import read_run
from tests.synthetic import make_run

APP = str(Path(__file__).parents[1] / "src" / "facts_explorer" / "app.py")
ROW = ("Workflow", "Scenario", "Component", "Scale", "Location")  # left to right, as in the Bokeh dashboard


def test_lines_frame_values_and_units(tmp_path):
    cat = read_run(make_run(tmp_path))
    mm, _ = lines_frame(cat, [Slot("ssp585", "wf1f", "total", "local", 9001)], "17-83", "mm")
    cm, _ = lines_frame(cat, [Slot("ssp585", "wf1f", "total", "local", 9001)], "17-83", "cm")
    assert cm["p50"].iloc[-1] == pytest.approx(mm["p50"].iloc[-1] / 10)
    assert (mm["lo"] == mm["p17"]).all() and (mm["hi"] == mm["p83"]).all()


def test_lines_frame_columns_and_line_label(tmp_path):
    cat = read_run(make_run(tmp_path))
    f, _ = lines_frame(cat, [Slot("ssp585", "wf1e", "total", "local", 9001), Slot("ssp126", "wf1e", "AIS", "global", -1)],
                       "5-95", "m")
    assert list(f.columns) == ["line", "experiment", "scenario", "workflow", "component", "scale", "location_id", "location_name",
                               "year", "p5", "p17", "p50", "p83", "p95", "lo", "hi", "units"]
    assert f["line"].unique().tolist() == ["Line 1: SSP5-8.5 - total - Station_A", "Line 2: SSP1-2.6 - AIS - Global mean"]
    assert f["scenario"].unique().tolist() == ["SSP5-8.5", "SSP1-2.6"]
    assert (f["lo"] == f["p5"]).all() and (f["hi"] == f["p95"]).all() and set(f["units"]) == {"m"}


def test_lines_frame_leaves_the_cached_loader_result_alone(tmp_path):
    cat = read_run(make_run(tmp_path))
    series = cat.find("ssp585", "wf1f", "total", "local")
    before = load_quantiles(series, (9001,)).values.copy()
    lines_frame(cat, [Slot("ssp585", "wf1f", "total", "local", 9001)], "17-83", "cm")
    assert np.array_equal(load_quantiles(series, (9001,)).values, before)


def test_lines_frame_series_with_different_end_years(tmp_path):
    cat = read_run(make_run(tmp_path))
    f, _ = lines_frame(cat, [Slot("ssp585", "wf1e", "total", "global", -1), Slot("ssp585", "wf4", "total", "global", -1)], "5-95", "mm")
    ends = f.groupby("workflow")["year"].max().to_dict()
    assert ends == {"wf1e": 2100, "wf4": 2150}


def test_unavailable_slot_gives_message_not_rows(tmp_path):
    cat = read_run(make_run(tmp_path))
    f, msgs = lines_frame(cat, [Slot("ssp585", "wf1e", "vlm", "global", -1)], "17-83", "mm")
    assert f.empty and msgs == ["Line 1: vlm is not available at global scale"]


def test_hidden_slot_has_no_rows(tmp_path):
    cat = read_run(make_run(tmp_path))
    f, _ = lines_frame(cat, [Slot("ssp585", "wf1e", "total", "local", 9001, show=False)], "17-83", "mm")
    assert f.empty


def test_slot_with_unknown_location_gives_message_not_a_crash(tmp_path):
    cat = read_run(make_run(tmp_path, experiments=("ssp126", "ssp585"), stations_per_experiment={"ssp126": 2, "ssp585": 4}))
    f, msgs = lines_frame(cat, [Slot("ssp126", "wf1e", "total", "local", 9004), Slot("ssp585", "wf1e", "total", "local", 9004)],
                          "17-83", "mm")
    assert msgs == ["Line 1: location 9004 is not in ssp126"] and f["line"].unique().tolist() == [
        "Line 2: SSP5-8.5 - total - Station_D"]


def test_experiments_with_the_same_scenario_label_stay_two_lines(tmp_path):
    cat = read_run(make_run(tmp_path, experiments=("ssp585", "ssp585.io"), workflows=("wf1e",)))
    f, msgs = lines_frame(cat, [Slot("ssp585", "wf1e", "total", "global", -1), Slot("ssp585.io", "wf1e", "total", "global", -1)],
                          "17-83", "mm")
    assert not msgs and f["line"].nunique() == 2
    by_line = f.groupby("line")
    assert by_line["experiment"].unique().map(list).tolist() == [["ssp585"], ["ssp585.io"]]
    assert by_line["year"].apply(lambda y: y.is_unique).all() and by_line.size().nunique() == 1
    assert not (f[f["experiment"] == "ssp585"]["p50"].to_numpy() == f[f["experiment"] == "ssp585.io"]["p50"].to_numpy()).all()


def test_line_labels_spell_out_the_experiment_when_two_share_a_scenario(tmp_path):
    cat = read_run(make_run(tmp_path, experiments=("ssp126", "ssp585", "ssp585.io"), workflows=("wf1e",)))
    slots = [Slot("ssp585", "wf1e", "total", "global", -1), Slot("ssp585.io", "wf1e", "total", "global", -1),
             Slot("ssp126", "wf1e", "total", "global", -1)]
    f, _ = lines_frame(cat, slots, "17-83", "mm")
    assert f["line"].unique().tolist() == ["Line 1: ssp585 - total - Global mean", "Line 2: ssp585.io - total - Global mean",
                                           "Line 3: SSP1-2.6 - total - Global mean"]
    hidden = [Slot("ssp585", "wf1e", "total", "global", -1), Slot("ssp585.io", "wf1e", "total", "global", -1, show=False)]
    f, _ = lines_frame(cat, hidden, "17-83", "mm")  # only the lines on show are told apart
    assert f["line"].unique().tolist() == ["Line 1: SSP5-8.5 - total - Global mean"]


def test_identical_slots_are_two_lines_not_one_doubled_line(tmp_path):
    cat = read_run(make_run(tmp_path))
    slot = Slot("ssp585", "wf1e", "total", "local", 9001)
    f, _ = lines_frame(cat, [slot, slot], "17-83", "mm")
    years = len(f) // 2
    assert f["line"].unique().tolist() == ["Line 1: SSP5-8.5 - total - Station_A", "Line 2: SSP5-8.5 - total - Station_A"]
    assert f.groupby("line")["year"].apply(lambda y: y.is_unique).all() and f.groupby("line").size().tolist() == [years, years]


def test_hidden_slots_still_count_in_the_line_number(tmp_path):
    cat = read_run(make_run(tmp_path))
    f, msgs = lines_frame(cat, [Slot("ssp585", "wf1e", "total", "local", 9001, show=False),
                                Slot("ssp585", "wf1e", "vlm", "global", -1), Slot("ssp126", "wf1e", "AIS", "global", -1)],
                          "17-83", "mm")
    assert msgs == ["Line 2: vlm is not available at global scale"]
    assert f["line"].unique().tolist() == ["Line 3: SSP1-2.6 - AIS - Global mean"]


def _with_empty_experiment(root):
    """An experiment folder that sorts first but holds no sea-level file."""
    out = root / "coupling.aaa" / "output"
    out.mkdir(parents=True)
    xr.Dataset({"temperature": (("x",), [1.0])}).to_netcdf(out / "coupling.aaa.other.nc")
    return root


def test_experiment_without_series_gives_a_message(tmp_path):
    cat = read_run(_with_empty_experiment(make_run(tmp_path)))
    assert cat.experiments()[0] == "aaa"
    f, msgs = lines_frame(cat, [Slot("aaa", "wf1e", "total", "local", 9001)], "17-83", "mm")
    assert f.empty and msgs == ["Line 1: aaa has no plottable series"]


def test_unreadable_file_becomes_a_line_message(tmp_path):
    root = make_run(tmp_path)
    cat = read_run(root)
    cat.find("ssp585", "wf1e", "total", "global").files[0].write_bytes(bytes(range(16)))
    f, msgs = lines_frame(cat, [Slot("ssp585", "wf1e", "total", "global", -1), Slot("ssp126", "wf1e", "total", "global", -1)],
                          "17-83", "mm")
    assert len(msgs) == 1 and msgs[0].startswith("Line 1: ") and "total.workflow.wf1e.global.nc" in msgs[0]
    assert f["experiment"].unique().tolist() == ["ssp126"]


def test_all_nan_location_is_no_data_not_zero(tmp_path):
    cat = read_run(make_run(tmp_path, nan_station=True))
    f, msgs = lines_frame(cat, [Slot("ssp585", "wf1e", "total", "local", 9004), Slot("ssp585", "wf1e", "total", "local", 9001)],
                          "17-83", "mm")
    assert msgs == ["Line 1: no data at Station_D"] and f["location_id"].unique().tolist() == [9001]


def test_lines_chart_inline_data_and_pdf(tmp_path):
    from facts_explorer.export import pdf_bytes
    cat = read_run(make_run(tmp_path))
    f, _ = lines_frame(cat, [Slot("ssp126", "wf1e", "AIS", "local", 9002)], "17-83", "mm")
    ch = lines_chart(f, {"ssp126": "#173c66"}, (2020, 2150), (0.0, 200.0))
    assert '"url"' not in json.dumps(ch.to_dict()) and pdf_bytes(ch)[:4] == b"%PDF"


def test_lines_chart_colours_by_experiment_and_styles_by_component_like_bokeh(tmp_path):
    cat = read_run(make_run(tmp_path))
    slots = [Slot("ssp126", "wf1e", "AIS", "global", -1), Slot("ssp585", "wf1e", "total", "global", -1),
             Slot("ssp126", "wf1e", "glaciers", "global", -1)]
    f, _ = lines_frame(cat, slots, "17-83", "mm")
    spec = lines_chart(f, {"ssp126": "#173c66", "ssp585": "#951b1e"}, (2020, 2100), (0, 500)).to_dict()
    line = next(layer for layer in spec["layer"] if layer["mark"]["type"] == "line")
    markers = next(layer for layer in spec["layer"] if layer["mark"]["type"] == "point" and "shape" in layer["encoding"])
    assert line["encoding"]["color"]["scale"] == {"domain": f["line"].unique().tolist(),
                                                  "range": ["#173c66", "#951b1e", "#173c66"]}
    assert line["encoding"]["strokeDash"]["scale"]["range"] == [[], [6, 4], []]  # AIS solid, total dashed
    assert markers["encoding"]["shape"]["scale"]["range"][2] == "circle"  # glaciers as circles, as in Bokeh
    assert line["transform"][0]["filter"]["oneOf"] == ["solid", "dashed", "dotted"]
    assert markers["transform"][0]["filter"]["oneOf"] == ["circle", "diamond", "asterisk", "triangle"]
    assert line["encoding"]["x"]["scale"]["domain"] == [2020, 2100]
    assert line["encoding"]["y"]["scale"] == {"domain": [0, 500]}
    assert line["encoding"]["color"]["legend"]["orient"] == "top-left"
    assert line["encoding"]["color"]["legend"]["labelColor"] == "black"  # white box: the dark theme's text is light
    assert spec["title"] == "Interactive sea-level projections"


def test_lines_chart_labels_only_years_that_are_in_the_data(tmp_path):
    cat = read_run(make_run(tmp_path))  # decadal years, 2020 to 2150
    f, _ = lines_frame(cat, [Slot("ssp585", "wf1e", "total", "global", -1)], "17-83", "mm")
    spec = lines_chart(f, {"ssp585": "#951b1e"}, (2030, 2100), (0, 500)).to_dict()
    axes = {json.dumps(layer["encoding"]["x"]["axis"]) for layer in spec["layer"]}
    assert len(axes) == 1  # every layer shares the one year axis
    assert json.loads(axes.pop())["values"] == [2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100]


def _open(root):
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["run_folder"] = str(root)
    at.run()
    return at.switch_page("views/lines.py").run()


def _hover_spec(tmp_path, units="mm", band="17-83"):
    """Spec of a two-line chart plus its layers by role: (spec, area, line, hover)."""
    cat = read_run(make_run(tmp_path))
    f, _ = lines_frame(cat, [Slot("ssp126", "wf1e", "AIS", "global", -1), Slot("ssp585", "wf1e", "total", "local", 9001)], band, units)
    spec = lines_chart(f, {"ssp126": "#173c66", "ssp585": "#951b1e"}, (2020, 2100), (0, 500), band).to_dict()
    layers = {layer["mark"]["type"]: layer for layer in spec["layer"] if "tooltip" not in layer["encoding"]}
    hover = next(layer for layer in spec["layer"] if "tooltip" in layer["encoding"])
    return spec, layers["area"], layers["line"], hover


def test_hover_shows_the_median_and_band_of_the_nearest_point_only(tmp_path):
    spec, area, line, hover = _hover_spec(tmp_path)
    assert area["mark"]["tooltip"] is False and "tooltip" not in area["encoding"]
    assert line["mark"]["tooltip"] is False and "tooltip" not in line["encoding"]
    tips = [(t["field"], t["title"], t.get("format")) for t in hover["encoding"]["tooltip"]]
    assert tips == [("location_name", "Location", ""), ("scenario", "Scenario", ""), ("workflow", "Workflow", ""),
                    ("component", "Component", ""), ("year", "Year", "d"), ("p50", "Median (mm)", ".1f"),
                    ("lo", "17th percentile (mm)", ".1f"), ("hi", "83rd percentile (mm)", ".1f")]
    assert "shade" not in json.dumps([layer["encoding"].get("tooltip") for layer in spec["layer"]])
    nearest = next(p for p in spec["params"] if p["select"]["type"] == "point")
    assert nearest["select"]["nearest"] is True and nearest["select"]["on"] == "pointerover"
    assert hover["encoding"]["y"]["field"] == "p50" and hover["encoding"]["opacity"]["condition"]["param"] == nearest["name"]


def test_hover_titles_follow_the_units_and_the_band(tmp_path):
    _, _, _, hover = _hover_spec(tmp_path, units="m", band="5-95")
    tips = [(t["title"], t.get("format")) for t in hover["encoding"]["tooltip"]]
    assert tips[5:] == [("Median (m)", ".3f"), ("5th percentile (m)", ".3f"), ("95th percentile (m)", ".3f")]
    _, _, _, hover = _hover_spec(tmp_path, units="cm")
    assert [t["title"] for t in hover["encoding"]["tooltip"]][5] == "Median (cm)"
    assert hover["encoding"]["tooltip"][5]["format"] == ".1f"


def test_wheel_zoom_needs_shift_so_the_page_still_scrolls(tmp_path):
    spec, *_ = _hover_spec(tmp_path)
    pan_zoom = next(p for p in spec["params"] if p.get("bind") == "scales")
    assert pan_zoom["select"]["zoom"] == "wheel![event.shiftKey]" and pan_zoom["select"]["encodings"] == ["x", "y"]


def _page(tmp_path, **run_args):
    return _open(make_run(tmp_path / "a", **run_args))


def _offered(box) -> bool:
    """The box holds one of its options (AppTest lists the options by their display labels)."""
    return box.format_func(box.value) in box.options


def _rows(at):
    """The Scenario/Workflow/Component/Scale/Location selectboxes of each line, one dict per line."""
    boxes = [b for b in at.selectbox if b.label in ROW]
    return [dict(zip(ROW, boxes[i:i + len(ROW)])) for i in range(0, len(boxes), len(ROW))]


@pytest.mark.usefixtures("private_config")
def test_lines_page_starts_like_bokeh_with_seven_lines_and_scale_change(tmp_path):
    at = _page(tmp_path)
    rows = _rows(at)
    assert not at.exception and len(rows) == 7 and len(at.get("vega_lite_chart")) == 1
    assert [r["Scenario"].value for r in rows] == ["ssp126", "ssp585"] * 3 + ["ssp126"]  # scenarios in turn
    assert {(r["Workflow"].value, r["Component"].value, r["Scale"].value, r["Location"].value) for r in rows} == {
        ("wf1e", "total", "local", "Station_A (9001)")}
    assert [b.key for b in at.button] == ["lines.prepare_pdf"]  # no add / remove: the Bokeh dashboard's slots are fixed
    rows[1]["Scale"].set_value("global").run()
    rows = _rows(at)
    assert not at.exception and rows[1]["Scale"].value == "global" and rows[1]["Location"].value == "Global mean"
    assert rows[0]["Scale"].value == "local" and len(at.get("vega_lite_chart")) == 1


@pytest.mark.usefixtures("private_config")
def test_component_not_offered_at_the_new_scale_falls_back_to_a_valid_one(tmp_path):
    at = _page(tmp_path)
    _rows(at)[0]["Component"].set_value("vlm").run()
    assert _rows(at)[0]["Component"].value == "vlm"
    _rows(at)[0]["Scale"].set_value("global").run()
    row = _rows(at)[0]
    assert not at.exception and "vlm" not in row["Component"].options
    assert row["Component"].value == "total" and row["Location"].value == "Global mean"
    assert not at.warning and len(at.get("vega_lite_chart")) == 1


@pytest.mark.usefixtures("private_config")
def test_lines_page_exports_and_workflow_reference(tmp_path):
    at = _page(tmp_path)
    assert [b.label for b in at.download_button] == ["Excel", "Python"]
    assert any(e.label.startswith("Workflow reference") for e in at.expander)
    assert len(at.table) == 2


@pytest.mark.usefixtures("private_config")
def test_workflow_reference_hidden_for_a_custom_workflow(tmp_path, monkeypatch):
    real = readers.read_run

    def with_custom_workflow(root):
        cat = real(root)
        cat.series.append(dataclasses.replace(cat.series[0], workflow="mine"))
        return cat
    monkeypatch.setattr(readers, "read_run", with_custom_workflow)
    at = _page(tmp_path)
    assert not at.exception and not any(e.label.startswith("Workflow reference") for e in at.expander)


@pytest.mark.usefixtures("private_config")
def test_chart_in_the_page_has_shift_zoom_hover_and_a_hint(tmp_path):
    at = _page(tmp_path)
    spec = json.loads(at.get("vega_lite_chart")[0].proto.spec)
    assert any(p.get("bind") == "scales" and p["select"]["zoom"] == "wheel![event.shiftKey]" for p in spec["params"])
    hover = next(layer for layer in spec["layer"] if "tooltip" in layer["encoding"])
    assert [t["title"] for t in hover["encoding"]["tooltip"]][5:] == ["Median (mm)", "17th percentile (mm)", "83rd percentile (mm)"]
    assert "Untick a Line box to hide that line. Drag to pan, Shift + scroll to zoom, double-click to reset." in [
        c.value for c in at.caption]
    at.selectbox(key="lines.band").set_value("5th to 95th percentile").run()
    spec = json.loads(at.get("vega_lite_chart")[0].proto.spec)
    hover = next(layer for layer in spec["layer"] if "tooltip" in layer["encoding"])
    assert [t["title"] for t in hover["encoding"]["tooltip"]][6:] == ["5th percentile (mm)", "95th percentile (mm)"]


@pytest.mark.usefixtures("private_config")
def test_hiding_every_line_says_so_instead_of_drawing(tmp_path):
    at = _page(tmp_path)
    for box in at.checkbox:
        box.uncheck()
    at.run()
    assert not at.exception and len(at.get("vega_lite_chart")) == 0
    assert any("No lines" in i.value for i in at.info)


@pytest.mark.usefixtures("private_config")
def test_y_range_slider_drives_the_axis_and_starts_over_when_units_change(tmp_path):
    at = _page(tmp_path)
    y = lambda: next(s for s in at.slider if s.label == "Y range")
    low, high = y().value
    assert low == 0 and high > 0  # like Bokeh: from 0 to just above the highest band
    y().set_value((0.0, 300.0)).run()
    spec = json.loads(at.get("vega_lite_chart")[0].proto.spec)
    assert any(layer["encoding"]["y"]["scale"].get("domain") == [0, 300] for layer in spec["layer"])
    at.sidebar.selectbox(key="units").set_value("m").run()
    assert not at.exception and y().value[1] == pytest.approx(high / 1000)


@pytest.mark.usefixtures("private_config")
def test_switching_run_folder_with_real_slot_widgets(tmp_path):
    """Review Focus 3: keyed widgets of run A must not leak invalid values into run B."""
    at = _page(tmp_path)
    rows = _rows(at)
    rows[1]["Scenario"].set_value("ssp585").run()
    _rows(at)[1]["Workflow"].set_value("wf4").run()
    _rows(at)[1]["Component"].set_value("AIS").run()
    _rows(at)[1]["Location"].set_value("Station_C (9003)").run()
    assert not at.exception and [b.value for b in _rows(at)[1].values()] == ["wf4", "ssp585", "AIS", "local", "Station_C (9003)"]

    other = make_run(tmp_path / "b", experiments=("rco.LL.nz",), workflows=("wf1e", "wf2e"), n_stations=2)
    at.text_input(key="run_folder").set_value(str(other)).run()
    assert not at.exception
    rows = _rows(at)
    assert len(rows) == 7
    for row in rows:
        for box in row.values():
            assert _offered(box)
    assert rows[0]["Scenario"].value == "rco.LL.nz" and rows[0]["Workflow"].value in ("wf1e", "wf2e")
    assert len(at.get("vega_lite_chart")) == 1


@pytest.mark.usefixtures("private_config")
def test_stale_slots_from_another_run_are_fixed_by_the_page_itself(tmp_path):
    """Even if slots outlive a run folder change, the page must show only options of the current run."""
    at = _page(tmp_path, experiments=("rco.LL.nz",))
    at.session_state["slots"] = [{"uid": 7, "experiment": "ssp585", "workflow": "wf4", "component": "AIS", "scale": "local",
                                  "location_id": 9003, "show": True}]
    at.run()
    assert not at.exception
    for box in _rows(at)[0].values():
        assert _offered(box)
    assert _rows(at)[0]["Scenario"].value == "rco.LL.nz" and len(at.get("vega_lite_chart")) == 1


@pytest.mark.usefixtures("private_config")
def test_each_slot_row_is_labelled_with_its_line_number(tmp_path):
    at = _page(tmp_path)
    assert [box.label for box in at.checkbox] == [f"**Line {n}**" for n in range(1, 8)]  # the Bokeh "Show" boxes


@pytest.mark.usefixtures("private_config")
def test_page_starts_on_the_first_experiment_that_has_series(tmp_path):
    at = _open(_with_empty_experiment(make_run(tmp_path)))
    row = _rows(at)[0]
    assert not at.exception and not at.warning and "aaa" in row["Scenario"].options
    assert row["Scenario"].value == "ssp126" and len(at.get("vega_lite_chart")) == 1
    row["Scenario"].set_value("aaa").run()
    assert not at.exception and [w.value for w in at.warning] == ["Line 1: aaa has no plottable series"]
    assert len(at.get("vega_lite_chart")) == 1  # the other six lines still draw


@pytest.mark.usefixtures("private_config")
def test_prepared_pdf_is_withdrawn_when_any_control_changes(tmp_path, monkeypatch):
    names, real = [], export.export_filename
    monkeypatch.setattr(export, "export_filename", lambda *args: names.append(real(*args)) or names[-1])
    at = _page(tmp_path)
    labels = lambda: [b.label for b in at.download_button]
    changes = {
        "a slot field": lambda: _rows(at)[0]["Component"].set_value("AIS"),
        "the band": lambda: at.selectbox(key="lines.band").set_value("5th to 95th percentile"),
        "the x range": lambda: at.select_slider[0].set_range(2020, 2050),
        "a y bound": lambda: next(s for s in at.slider if s.label == "Y range").set_value((0.0, 300.0)),
    }
    for what, change in changes.items():
        at.button(key="lines.prepare_pdf").click().run()
        assert labels() == ["Excel", "Python", "Download PDF"], what
        change().run()
        assert not at.exception and labels() == ["Excel", "Python"], what
    at.button(key="lines.prepare_pdf").click().run()
    assert labels() == ["Excel", "Python", "Download PDF"]
    stems = lambda ext: [n.rsplit(".", 1)[0] for n in names if n.endswith(ext)]
    assert stems(".pdf") and all(stem.split("_").count("mm") == 1 and stem.endswith("_mm") for stem in stems(".pdf") + stems(".xlsx"))
    at.sidebar.selectbox(key="units").set_value("cm").run()
    assert labels() == ["Excel", "Python"]
    last = stems(".xlsx")[-1]
    assert last.endswith("_cm") and last.split("_").count("cm") == 1 and "mm" not in last.split("_")


def _vlm_from_2005(root):
    """The real VLM files hold 2005 and then 2020 onwards; every other file starts at 2020."""
    for path in root.glob("coupling.*/output/*verticallandmotion*localsl.nc"):
        ds = xr.load_dataset(path)
        ds.close()
        ds.reindex(years=[2005, *ds["years"].values]).fillna(0.0).to_netcdf(path)


@pytest.mark.usefixtures("private_config")
def test_x_range_reaches_back_to_the_earliest_year_of_the_run(tmp_path):
    root = make_run(tmp_path / "a")
    _vlm_from_2005(root)
    at = _open(root)
    slider = lambda: at.select_slider[0]
    assert [int(y) for y in slider().options][:2] == [2005, 2020] and slider().value[0] == 2020  # the totals start at 2020
    _rows(at)[0]["Component"].set_value("vlm").run()
    assert not at.exception and slider().value[0] == 2005  # a line that starts earlier starts the range over
    slider().set_range(2020, 2050).run()
    assert not at.exception and slider().value == (2020, 2050)


@pytest.mark.usefixtures("private_config")
def test_x_range_offers_the_base_year_even_when_no_file_holds_it(tmp_path):
    at = _open(make_run(tmp_path / "a", base_year=2005))
    options = [int(y) for y in at.select_slider[0].options]
    assert options[0] == 2005 and options[1] == 2020 and at.select_slider[0].value[0] == 2020


@pytest.mark.usefixtures("private_config")
def test_excel_holds_only_the_years_in_view(tmp_path, monkeypatch):
    seen, real = [], ui.export_buttons
    monkeypatch.setattr(ui, "export_buttons", lambda page, frame, chart, parts, settings: seen.append(frame) or real(page, frame, chart, parts, settings))
    at = _page(tmp_path)
    assert seen[-1]["year"].unique().tolist() == list(range(2020, 2101, 10))
    at.select_slider[0].set_range(2040, 2070).run()
    assert not at.exception and seen[-1]["year"].unique().tolist() == [2040, 2050, 2060, 2070]
    assert seen[-1]["line"].nunique() == 7 and not seen[-1]["p50"].isna().any()


@pytest.mark.usefixtures("private_config")
def test_sidebar_components_choose_what_the_lines_offer(tmp_path):
    at = _page(tmp_path)
    box = next(m for m in at.sidebar.multiselect if m.label == "Components")
    assert box.value == ["total", "AIS", "GrIS", "glaciers", "sterodynamics", "landwaterstorage", "vlm"]  # all ticked
    box.set_value(["GrIS", "total"]).run()
    rows = _rows(at)
    assert not at.exception and rows[0]["Component"].options == ["Total", "GrIS (Greenland Ice Sheet)"]
    next(m for m in at.sidebar.multiselect if m.label == "Components").set_value([]).run()
    assert not at.exception and any("Pick at least one component" in i.value for i in at.info)
    assert len(at.get("vega_lite_chart")) == 0


@pytest.mark.usefixtures("private_config")
def test_sidebar_scenarios_choose_what_the_lines_offer(tmp_path):
    at = _page(tmp_path, experiments=("ssp126", "ssp245", "ssp585"))
    box = next(m for m in at.sidebar.multiselect if m.label == "Scenarios")
    assert box.value == ["ssp126", "ssp245", "ssp585"]  # all ticked to start
    box.set_value(["ssp585", "ssp126"]).run()
    rows = _rows(at)
    assert not at.exception and rows[0]["Scenario"].options == ["SSP1-2.6", "SSP5-8.5"]  # run order, not click order
    next(m for m in at.sidebar.multiselect if m.label == "Scenarios").set_value([]).run()
    assert not at.exception and any("Pick at least one scenario" in i.value for i in at.info)
    assert len(at.get("vega_lite_chart")) == 0


@pytest.mark.usefixtures("private_config")
def test_station_list_feeds_the_location_boxes(tmp_path):
    at = _page(tmp_path, experiments=("ssp126", "ssp585"), stations_per_experiment={"ssp126": 2, "ssp585": 4})
    station_list = next(b for b in at.sidebar.selectbox if b.label == "Station list")
    assert station_list.options == ["ssp126", "ssp585"]
    assert len(_rows(at)[0]["Location"].options) == 2
    station_list.set_value("ssp585").run()
    rows = _rows(at)
    assert len(rows[0]["Location"].options) == 4
    rows[0]["Location"].set_value("Station_D (9004)").run()  # line 1 is ssp126, whose run has only 2 stations
    assert not at.exception and "Line 1: location 9004 is not in ssp126" in [w.value for w in at.warning]


def test_default_y_range():
    assert default_y_range(5.0, 100.0) == (0.0, 105.0)
    assert default_y_range(-10.0, 20.0) == (-10.0, 21.0)
