import io
import shutil
import sys

import openpyxl
import pandas as pd
import pytest
from pathlib import Path
from streamlit import config
from streamlit.testing.v1 import AppTest

from facts_explorer import cli, export, readers, ui
from tests.synthetic import make_run

APP = str(Path(__file__).parents[1] / "src" / "facts_explorer" / "app.py")


def test_cli_passes_privacy_flags():
    cmd = cli.build_command(["/runs/x y"])
    assert "--server.address=localhost" in cmd and "--browser.gatherUsageStats=false" in cmd
    assert "--server.showEmailPrompt=false" in cmd and "--client.toolbarMode=viewer" in cmd
    assert cmd[-2:] == ["--", "/runs/x y"]


def test_cli_without_run_folder_has_no_separator():
    assert "--" not in cli.build_command([])


def test_cli_main_returns_exit_code_and_ctrl_c_is_quiet(monkeypatch):
    monkeypatch.setattr(cli.subprocess, "call", lambda cmd: 3)
    assert cli.main(["/runs/x"]) == 3

    def interrupted(cmd):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli.subprocess, "call", interrupted)
    assert cli.main([]) == 130


@pytest.mark.parametrize("option, value", [("server.address", "0.0.0.0"), ("browser.gatherUsageStats", True)])
def test_refuses_without_privacy_settings(private_config, option, value):
    config.set_option(option, value)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert any("only runs on this computer" in e.value for e in at.error)
    assert not at.sidebar.text_input


@pytest.mark.usefixtures("private_config")
def test_found_summary(tmp_path):
    at = AppTest.from_file(APP, default_timeout=60); at.session_state["run_folder"] = str(make_run(tmp_path)); at.run()
    assert not at.exception
    assert any("FACTS-1" in m.value and "2 experiments" in m.value for m in at.sidebar.markdown)


@pytest.mark.usefixtures("private_config")
def test_footer_on_the_page(tmp_path):
    at = AppTest.from_file(APP, default_timeout=60); at.session_state["run_folder"] = str(make_run(tmp_path)); at.run()
    assert any("Tarun Theegela" in m.value and "10.5194/gmd-16-7461-2023" in m.value for m in at.main.caption)


@pytest.mark.usefixtures("private_config")
def test_entrypoint_reruns_on_a_switched_page(tmp_path):
    at = AppTest.from_file(APP, default_timeout=60); at.session_state["run_folder"] = str(make_run(tmp_path)); at.run()
    at.switch_page("views/map.py").run()
    assert not at.exception and len(at.get("vega_lite_chart")) == 1  # the Map page ran, with the run read by the entrypoint
    assert at.sidebar.text_input(key="run_folder").value == str(tmp_path)
    assert any("Tarun Theegela" in c.value for c in at.caption)


@pytest.mark.usefixtures("private_config")
def test_footer_survives_a_page_that_stops(tmp_path):
    shutil.copy(APP, tmp_path / "app.py")
    shutil.copytree(Path(APP).parent / "views", tmp_path / "views")
    (tmp_path / "views" / "lines.py").write_text("import streamlit as st\nst.stop()\n")
    at = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=60).run()
    assert any("Tarun Theegela" in c.value for c in at.caption)


@pytest.mark.usefixtures("private_config")
def test_bad_folder_message(tmp_path):
    at = AppTest.from_file(APP, default_timeout=60); at.session_state["run_folder"] = str(tmp_path); at.run()
    assert any("No FACTS run found" in e.value for e in at.error)
    assert at.session_state["catalog"] is None


@pytest.mark.usefixtures("private_config")
@pytest.mark.parametrize("arg, used", [("{run}", True), ("'{run}'", True), ("{file}", False), ("{tmp}/missing", False)])
def test_argv_run_folder_is_used_only_if_it_is_a_folder(tmp_path, monkeypatch, arg, used):
    fields = {"run": make_run(tmp_path / "run"), "file": tmp_path / "notes.txt", "tmp": tmp_path}
    fields["file"].write_text("x")
    monkeypatch.setattr(sys, "argv", ["app.py", arg.format(**fields)])
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert at.session_state["run_folder"] == (str(fields["run"]) if used else "")
    assert (at.session_state["catalog"] is not None) == used


@pytest.mark.usefixtures("private_config")
def test_preset_run_folder_beats_argv(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["app.py", str(make_run(tmp_path / "a"))])
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["run_folder"] = str(make_run(tmp_path / "b", experiments=("rco.LL.nz",))); at.run()
    assert at.session_state["catalog"].experiments() == ["rco.LL.nz"]


@pytest.mark.usefixtures("private_config")
@pytest.mark.parametrize("typed", ['"{run}"', "'{run}'", "  {run}  ", "~/run"])
def test_typed_run_folder_is_cleaned(tmp_path, monkeypatch, typed):
    run = make_run(tmp_path / "run")
    monkeypatch.setenv("HOME", str(tmp_path)); monkeypatch.setenv("USERPROFILE", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input(key="run_folder").set_value(typed.format(run=run)).run()
    assert not at.exception and at.session_state["catalog"].root == run


@pytest.mark.usefixtures("private_config")
def test_tilde_of_an_unknown_user_is_just_not_found():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input(key="run_folder").set_value("~no-such-user-xyz/run").run()
    assert not at.exception and any("No FACTS run found" in e.value for e in at.error)


@pytest.mark.usefixtures("private_config")
def test_switching_run_folder_resets_choices(tmp_path):
    at = AppTest.from_file(APP, default_timeout=60); at.session_state["run_folder"] = str(make_run(tmp_path / "a")); at.run()
    at.text_input(key="run_folder").set_value(str(make_run(tmp_path / "b", experiments=("rco.LL.nz",)))).run()
    assert not at.exception and at.session_state["catalog"].experiments() == ["rco.LL.nz"]


@pytest.mark.usefixtures("private_config")
def test_switching_run_folder_drops_old_selections(tmp_path):
    at = AppTest.from_file(APP, default_timeout=60); at.session_state["run_folder"] = str(make_run(tmp_path / "a")); at.run()
    at.session_state["lines.slot1"] = "ssp585"; at.session_state["units"] = "cm"
    at.text_input(key="run_folder").set_value(str(make_run(tmp_path / "b", experiments=("rco.LL.nz",)))).run()
    assert "lines.slot1" not in at.session_state and at.session_state["units"] == "cm"


@pytest.mark.usefixtures("private_config")
def test_catalog_is_read_once_per_folder(tmp_path, monkeypatch):
    calls = []
    real = readers.read_run
    monkeypatch.setattr(readers, "read_run", lambda root: calls.append(root) or real(root))
    at = AppTest.from_file(APP, default_timeout=60); at.session_state["run_folder"] = str(make_run(tmp_path)); at.run()
    at.selectbox(key="units").set_value("cm").run()
    assert len(calls) == 1 and at.session_state["units"] == "cm"


def test_excel_bytes_roundtrip():
    wb = openpyxl.load_workbook(io.BytesIO(export.excel_bytes(pd.DataFrame({"a": [1.5]}), "Lines")))
    assert wb["Lines"]["A2"].value == 1.5


def test_export_filename():
    assert (export.export_filename("lines", ["SSP5-8.5", "wf1e", "Station A/B"], "pdf")
            == "facts_lines_SSP5-8.5_wf1e_Station-A-B.pdf")
    assert export.export_filename("map", [], "xlsx") == "facts_map.xlsx"


def test_option_key_changes_with_options():
    a, b = ui.option_key("slot1", ["x", "y"]), ui.option_key("slot1", ["x", "z"])
    assert a == ui.option_key("slot1", ["x", "y"]) and a != b and a.startswith("slot1")


def _export_page():
    import altair as alt, pandas as pd, streamlit as st
    from facts_explorer.ui import export_buttons
    frame = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
    chart = alt.Chart(frame).mark_line().encode(x="x:Q", y="y:Q")
    st.session_state["read_folder"] = "/runs/a"  # set by app.py, which this page stands in for
    st.selectbox("units", ["mm", "cm"], key="units")
    export_buttons("lines", frame, chart, [st.selectbox("pick", ["a", "b"], key="pick")], {})


def test_pdf_is_offered_only_for_the_selection_it_was_prepared_for():
    at = AppTest.from_function(_export_page, default_timeout=60).run()
    labels = lambda: [b.label for b in at.download_button]
    assert labels() == ["Excel", "Python"]
    at.button(key="lines.prepare_pdf").click().run()
    assert labels() == ["Excel", "Python", "Download PDF"] and at.session_state["lines.pdf"][1][:4] == b"%PDF"
    at.selectbox(key="pick").set_value("b").run()
    assert labels() == ["Excel", "Python"]
    at.selectbox(key="pick").set_value("a").run()
    assert labels() == ["Excel", "Python", "Download PDF"]


def test_pdf_is_tied_to_the_units_and_named_with_them(monkeypatch):
    names, real = [], export.export_filename
    monkeypatch.setattr(export, "export_filename", lambda *args: names.append(real(*args)) or names[-1])
    at = AppTest.from_function(_export_page, default_timeout=60).run()
    labels = lambda: [b.label for b in at.download_button]
    at.button(key="lines.prepare_pdf").click().run()
    assert labels() == ["Excel", "Python", "Download PDF"] and "facts_lines_a_mm.pdf" in names
    at.selectbox(key="units").set_value("cm").run()
    assert labels() == ["Excel", "Python"] and "facts_lines_a_cm.xlsx" in names
    at.button(key="lines.prepare_pdf").click().run()
    assert labels() == ["Excel", "Python", "Download PDF"] and "facts_lines_a_cm.pdf" in names


def test_pick_keeps_current_else_default_else_first_and_copes_with_no_options():
    def script():
        import streamlit as st
        from facts_explorer.ui import pick
        out = st.session_state.setdefault("out", {})
        out["kept"] = pick(st, "a", ["x", "y", "z"], "z", "a", default="y")
        out["default"] = pick(st, "b", ["x", "y", "z"], "gone", "b", default="y")
        out["first"] = pick(st, "c", ["x", "y", "z"], None, "c", default="gone")
        out["plain"] = pick(st, "d", ["x", "y", "z"], None, "d")
        out["empty"] = pick(st, "e", [], None, "e")
    at = AppTest.from_function(script).run()
    assert not at.exception
    assert at.session_state["out"] == {"kept": "z", "default": "y", "first": "x", "plain": "x", "empty": None}
