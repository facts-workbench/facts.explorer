"""The Python download of each page: run in an empty folder, the script draws the chart the page drew, from the run folder."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from facts_explorer import script, ui
from tests.synthetic import make_run

APP = str(Path(__file__).parents[1] / "src" / "facts_explorer" / "app.py")


def _page_export(monkeypatch, root, page):
    """(page, chart, settings) that `views/<page>.py` hands to export_buttons, with every control at its start value; the
    Bars page starts with no location, so its locations are all ticked."""
    seen = []
    monkeypatch.setattr(ui, "export_buttons", lambda *args: seen.append(args))
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["run_folder"] = str(root)
    at.run()
    at.switch_page(f"views/{page}.py").run()
    if page == "bars":
        locations = next(m for m in at.multiselect if m.label == "Locations")
        locations.set_value(locations.options).run()
    assert not at.exception and seen
    name, _, chart, _, settings = seen[-1]
    return name, chart, settings


@pytest.mark.usefixtures("private_config")
@pytest.mark.parametrize("page", ["lines", "table", "bars", "map"])
def test_script_draws_the_chart_the_page_drew(tmp_path, monkeypatch, page):
    root = make_run(tmp_path / "run")
    name, chart, settings = _page_export(monkeypatch, root, page)
    code = script.python_script(name, str(root), settings).decode()
    monkeypatch.chdir(tmp_path)  # the script writes its files next to where it is run
    namespace = {}
    exec(compile(code, f"facts_{page}.py", "exec"), namespace)
    assert namespace["chart"].to_dict() == chart.to_dict()
    assert (tmp_path / f"facts_{page}.pdf").read_bytes()[:4] == b"%PDF"
    assert (tmp_path / f"facts_{page}.png").read_bytes()[:4] == b"\x89PNG"


def test_literals_are_plain_python():
    import numpy as np
    assert script._literal(np.int64(2100)) == "2100"
    assert script._literal((np.int64(2020), 2100)) == "(2020, 2100)"
    assert script._literal((1,)) == "(1,)"
    assert script._literal(["a", "b"]) == "['a', 'b']"
    assert script._literal(["x" * 40, "y" * 40]) == "[\n    'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx',\n    'yyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy',\n]"
