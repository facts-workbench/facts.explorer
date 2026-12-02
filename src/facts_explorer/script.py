"""The Python script behind a chart: the picks made on a page as settings, then the calls the page makes with them."""
import numpy as np

HEADER = '''"""FACTS Explorer, {page} page: the chart as drawn in the app, with the picks made there.
Needs the facts-explorer package (see its README). Change the settings, then run: python <this file>
It writes facts_{page}.pdf and facts_{page}.png. `chart` is an Altair chart: change it before the files are written."""
from pathlib import Path

from facts_explorer import export
{imports}from facts_explorer.readers import read_run

RUN_FOLDER = {run_folder!r}
{settings}
catalog = read_run(Path(RUN_FOLDER))
{calls}
print(*messages, sep="\\n")
Path("facts_{page}.pdf").write_bytes(export.pdf_bytes(chart))
Path("facts_{page}.png").write_bytes(export.png_bytes(chart))
'''

# Per page: the imports and the calls from the settings to `chart`. `messages` are the notes the page shows under it.
IMPORTS = {
    "lines": """\
from facts_explorer.charts import lines_chart
from facts_explorer.colors import scenario_colors
from facts_explorer.frames import Slot, lines_frame
""", "bars": """\
from facts_explorer.charts import bars_chart
from facts_explorer.colors import scenario_colors
from facts_explorer.frames import bars_frame
""", "table": """\
from facts_explorer.charts import table_chart
from facts_explorer.frames import table_display, table_frame
""", "map": """\
from facts_explorer.charts import map_chart
from facts_explorer.frames import color_domain, map_extent, map_frame
""",
}
CALLS = {
    "lines": """\
frame, messages = lines_frame(catalog, SLOTS, BAND, UNITS)
chart = lines_chart(frame, scenario_colors(catalog.experiments()), X_RANGE, Y_RANGE, BAND)
""", "bars": """\
frame, messages = bars_frame(catalog, SCENARIOS, WORKFLOW, COMPONENT, SCALE, LOCATION_IDS, YEAR, QUANTILE, UNITS)
chart = bars_chart(frame, scenario_colors(catalog.experiments()), Y_RANGE, TITLE)
""", "table": """\
catalog.series = [s for s in catalog.series if s.component in COMPONENTS]  # the sidebar's Components
frame = table_frame(catalog, SCENARIOS, WORKFLOW, SCALE, LOCATION_ID, YEAR, UNITS)
messages = frame.attrs["errors"]
chart = table_chart(table_display(frame), TITLE)
""", "map": """\
frame, messages = map_frame(catalog, EXPERIMENT, WORKFLOW, COMPONENT, QUANTILE, UNITS)
chart = map_chart(frame[frame["year"] == YEAR], color_domain(frame), map_extent(frame), QUANTILE, TITLE,
                  LEGEND_POSITION, LEGEND_SIZE)
""",
}


def _literal(value) -> str:
    """Python source of a setting: numpy numbers as plain ones, a long list one item per line."""
    if isinstance(value, np.generic):
        return repr(value.item())
    if isinstance(value, tuple):
        items = [_literal(v) for v in value]
        return f"({', '.join(items)}{',' if len(items) == 1 else ''})"
    if isinstance(value, list):
        items = [_literal(v) for v in value]
        return "[\n" + "".join(f"    {item},\n" for item in items) + "]" if sum(map(len, items)) > 60 else f"[{', '.join(items)}]"
    return repr(value)


def python_script(page: str, run_folder: str, settings: dict) -> bytes:
    """A script that redraws the `page` chart from the run folder. `settings` maps each setting's name (the capitals in
    CALLS[page]) to the value picked on the page; the script does with them what the page does."""
    return HEADER.format(
        page=page, imports=IMPORTS[page], run_folder=run_folder, calls=CALLS[page],
        settings="".join(f"{name} = {_literal(value)}\n" for name, value in settings.items()),
    ).encode()
