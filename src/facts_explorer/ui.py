"""Helpers the pages share. Pages are scripts run by st.navigation, so they import from here, never from app.py."""
import hashlib
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from facts_explorer import export, script
from facts_explorer.frames import default_y_range
from facts_explorer.loader import UNIT_FACTOR

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
PYTHON = "text/x-python"
# label -> percentile, for the pickers; the Bokeh dashboard's labels
QUANTILE_CHOICES = {"5th percentile": 5, "17th percentile": 17, "Median (50th)": 50, "83rd percentile": 83, "95th percentile": 95}
Y_LIMITS_MM = (-500, 4000)  # the Bokeh dashboard's Y range slider, widened when the data go further


def _digest(items: list) -> str:
    return hashlib.sha256(repr(items).encode()).hexdigest()[:10]


def option_key(name: str, options: list) -> str:
    """Widget key that changes with the options, so a keyed widget never keeps a value that is no longer one of them."""
    return f"{name}-{_digest(list(options))}"


def chosen_scenarios() -> list[str]:
    """The runs ticked in the sidebar's Scenarios box; stops the page with a note until there is one."""
    chosen = st.session_state.get("scenarios") or []
    if not chosen:
        st.info("Pick at least one scenario in the sidebar.")
        st.stop()
    return chosen


def pick(container, label: str, options: list, current, key: str, default=None, format_func=str):
    """A selectbox that keeps `current` if it is still offered, else `default`, else takes the first option. The key
    follows the options, so a value that is no longer one of them never lingers in the widget. No options: returns None."""
    wanted = current if current in options else default
    index = options.index(wanted) if wanted in options else 0
    return container.selectbox(label, options, index=index if options else None, key=option_key(key, options),
                               format_func=format_func)


def y_range(low: float, high: float, key: str) -> tuple[float, float]:
    """The Bokeh dashboard's Y range slider, in the sidebar's units, for data from `low` to `high`: it starts at 0 (lower
    when the data go below 0) and ends just above the highest value. A new `key` starts it over."""
    factor = UNIT_FACTOR[st.session_state["units"]]
    low, high = default_y_range(low, high)
    return st.slider("Y range", min(Y_LIMITS_MM[0] * factor, low), max(Y_LIMITS_MM[1] * factor, high), (low, high), key=key)


def export_buttons(page: str, frame: pd.DataFrame, chart: alt.TopLevelMixin, parts: list[str], settings: dict) -> None:
    """Excel download of `frame`, a Python script that redraws `chart`, and a PDF of `chart`. `parts` name the selection
    (file name, and which PDF is current), so they must cover every control that changes the chart. The units are added
    here, so a page cannot forget them. `settings` are the picks the script starts from (see script.CALLS)."""
    parts = [*parts, *filter(None, [st.session_state.get("units")])]
    run_folder = str(Path(st.session_state["read_folder"]).expanduser().absolute())
    with st.container(horizontal=True):
        st.download_button("Excel", lambda: export.excel_bytes(frame, page.title()), key=f"{page}.xlsx",
                           file_name=export.export_filename(page, parts, "xlsx"), mime=XLSX)
        st.download_button("Python", lambda: script.python_script(page, run_folder, settings), key=f"{page}.py",
                           file_name=export.export_filename(page, parts, "py"), mime=PYTHON)
        if st.button("Prepare PDF", key=f"{page}.prepare_pdf"):  # the PDF is slow to make, so only on request
            st.session_state[f"{page}.pdf"] = (_digest(parts), export.pdf_bytes(chart))
        digest, pdf = st.session_state.get(f"{page}.pdf", (None, b""))
        if digest == _digest(parts):
            st.download_button("Download PDF", pdf, key=f"{page}.pdf_download",
                               file_name=export.export_filename(page, parts, "pdf"), mime="application/pdf")


def html_table(display: pd.DataFrame) -> str:
    """The Bokeh dashboard's component table from a table_display: bold component names, one column per scenario,
    three-line cells. For st.markdown(..., unsafe_allow_html=True): st.table would run the lines of a cell together."""
    cell = lambda text: escape(str(text)).replace("\n", "<br>")
    head = "".join(f"<th>{escape(c)}</th>" for c in display.columns)
    body = "".join(f"<tr><td><b><code>{escape(i)}</code></b></td>{''.join(f'<td>{cell(v)}</td>' for v in row)}</tr>"
                   for i, row in display.iterrows())
    return f"<table><thead><tr><th>Component</th>{head}</tr></thead><tbody>{body}</tbody></table>"


def conflict_warning(conflicts: list[str]) -> None:
    """One banner for the location IDs the selected runs disagree on, the messages in an expander: a run can disagree
    on dozens. Nothing when there are none."""
    if conflicts:
        st.warning(f"{len(conflicts)} location ID{' differs' if len(conflicts) == 1 else 's differ'} between the selected runs")
        with st.expander("Conflicting location IDs"):
            for message in conflicts:
                st.text(message)
