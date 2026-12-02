"""FACTS Explorer: privacy guard, run folder sidebar, page navigation, footer."""
import sys
from dataclasses import replace
from pathlib import Path

import streamlit as st

from facts_explorer.catalog import COMPONENTS
from facts_explorer.colors import component_label
from facts_explorer.readers import UnrecognisedRun, read_run
from facts_explorer.ui import option_key

FOOTER = (
    "Developed and maintained by **Tarun Theegela**, **Praveen Kumar**, **Bob Kopp**. "
    "FACTS (Framework for Assessing Changes To Sea-level): "
    "[Kopp et al. (2023), Geosci. Model Dev.](https://doi.org/10.5194/gmd-16-7461-2023). "
    "Values shown in the selected unit relative to the experiment base year."
)
APP_STATE = ("run_folder", "units", "run_catalog", "run_error", "read_folder")  # everything else is a page's selections

if st.get_option("server.address") not in ("localhost", "127.0.0.1") or st.get_option("browser.gatherUsageStats"):
    st.error("This dashboard only runs on this computer. Start it with the facts-explorer command, "
             "or pass --server.address=localhost --browser.gatherUsageStats=false.")
    st.stop()

st.set_page_config(page_title="FACTS Explorer", layout="wide")


def count(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def clean(text: str) -> str:
    """Drop surrounding spaces and one pair of quotes, as left by pasting a path from a terminal or file manager."""
    text = text.strip()
    return text[1:-1] if len(text) > 1 and text[0] == text[-1] and text[0] in "'\"" else text


def as_path(text: str) -> Path:
    try:
        return Path(text).expanduser()
    except RuntimeError:  # "~name" of an unknown user: keep it as typed, it is simply not found
        return Path(text)


if "run_folder" not in st.session_state:
    first = clean(sys.argv[1]) if len(sys.argv) > 1 else ""
    st.session_state["run_folder"] = first if first and as_path(first).is_dir() else ""
folder = clean(st.sidebar.text_input("Run folder", key="run_folder"))

if folder != st.session_state.get("read_folder"):  # read the run once per folder, and drop selections made on the old run
    for key in [k for k in st.session_state if k not in APP_STATE]:
        del st.session_state[key]
    st.session_state["read_folder"] = folder
    st.session_state["run_catalog"] = st.session_state["run_error"] = None
    if folder:
        try:
            st.session_state["run_catalog"] = read_run(as_path(folder))
        except UnrecognisedRun as err:
            st.session_state["run_error"] = str(err)

catalog, no_components = st.session_state["run_catalog"], False
if st.session_state["run_error"]:
    st.sidebar.error(st.session_state["run_error"])
if catalog:
    present = {s.component for s in catalog.series}
    sites = {loc.id for locs in catalog.locations.values() for loc in locs}
    st.sidebar.markdown(
        f"{catalog.format}: {count(len(catalog.experiments()), 'experiment')}, "
        f"{count(len(catalog.workflows()), 'workflow')}, components {'/'.join(c for c in COMPONENTS if c in present)}, "
        f"local locations {len(sites)}"
    )
    if catalog.warnings:
        with st.sidebar.expander(count(len(catalog.warnings), "warning")):
            for warning in catalog.warnings:
                st.text(warning)
    # as in the GMD figures dashboard: the runs to plot, and which run's location.lst the stations come from
    runs = catalog.experiments()
    picked = st.sidebar.multiselect("Scenarios", runs, default=runs, key=option_key("scenarios", runs),
                                    help="The runs the pages plot.")
    st.session_state["scenarios"] = [r for r in runs if r in picked]  # in run order, whatever the click order
    found = [c for c in COMPONENTS if c in present] + sorted(present - set(COMPONENTS))
    chosen = st.sidebar.multiselect("Components", found, default=found, key=option_key("components", found),
                                    format_func=component_label, help="The components the pages offer.")
    catalog, no_components = replace(catalog, series=[s for s in catalog.series if s.component in chosen]), not chosen
    lists = [r for r in runs if catalog.locations.get(r)]
    st.session_state["station_list"] = st.sidebar.selectbox(
        "Station list", lists, key=option_key("station_list", lists),
        help="Which run's location.lst the stations come from.") if lists else None
st.sidebar.selectbox("Units", ["mm", "cm", "m"], key="units")
st.session_state["catalog"] = catalog  # what the pages see: the run, cut to the ticked components

page = st.navigation([st.Page("views/lines.py", title="Lines"), st.Page("views/table.py", title="Table"),
                      st.Page("views/bars.py", title="Bars"), st.Page("views/map.py", title="Map")], position="top")
# Containers keep their place on screen, so the footer is drawn first: a page may st.stop() and end the script.
body, footer = st.container(), st.container()
footer.caption(FOOTER)
with body:
    if no_components:
        st.info("Pick at least one component in the sidebar.")
    else:
        page.run()
