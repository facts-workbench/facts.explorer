"""Lines page, laid out like the Bokeh dashboard: 7 line slots (workflow, scenario, component, scale, location), each drawn
as a median with an uncertainty band."""
from dataclasses import fields

import pandas as pd
import streamlit as st

from facts_explorer.catalog import BY_MODULE, GLOBAL_ID, OTHER
from facts_explorer.charts import lines_chart
from facts_explorer.colors import SCALE_LABELS as SCALES, STYLE_PREVIEW, component_label, component_style, scenario_colors
from facts_explorer.frames import Slot, lines_frame, scenario_names, series_year_options
from facts_explorer.locations import location_label
from facts_explorer.ui import chosen_scenarios, export_buttons, option_key, pick, y_range

N_LINES = 7  # the Bokeh dashboard's line slots
BANDS = {"17th to 83rd percentile": "17-83", "5th to 95th percentile": "5-95"}
# Kopp et al. (2023) Table 2: workflow, GrIS, AIS, Glaciers, Land water, Sterodynamic
REFERENCE_COLUMNS = ["Workflow", "GrIS", "AIS", "Glaciers", "Land water", "Sterodynamic"]
MEDIUM_CONFIDENCE = [
    ("1e", "emulandice", "emulandice", "emulandice", "ssp", "tlm"),
    ("1f", "FittedISMIP", "ipccar5", "ipccar5 (GMIP2)", "ssp", "tlm"),
    ("2e", "emulandice", "larmip", "emulandice", "ssp", "tlm"),
    ("2f", "FittedISMIP", "larmip", "ipccar5 (GMIP2)", "ssp", "tlm"),
]
LOW_CONFIDENCE = [
    ("3e", "emulandice", "deconto21", "emulandice", "ssp", "tlm"),
    ("3f", "FittedISMIP", "deconto21", "ipccar5 (GMIP2)", "ssp", "tlm"),
    ("4", "bamber19", "bamber19", "ipccar5 (GMIP2)", "ssp", "tlm"),
]

catalog, units = st.session_state["catalog"], st.session_state["units"]
if catalog is None:
    st.info("Enter a run folder in the sidebar to draw lines.")
    st.stop()
colors = scenario_colors(catalog.experiments())
scenarios = chosen_scenarios()
names = scenario_names(scenarios)  # SSP5-8.5, or the run's own name when two runs share one (ssp585, ssp585.io)
stations = catalog.locations.get(st.session_state.get("station_list"), [])


def location_choices(scale: str) -> dict[str, int]:
    """The sidebar's Station list; each line then takes that station ID in its own run, as the GMD dashboard does."""
    if scale == "global":
        return {"Global mean": GLOBAL_ID}
    return {location_label(loc): loc.id for loc in stations}


def location_info(experiment: str, scale: str, loc_id: int) -> str:
    if scale == "global":
        return "**Global mean**"
    loc = next((loc for loc in catalog.locations.get(experiment, []) if loc.id == loc_id), None)
    if loc is None:
        return f"**Location {loc_id}**  \nnot in {experiment}"
    return f"**Location {loc.id}**  \n**{loc.name}**  \nlat: {loc.lat:.3f} lon: {loc.lon:.3f}"


def swatch(color: str) -> str:
    return (f'<div style="width:18px;height:18px;margin-top:30px;background:{color};'
            'border:1px solid #444;border-radius:3px"></div>')


def slot_row(n: int, slot: dict) -> None:
    uid = slot["uid"]
    cols = st.columns([0.8, 1.1, 1.4, 0.22, 1.9, 0.75, 1.45, 2.2, 1.4], gap="xsmall", vertical_alignment="center")
    slot["show"] = cols[0].checkbox(f"**Line {n}**", value=slot["show"], key=f"{uid}-show")  # the Bokeh "Show" box
    slot["experiment"] = pick(cols[2], "Scenario", scenarios, slot["experiment"], f"{uid}-experiment", format_func=names.get)
    slot["workflow"] = pick(cols[1], "Workflow", catalog.workflows(slot["experiment"]), slot["workflow"], f"{uid}-workflow")
    cols[3].markdown(swatch(colors[slot["experiment"]]), unsafe_allow_html=True)
    scales = [s for s in SCALES if catalog.components(slot["experiment"], slot["workflow"], s)]
    slot["scale"] = pick(cols[6], "Scale", scales, slot["scale"], f"{uid}-scale", format_func=SCALES.get)
    slot["component"] = pick(cols[4], "Component", catalog.components(slot["experiment"], slot["workflow"], slot["scale"]),
                             slot["component"], f"{uid}-component", format_func=component_label)
    cols[5].markdown(f"<div style='margin-top:30px;font-family:monospace;white-space:nowrap'>{STYLE_PREVIEW[component_style(slot['component'])]}</div>",
                     unsafe_allow_html=True)
    locations = location_choices(slot["scale"])
    current = next((label for label, i in locations.items() if i == slot["location_id"]), None)
    slot["location_id"] = locations.get(pick(cols[7], "Location", list(locations), current, f"{uid}-location"), GLOBAL_ID)
    cols[8].caption(location_info(slot["experiment"], slot["scale"], slot["location_id"]))


if "slots" not in st.session_state:  # like the Bokeh dashboard: scenarios in turn, first workflow, total, first location
    plottable = {s.experiment for s in catalog.series}
    experiments = [e for e in scenarios if e in plottable] or scenarios
    st.session_state["slots"] = [{"uid": i, "experiment": experiments[i % len(experiments)], "workflow": "",
                                  "component": "total", "scale": "local", "location_id": GLOBAL_ID, "show": True}
                                 for i in range(N_LINES)]
for n, slot in enumerate(st.session_state["slots"], 1):
    slot_row(n, slot)

slots = [Slot(**{f.name: s[f.name] for f in fields(Slot)}) for s in st.session_state["slots"]]
band = BANDS[st.selectbox("Shading", list(BANDS), key="lines.band")]
frame, messages = lines_frame(catalog, slots, band, units)
for message in messages:
    st.warning(message)
if frame.empty:
    st.info("No lines to show. Turn on at least one line that has data.")
    st.stop()

years = sorted(frame["year"].unique())
# The slider spans every year of the chosen runs and their base years (the VLM files start at the base year), and starts on
# the years of the lines drawn; a change of lines starts it over.
run_years, _ = series_year_options([s for s in catalog.series if s.experiment in scenarios])
available = sorted({*run_years, *(catalog.base_years[e] for e in scenarios if e in catalog.base_years), *map(int, years)})
x_range = st.select_slider("X range (years)", available, value=(years[0], years[-1]),
                           key=option_key("lines.x", [available, years]))
# starts over whenever the lines, the band or the units change
y = y_range(float(frame["lo"].min()), float(frame["hi"].max()), option_key("lines.y", [slots, band, units]))

chart = lines_chart(frame, colors, x_range, y, band)
st.altair_chart(chart, width="stretch")
st.caption("Untick a Line box to hide that line. Drag to pan, Shift + scroll to zoom, double-click to reset.")
in_view = frame[frame["year"].between(*x_range)]  # the Excel holds the numbers of the years on screen
export_buttons("lines", in_view, chart, [option_key(f"{frame['line'].nunique()}-lines", slots), band,
                                         f"x{x_range[0]}-{x_range[1]}", f"y{y[0]:g}-{y[1]:g}"],
               {"SLOTS": slots, "BAND": band, "UNITS": units, "X_RANGE": x_range, "Y_RANGE": y})

styles = " &nbsp; ".join(f"`{STYLE_PREVIEW[component_style(c)]}` {component_label(c)}" for c in
                         ("total", "AIS", "GrIS", "glaciers", "sterodynamics", "landwaterstorage", "vlm"))
swatches = " &nbsp; ".join(f"<span style='color:{colors[e]}'>&#9632;</span> {names[e]}" for e in scenarios)
st.markdown(f"**Component legend:** &nbsp; {styles}  \n**Scenario colours:** &nbsp; {swatches}", unsafe_allow_html=True)

named = [w for w in catalog.workflows() if w not in (BY_MODULE, OTHER)]
if catalog.workflow_order and all(w in catalog.workflow_order for w in named):
    with st.expander("Workflow reference (Kopp et al. 2023, Table 2)"):
        st.markdown("Workflows as defined in Table 2 of [Kopp et al. (2023) FACTS GMD](https://doi.org/10.5194/gmd-16-7461-2023) "
                    "and matching those of AR6 [(Fox-Kemper et al., 2021)](https://doi.org/10.1017/9781009157896.011).")
        for title, rows in (("Medium-confidence workflows", MEDIUM_CONFIDENCE), ("Low-confidence workflows", LOW_CONFIDENCE)):
            st.caption(title)
            st.table(pd.DataFrame(rows, columns=REFERENCE_COLUMNS).set_index("Workflow"))
