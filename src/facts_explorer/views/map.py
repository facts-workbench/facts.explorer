"""Map page, after the NASA IPCC AR6 Sea Level Projection Tool: a dot per location, coloured by the sea-level change of the
chosen scenario, workflow, component and percentile in a chosen decade. Clicking a dot opens that location's full projection
under the map: the curves of every scenario ticked in the sidebar and the component table of the decade."""
import streamlit as st

from facts_explorer.charts import LEGEND_POSITIONS, LEGEND_SIZES, lines_chart, map_chart
from facts_explorer.colors import component_label, scenario_colors, workflow_label
from facts_explorer.frames import (Slot, color_domain, lines_frame, map_export, map_extent, map_frame, scenario_names,
                                   table_display, table_frame)
from facts_explorer.ui import QUANTILE_CHOICES, chosen_scenarios, export_buttons, html_table, option_key, pick

catalog, units = st.session_state["catalog"], st.session_state["units"]
if catalog is None:
    st.info("Enter a run folder in the sidebar to see the map.")
    st.stop()


chosen = st.session_state.setdefault("map.chosen", {})  # each control's last choice, kept while it is still offered
selected = chosen_scenarios()
names = scenario_names(selected)

controls, view = st.columns([0.8, 3], gap="medium")  # the NASA tool's control panel beside the map
panel = controls.container(border=True)
panel.markdown("**FACTS sea-level projections by location** (MAP)  \nLocal sea-level change relative to the run's base "
               "year. Click a location for its full projection.")
experiment = chosen["experiment"] = pick(panel, "Scenario", selected, chosen.get("experiment"), "map.experiment",
                                         format_func=names.get)
workflows = [w for w in catalog.workflows(experiment) if catalog.components(experiment, w, "local")]
if not workflows:
    st.info(f"{experiment} has no local series, so there are no locations to map.")
    st.stop()
workflow = chosen["workflow"] = pick(panel, "Workflow", workflows, chosen.get("workflow"), "map.workflow",
                                     format_func=workflow_label)
component = chosen["component"] = pick(panel, "Component", catalog.components(experiment, workflow, "local"),
                                       chosen.get("component"), "map.component", default="total", format_func=component_label)
quantile_label = chosen["quantile"] = pick(panel, "Show", list(QUANTILE_CHOICES), chosen.get("quantile"), "map.quantile",
                                           default="Median (50th)")
quantile = QUANTILE_CHOICES[quantile_label]
panel.caption("Local scale only: one dot per location.")

frame, messages = map_frame(catalog, experiment, workflow, component, quantile, units)
if frame.empty:  # nothing can be drawn, so the notes are the reason
    for message in messages:
        st.warning(message)
    st.info("Nothing to map for this selection.")
    st.stop()

years = [int(y) for y in sorted(frame["year"].unique())]
# ponytail: a play button that steps through the decades is a follow-up (spec 7.3, optional); the slider does it by hand
if len(years) == 1:  # a slider needs two positions
    year = chosen["year"] = years[0]
    panel.caption(f"The series has one year, {year}.")
else:
    remembered = chosen.get("year") if chosen.get("year") in years else (2100 if 2100 in years else years[-1])
    year = chosen["year"] = panel.select_slider("Decade", years, value=remembered, key=option_key("map.decade", years))

# The picked location (a click on a dot). The chart drops its selection whenever its data change (a new decade, say), so
# the pick is kept here and only a new click replaces it; Close clears it.
state = st.session_state.get("map.chart") or {}
# a click on the land or the sea is a selection too, one without a location_id: it picks nothing
clicked = [p["location_id"] for p in state.get("selection", {}).get("station") or [] if "location_id" in p]
if clicked and clicked != chosen.get("clicked"):
    chosen["station"] = clicked[0]
chosen["clicked"] = clicked
loc = next((loc for loc in catalog.locations.get(experiment, []) if loc.id == chosen.get("station")), None)
panel.caption("Scroll (or pinch) on the map to zoom, drag to move it, double-click to see every location again.")
legend_box = panel.expander("Legend")
legend_position = chosen["legend_position"] = pick(legend_box, "Legend position", list(LEGEND_POSITIONS),
                                                   chosen.get("legend_position"), "map.legend_position")
legend_size = chosen["legend_size"] = legend_box.select_slider("Legend size", list(LEGEND_SIZES),
                                                               value=chosen.get("legend_size", "Medium"), key="map.legend_size")

# the colours and the view come from every decade and location, so they stay put while the decade changes
title = f"{names[experiment]}, {workflow}, {component}, {year} ({units})"
chart = map_chart(frame[frame["year"] == year], color_domain(frame), map_extent(frame), quantile, title, legend_position,
                  legend_size)
# it stretches to the column (and the screen, in full screen) and keeps the whole view in it, the PDF is MAP_WIDTH x
# MAP_HEIGHT; one key, so a picked location stays while the controls change
view.altair_chart(chart, width="stretch", on_select="rerun", selection_mode="station", key="map.chart")
with view:
    for message in messages:
        st.caption(message)
    export_buttons("map", map_export(frame, experiment, workflow, component, quantile), chart,
                   [experiment, workflow, component, f"p{quantile}", str(year), legend_position, legend_size],
                   {"EXPERIMENT": experiment, "WORKFLOW": workflow, "COMPONENT": component, "QUANTILE": quantile,
                    "YEAR": year, "UNITS": units, "TITLE": title, "LEGEND_POSITION": legend_position,
                    "LEGEND_SIZE": legend_size})

# the NASA tool's "full projection" of the picked location
if loc is None:
    st.stop()
head, close = st.columns([8, 1], vertical_alignment="bottom")
if close.button("Close", key="map.close"):
    del chosen["station"]
    st.rerun()  # draw the map again without the pick
head.subheader(f"{loc.name} ({loc.id})")
st.caption(f"lat {loc.lat:.3f}, lon {loc.lon:.3f}. {workflow_label(workflow)}. Relative to the run's base year.")

in_runs = [e for e in selected if catalog.find(e, workflow, component, "local")
           and any(other.id == loc.id for other in catalog.locations.get(e, []))]
lines, notes = lines_frame(catalog, [Slot(e, workflow, component, "local", loc.id) for e in in_runs], "17-83", units)
for note in notes:
    st.caption(note)
if not lines.empty:
    lines = lines.assign(line=lines["scenario"])  # one curve per scenario, named by it, as in the NASA tool
    x = (int(lines["year"].min()), int(lines["year"].max()))
    y = (min(0.0, float(lines["lo"].min())), max(0.0, float(lines["hi"].max())) * 1.05)
    projection = lines_chart(lines, scenario_colors(catalog.experiments()), x, y).properties(
        title=f"Projected sea-level change at {loc.name} ({loc.id}), {workflow}, {component}")
    st.altair_chart(projection, width="stretch")
    st.caption("Median with the 17th to 83rd percentile range shaded, for every scenario ticked in the sidebar.")

table = table_frame(catalog, selected, workflow, "local", loc.id, year, units)
for message in table.attrs["errors"]:
    st.warning(message)
st.markdown(f"**Projected sea-level change in {year}, by component**: median, (17th, 83rd) and [5th, 95th] percentile, "
            f"in {units}")
st.markdown(html_table(table_display(table)), unsafe_allow_html=True)
