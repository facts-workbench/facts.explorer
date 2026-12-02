"""Bars page, laid out like the Bokeh dashboard's grouped bar chart: a group of bars per tide gauge, one bar per scenario,
for a chosen workflow, component, scale, year and quantile. The scenarios and the stations come from the sidebar."""
import streamlit as st

from facts_explorer.catalog import GLOBAL_ID
from facts_explorer.charts import bars_chart
from facts_explorer.colors import SCALE_LABELS, scenario_colors, workflow_label
from facts_explorer.frames import bars_frame, component_union, series_year_options
from facts_explorer.locations import location_conflicts, location_label
from facts_explorer.ui import (QUANTILE_CHOICES, chosen_scenarios, conflict_warning, export_buttons, option_key, pick,
                               y_range)

catalog, units = st.session_state["catalog"], st.session_state["units"]
if catalog is None:
    st.info("Enter a run folder in the sidebar to see the bars.")
    st.stop()

st.markdown("**FACTS sea-level projections, scenario comparison** (GROUPED BAR CHART)  \n"
            "Each group = one tide gauge location. Bars within each group = the scenarios ticked in the sidebar.  \n"
            "Select **workflow**, **component**, **scale**, **year**, **quantile** and **locations**. Pick any combination "
            "of locations to compare them. Hover over any bar for location details and its value.")

chosen = st.session_state.setdefault("bars.chosen", {})  # each control's last choice, kept while it is still offered
selected = chosen_scenarios()

workflows = [w for w in catalog.workflows() if any(w in catalog.workflows(e) for e in selected)]
if not workflows:
    st.info("The selected scenarios have no series to show.")
    st.stop()

workflow_col, component_col, scale_col, year_col, quantile_col = st.columns([3, 1.4, 1.4, 1, 1.6])
workflow = chosen["workflow"] = pick(workflow_col, "Workflow", workflows, chosen.get("workflow"), "bars.workflow",
                                     format_func=workflow_label)
scales = [s for s in ("local", "global") if component_union(catalog, selected, workflow, (s,))]
scale = chosen["scale"] = pick(scale_col, "Scale", scales, chosen.get("scale"), "bars.scale", format_func=SCALE_LABELS.get)
components = component_union(catalog, selected, workflow, (scale,))
component = chosen["component"] = pick(component_col, "Component", components, chosen.get("component"), "bars.component",
                                       default="total")

# the years of the chosen component, so a scenario that stops earlier reads "no data for <year>"
years, problems = series_year_options([s for e in selected if (s := catalog.find(e, workflow, component, scale))])
if not years:
    for message in problems:
        st.warning(message)
    st.info("No years to show.")
    st.stop()
year = chosen["year"] = pick(year_col, "Year", years, chosen.get("year"), "bars.year", default=2100 if 2100 in years else years[-1])
quantile_label = chosen["quantile"] = pick(quantile_col, "Quantile", list(QUANTILE_CHOICES), chosen.get("quantile"),
                                           "bars.quantile", default="Median (50th)")
quantile = QUANTILE_CHOICES[quantile_label]

if scale == "global":
    location_ids = [GLOBAL_ID]  # one group, the global mean: nothing to choose
else:  # the sidebar's Station list, each station taken by its ID in every scenario's own run, as on the Lines page
    locations = {location_label(loc): loc.id for loc in catalog.locations.get(st.session_state.get("station_list"), [])}
    if not locations:
        st.info("The Station list in the sidebar has no locations.")
        st.stop()
    # like the Bokeh dashboard it starts with none; the choice is kept in `chosen` while the Global scale hides the box
    picked = chosen["locations"] = st.multiselect(
        "Locations", list(locations), default=[label for label in chosen.get("locations", []) if label in locations],
        placeholder="Search locations...", key=option_key("bars.locations", list(locations)))
    if not picked:
        st.info("Pick at least one location to draw its bars.")
        st.stop()
    location_ids = [locations[label] for label in picked]

frame, messages = bars_frame(catalog, selected, workflow, component, scale, location_ids, year, quantile, units)
conflict_warning(location_conflicts(catalog, selected))
for message in dict.fromkeys([*problems, *messages]):
    st.warning(message)
if frame.empty:
    st.info("No bars to show.")
    st.stop()

# starts over whenever the bars or the units change
y = y_range(float(frame["value"].min()), float(frame["value"].max()),
            option_key("bars.y", [selected, workflow, component, scale, location_ids, year, quantile, units]))
title = (f"RSL Projections at {year} - SSP Comparison per Tide Gauge "
         f"({workflow}, {component}, {scale}, {quantile_label}, {units})")
chart = bars_chart(frame, scenario_colors(catalog.experiments()), y, title)
st.altair_chart(chart, width="stretch")
export_buttons("bars", frame, chart, [
    option_key(f"{len(selected)}-scenarios", selected), workflow, component, scale,
    option_key(f"{len(location_ids)}-locations", location_ids) if scale == "local" else "mean", str(year),
    f"p{quantile}", f"y{y[0]:g}-{y[1]:g}"],
    {"SCENARIOS": selected, "WORKFLOW": workflow, "COMPONENT": component, "SCALE": scale, "LOCATION_IDS": location_ids,
     "YEAR": year, "QUANTILE": quantile, "UNITS": units, "Y_RANGE": y, "TITLE": title})
