"""Table page, laid out like the Bokeh dashboard's component table: one cell per component and scenario for a chosen
workflow, year, scale and location. The scenarios and the stations come from the sidebar."""
import streamlit as st

from facts_explorer.catalog import GLOBAL_ID
from facts_explorer.charts import table_chart
from facts_explorer.colors import SCALE_LABELS, workflow_label
from facts_explorer.frames import TABLE_DIGITS, series_year_options, table_display, table_frame
from facts_explorer.locations import location_conflicts, location_label
from facts_explorer.ui import chosen_scenarios, conflict_warning, export_buttons, html_table, option_key, pick

catalog, units = st.session_state["catalog"], st.session_state["units"]
if catalog is None:
    st.info("Enter a run folder in the sidebar to see the table.")
    st.stop()

st.markdown("**FACTS sea-level projections, by component** (TABLE)  \n"
            "Select a **workflow**, **year**, **scale** and **location** to view the median, (17th, 83rd) and "
            "[5th, 95th] percentile values for each sea-level component and scenario. Global Mean SL is the global "
            "mean; Local RSL uses the selected tide gauge.")


chosen = st.session_state.setdefault("table.chosen", {})  # each selectbox's last choice, kept while it is still offered
selected = chosen_scenarios()

workflows = [w for w in catalog.workflows() if any(w in catalog.workflows(e) for e in selected)]
if not workflows:
    st.info("The selected scenarios have no series to show.")
    st.stop()

workflow_col, year_col, scale_col, location_col = st.columns([3, 1, 1.4, 2.4])
workflow = chosen["workflow"] = pick(workflow_col, "Workflow", workflows, chosen.get("workflow"), "table.workflow",
                                     format_func=workflow_label)
scales = [s for s in ("global", "local") if any(catalog.components(e, workflow, s) for e in selected)]
scale = chosen["scale"] = pick(scale_col, "Scale", scales, chosen.get("scale"), "table.scale", format_func=SCALE_LABELS.get)

if scale == "global":
    locations = {"Global mean": GLOBAL_ID}
else:  # the sidebar's Station list, each station taken by its ID in every scenario's own run, as on the Lines page
    locations = {location_label(loc): loc.id for loc in catalog.locations.get(st.session_state.get("station_list"), [])}
if not locations:
    st.info("The Station list in the sidebar has no locations.")
    st.stop()
location = chosen["location"] = pick(location_col, "Location", list(locations), chosen.get("location"), "table.location")
location_id = locations[location]

# the years of the totals (of every series when the workflow has no total): a shorter series then reads "no data for this year"
in_scope = [s for s in catalog.series if s.experiment in selected and s.workflow == workflow and s.scale == scale]
years, problems = series_year_options([s for s in in_scope if s.component == "total"] or in_scope)
if not years:
    for message in problems:
        st.warning(message)
    st.info("No years to show.")
    st.stop()
year = chosen["year"] = pick(year_col, "Year", years, chosen.get("year"), "table.year",
                             default=2100 if 2100 in years else years[-1])

frame = table_frame(catalog, selected, workflow, scale, location_id, year, units)
display = table_display(frame)
conflict_warning(location_conflicts(catalog, selected))
for message in dict.fromkeys([*problems, *frame.attrs["errors"]]):
    st.warning(message)
st.markdown(html_table(display), unsafe_allow_html=True)
st.caption(f"Each cell: median, (17th, 83rd) and [5th, 95th] percentile, in {units} "
           f"({TABLE_DIGITS[units]} decimals, as in the Bokeh dashboard).")

title = f"{workflow}, {scale}, {location}, {year} ({units})"
chart = table_chart(display, title)
export_buttons("table", frame, chart, [option_key(f"{len(selected)}-scenarios", selected), workflow, scale,
                                       f"id{location_id}" if scale == "local" else "mean", str(year)],
               {"SCENARIOS": selected, "WORKFLOW": workflow, "SCALE": scale, "LOCATION_ID": location_id, "YEAR": year,
                "UNITS": units, "COMPONENTS": sorted({s.component for s in catalog.series}), "TITLE": title})
