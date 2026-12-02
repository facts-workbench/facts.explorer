"""Tidy frames for the views. Percentiles come from the loader; frames only select slices and convert units."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from facts_explorer.catalog import COMPONENTS, GLOBAL_ID, Catalog, Location, Series
from facts_explorer.colors import scenario_label
from facts_explorer.loader import QUANTILES, UNIT_FACTOR, DataError, load_quantiles, series_years
from facts_explorer.locations import location_label, union_locations

# The frames are what the Excel files hold: one row per plotted value, the selection spelled out in columns.
TABLE_COLUMNS = ["experiment", "workflow", "component", "scale", "location_id", "location_name", "year",
                 *(f"p{q}" for q in QUANTILES), "units", "status"]
BARS_COLUMNS = ["location_id", "location_name", "lat", "lon", "experiment", "scenario", "workflow", "component", "scale", "year",
                "value", "p17", "p83", "quantile", "units"]
MAP_COLUMNS = ["location_id", "name", "lat", "lon", "year", "value", "p17", "p83", "units"]
MAP_EXPORT_COLUMNS = ["experiment", "workflow", "component", "location_id", "name", "lat", "lon", "year", "value", "p17", "p83",
                      "quantile", "units"]
TABLE_DIGITS = {"mm": 1, "cm": 2, "m": 4}  # the Bokeh dashboard's table: 0.1 mm in every unit
MAP_NAMES_SHOWN = 10  # locations named in one note of the Map before "and N more"
LINE_COLUMNS = ["line", "experiment", "scenario", "workflow", "component", "scale", "location_id", "location_name", "year",
                *(f"p{q}" for q in QUANTILES), "lo", "hi", "units"]


@dataclass(frozen=True)
class Slot:
    """One line of the Lines page. `component` is the catalog label; `location_id` is GLOBAL_ID at global scale."""
    experiment: str
    workflow: str
    component: str
    scale: str
    location_id: int
    show: bool = True


def lines_frame(catalog: Catalog, slots: list[Slot], band: str, units: str) -> tuple[pd.DataFrame, list[str]]:
    """One row per line and year, values in `units`, `lo`/`hi` = the band's percentiles ("17-83" or "5-95"). The `line`
    label is the Bokeh dashboard's legend entry, "Line N: <scenario> - <component> - <location>": the slot number keeps it
    unique, and the scenario is named as the Table and Bars do (the experiment itself when two shown slots have experiments
    with the same scenario label, ssp585 and ssp585.io).
    Slots that are hidden or cannot be drawn add no rows; the second item says why for each one that cannot."""
    lo_q, hi_q = band.split("-")
    factor = UNIT_FACTOR[units]
    scenarios = scenario_names(list(dict.fromkeys(s.experiment for s in slots if s.show)))
    parts, msgs = [], []
    for n, slot in enumerate(slots, 1):
        if not slot.show:
            continue
        if not any(s.experiment == slot.experiment for s in catalog.series):
            msgs.append(f"Line {n}: {slot.experiment} has no plottable series")
            continue
        series = catalog.find(slot.experiment, slot.workflow, slot.component, slot.scale)
        if series is None:
            msgs.append(f"Line {n}: {slot.component} is not available at {slot.scale} scale")
            continue
        if slot.scale == "global":
            loc_id, name = GLOBAL_ID, "Global mean"
        else:
            loc = next((loc for loc in catalog.locations.get(slot.experiment, []) if loc.id == slot.location_id), None)
            if loc is None:
                msgs.append(f"Line {n}: location {slot.location_id} is not in {slot.experiment}")
                continue
            loc_id, name = loc.id, loc.name
        try:
            quantiles = load_quantiles(series, (loc_id,))
        except DataError as err:
            msgs.append(f"Line {n}: {err}")
            continue
        values = quantiles.isel(locations=0).values * factor  # a new array: the loader's result is cached and shared
        if np.isnan(values[QUANTILES.index(50)]).all():
            msgs.append(f"Line {n}: no data at {name}")
            continue
        part = pd.DataFrame(values.T, columns=[f"p{q}" for q in QUANTILES])
        # numbered by slot (hidden ones count), so two slots never share a label, whatever they select
        label = f"Line {n}: " + " - ".join([scenarios[slot.experiment], slot.component, name])
        parts.append(part.assign(
            line=label, experiment=slot.experiment, scenario=scenarios[slot.experiment], workflow=slot.workflow, component=slot.component, scale=slot.scale,
            location_id=loc_id, location_name=name, year=quantiles["years"].values, lo=part[f"p{lo_q}"],
            hi=part[f"p{hi_q}"], units=units))
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=LINE_COLUMNS)
    return frame[LINE_COLUMNS], msgs


def scenario_names(experiments: list[str]) -> dict[str, str]:
    """How each experiment is named as a column or legend entry: its scenario label, or the experiment name itself when
    two of them share a label (ssp585 and ssp585.io)."""
    labels = [scenario_label(e) for e in experiments]
    return {e: e if labels.count(label) > 1 else label for e, label in zip(experiments, labels)}


def component_union(catalog: Catalog, experiments: list[str], workflow: str, scales: tuple[str, ...]) -> list[str]:
    """The components the workflow has at any of `scales` in any of the experiments: those of COMPONENTS first, then the
    others sorted."""
    found = {c for e in experiments for sc in scales for c in catalog.components(e, workflow, sc)}
    return [c for c in COMPONENTS if c in found] + sorted(found - set(COMPONENTS))


def series_year_options(series: list[Series]) -> tuple[list[int], list[str]]:
    """The years found in any of `series`, sorted, and the message of each series whose years cannot be read."""
    years, problems = set(), []
    for s in series:
        try:
            years.update(series_years(s))
        except DataError as err:
            problems.append(str(err))
    return sorted(years), problems


def _cells(catalog: Catalog, experiment: str, workflow: str, component: str, scale: str, loc_ids: list[int],
           year: int) -> list[tuple[np.ndarray | None, str]]:
    """(percentiles in mm, status) of one series at each of `loc_ids`, in that order; the percentiles are None unless the
    status is "ok". The series is read once for all the locations. A DataError from the loader passes up.
    This is the one place that decides a cell's status, for the Table and the Bars."""
    series = catalog.find(experiment, workflow, component, scale)
    if series is None:
        return [(None, "not available")] * len(loc_ids)
    known = {loc.id for loc in catalog.locations.get(experiment, [])}
    cells = {i: (None, "not in this run") for i in loc_ids if scale == "local" and i not in known}
    here = [i for i in loc_ids if i not in cells]
    if here and year not in series_years(series):
        cells.update({i: (None, "no data for this year") for i in here})
    elif here:
        values = load_quantiles(series, tuple(here)).sel(years=year).values  # quantile x location
        cells.update({i: (None, "no data") if np.isnan(v).any() else (v, "ok") for i, v in zip(here, values.T)})
    return [cells[i] for i in loc_ids]


def table_frame(catalog: Catalog, experiments: list[str], workflow: str, scale: str, location_id: int, year: int,
                units: str) -> pd.DataFrame:
    """One row per component and experiment, values in `units`, each row carrying the selection (workflow, scale, location
    and year). The components are those the workflow has at either scale in any of the experiments, so one that exists
    only at the other scale reads "not available". A cell the loader cannot read is "no data"; the loader's messages (each
    once) are in `frame.attrs["errors"]`."""
    factor = UNIT_FACTOR[units]
    components = component_union(catalog, experiments, workflow, ("global", "local"))
    loc_id = GLOBAL_ID if scale == "global" else location_id
    loc_name = _group_names(catalog, experiments, scale, [loc_id])[loc_id]
    rows, errors = [], []
    for component in components:
        for experiment in experiments:
            try:
                values, status = _cells(catalog, experiment, workflow, component, scale, [loc_id], year)[0]
            except DataError as err:
                values, status = None, "no data"
                errors.append(str(err))
            # a new array: the loader's result is cached and shared
            rows.append([experiment, workflow, component, scale, loc_id, loc_name, year,
                         *(np.full(len(QUANTILES), np.nan) if values is None else values * factor), units, status])
    frame = pd.DataFrame(rows, columns=TABLE_COLUMNS)
    frame.attrs["errors"] = list(dict.fromkeys(errors))
    return frame


def table_display(frame: pd.DataFrame) -> pd.DataFrame:
    """Strings for the page: rows are the components, columns the scenarios, both in the order of `frame`. A cell reads,
    as in the Bokeh dashboard, "median" / "(17th, 83rd)" / "[5th, 95th]" on three lines, or its status when there is no
    number. Two experiments with the same scenario label (ssp585 and ssp585.io) are both headed by their experiment name."""
    names = scenario_names(list(dict.fromkeys(frame["experiment"])))
    digits = TABLE_DIGITS[frame["units"].iloc[0]]

    def text(row) -> str:
        if row["status"] != "ok":
            return row["status"]
        p5, p17, p50, p83, p95 = (f"{row[f'p{q}']:.{digits}f}" for q in QUANTILES)
        return f"{p50}\n({p17}, {p83})\n[{p5}, {p95}]"

    cells = frame.assign(text=frame.apply(text, axis=1), column=frame["experiment"].map(names))
    wide = cells.pivot(index="component", columns="column", values="text")
    return wide.reindex(index=list(dict.fromkeys(frame["component"])), columns=list(names.values())).rename_axis(index=None, columns=None)


def _group_names(catalog: Catalog, experiments: list[str], scale: str, location_ids: list[int]) -> dict[int, str]:
    """The name of each bar group by location ID, in the order given: the location's name, with " (ID)" added when two
    of the groups would otherwise read the same. At global scale the one group is the global mean."""
    if scale == "global":
        return {GLOBAL_ID: "Global mean"}
    found = {loc.id: loc.name for loc in union_locations(catalog, experiments)}
    names = {i: found.get(i, str(i)) for i in location_ids}
    taken = list(names.values())
    return {i: f"{name} ({i})" if taken.count(name) > 1 else name for i, name in names.items()}


def bars_frame(catalog: Catalog, experiments: list[str], workflow: str, component: str, scale: str,
               location_ids: list[int], year: int, quantile: int, units: str) -> tuple[pd.DataFrame, list[str]]:
    """One row per bar (a location and an experiment) at `year`, in `units`: `value` is percentile `quantile`, with the
    17th and 83rd percentiles for the range; each row carries the location's lat and lon (NaN for the global mean), the
    workflow, component, scale and year. Rows are grouped by location, in the order given, then by experiment.
    A bar that cannot be drawn has no row and the second item says why (each message once): the status of a cell is
    the Table's, a number is never filled in. At global scale `location_ids` is ignored: the one group is the global
    mean. A DataError blanks only the bars it concerns, and its message (it names the file) is one of the messages."""
    factor = UNIT_FACTOR[units]
    q, lo, hi = (QUANTILES.index(p) for p in (quantile, 17, 83))
    scenarios = scenario_names(experiments)
    names = _group_names(catalog, experiments, scale, location_ids)
    coords = {loc.id: (loc.lat, loc.lon) for loc in union_locations(catalog, experiments)}  # the global mean has none
    ids = list(names)
    cells, errors = {}, []
    for experiment in experiments:
        try:
            cells[experiment] = _cells(catalog, experiment, workflow, component, scale, ids, year)
        except DataError:  # a location the files lack must not blank the others, so find out which ones fail
            cells[experiment] = []
            for i in ids:
                try:
                    cells[experiment] += _cells(catalog, experiment, workflow, component, scale, [i], year)
                except DataError as err:
                    errors.append(str(err))
                    cells[experiment].append((None, "error"))
    rows, msgs = [], []
    for k, (loc_id, name) in enumerate(names.items()):
        for experiment in experiments:
            values, status = cells[experiment][k]
            scenario = scenarios[experiment]
            if values is None:
                if status != "error":
                    msgs.append({"not available": f"{scenario}: {component} is not available at {scale} scale",
                                 "not in this run": f"{scenario}: {name} not in this run",
                                 "no data for this year": f"{workflow}: no data for {year}",
                                 "no data": f"{scenario}: {name} has no data"}[status])
                continue
            scaled = values * factor  # a new array: the loader's result is cached and shared
            rows.append([loc_id, name, *coords.get(loc_id, (np.nan, np.nan)), experiment, scenario, workflow, component, scale, year,
                         scaled[q], scaled[lo], scaled[hi], quantile, units])
    return pd.DataFrame(rows, columns=BARS_COLUMNS), list(dict.fromkeys([*msgs, *errors]))


def _locations_note(what: str, locations: list[Location]) -> str:
    """"No data for 3 locations: Station_D (9004), ...": at most MAP_NAMES_SHOWN of them named, then "and N more"."""
    names = [location_label(loc) for loc in locations]
    more = f", and {len(names) - MAP_NAMES_SHOWN} more" if len(names) > MAP_NAMES_SHOWN else ""
    return f"{what} for {len(names)} location{'' if len(names) == 1 else 's'}: {', '.join(names[:MAP_NAMES_SHOWN])}{more}"


def map_frame(catalog: Catalog, experiment: str, workflow: str, component: str, quantile: int,
              units: str) -> tuple[pd.DataFrame, list[str]]:
    """One row per year and location of the local series, in `units`: `value` is percentile `quantile`, with the 17th and
    83rd percentiles for the range. Only rows with a finite value at a place with finite coordinates are kept (NaN is never
    drawn as 0). The notes say which locations have no row and why, each group once: "No data for ..." (NaN in every year,
    or missing from the file) and "No coordinates for ..." (not in the run's location list, or no finite lat/lon).
    A series that is missing or that the loader cannot read gives an empty frame and one note (the loader's names the file)."""
    series = catalog.find(experiment, workflow, component, "local")
    if series is None:
        return pd.DataFrame(columns=MAP_COLUMNS), [f"{experiment} has no {component} series at local scale in {workflow}"]
    try:
        quantiles = load_quantiles(series)
    except DataError as err:
        return pd.DataFrame(columns=MAP_COLUMNS), [str(err)]
    q, lo, hi = (QUANTILES.index(p) for p in (quantile, 17, 83))
    scaled = quantiles.values * UNIT_FACTOR[units]  # a new array: the loader's result is cached and shared
    ids, years = quantiles["locations"].values, quantiles["years"].values
    listed = {loc.id: loc for loc in catalog.locations.get(experiment, [])}
    places = [listed.get(int(i), Location(int(i), str(int(i)), np.nan, np.nan)) for i in ids]
    rows = pd.DataFrame({"location_id": ids, "name": [loc.name for loc in places], "lat": [loc.lat for loc in places],
                         "lon": [loc.lon for loc in places]}).iloc[np.tile(np.arange(len(ids)), len(years))]
    rows = rows.reset_index(drop=True).assign(year=np.repeat(years, len(ids)), value=scaled[q].ravel(), p17=scaled[lo].ravel(),
                                              p83=scaled[hi].ravel(), units=units)
    frame = rows[np.isfinite(rows[["value", "lat", "lon"]]).all(axis=1)].reset_index(drop=True)
    has_value, in_file = np.isfinite(scaled[q]).any(axis=0), set(ids.tolist())
    no_data = [loc for loc, ok in zip(places, has_value) if not ok] + [loc for i, loc in listed.items() if i not in in_file]
    no_place = [loc for loc, ok in zip(places, has_value) if ok and not (np.isfinite(loc.lat) and np.isfinite(loc.lon))]
    notes = [_locations_note(what, group) for what, group in (("No data", no_data), ("No coordinates", no_place)) if group]
    return frame[MAP_COLUMNS], notes


def map_export(frame: pd.DataFrame, experiment: str, workflow: str, component: str, quantile: int) -> pd.DataFrame:
    """The Map's Excel sheet: the `map_frame` rows with the selection spelled out in columns, as on the other pages. They
    are not in `map_frame` itself, because the chart embeds that frame and a gridded run has thousands of rows a decade."""
    return frame.assign(experiment=experiment, workflow=workflow, component=component, quantile=quantile)[MAP_EXPORT_COLUMNS]


def color_domain(frame: pd.DataFrame) -> tuple[float, float, str]:
    """The colour scale of the Map over every year of `frame`, so it stays put while the decade changes:
    (0, max, "seq") when no value is negative, else (-m, m, "div") with m the largest absolute value."""
    low, high = float(frame["value"].min()), float(frame["value"].max())
    if low >= 0:
        return 0.0, high, "seq"
    m = max(abs(low), abs(high))
    return -m, m, "div"


def map_extent(frame: pd.DataFrame) -> tuple[float, float, float, float]:
    """(lon_min, lat_min, lon_max, lat_max) of the `lon` and `lat` columns, padded on each side by 10 % of the span but at
    least 2 degrees, and kept within the globe. Longitudes are read modulo 360, so a file that runs from 0 to 360 gives the
    same view as one from -180 to 180; the frame keeps the file's longitudes (the Vega projection wraps the dots itself)."""
    def padded(values: pd.Series, limit: float) -> tuple[float, float]:
        low, high = float(values.min()), float(values.max())
        pad = max(0.1 * (high - low), 2.0)
        return max(low - pad, -limit), min(high + pad, limit)

    lon = (frame["lon"] + 180.0) % 360.0 - 180.0
    (lon_min, lon_max), (lat_min, lat_max) = padded(lon, 180.0), padded(frame["lat"], 90.0)
    return lon_min, lat_min, lon_max, lat_max


def default_y_range(low: float, high: float) -> tuple[float, float]:
    """The default Y range of a chart of data from `low` to `high`: from 0 (lower when the data go below 0) to just above
    the highest value."""
    return min(0.0, low), max(0.0, high) * 1.05
