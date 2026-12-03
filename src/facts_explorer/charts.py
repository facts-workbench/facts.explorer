"""Altair charts for the views. Each takes a tidy frame from frames.py; the data is embedded in the spec."""
import math
from functools import cache
from importlib.resources import files

import altair as alt
import pandas as pd

from facts_explorer.colors import component_style, continuous_range

alt.data_transformers.disable_max_rows()  # a gridded run has thousands of dots, past Altair's default limit of 5000 rows
ORDINAL = {"5": "5th", "17": "17th", "83": "83rd", "95": "95th"}
MAP_WIDTH, MAP_HEIGHT = 760, 480  # pixels; the Map is drawn at this size on screen and in the PDF
MAX_MERCATOR_LAT = 85.0  # Mercator stretches without limit towards the poles
MANY_DOTS = 200  # more dots than this on the Map (a gridded run) are drawn smaller


def _digits(units: str) -> str:
    return ".3f" if units == "m" else ".1f"  # 1 mm precision in metres, 0.1 in mm and cm

def _quantile_name(q: int) -> str:
    return "Median" if q == 50 else f"{ORDINAL[str(q)]} percentile"


DASH = {"solid": [], "dashed": [6, 4], "dotted": [1, 3]}  # the Bokeh dashboard's line styles
ASTERISK = "M0,-1L0,1M-0.87,-0.5L0.87,0.5M-0.87,0.5L0.87,-0.5"  # Vega has no asterisk shape
SHAPE = {"circle": "circle", "diamond": "diamond", "asterisk": ASTERISK, "triangle": "triangle-up"}  # its marker styles


def lines_chart(frame: pd.DataFrame, colors: dict[str, str], x_range: tuple[int, int],
                y_range: tuple[float, float], band: str = "17-83") -> alt.LayerChart:
    """The Bokeh dashboard's line plot: per `line` a shaded band and the median, coloured by the line's experiment
    (`colors[experiment]`) and drawn in its component's style (a dashed, solid or dotted line, or markers). The legend
    sits in the plot. `band` ("17-83" or "5-95") names the band in the hover. Drag
    pans, Shift + scroll zooms, double-click resets. Hovering shows the nearest median point: Location, Scenario,
    Workflow, Component, Year, Median and the band."""
    lines = frame.drop_duplicates("line")
    names, styles = lines["line"].tolist(), [component_style(c) for c in lines["component"]]
    units = frame["units"].iloc[0]
    digits = _digits(units)
    # labels only at years the data has: left to itself Vega-Lite labels "nice" years (2025 in decadal data)
    years = sorted(int(y) for y in frame["year"].unique() if x_range[0] <= y <= x_range[1])
    x = alt.X("year:Q", title="Years", axis=alt.Axis(format="d", values=years), scale=alt.Scale(domain=list(x_range)))
    title = f"Sea-level change ({units})"
    y_scale = alt.Scale(domain=list(y_range))
    y_median = alt.Y("p50:Q", title=title, scale=y_scale)
    # the band and the hover point take their colour straight from the data (no scale), which keeps them out of the legend
    data = frame.assign(shade=frame["experiment"].map(colors), style=frame["component"].map(component_style))
    color_scale = alt.Scale(domain=names, range=[colors[e] for e in lines["experiment"]])
    color = alt.Color("line:N", scale=color_scale,
                      legend=alt.Legend(title=None, orient="top-left", labelLimit=0, symbolType="stroke",
                                        symbolStrokeWidth=2, fillColor="white", labelColor="black", padding=4))
    area = alt.Chart(data).mark_area(clip=True, tooltip=False).encode(
        x=x, y=alt.Y("lo:Q", title=title, scale=y_scale), y2="hi:Q", detail="line:N",
        fill=alt.Fill("shade:N", scale=None), opacity=alt.value(0.2))
    median = alt.Chart(data).transform_filter(alt.FieldOneOfPredicate("style", list(DASH))).mark_line(
        clip=True, strokeWidth=2, tooltip=False).encode(
        x=x, y=y_median, color=color,
        strokeDash=alt.StrokeDash("line:N", legend=None, scale=alt.Scale(domain=names, range=[DASH.get(s, []) for s in styles])))
    markers = alt.Chart(data).transform_filter(alt.FieldOneOfPredicate("style", list(SHAPE))).mark_point(
        clip=True, size=60, strokeWidth=1.5, tooltip=False).encode(
        x=x, y=y_median, color=alt.Color("line:N", scale=color_scale, legend=None),
        shape=alt.Shape("line:N", legend=None, scale=alt.Scale(domain=names, range=[SHAPE.get(s, "circle") for s in styles])))
    lo_q, hi_q = band.split("-")
    # format="" on text tooltips: without a format Vega-Lite reads those fields from the wrong object in the nearest-point tooltip
    nearest = alt.selection_point(nearest=True, on="pointerover", clear="pointerout", fields=["line", "year"], empty=False)
    hover = alt.Chart(data).mark_point(filled=True, size=70, clip=True).encode(
        x=x, y=y_median, fill=alt.Fill("shade:N", scale=None), opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("location_name:N", title="Location", format=""),
                 alt.Tooltip("scenario:N", title="Scenario", format=""),
                 alt.Tooltip("workflow:N", title="Workflow", format=""),
                 alt.Tooltip("component:N", title="Component", format=""),
                 alt.Tooltip("year:Q", title="Year", format="d"),
                 alt.Tooltip("p50:Q", title=f"Median ({units})", format=digits),
                 alt.Tooltip("lo:Q", title=f"{ORDINAL[lo_q]} percentile ({units})", format=digits),
                 alt.Tooltip("hi:Q", title=f"{ORDINAL[hi_q]} percentile ({units})", format=digits)]).add_params(nearest)
    pan_zoom = alt.selection_interval(bind="scales", encodings=["x", "y"], zoom="wheel![event.shiftKey]")
    # independent legends: otherwise the marker layer turns the legend symbols into dashed circles
    return alt.layer(area.add_params(pan_zoom), median, markers, hover).properties(
        height=500, title="Interactive sea-level projections").resolve_legend(
        color="independent", strokeDash="independent", shape="independent")


def table_chart(display: pd.DataFrame, title: str = "") -> alt.Chart:
    """The displayed table as a plain grid of text, one row per component and one column per scenario (for the PDF)."""
    cells = display.reset_index(names="component").melt("component", var_name="scenario", value_name="text")
    x = alt.X("scenario:N", sort=display.columns.tolist(), title=None, axis=alt.Axis(orient="top", labelAngle=0, domain=False))
    y = alt.Y("component:N", sort=display.index.tolist(), title=None, axis=alt.Axis(domain=False))
    return alt.Chart(cells, title=title).mark_text(fontSize=11, lineBreak="\n").encode(x=x, y=y, text="text:N").properties(
        width=220 * display.shape[1], height=60 * display.shape[0])


def bars_chart(frame: pd.DataFrame, colors: dict[str, str], y_range: tuple[float, float], title: str = "") -> alt.Chart:
    """The Bokeh dashboard's grouped bar chart from a bars_frame: a group per tide gauge and a bar per scenario, both in
    the order of `frame`, the bar coloured by its experiment (`colors[experiment]`), the y axis over `y_range`. Hover
    shows the Bokeh dashboard's Location, Scenario, Value, Lat and Lon (no coordinates for the global mean)."""
    units = frame["units"].iloc[0]
    digits = _digits(units)
    bars = frame.drop_duplicates("experiment")
    scenarios = bars["scenario"].tolist()
    tooltip = [alt.Tooltip("location_name:N", title="Location"), alt.Tooltip("scenario:N", title="Scenario"),
               alt.Tooltip("value:Q", title=f"Value ({units})", format=digits)]
    if frame["lat"].notna().all():
        tooltip += [alt.Tooltip("lat:Q", title="Lat", format=".3f"), alt.Tooltip("lon:Q", title="Lon", format=".3f")]
    gap = 1 - len(scenarios) * min(0.15, 0.8 / len(scenarios))  # Bokeh's bar width: 0.15 of the gauge spacing, 0.8 at most
    chart = alt.Chart(frame, title=title or alt.Undefined).mark_bar(clip=True, stroke="white", strokeWidth=0.5).encode(
        x=alt.X("location_name:N", sort=frame["location_name"].drop_duplicates().tolist(), title="Tide Gauge",
                scale=alt.Scale(paddingInner=gap, paddingOuter=gap / 2),
                axis=alt.Axis(labelAngle=-57)),  # Bokeh's label orientation of 1 radian
        xOffset=alt.XOffset("scenario:N", sort=scenarios),
        y=alt.Y("value:Q", title=f"RSL Change ({units})", scale=alt.Scale(domain=list(y_range))),
        color=alt.Color("scenario:N", legend=alt.Legend(title="Scenario", orient="right"),
                        scale=alt.Scale(domain=scenarios, range=[colors[e] for e in bars["experiment"]])),
        tooltip=tooltip)
    return chart.properties(width=alt.Step(30 * len(scenarios) + 30), height=520)  # the step only sizes the PDF: the page stretches it


@cache
def _land() -> str:
    """The bundled coastline (Natural Earth land, TopoJSON text), read once. It stays text: Altair walks every number of a
    parsed one on each build and serialisation (over a second), and Vega-Lite parses a string by the data's format."""
    return (files("facts_explorer") / "data" / "land-50m.json").read_text(encoding="utf-8")


def mercator_view(extent: tuple[float, float, float, float], width: float, height: float) -> dict:
    """Projection `scale` (pixels per radian) and `center` ([lon, lat] in degrees) that make a Mercator map of `extent`
    (lon_min, lat_min, lon_max, lat_max) fill a width x height view, the extent touching the edges of the tighter dimension.
    Latitudes are held within MAX_MERCATOR_LAT. ponytail: no wrap across the antimeridian, and an extent entirely beyond
    85 degrees has no height to fit."""
    lon_min, lat_min, lon_max, lat_max = extent
    y_min, y_max = (math.asinh(math.tan(math.radians(max(-MAX_MERCATOR_LAT, min(MAX_MERCATOR_LAT, lat))))) for lat in (lat_min, lat_max))
    scale = min(width / math.radians(lon_max - lon_min), height / (y_max - y_min))
    return {"scale": scale, "center": [(lon_min + lon_max) / 2, math.degrees(math.atan(math.sinh((y_min + y_max) / 2)))]}


# Vega legend orient: a corner inside the map (outside, it would stick out of the stretched chart and be cut off)
LEGEND_POSITIONS = {"Bottom right": "bottom-right", "Bottom left": "bottom-left", "Top right": "top-right", "Top left": "top-left"}
LEGEND_SIZES = {"Small": (110, 8, 9, 10), "Medium": (180, 12, 11, 12), "Large": (300, 18, 14, 15)}  # length, thickness, label, title


def map_chart(frame_for_year: pd.DataFrame, domain: tuple[float, float, str], extent: tuple[float, float, float, float],
              quantile: int = 50, title: str = "", legend_position: str = "Bottom right",
              legend_size: str = "Medium") -> alt.LayerChart:
    """Laid out after the NASA IPCC AR6 Sea Level Projection Tool: sea, dark land (the bundled coastline) and a dot per row
    of `frame_for_year` (a map_frame cut to one year), coloured by `value` with the IPCC sea-level colours over `domain`
    (lo, hi, "seq" or "div" from color_domain), the legend in the `legend_position` corner (a LEGEND_POSITIONS key) at
    `legend_size` (a LEGEND_SIZES key). `quantile` only names the
    value in the legend and the hover. The view is `extent`, a Mercator projection of fixed size (Vega-Lite `fit` is ignored
    by Streamlit, so the scale and centre are computed here). Hover shows name, ID, coordinates, the value and the 17th and
    83rd percentiles. A click picks a dot: the selection "station" holds its location_id. The mouse wheel (or a pinch)
    zooms and a drag pans, in the browser; a double-click goes back to `extent`.

    Vega-Lite pans and zooms only x/y scales, so an invisible layer carries them: longitude in degrees on x and Mercator
    y (asinh(tan(lat))) on y, both starting on the fitted view. The projection follows their domains, so the map moves
    with them: the scale fits both spans into the chart's live width and height (Streamlit's full-screen view makes them
    bigger, and the map fills it), the middle of both spans is the centre."""
    lo, hi, kind = domain
    units, name = frame_for_year["units"].iloc[0], _quantile_name(quantile)
    digits = _digits(units)
    view = mercator_view(extent, MAP_WIDTH, MAP_HEIGHT)
    (lon, lat), scale = view["center"], view["scale"]
    x = [lon - math.degrees(MAP_WIDTH / 2 / scale), lon + math.degrees(MAP_WIDTH / 2 / scale)]
    y0 = math.asinh(math.tan(math.radians(lat)))
    y = [y0 - MAP_HEIGHT / 2 / scale, y0 + MAP_HEIGHT / 2 / scale]
    # px: pixels per radian (and per Mercator unit) at the starting zoom, for the live size: the starting view fits the chart
    # whatever its shape. The invisible scales span the same pixels, centred, so a drag moves the map as far as the pointer.
    x_span, y_span = math.radians(x[1] - x[0]), y[1] - y[0]
    px = f"min(width / {x_span}, height / {y_span})"
    expr = lambda text: alt.ExprRef(expr=text)
    pan = alt.selection_interval(name="pan", bind="scales", zoom="wheel!")
    axes = alt.Chart(pd.DataFrame({"x": x, "y": y})).mark_point(opacity=0).encode(
        x=alt.X("x:Q", axis=None, scale=alt.Scale(domain=x, nice=False, zero=False, range=[
            expr(f"width / 2 - {px} * {x_span} / 2"), expr(f"width / 2 + {px} * {x_span} / 2")])),
        y=alt.Y("y:Q", axis=None, scale=alt.Scale(domain=y, nice=False, zero=False, range=[
            expr(f"height / 2 + {px} * {y_span} / 2"), expr(f"height / 2 - {px} * {y_span} / 2")]))).add_params(pan)
    mid_y = "(domain('y')[0] + domain('y')[1]) / 2"
    projection = alt.Projection(
        type="mercator", translate=alt.ExprRef(expr="[width / 2, height / 2]"),
        clipExtent=alt.ExprRef(expr="[[0, 0], [width, height]]"),  # zoomed in, the land is huge in pixels: cut it to the view
        scale=alt.ExprRef(expr=f"{px} * {x_span} / ((domain('x')[1] - domain('x')[0]) * PI / 180)"),  # px times the zoom
        center=alt.ExprRef(expr=f"[(domain('x')[0] + domain('x')[1]) / 2, "
                                f"atan((exp({mid_y}) - exp(-{mid_y})) / 2) * 180 / PI]"))  # atan(sinh(y)): Vega has no sinh
    ocean = alt.Chart(alt.sphere()).mark_geoshape(fill="#e8eef3", stroke=None, clip=True)
    land = alt.Chart(alt.Data(values=_land(), format=alt.DataFormat(type="topojson", feature="land"))).mark_geoshape(
        fill="#6b6b6b", stroke="#555555", strokeWidth=0.4, clip=True)
    station = alt.selection_point(name="station", fields=["location_id"], on="click", empty=False)
    orient, (length, thickness, label, title_size) = LEGEND_POSITIONS[legend_position], LEGEND_SIZES[legend_size]
    dots = alt.Chart(frame_for_year).mark_circle(size=12 if len(frame_for_year) > MANY_DOTS else 90, opacity=1, clip=True).encode(
        longitude="lon:Q", latitude="lat:Q",
        color=alt.Color("value:Q", scale=alt.Scale(domain=[lo, hi], range=continuous_range(kind)),
                        legend=alt.Legend(title=f"{name} sea-level change ({units})", orient=orient,
                                          direction="horizontal",
                                          gradientLength=length, gradientThickness=thickness, labelFontSize=label,
                                          titleFontSize=title_size, titleLimit=0, fillColor="white", labelColor="black",
                                          titleColor="black", padding=8)),  # 0: whole title
        stroke=alt.condition(station, alt.value("black"), alt.value("white")),
        strokeWidth=alt.condition(station, alt.value(2.5), alt.value(1)),
        tooltip=[alt.Tooltip("name:N", title="Location"), alt.Tooltip("location_id:Q", title="ID", format="d"),
                 alt.Tooltip("lat:Q", title="Latitude", format=".2f"), alt.Tooltip("lon:Q", title="Longitude", format=".2f"),
                 alt.Tooltip("value:Q", title=f"{name} ({units})", format=digits),
                 alt.Tooltip("p17:Q", title=f"{ORDINAL['17']} percentile ({units})", format=digits),
                 alt.Tooltip("p83:Q", title=f"{ORDINAL['83']} percentile ({units})", format=digits)]).add_params(station)
    # Streamlit's theme sets autosize "fit" in the spec's config, which squeezes the title and the legend INTO width x height and
    # shrinks the plot, while the projection's translate assumes the full size; an explicit "pad" in the spec overrides it
    # (Vega-Lite merges the spec's autosize over the config's) and keeps the plot exactly width x height, as in the PDF.
    # "contains" is set too, because the theme's "padding" would otherwise be merged in.
    return alt.layer(axes, ocean, land, dots, title=title or alt.Undefined).properties(
        width=MAP_WIDTH, height=MAP_HEIGHT, projection=projection, autosize=alt.AutoSizeParams(type="pad", contains="content"))
