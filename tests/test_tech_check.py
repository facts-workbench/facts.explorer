import json, numpy as np, pandas as pd, altair as alt, vl_convert as vlc
from importlib.resources import files
from facts_explorer.export import png_bytes

def _has_url(obj):
    if isinstance(obj, dict):
        return "url" in obj or any(_has_url(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_url(v) for v in obj)
    return False

def _band_chart():
    df = pd.DataFrame({"year": [2020, 2050, 2100], "lo": [0, 10, 40], "mid": [0, 20, 60], "hi": [0, 30, 90]})
    base = alt.Chart(df).encode(x="year:Q")
    return base.mark_area(opacity=0.2).encode(y="lo:Q", y2="hi:Q") + base.mark_line().encode(y="mid:Q")

def _grouped_bars():
    df = pd.DataFrame({"loc": ["A", "A", "B", "B"], "exp": ["ssp126", "ssp585"] * 2, "v": [1, 2, 3, 4]})
    return alt.Chart(df).mark_bar().encode(x="loc:N", xOffset="exp:N", y="v:Q", color="exp:N")

def _map(n=9000):
    alt.data_transformers.disable_max_rows()
    land = json.loads((files("facts_explorer") / "data" / "land-50m.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(0)
    pts = pd.DataFrame({"lon": rng.uniform(60, 100, n), "lat": rng.uniform(0, 25, n), "v": rng.uniform(0, 1, n)})
    bbox = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[58, -2], [102, -2], [102, 27], [58, 27], [58, -2]]]}, "properties": {}}
    landlayer = alt.Chart(alt.Data(values=land, format=alt.DataFormat(type="topojson", feature="land"))).mark_geoshape(fill="#eeeeee")
    dots = alt.Chart(pts).mark_circle(size=12).encode(longitude="lon:Q", latitude="lat:Q", color="v:Q")
    return (landlayer + dots).project(type="mercator", fit=bbox)

def test_charts_have_no_url_data():
    for chart in (_band_chart(), _grouped_bars(), _map()):
        assert not _has_url(chart.to_dict())

def test_vl_convert_makes_pdfs():
    for chart in (_band_chart(), _grouped_bars(), _map()):
        assert vlc.vegalite_to_pdf(chart.to_json())[:4] == b"%PDF"

def test_png_bytes_is_png():
    chart = alt.Chart(pd.DataFrame({"x": [1, 2], "y": [3, 4]})).mark_line().encode(x="x", y="y")
    assert png_bytes(chart)[:8] == b"\x89PNG\r\n\x1a\n"
