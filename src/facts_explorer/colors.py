"""IPCC colours, scenario labels and component line styles. Pure data helpers, no plotting imports."""
# Provenance. The colour files in data/ipcc/ are IPCC WG1 colormaps, copied unchanged from
# https://github.com/IPCC-WG1/colormaps at commit b7d3849d4fa521d2583b91360e875e38f191d209:
#   continuous_colormaps_rgb_0-255/slev_seq.txt
#   continuous_colormaps_rgb_0-255/slev_div.txt
#   categorical_colors_rgb_0-255/bright_cat.txt
#   categorical_colors_rgb_0-255/dark_cat.txt
# Each line is "R G B", integers 0-255. They are read from the package, never fetched at run time.
# The coastline data/land-50m.json is https://cdn.jsdelivr.net/npm/world-atlas@2.0.2/land-50m.json
# (world-atlas is ISC licensed; the data is Natural Earth, public domain).
import re
from functools import lru_cache
from importlib.resources import files

# IPCC ssp_cat_2
SSP_COLORS = {
    "ssp119": "#00adcf",
    "ssp126": "#173c66",
    "ssp245": "#f79420",
    "ssp370": "#e71d25",
    "ssp585": "#951b1e",
}

_SSP = re.compile(r"ssp(\d)(\d)(\d)")


# Line style and display name per component, as in the Bokeh dashboard; other components are drawn solid under their own name
COMPONENT_STYLE = {"total": "dashed", "AIS": "solid", "GrIS": "dotted", "glaciers": "circle",
                   "sterodynamics": "diamond", "landwaterstorage": "asterisk", "vlm": "triangle"}
STYLE_PREVIEW = {"solid": "────", "dashed": "- - - -", "dotted": "⋅ ⋅ ⋅ ⋅", "circle": "○ ○ ○ ○",
                 "diamond": "◇ ◇ ◇ ◇", "asterisk": "* * * *", "triangle": "▲ ▲ ▲ ▲"}
COMPONENT_LABELS = {"total": "Total", "AIS": "AIS (Antarctic Ice Sheet)", "GrIS": "GrIS (Greenland Ice Sheet)",
                    "glaciers": "Glaciers", "sterodynamics": "Sterodynamics", "landwaterstorage": "Land water storage",
                    "vlm": "VLM (Vertical Land Motion)"}


SCALE_LABELS = {"local": "Local RSL", "global": "Global Mean SL"}
# the Bokeh dashboard's workflow descriptions; other workflow names are shown as they are
WORKFLOW_LABELS = {
    "wf1e": "wf1e - emulandice AIS+GrIS, emulandice glaciers (to 2100)",
    "wf1f": "wf1f - FittedISMIP GrIS, AR5 AIS+glaciers (to 2300)",
    "wf2e": "wf2e - emulandice GrIS, LARMIP AIS, emulandice glaciers (to 2100)",
    "wf2f": "wf2f - FittedISMIP GrIS, LARMIP AIS, AR5 glaciers (to 2300)",
    "wf3e": "wf3e - emulandice GrIS, DeConto21 AIS, emulandice glaciers (to 2100)",
    "wf3f": "wf3f - FittedISMIP GrIS, DeConto21 AIS, AR5 glaciers (to 2300)",
    "wf4": "wf4 - Bamber19 ice sheets, AR5 glaciers (to 2300)",
}


def workflow_label(workflow: str) -> str:
    return WORKFLOW_LABELS.get(workflow, workflow)


def component_style(component: str) -> str:
    return COMPONENT_STYLE.get(component, "solid")


def component_label(component: str) -> str:
    return COMPONENT_LABELS.get(component, component)


def scenario_label(experiment: str) -> str:
    """'ssp585' -> 'SSP5-8.5' (first ssp token anywhere in the name); no token -> name unchanged."""
    m = _SSP.search(experiment)
    return f"SSP{m[1]}-{m[2]}.{m[3]}" if m else experiment


@lru_cache(maxsize=None)
def _rows(name: str) -> tuple[str, ...]:
    """Colours of a bundled IPCC file as '#rrggbb', in file order."""
    text = (files("facts_explorer") / "data" / "ipcc" / f"{name}.txt").read_text(encoding="utf-8")
    return tuple("#{:02x}{:02x}{:02x}".format(*map(int, line.split())) for line in text.splitlines() if line.strip())


def scenario_colors(experiments: list[str]) -> dict[str, str]:
    """Every experiment with an SSP token gets that SSP's IPCC colour (ssp585 and ssp585.io both dark red). The rest
    take the next colour of bright_cat then dark_cat (14 in all), in list order, and cycle if there are more than 14."""
    pool = _rows("bright_cat") + _rows("dark_cat")
    out, spare = {}, 0
    for exp in experiments:
        m = _SSP.search(exp)
        if m and m[0] in SSP_COLORS:
            out[exp] = SSP_COLORS[m[0]]
        else:
            out[exp] = pool[spare % len(pool)]
            spare += 1
    return out


def continuous_range(kind: str, n: int = 9) -> list[str]:
    """n colours spread evenly over slev_seq ("seq") or slev_div ("div"), low value to high value.
    seq: light (low) to dark blue (high). div: low (negative, sea-level fall) = blue, through near
    white, to high (positive, rise) = brown. This is the slev_div file order, which follows the IPCC
    sibling maps (temp_div, prec_div run negative to positive in file order). The AR6 WGI Visual
    Style Guide does not state the slev_div orientation explicitly."""
    if kind not in ("seq", "div"):
        raise ValueError(f"kind must be 'seq' or 'div', not {kind!r}")
    if n < 2:
        raise ValueError("n must be at least 2")
    rows = _rows("slev_seq" if kind == "seq" else "slev_div")
    return [rows[round(i * (len(rows) - 1) / (n - 1))] for i in range(n)]
