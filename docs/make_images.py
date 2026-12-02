"""Redraw docs/img/*.png for the README from a synthetic run (never real FACTS output).

Run from the repository root with the development environment active:
    python docs/make_images.py
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # tests/synthetic.py is not part of the installed package

import vl_convert  # noqa: E402

from facts_explorer.charts import bars_chart, lines_chart, map_chart, table_chart  # noqa: E402
from facts_explorer.colors import scenario_colors  # noqa: E402
from facts_explorer.frames import (  # noqa: E402
    Slot, bars_frame, color_domain, lines_frame, map_extent, map_frame, table_display, table_frame)
from facts_explorer.readers import read_run  # noqa: E402
from tests.synthetic import make_run  # noqa: E402

UNITS, WORKFLOW, YEAR, STATION = "mm", "wf1e", 2100, 9001
OUT = ROOT / "docs" / "img"


def save(name: str, chart) -> None:
    path = OUT / f"{name}.png"
    path.write_bytes(vl_convert.vegalite_to_png(chart.to_json(), scale=1.25))
    print(f"{path.relative_to(ROOT)}: {path.stat().st_size // 1024} KB")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        catalog = read_run(make_run(Path(tmp)))
        experiments = catalog.experiments()
        colors = scenario_colors(experiments)
        station_ids = [loc.id for loc in catalog.locations[experiments[0]]]

        slots = [Slot("ssp126", WORKFLOW, "total", "local", STATION), Slot("ssp585", WORKFLOW, "total", "local", STATION),
                 Slot("ssp585", WORKFLOW, "AIS", "local", STATION)]
        frame, _ = lines_frame(catalog, slots, "17-83", UNITS)
        chart = lines_chart(frame, colors, (2020, 2100), (0.0, float(frame["hi"].max()) * 1.05))
        save("lines", chart.properties(width=760))

        table = table_frame(catalog, experiments, WORKFLOW, "local", STATION, YEAR, UNITS)
        save("table", table_chart(table_display(table), f"{WORKFLOW}, local, Station_A (9001), {YEAR} ({UNITS})"))

        bars, _ = bars_frame(catalog, experiments, WORKFLOW, "total", "local", station_ids, YEAR, 50, UNITS)
        save("bars", bars_chart(bars, colors, (0.0, float(bars["value"].max()) * 1.05),
                                f"RSL Projections at {YEAR} - SSP Comparison per Tide Gauge ({WORKFLOW}, total, local, "
                                f"Median (50th), {UNITS})"))

        points, _ = map_frame(catalog, "ssp585", WORKFLOW, "total", 50, UNITS)
        save("map", map_chart(points[points["year"] == YEAR], color_domain(points), map_extent(points), 50,
                              f"ssp585, {WORKFLOW}, total, {YEAR} ({UNITS})"))


if __name__ == "__main__":
    main()
