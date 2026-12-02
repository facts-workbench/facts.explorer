"""Fake FACTS-1 runs with deterministic values. Never reads or copies real FACTS output."""
from pathlib import Path
from string import ascii_uppercase

import numpy as np
import xarray as xr
import yaml

from facts_explorer.readers.facts1 import STANDARD_ORDER

BASE_MM_2100 = {"AIS": 90, "GrIS": 70, "glaciers": 100, "sterodynamics": 150, "landwaterstorage": 30, "vlm": 40}
SCENARIO = {"ssp126": 0.6, "ssp585": 1.35}  # any other experiment: 1.0
MODEL = {"emulandice": 1.0, "ipccar5": 0.8, "FittedISMIP": 1.1, "larmip": 1.6, "deconto21": 1.3, "bamber19": 2.0}
STATION_FACTOR = (0.9, 1.05, 1.1, 0.95)  # local = global * factor, cycling after 4 stations
STATION_LATLON = ((10.0, 70.0), (15.0, 75.0), (20.0, 85.0), (5.0, 80.0))  # then (5 + 5k, 60 + 5k)

# File name stem per workflow and component: label.module_set.module[_sub], copied from facts_dashboard.py
# WORKFLOW_COMPONENT_FILES / WORKFLOW_INDEPENDENT_COMPONENTS (the file ends in _<scale>sl.nc).
_EMU = {"GrIS": "emuGrIS.emulandice.GrIS", "glaciers": "emuglaciers.emulandice.glaciers"}
_FITTED = {"GrIS": "GrIS1f.FittedISMIP.GrIS_GIS", "glaciers": "ar5glaciers.ipccar5.glaciers"}
_EVERY = {
    "sterodynamics": "ocean.tlm.sterodynamics",
    "landwaterstorage": "lws.ssp.landwaterstorage",
    "vlm": "k14vlm.kopp14.verticallandmotion",
}
STEMS = {
    "wf1e": {"AIS": "emuAIS.emulandice.AIS", **_EMU, **_EVERY},
    "wf1f": {"AIS": "ar5AIS.ipccar5.icesheets_AIS", **_FITTED, **_EVERY},
    "wf2e": {"AIS": "larmip.larmip.AIS", **_EMU, **_EVERY},
    "wf2f": {"AIS": "larmip.larmip.AIS", **_FITTED, **_EVERY},
    "wf3e": {"AIS": "deconto21.deconto21.AIS_AIS", **_EMU, **_EVERY},
    "wf3f": {"AIS": "deconto21.deconto21.AIS_AIS", **_FITTED, **_EVERY},
    "wf4": {"AIS": "bamber19.bamber19.icesheets_AIS", "GrIS": "bamber19.bamber19.icesheets_GIS",
            "glaciers": _FITTED["glaciers"], **_EVERY},
}
# ar5 AIS: no combined local file, only these two halves (shares of the AIS value).
_LOCAL_HALVES = {"ar5AIS.ipccar5.icesheets_AIS": {"ar5AIS.ipccar5.icesheets_EAIS": 0.6, "ar5AIS.ipccar5.icesheets_WAIS": 0.4}}
# emulandice AIS also writes part files that no workflow totals.
_PARTS = {"emuAIS.emulandice.AIS": {"emuAIS.emulandice.AIS_EAIS": 0.5, "emuAIS.emulandice.AIS_WAIS": 0.3,
                                    "emuAIS.emulandice.AIS_PEN": 0.2}}


def _totalled(stem: str, scale: str) -> dict[str, float]:
    """Files (stem -> share of the component) that a workflow totals for this component."""
    return _LOCAL_HALVES[stem] if scale == "local" and stem in _LOCAL_HALVES else {stem: 1.0}


def _stations(n: int) -> list[tuple[int, str, float, float]]:
    return [(9001 + k, f"Station_{ascii_uppercase[k]}", *(STATION_LATLON[k] if k < 4 else (5.0 + 5 * k, 60.0 + 5 * k)))
            for k in range(n)]


def _write_nc(path, terms, scale, end, scen, n_samples, stations, nan_station):
    """terms: (component, module_set, share) triples, summed at sample level."""
    years = np.arange(2020, end + 1, 10)
    mm = sum(share * BASE_MM_2100[c] * MODEL.get(ms, 1.0) for c, ms, share in terms) * scen
    data = np.linspace(0.5, 1.5, n_samples)[:, None] * (mm * ((years - 2020) / 80) ** 1.4)[None, :]
    if scale == "global":
        ids, lat, lon, data = [-1], [np.inf], [np.inf], data[:, :, None]
    else:
        ids = [s[0] for s in stations]
        lat, lon = [s[2] for s in stations], [s[3] for s in stations]
        data = data[:, :, None] * np.array([STATION_FACTOR[k % 4] for k in range(len(stations))])
        if nan_station:
            data[:, :, -1] = np.nan
    xr.Dataset(
        {"sea_level_change": (("samples", "years", "locations"), data.astype("float32"), {"units": "mm"})},
        coords={"years": years, "locations": ids, "lat": ("locations", lat), "lon": ("locations", lon)},
    ).to_netcdf(path)


def make_run(root: Path, experiments=("ssp126", "ssp585"), *, workflows=STANDARD_ORDER, totals=None, n_samples=101,
             n_stations=4, stations_per_experiment=None, with_location_lst=True, with_workflows_yml=False,
             nan_station=False, extra=(), locations=None, base_year: int | None = None) -> Path:
    """Write coupling.<exp>/{location.lst, output/*.nc} for each experiment under root (at most 26 stations).
    `locations`, (id, name, lat, lon) tuples, replaces the made-up stations in every experiment (real tide gauges, say).
    `base_year` also writes coupling.<exp>/config.yml with `global-options: {baseyear: <base_year>}`."""
    root = Path(root)
    totals = workflows if totals is None else totals
    prefixes = {exp: f"coupling.{exp}" for exp in experiments}
    for name in extra:
        if not any(name.startswith(p + ".") for p in prefixes.values()):
            raise ValueError(f"extra file {name!r} matches no experiment prefix")
    root.mkdir(parents=True, exist_ok=True)
    for exp, prefix in prefixes.items():
        folder = root / prefix
        out = folder / "output"
        out.mkdir(parents=True, exist_ok=True)
        stations = list(locations) if locations else _stations((stations_per_experiment or {}).get(exp, n_stations))
        scen = SCENARIO.get(exp, 1.0)

        done = set()  # workflows share files (e.g. emuGrIS); each is written once

        def put(name, terms, scale, end):
            if name not in done:
                done.add(name)
                _write_nc(out / name, terms, scale, end, scen, n_samples, stations, nan_station)

        for wf in workflows:
            for comp, stem in STEMS[wf].items():
                for scale in ("global", "local"):
                    if comp == "vlm" and scale == "global":
                        continue  # no global VLM file exists
                    pieces = {**_totalled(stem, scale), **_PARTS.get(stem, {})}
                    for piece, share in pieces.items():
                        ms = piece.split(".")[1]
                        put(f"{prefix}.{piece}_{scale}sl.nc", [(comp, ms, share)], scale, 2100 if ms == "emulandice" else 2150)
        for wf in totals:
            for scale in ("global", "local"):
                terms = [(c, s.split(".")[1], 1.0) for c, s in STEMS[wf].items() if not (c == "vlm" and scale == "global")]
                put(f"{prefix}.total.workflow.{wf}.{scale}.nc", terms, scale, 2100 if wf.endswith("e") else 2150)
        for name in extra:
            if name.startswith(prefix + "."):
                if ".bad." in name:
                    (out / name).write_bytes(bytes(range(16)))
                else:
                    put(name, [("AIS", "", 1.0)], "local", 2100)
        if with_location_lst:
            rows = "".join(f"{n}\t{i}\t{la}\t{lo}\n" for i, n, la, lo in stations)
            (folder / "location.lst").write_text(rows, encoding="utf-8", newline="\n")
        if base_year is not None:
            text = yaml.safe_dump({"global-options": {"baseyear": base_year}})
            (folder / "config.yml").write_text(text, encoding="utf-8", newline="\n")
        if with_workflows_yml:
            doc = {}
            for wf in totals:
                listed = {sc: [f"{sc}/{prefix}.{piece}_{sc}sl.nc" for c, stem in STEMS[wf].items()
                               if not (c == "vlm" and sc == "global") for piece in _totalled(stem, sc)]
                          for sc in ("global", "local")}
                doc[wf] = {**listed, "options": {"pyear_end": 2100 if wf.endswith("e") else 2150}}
            text = "# automatically generated by runFACTS.py\n" + yaml.safe_dump(doc, sort_keys=False)
            (folder / "workflows.yml").write_text(text, encoding="utf-8", newline="\n")
    return root
