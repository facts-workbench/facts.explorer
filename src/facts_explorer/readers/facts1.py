"""FACTS-1 reader: file-name parsing, the standard-workflow tables, and read() -> Catalog."""
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import xarray as xr
import yaml

from facts_explorer.catalog import BY_MODULE, OTHER, Catalog, Location, Series


@dataclass(frozen=True)
class ComponentFile:
    prefix: str  # experiment, may contain dots: "coupling.ssp585", "rco.LL.nz"
    label: str  # free text from the run config, never rely on it
    module: str  # "<module_set>.<module>", e.g. "ipccar5.icesheets"
    sub: str | None  # token after the module name: "AIS", "EAIS", "GIS", ...
    scale: str  # "global" or "local"


_SCALE_SUFFIX = {"_globalsl.nc": "global", "_localsl.nc": "local"}
_TOTAL = re.compile(r"^(?P<prefix>.+)\.total\.workflow\.(?P<wf>[^.]+)\.(?P<scale>global|local)(?:sl)?\.nc$")


def parse_component_file(name: str) -> ComponentFile | None:
    """`<prefix>.<label>.<module_set>.<module>[_<sub>]_<scale>sl.nc`; None for anything else."""
    for suffix, scale in _SCALE_SUFFIX.items():
        if name.endswith(suffix):
            segs = name[: -len(suffix)].split(".")
            break
    else:
        return None
    if len(segs) < 4:
        return None
    module_name, _, sub = segs[-1].partition("_")
    return ComponentFile(".".join(segs[:-3]), segs[-3], f"{segs[-2]}.{module_name}", sub or None, scale)


def parse_total_file(name: str) -> tuple[str, str, str] | None:
    """`<prefix>.total.workflow.<wf>.<global|local>[sl].nc` -> (prefix, workflow, scale)."""
    m = _TOTAL.match(name)
    return (m["prefix"], m["wf"], m["scale"]) if m else None


# (module_set.module, sub) -> component, for every sea-level module in FACTS-1 modules/
MODULE_COMPONENT: dict[tuple[str, str | None], str] = {
    ("emulandice.AIS", None): "AIS", ("larmip.AIS", None): "AIS", ("deconto21.AIS", "AIS"): "AIS",
    ("deconto16.AIS", "AIS"): "AIS", ("ipccar5.icesheets", "AIS"): "AIS", ("bamber19.icesheets", "AIS"): "AIS",
    ("kopp14.icesheets", "AIS"): "AIS", ("ipccar6.ismipemuicesheets", "AIS"): "AIS",
    ("ipccar6.larmipAIS", "AIS"): "AIS", ("ipccar6.larmipAIS", "TOT"): "AIS",
    ("emulandice.GrIS", None): "GrIS", ("FittedISMIP.GrIS", "GIS"): "GrIS", ("ipccar5.icesheets", "GIS"): "GrIS",
    ("bamber19.icesheets", "GIS"): "GrIS", ("kopp14.icesheets", "GIS"): "GrIS", ("ipccar6.ismipemuicesheets", "GIS"): "GrIS",
    ("emulandice.glaciers", None): "glaciers", ("ipccar5.glaciers", None): "glaciers",
    ("kopp14.glaciers", None): "glaciers", ("ipccar6.gmipemuglaciers", None): "glaciers",
    ("tlm.sterodynamics", None): "sterodynamics", ("kopp14.sterodynamics", None): "sterodynamics",
    ("ipccar5.thermalexpansion", None): "sterodynamics",
    ("ssp.landwaterstorage", None): "landwaterstorage", ("kopp14.landwaterstorage", None): "landwaterstorage",
    ("kopp14.verticallandmotion", None): "vlm", ("NZInsarGPS.verticallandmotion", None): "vlm",
}

# Subs of files that FACTS writes for download only: parts of a total, never components.
PART_SUBS = frozenset({"EAIS", "WAIS", "PEN", "SMB"} | {f"glac{i}" for i in range(1, 20)})

# Local AIS has no `_AIS_localsl` file for these modules: it is the sum of these two subs.
LOCAL_SPLIT_SUM: dict[str, tuple[str, str]] = {
    "ipccar5.icesheets": ("EAIS", "WAIS"),
    "kopp14.icesheets": ("EAIS", "WAIS"),
}

# wf -> (AIS, GrIS, glaciers) module; the standard workflows of experiments/coupling.ssp585/config.yml
_ICE_SHEETS_GLACIERS = {
    "wf1e": ("emulandice.AIS", "emulandice.GrIS", "emulandice.glaciers"),
    "wf1f": ("ipccar5.icesheets", "FittedISMIP.GrIS", "ipccar5.glaciers"),
    "wf2e": ("larmip.AIS", "emulandice.GrIS", "emulandice.glaciers"),
    "wf2f": ("larmip.AIS", "FittedISMIP.GrIS", "ipccar5.glaciers"),
    "wf3e": ("deconto21.AIS", "emulandice.GrIS", "emulandice.glaciers"),
    "wf3f": ("deconto21.AIS", "FittedISMIP.GrIS", "ipccar5.glaciers"),
    "wf4": ("bamber19.icesheets", "bamber19.icesheets", "ipccar5.glaciers"),
}
_EVERY_WORKFLOW = {
    "sterodynamics": "tlm.sterodynamics",
    "landwaterstorage": "ssp.landwaterstorage",
    "vlm": "kopp14.verticallandmotion",
}

STANDARD_WORKFLOWS: dict[str, dict[str, str]] = {
    wf: {"AIS": ais, "GrIS": gris, "glaciers": glaciers, **_EVERY_WORKFLOW}
    for wf, (ais, gris, glaciers) in _ICE_SHEETS_GLACIERS.items()
}
STANDARD_ORDER: tuple[str, ...] = tuple(STANDARD_WORKFLOWS)


_KNOWN_MODULES = {module for module, _ in MODULE_COMPONENT}


def _unreadable(folder: Path, err: OSError, notes: list[str]) -> None:
    """Note a folder that could not be read (no permission, say). A folder that is not there, or is a file, is just not a
    run folder."""
    if not isinstance(err, (FileNotFoundError, NotADirectoryError)):
        notes.append(f"could not read {folder}: {err.strerror or err} (check folder permissions)")


def _nc_files(folder: Path, notes: list[str]) -> list[Path]:
    try:  # iterdir, not glob: before Python 3.13 glob skips a folder it may not read without saying so
        return sorted(p for p in folder.iterdir() if p.match("*.nc") and p.is_file())
    except OSError as err:
        _unreadable(folder, err, notes)
        return []


def _experiment_folders(root: Path, notes: list[str]) -> list[Path]:
    if _nc_files(root / "output", notes):
        return [root]
    try:
        return [p for p in sorted(root.iterdir()) if p.is_dir() and _nc_files(p / "output", notes)]
    except OSError as err:
        _unreadable(root, err, notes)
        return []


def _repeated(ids) -> str:
    """The IDs that occur more than once in `ids`, as "9001, 9004" ("" when none)."""
    return ", ".join(str(i) for i, n in Counter(ids).items() if n > 1)


def _placed(comps: dict[Path, ComponentFile]) -> dict[tuple[str, str, str], tuple[Path, ...]]:
    """(module, component, scale) -> files that make it. Local AIS of LOCAL_SPLIT_SUM modules is its two halves."""
    placed: dict[tuple[str, str, str], tuple[Path, ...]] = {}
    for path, c in comps.items():
        component = MODULE_COMPONENT.get((c.module, c.sub))
        if component:
            placed.setdefault((c.module, component, c.scale), (path,))
    for module, halves in LOCAL_SPLIT_SUM.items():
        if (module, "AIS", "local") not in placed:
            found = [next((p for p, c in comps.items() if (c.module, c.sub, c.scale) == (module, h, "local")), None)
                     for h in halves]
            if None not in found:
                placed[(module, "AIS", "local")] = tuple(found)
    return placed


def _table_series(exp: str, names: set[str], placed: dict) -> list[Series]:
    """Workflow series from the standard-workflow table, for the standard workflows in `names`."""
    series = []
    for wf in (w for w in STANDARD_ORDER if w in names):
        for component, module in STANDARD_WORKFLOWS[wf].items():
            for scale in ("global", "local"):
                if files := placed.get((module, component, scale)):
                    series.append(Series(exp, wf, component, module, scale, files))
    return series


def _listed_series(exp: str, doc: dict, out: Path) -> list[Series]:
    """Workflow series from workflows.yml: the files it lists for each workflow and scale."""
    series = []
    for wf, spec in doc.items():
        for scale in ("global", "local"):
            listed = {}
            for entry in spec.get(scale) or []:
                name = Path(str(entry)).name  # FACTS lists "global/<file>", "local/<file>"; output/ holds the files flat
                c = parse_component_file(name)
                if c and (out / name).is_file():
                    listed[out / name] = c
            series += [Series(exp, str(wf), component, module, sc, files)
                       for (module, component, sc), files in _placed(listed).items()]
    return series


def _read_lst(path: Path, exp: str, warnings: list[str]) -> dict[int, tuple[str, float, float]]:
    """location.lst: tab-separated `name id lat lon` -> {id: (name, lat, lon)}. An ID listed twice keeps its last line, with
    a warning that names the experiment `exp`."""
    if not path.is_file():
        return {}
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except Exception as err:
        warnings.append(f"Could not read {path.name}: {err}")
        return {}
    found, listed = {}, []
    for number, line in enumerate(lines, 1):
        if line.strip():
            try:
                name, ident, lat, lon = line.rstrip("\r").split("\t")[:4]
                found[int(ident)] = (name.strip(), float(lat), float(lon))
                listed.append(int(ident))
            except ValueError as err:
                warnings.append(f"Could not read {path.name} line {number}: {err}")
    if repeats := _repeated(listed):
        warnings.append(f"{exp}: location ID {repeats} is listed more than once in {path.name}; the last entry is used")
    return found


def _base_year(folder: Path, exp: str, warnings: list[str]) -> int | None:
    """`global-options: baseyear` of the experiment's config.yml; None when the file, the key or an integer is missing."""
    path = folder / "config.yml"
    if not path.is_file():
        return None
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as err:
        warnings.append(f"{exp}: could not read {path.name}: {err}")
        return None
    options = doc.get("global-options") if isinstance(doc, dict) else None
    year = options.get("baseyear") if isinstance(options, dict) else None
    return year if type(year) is int else None  # not bool: YAML `true` is a bool, and a bool is an int


def _read_experiment(folder: Path, exp: str, warnings: list[str]) -> tuple[list[Series], list[Location]]:
    out = folder / "output"
    files = _nc_files(out, warnings)
    totals, comps = {}, {}
    for p in files:
        if t := parse_total_file(p.name):
            totals[p] = t
        elif c := parse_component_file(p.name):
            comps[p] = c
    counts = Counter(t[0] for t in totals.values()) or Counter(c.prefix for c in comps.values())
    prefix = counts.most_common(1)[0][0] if counts else None
    if len(counts) > 1:
        warnings.append(f"{out} holds files of several experiments ({', '.join(sorted(counts))}); using {prefix}")

    series, used = [], set()
    for p, (file_prefix, wf, scale) in totals.items():
        if file_prefix == prefix:
            series.append(Series(exp, wf, "total", "total", scale, (p,)))
            used.add(p)

    placed = _placed({p: c for p, c in comps.items() if c.prefix == prefix})
    workflow_series = None
    yml = folder / "workflows.yml"
    if yml.is_file():
        try:
            workflow_series = _listed_series(exp, yaml.safe_load(yml.read_text(encoding="utf-8")), out)
        except Exception as err:
            warnings.append(f"Could not read {yml.name}: {err}")
    if workflow_series is None:
        workflow_series = _table_series(exp, {s.workflow for s in series}, placed)
    series += workflow_series
    used.update(p for s in workflow_series for p in s.files)
    for (module, component, scale), group in placed.items():
        if not used.intersection(group):
            series.append(Series(exp, BY_MODULE, component, module, scale, group))
            used.update(group)

    for p in files:  # everything left: keep what holds sea level, except FACTS download-only parts of known modules
        c = comps.get(p)
        if p in used or (c and c.sub in PART_SUBS and c.module in _KNOWN_MODULES):
            continue
        try:
            with xr.open_dataset(p) as ds:
                has_sea_level = "sea_level_change" in ds.data_vars
        except Exception as err:
            warnings.append(f"Could not read {p.name}: {err}")
            continue
        if has_sea_level:
            scale = totals[p][2] if p in totals else next((v for k, v in _SCALE_SUFFIX.items() if p.name.endswith(k)), "local")
            series.append(Series(exp, OTHER, p.name, p.name, scale, (p,)))

    names = _read_lst(folder / "location.lst", exp, warnings)
    locations: list[Location] = []
    for p in dict.fromkeys(s.files[0] for s in series if s.scale == "local" and s.workflow != OTHER):
        try:
            with xr.open_dataset(p) as ds:
                rows = list(zip(ds["locations"].values.tolist(), ds["lat"].values.tolist(), ds["lon"].values.tolist()))
        except Exception as err:
            warnings.append(f"Could not read {p.name}: {err}")
            continue
        if repeats := _repeated(i for i, _, _ in rows):  # the loader takes the last column of an ID
            warnings.append(f"{exp}: location ID {repeats} appears more than once in {p.name}; the last entry is used")
        locations = [Location(i, *names.get(i, (str(i), lat, lon))) for i, lat, lon in rows]
        break
    return series, locations


def read(root: Path) -> Catalog | None:
    """A Catalog of the FACTS-1 run in `root`, or None when it holds no experiment folder. Raises OSError, with a message
    that says which folders, when it finds none because it may not read some; a folder that cannot be read next to
    readable ones is a warning."""
    warnings: list[str] = []
    folders = _experiment_folders(root, warnings)
    if not folders:
        if warnings:
            raise OSError("; ".join(warnings))
        return None
    names = {folder: folder.name or folder.resolve().name for folder in folders}
    bare = {folder: name.removeprefix("coupling.") for folder, name in names.items()}
    taken = Counter(bare.values())
    for name in (n for n, count in taken.items() if count > 1):
        group = ", ".join(names[f] for f in folders if bare[f] == name)
        warnings.append(f"Folders {group} would all become the experiment {name} (a leading 'coupling.' is dropped); "
                        "each keeps its full folder name")
    series, locations, base_years = [], {}, {}
    for folder in folders:
        exp = names[folder] if taken[bare[folder]] > 1 else bare[folder]
        found, locations[exp] = _read_experiment(folder, exp, warnings)
        series += found
        if (year := _base_year(folder, exp, warnings)) is not None:
            base_years[exp] = year
    return Catalog(root, "FACTS-1", series, locations, warnings, STANDARD_ORDER, base_years)
