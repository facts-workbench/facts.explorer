import shutil
import sys
from pathlib import Path

import pytest, xarray as xr, numpy as np
from tests.synthetic import make_run
from facts_explorer.readers import read_run, UnrecognisedRun
from facts_explorer.catalog import BY_MODULE, OTHER

def test_experiments_and_workflows(tmp_path):
    cat = read_run(make_run(tmp_path))
    assert cat.format == "FACTS-1"
    assert cat.experiments() == ["ssp126", "ssp585"]
    assert cat.workflows("ssp585") == ["wf1e", "wf1f", "wf2e", "wf2f", "wf3e", "wf3f", "wf4"]

def test_components_per_workflow_and_scale(tmp_path):
    cat = read_run(make_run(tmp_path))
    assert cat.components("ssp585", "wf1e", "local") == ["total", "AIS", "GrIS", "glaciers", "sterodynamics", "landwaterstorage", "vlm"]
    assert "vlm" not in cat.components("ssp585", "wf1e", "global")

def test_wf1f_local_ais_is_eais_plus_wais(tmp_path):
    s = read_run(make_run(tmp_path)).find("ssp585", "wf1f", "AIS", "local")
    assert sorted(p.name for p in s.files) == ["coupling.ssp585.ar5AIS.ipccar5.icesheets_EAIS_localsl.nc", "coupling.ssp585.ar5AIS.ipccar5.icesheets_WAIS_localsl.nc"]

def test_part_files_never_become_components(tmp_path):
    cat = read_run(make_run(tmp_path))
    used = {p.name for s in cat.series if s.workflow not in (OTHER,) for p in s.files}
    assert not any("_PEN_" in n for n in used)

def test_locations_from_location_lst(tmp_path):
    locs = read_run(make_run(tmp_path)).locations["ssp585"]
    assert [l.id for l in locs] == [9001, 9002, 9003, 9004] and locs[0].name == "Station_A"

def test_locations_fallback_to_file_coords(tmp_path):
    locs = read_run(make_run(tmp_path, with_location_lst=False)).locations["ssp585"]
    assert locs[0].name == "9001" and locs[0].lat == pytest.approx(10.0)

def test_unclaimed_module_goes_by_module(tmp_path):
    root = make_run(tmp_path, totals=("wf1e",))
    cat = read_run(root)
    assert "AIS (larmip.AIS)" in cat.components("ssp585", BY_MODULE, "local")

def test_unknown_sea_level_file_is_other(tmp_path):
    root = make_run(tmp_path, extra=("coupling.ssp585.mine.custom.thing_localsl.nc",))
    assert read_run(root).find("ssp585", OTHER, "coupling.ssp585.mine.custom.thing_localsl.nc", "local") is not None

def test_workflows_yml_is_used_when_present(tmp_path):
    cat = read_run(make_run(tmp_path, with_workflows_yml=True))
    assert cat.find("ssp585", "wf2f", "AIS", "local").source == "larmip.AIS"

def test_root_can_be_a_single_experiment_folder(tmp_path):
    root = make_run(tmp_path, experiments=("ssp245",))
    assert read_run(root / "coupling.ssp245").experiments() == ["ssp245"]

def test_non_ssp_experiment_name_kept(tmp_path):
    assert "rco.LL.nz" in read_run(make_run(tmp_path, experiments=("rco.LL.nz",))).experiments()

def test_corrupt_file_is_warned_not_fatal(tmp_path):
    root = make_run(tmp_path, extra=("coupling.ssp585.bad.junk.file_localsl.nc",))
    cat = read_run(root)
    assert any("coupling.ssp585.bad.junk.file_localsl.nc" in w for w in cat.warnings)
    assert cat.find("ssp585", "wf1e", "total", "local") is not None

@pytest.mark.skipif(sys.platform == "win32", reason="netCDF4 on Windows cannot open files under a non-ASCII path")
def test_path_with_spaces_and_non_ascii(tmp_path):
    cat = read_run(make_run(tmp_path / "my runs" / "données"))
    assert cat.experiments() == ["ssp126", "ssp585"]

def test_empty_folder_raises_with_path(tmp_path):
    with pytest.raises(UnrecognisedRun, match=str(tmp_path.name)):
        read_run(tmp_path)


# Beyond the brief: behaviours the reader must keep.
import yaml
from facts_explorer.catalog import Catalog, Series


def _out(root, exp="ssp585"):
    return root / f"coupling.{exp}" / "output"


def test_workflow_order_standard_then_custom_then_by_module_then_other(tmp_path):
    root = make_run(tmp_path, totals=("wf4", "wf1e"), extra=("coupling.ssp585.mine.custom.thing_localsl.nc",))
    out = _out(root)
    shutil.copy(out / "coupling.ssp585.total.workflow.wf1e.local.nc", out / "coupling.ssp585.total.workflow.mywf.local.nc")
    assert read_run(root).workflows("ssp585") == ["wf1e", "wf4", "mywf", BY_MODULE, OTHER]


def test_by_module_labels_follow_the_total_and_standard_components(tmp_path):
    comps = read_run(make_run(tmp_path, totals=("wf1e",))).components("ssp585", BY_MODULE, "local")
    assert comps == sorted(comps) and "AIS (deconto21.AIS)" in comps and "total" not in comps


def test_ar5_local_halves_are_by_module_ais_when_no_workflow_claims_them(tmp_path):
    s = read_run(make_run(tmp_path, totals=("wf1e",))).find("ssp585", BY_MODULE, "AIS (ipccar5.icesheets)", "local")
    assert s.source == "ipccar5.icesheets" and len(s.files) == 2


def test_part_file_of_unknown_module_is_other(tmp_path):
    name = "coupling.ssp585.mine.custom.thing_EAIS_localsl.nc"
    assert read_run(make_run(tmp_path, extra=(name,))).find("ssp585", OTHER, name, "local") is not None


def test_non_sea_level_nc_is_skipped_silently(tmp_path):
    root = make_run(tmp_path)
    xr.Dataset({"temperature": (("years",), np.zeros(3))}).to_netcdf(_out(root) / "coupling.ssp585.fair.temperature_gsat.nc")
    cat = read_run(root)
    assert not cat.warnings and OTHER not in cat.workflows("ssp585")


def test_locations_missing_from_lst_keep_file_id_and_coords(tmp_path):
    root = make_run(tmp_path)
    (root / "coupling.ssp585" / "location.lst").write_text("Renamed\t9001\t11.5\t71.5\nbad line\n", encoding="utf-8")
    cat = read_run(root)
    first, last = cat.locations["ssp585"][0], cat.locations["ssp585"][-1]
    assert (first.name, first.lat, first.lon) == ("Renamed", 11.5, 71.5)
    assert (last.id, last.name, last.lat, last.lon) == (9004, "9004", 5.0, 80.0)
    assert any("location.lst line 2" in w for w in cat.warnings)


def test_broken_workflows_yml_warns_and_falls_back_to_the_table(tmp_path):
    root = make_run(tmp_path, with_workflows_yml=True)
    (root / "coupling.ssp585" / "workflows.yml").write_text("wf1e: [unclosed", encoding="utf-8")
    cat = read_run(root)
    assert any("workflows.yml" in w for w in cat.warnings)
    assert cat.find("ssp585", "wf2f", "AIS", "local").source == "larmip.AIS"


def test_files_of_another_experiment_are_not_attributed_here(tmp_path):
    root = make_run(tmp_path)
    for name in ("coupling.ssp126.total.workflow.wf1e.local.nc", "coupling.ssp126.emuAIS.emulandice.AIS_localsl.nc"):
        shutil.copy(_out(root, "ssp126") / name, _out(root) / name)
    cat = read_run(root)
    assert any("several experiments" in w and "coupling.ssp126" in w for w in cat.warnings)
    for component in ("total", "AIS"):
        assert cat.find("ssp585", "wf1e", component, "local").files[0].name.startswith("coupling.ssp585.")


def test_run_without_totals_still_lists_components_by_module(tmp_path):
    root = make_run(tmp_path, totals=())
    cat = read_run(root)
    assert cat.workflows("ssp585") == [BY_MODULE] and "AIS (emulandice.AIS)" in cat.components("ssp585", BY_MODULE, "global")
    assert len(cat.locations["ssp585"]) == 4


def test_catalog_methods_work_on_a_hand_built_catalog(tmp_path):
    f = (tmp_path / "x.nc",)
    cat = Catalog(tmp_path, "t", [Series("e", "wf2e", "total", "total", "local", f), Series("e", "wf1e", "AIS", "m", "local", f)], {}, [])
    assert cat.workflows() == ["wf1e", "wf2e"] and cat.components("e", "wf1e", "local") == ["AIS"]
    assert cat.find("e", "wf1e", "GrIS", "local") is None and cat.experiments() == ["e"]


def test_workflow_order_comes_from_the_catalog_not_from_a_reader(tmp_path):
    f = (tmp_path / "x.nc",)
    names = ["wf1e", "zzz", "aaa", BY_MODULE, OTHER]
    series = [Series("e", w, "total", "total", "local", f) for w in names]
    assert Catalog(tmp_path, "t", series, {}, [], ("zzz", "wf1e")).workflows() == ["zzz", "wf1e", "aaa", BY_MODULE, OTHER]
    assert Catalog(tmp_path, "t", series, {}, []).workflows() == ["aaa", "wf1e", "zzz", BY_MODULE, OTHER]


def test_workflows_yml_differs_from_the_table_and_the_catalog_follows_it(tmp_path):
    root = make_run(tmp_path, with_workflows_yml=True)
    p = "coupling.ssp585."
    emu_ais, ar5_gl = p + "emuAIS.emulandice.AIS", p + "ar5glaciers.ipccar5.glaciers"
    doc = {
        "mywf": {"global": [emu_ais + "_globalsl.nc"], "local": [emu_ais + "_localsl.nc", ar5_gl + "_localsl.nc"],
                 "options": {"pyear_end": 2100}},
        "wf1e": {"local": [p + "deconto21.deconto21.AIS_AIS_localsl.nc", p + "ocean.tlm.sterodynamics_localsl.nc"]},
    }
    (root / "coupling.ssp585" / "workflows.yml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    cat = read_run(root)
    assert cat.components("ssp585", "mywf", "local") == ["AIS", "glaciers"]
    assert cat.components("ssp585", "mywf", "global") == ["AIS"]
    assert cat.find("ssp585", "wf1e", "AIS", "local").source == "deconto21.AIS"  # the table says emulandice.AIS
    assert cat.components("ssp585", "wf1e", "local") == ["total", "AIS", "sterodynamics"]
    assert cat.components("ssp585", "wf2e", "local") == ["total"]  # not in the yml: the table is not used
    by_module = cat.components("ssp585", BY_MODULE, "local")
    assert "GrIS (emulandice.GrIS)" in by_module and "AIS (emulandice.AIS)" not in by_module  # claimed by mywf
    assert "mywf" in cat.workflows("ssp585")
    assert cat.find("ssp126", "wf1e", "AIS", "local").source == "emulandice.AIS"  # each experiment has its own yml


def test_unparsed_other_file_takes_scale_from_its_suffix(tmp_path):
    names = ("coupling.ssp585.thing_globalsl.nc", "coupling.ssp585.thing_localsl.nc", "coupling.ssp585.thing.nc")
    cat = read_run(make_run(tmp_path, extra=names))
    assert [cat.find("ssp585", OTHER, n, sc) is not None for n, sc in zip(names, ("global", "local", "local"))] == [True] * 3
    assert cat.find("ssp585", OTHER, names[0], "local") is None


# ---- two folders, one name ----

def test_folders_that_would_share_an_experiment_name_keep_their_folder_names(tmp_path):
    root = make_run(tmp_path, experiments=("ssp585",), workflows=("wf1e",))
    shutil.copytree(root / "coupling.ssp585", root / "ssp585")
    cat = read_run(root)
    assert cat.experiments() == ["coupling.ssp585", "ssp585"] and set(cat.locations) == {"coupling.ssp585", "ssp585"}
    warning = next(w for w in cat.warnings if "coupling.ssp585" in w)
    assert "ssp585" in warning and "full folder name" in warning
    for exp in ("coupling.ssp585", "ssp585"):  # neither merged into the other: each keeps its own files
        assert cat.find(exp, "wf1e", "total", "global").files[0].parent.parent.name == exp


def test_folders_with_different_names_are_not_warned_about(tmp_path):
    cat = read_run(make_run(tmp_path))
    assert cat.experiments() == ["ssp126", "ssp585"] and not cat.warnings


# ---- repeated location IDs ----

def _repeat_first_id(out):
    """Give the first two locations of every local file the same ID, as a damaged run could."""
    for path in out.glob("*local*.nc"):
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        ids = ds["locations"].values.copy()
        ids[1] = ids[0]
        ds.assign_coords(locations=ids).to_netcdf(path)


def test_repeated_location_id_in_the_files_is_warned_with_experiment_and_id(tmp_path):
    root = make_run(tmp_path, experiments=("ssp126", "ssp585"))
    _repeat_first_id(_out(root))
    cat = read_run(root)
    warning = next(w for w in cat.warnings if "9001" in w)
    assert "ssp585" in warning and "more than once" in warning and "9003" not in warning
    assert not any("ssp126" in w and "more than once" in w for w in cat.warnings)


def test_repeated_location_id_in_location_lst_is_warned_with_experiment_and_id(tmp_path):
    root = make_run(tmp_path)
    (root / "coupling.ssp585" / "location.lst").write_text("A\t9001\t10\t70\nB\t9001\t11\t71\nC\t9002\t15\t75\n", encoding="utf-8")
    cat = read_run(root)
    warning = next(w for w in cat.warnings if "location.lst" in w and "more than once" in w)
    assert "ssp585" in warning and "9001" in warning and "9002" not in warning


# ---- a folder that cannot be read ----

def _deny(monkeypatch, *, under=None):
    """Path.iterdir raises PermissionError, for every folder or only for those inside `under`."""
    real = Path.iterdir

    def iterdir(self):
        if under is None or under in self.parents or self == under:
            raise PermissionError(13, "Permission denied", str(self))
        return real(self)
    monkeypatch.setattr(Path, "iterdir", iterdir)


def test_a_folder_that_cannot_be_read_is_not_reported_as_empty(tmp_path, monkeypatch):
    root = make_run(tmp_path)
    _deny(monkeypatch)
    with pytest.raises(UnrecognisedRun, match=r"could not read .*Permission denied.*\(check folder permissions\)") as err:
        read_run(root)
    assert str(root) in str(err.value)


def test_an_empty_or_missing_folder_is_still_just_not_a_run(tmp_path):
    for folder in (tmp_path, tmp_path / "nope"):
        with pytest.raises(UnrecognisedRun) as err:
            read_run(folder)
        assert "could not read" not in str(err.value)


def test_one_experiment_that_cannot_be_read_is_a_warning_and_the_others_are_kept(tmp_path, monkeypatch):
    root = make_run(tmp_path)
    _deny(monkeypatch, under=_out(root, "ssp126"))
    cat = read_run(root)
    assert cat.experiments() == ["ssp585"]
    assert any("could not read" in w and "ssp126" in w and "check folder permissions" in w for w in cat.warnings)


def test_base_year_read_from_config(tmp_path):
    cat = read_run(make_run(tmp_path, base_year=2005))
    assert cat.base_years == {"ssp126": 2005, "ssp585": 2005}

def test_base_year_absent_when_not_recorded(tmp_path):
    assert read_run(make_run(tmp_path)).base_years == {}

def test_base_year_ignores_unreadable_config(tmp_path):
    root = make_run(tmp_path, base_year=2005)
    (root / "coupling.ssp126" / "config.yml").write_text("global-options: [", encoding="utf-8")
    cat = read_run(root)
    assert cat.base_years == {"ssp585": 2005} and any("config.yml" in w for w in cat.warnings)
