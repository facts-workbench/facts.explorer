from facts_explorer.readers.facts1 import parse_component_file, parse_total_file, MODULE_COMPONENT, PART_SUBS

def test_parse_plain_module():
    f = parse_component_file("coupling.ssp585.emuAIS.emulandice.AIS_localsl.nc")
    assert (f.prefix, f.label, f.module, f.sub, f.scale) == ("coupling.ssp585", "emuAIS", "emulandice.AIS", None, "local")

def test_parse_module_with_sub():
    f = parse_component_file("coupling.ssp585.deconto21.deconto21.AIS_AIS_globalsl.nc")
    assert (f.module, f.sub, f.scale) == ("deconto21.AIS", "AIS", "global")

def test_sub_is_exact_token_not_substring():
    f = parse_component_file("coupling.ssp585.ar5AIS.ipccar5.icesheets_WAIS_localsl.nc")
    assert f.sub == "WAIS" and "WAIS" in PART_SUBS and MODULE_COMPONENT.get((f.module, f.sub)) is None

def test_non_ssp_prefix_with_dots():
    assert parse_component_file("rco.LL.nz.ocean.tlm.sterodynamics_localsl.nc").prefix == "rco.LL.nz"

def test_totals_both_suffix_styles():
    assert parse_total_file("coupling.ssp126.total.workflow.wf1e.local.nc") == ("coupling.ssp126", "wf1e", "local")
    assert parse_total_file("src.H.ssp370.total.workflow.wf4.globalsl.nc") == ("src.H.ssp370", "wf4", "global")

def test_non_sea_level_files_are_none():
    for name in ("coupling.ssp585.fair.temperature_gsat.nc", "x_extremesl.tgz", "location.lst"):
        assert parse_component_file(name) is None and parse_total_file(name) is None

def test_every_facts1_component_module_is_mapped():
    expected = {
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
    assert MODULE_COMPONENT == expected

def test_synthetic_run_layout(tmp_path):
    from tests.synthetic import make_run
    root = make_run(tmp_path)
    out = root / "coupling.ssp585" / "output"
    assert (root / "coupling.ssp585" / "location.lst").exists()
    assert (out / "coupling.ssp585.total.workflow.wf1e.local.nc").exists()
    assert not (out / "coupling.ssp585.k14vlm.kopp14.verticallandmotion_globalsl.nc").exists()
    assert not (out / "coupling.ssp585.ar5AIS.ipccar5.icesheets_AIS_localsl.nc").exists()
    assert (out / "coupling.ssp585.ar5AIS.ipccar5.icesheets_EAIS_localsl.nc").exists()
