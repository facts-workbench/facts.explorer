import pytest

from facts_explorer.colors import (
    component_label,
    component_style,
    SSP_COLORS,
    continuous_range,
    scenario_colors,
    scenario_label,
)


def test_labels():
    assert scenario_label("ssp585") == "SSP5-8.5"
    assert scenario_label("H.ssp370") == "SSP3-7.0"
    assert scenario_label("rco.LL.nz") == "rco.LL.nz"


def test_ssp_and_fallback_colours_distinct():
    c = scenario_colors(["ssp126", "rco.LL.nz", "rff.LL", "ssp585"])
    assert c["ssp126"] == SSP_COLORS["ssp126"] and c["ssp585"] == SSP_COLORS["ssp585"]
    assert len({c["rco.LL.nz"], c["rff.LL"], c["ssp126"], c["ssp585"]}) == 4


def test_every_experiment_of_an_ssp_gets_the_ipcc_colour():
    c = scenario_colors(["ssp585", "ssp585.io", "rff.LL"])
    assert c["ssp585"] == c["ssp585.io"] == SSP_COLORS["ssp585"] == "#951b1e"
    assert c["rff.LL"] == scenario_colors(["exp0"])["exp0"]  # the first fallback colour


def test_fallback_colours_cycle_after_fourteen():
    names = [f"exp{i}" for i in range(20)]
    c = scenario_colors(names)
    assert list(c) == names
    assert len({c[n] for n in names[:14]}) == 14  # bright_cat (6) then dark_cat (8), all distinct
    assert c["exp14"] == c["exp0"] and c["exp19"] == c["exp5"]  # then it cycles, no crash


def test_ssp_token_not_in_palette_takes_a_fallback_colour():
    c = scenario_colors(["ssp460", "ssp126"])
    assert c["ssp460"] not in SSP_COLORS.values()
    assert c["ssp126"] == SSP_COLORS["ssp126"]


def test_continuous_ranges():
    seq = continuous_range("seq")
    assert len(seq) == 9 and seq[0].lower() in ("#fefefe", "#ffffff")
    div = continuous_range("div")
    # slev_div file order: low (negative) = blue, middle light, high (positive) = brown
    assert div[0].lower() == "#024768" and div[-1].lower() == "#503821"
    assert all(int(div[4][i:i + 2], 16) > 200 for i in (1, 3, 5))


def test_continuous_range_sizes_and_errors():
    assert len(continuous_range("seq", 5)) == 5
    with pytest.raises(ValueError):
        continuous_range("rainbow")
    with pytest.raises(ValueError):
        continuous_range("seq", 1)


def test_component_styles_and_labels_follow_the_bokeh_dashboard():
    assert [component_style(c) for c in ("total", "AIS", "GrIS", "glaciers", "sterodynamics", "landwaterstorage", "vlm")] == [
        "dashed", "solid", "dotted", "circle", "diamond", "asterisk", "triangle"]
    assert component_style("AIS (deconto16.AIS)") == "solid"
    assert component_label("vlm") == "VLM (Vertical Land Motion)" and component_label("x.nc") == "x.nc"
