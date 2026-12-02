import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]


def _name(requirement: str) -> str:
    return re.split(r"[=<>~!@\[ ;]", requirement, maxsplit=1)[0].lower().replace("_", "-")


def test_constraints_pin_every_library_and_repeat_the_pins_of_pyproject():
    lines = [line for line in (ROOT / "constraints.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    pinned = {_name(line): line.split("==")[1] for line in lines if not line.startswith("#")}
    assert all(re.fullmatch(r"[A-Za-z0-9_.\-\[\]]+==\S+", line) for line in lines if not line.startswith("#"))  # no URLs or paths
    assert "facts-explorer" not in pinned
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    direct = project["dependencies"] + project["optional-dependencies"]["test"]
    assert {_name(d) for d in direct} <= set(pinned)
    assert {_name(d): d.split("==")[1] for d in direct if "==" in d}.items() <= pinned.items()  # the same version as pyproject
    assert len(pinned) > len(direct)  # and the libraries they pull in


def test_the_tests_workflow_installs_with_the_constraints():
    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert "-c constraints.txt" in workflow
