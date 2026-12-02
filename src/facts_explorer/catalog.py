"""What a run contains, independent of file format. Readers build a Catalog; views only use it."""
from dataclasses import dataclass, field
from pathlib import Path

COMPONENTS = ("total", "AIS", "GrIS", "glaciers", "sterodynamics", "landwaterstorage", "vlm")
BY_MODULE = "by module"  # pseudo-workflow: components that no standard workflow claims
OTHER = "other"  # pseudo-workflow: sea-level files that match no known module
GLOBAL_ID = -1  # location id of the global mean


@dataclass(frozen=True)
class Series:
    """One plottable series. Several `files` are summed at sample level."""
    experiment: str
    workflow: str  # a workflow name, BY_MODULE or OTHER
    component: str
    source: str  # module that provides it ("total" for totals)
    scale: str  # "global" or "local"
    files: tuple[Path, ...]

    @property
    def label(self) -> str:
        if self.workflow == BY_MODULE:
            return f"{self.component} ({self.source})"
        return self.files[0].name if self.workflow == OTHER else self.component


@dataclass(frozen=True)
class Location:
    id: int
    name: str
    lat: float
    lon: float


@dataclass
class Catalog:
    root: Path
    format: str
    series: list[Series]
    locations: dict[str, list[Location]]  # by experiment: each experiment keeps its own list
    warnings: list[str]
    workflow_order: tuple[str, ...] = ()  # workflow names that sort first, in this order; the reader fills it
    base_years: dict[str, int] = field(default_factory=dict)  # by experiment; an experiment with no recorded one is absent

    def experiments(self) -> list[str]:
        return sorted({s.experiment for s in self.series} | set(self.locations))

    def workflows(self, experiment: str | None = None) -> list[str]:
        present = {s.workflow for s in self.series if experiment in (None, s.experiment)}
        pseudo = (BY_MODULE, OTHER)
        named = [w for w in self.workflow_order if w in present] + sorted(present - set(self.workflow_order) - set(pseudo))
        return named + [w for w in pseudo if w in present]

    def components(self, experiment: str, workflow: str, scale: str) -> list[str]:
        labels = {s.label for s in self.series if (s.experiment, s.workflow, s.scale) == (experiment, workflow, scale)}
        return [c for c in COMPONENTS if c in labels] + sorted(labels - set(COMPONENTS))

    def find(self, experiment: str, workflow: str, component: str, scale: str) -> Series | None:
        wanted = (experiment, workflow, scale, component)
        return next((s for s in self.series if (s.experiment, s.workflow, s.scale, s.label) == wanted), None)
