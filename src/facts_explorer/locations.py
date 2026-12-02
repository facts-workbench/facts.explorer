"""Locations across experiments. A station is matched by its ID only: names and coordinates may differ between runs."""
from math import asin, cos, isfinite, nan, radians, sin, sqrt

from facts_explorer.catalog import Catalog, Location

EARTH_RADIUS_KM = 6371.0088  # mean radius
SAME_PLACE_KM = 1.0  # the same ID further apart than this is reported as a conflict


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance; NaN when a coordinate is NaN or infinite, i.e. the two places cannot be compared."""
    if not all(map(isfinite, (lat1, lon1, lat2, lon2))):
        return nan
    p1, p2 = radians(lat1), radians(lat2)
    a = sin((p2 - p1) / 2) ** 2 + cos(p1) * cos(p2) * sin(radians(lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * asin(min(1.0, sqrt(a)))


def location_label(loc: Location) -> str:
    """"Name (ID)", or just the ID when the run lists no name for it."""
    return loc.name if loc.name == str(loc.id) else f"{loc.name} ({loc.id})"


def union_locations(catalog: Catalog, experiments: list[str]) -> list[Location]:
    """Every ID found in the experiments once, with the first-seen entry (in `experiments` order), sorted by name."""
    first: dict[int, Location] = {}
    for experiment in experiments:
        for loc in catalog.locations.get(experiment, []):
            first.setdefault(loc.id, loc)
    return sorted(first.values(), key=lambda loc: (loc.name.lower(), loc.id))


def location_conflicts(catalog: Catalog, experiments: list[str]) -> list[str]:
    """One message per ID whose name differs, or whose coordinates are more than SAME_PLACE_KM apart, between two of the
    experiments. Each entry is compared with the first-seen one, and the message names both:
    "ID 430: 'MUMBAI' in ssp585.io vs 'PROVIDENCE' in ssp585". Missing (NaN) coordinates are not compared."""
    first: dict[int, tuple[str, Location]] = {}
    messages: dict[int, str] = {}
    for experiment in experiments:
        for loc in catalog.locations.get(experiment, []):
            ref_experiment, ref = first.setdefault(loc.id, (experiment, loc))
            if loc.id in messages:
                continue
            text = f"ID {loc.id}: '{ref.name}' in {ref_experiment} vs '{loc.name}' in {experiment}"
            if loc.name != ref.name:
                messages[loc.id] = text
            elif (km := haversine_km(ref.lat, ref.lon, loc.lat, loc.lon)) > SAME_PLACE_KM:
                messages[loc.id] = f"{text} ({km:.1f} km apart)"
    return list(messages.values())
