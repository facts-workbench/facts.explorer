"""Readers turn a run folder into a Catalog. The first reader that recognises the folder wins."""
from collections.abc import Callable
from pathlib import Path

from facts_explorer.catalog import Catalog
from facts_explorer.readers import facts1


class UnrecognisedRun(Exception):
    pass


READERS: list[Callable[[Path], Catalog | None]] = [facts1.read]


def read_run(root: Path) -> Catalog:
    unreadable = []
    for read in READERS:
        try:
            catalog = read(root)
        except OSError as err:  # a reader that found nothing because it may not read some folders says which
            unreadable.append(str(err))
            continue
        if catalog is not None:
            return catalog
    raise UnrecognisedRun(
        f"No FACTS run found in {root}. Expected {root} or its subfolders to contain an output/ folder with FACTS .nc files."
        + (f" Problem: {'; '.join(unreadable)}." if unreadable else "")
    )
