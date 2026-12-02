# Adding a reader for another format

The app has one reader, one catalog and four pages:

```
run folder --> reader --> Catalog --> pages (Lines, Table, Bars, Map)
                             \------> loader (samples to percentiles)
```

The reader is the only code that knows file names and folder layout. The pages only see the `Catalog` and the
loader. So a new format means one new reader. To add one:

1. Write `src/facts_explorer/readers/<name>.py` with a function `read(root: Path) -> Catalog | None`. Return
   `None` when the folder is not in your format, so that the next reader can try it. If you find nothing
   because you may not read a folder (no permission), raise `OSError` with a message such as "could not read
   <folder>: <reason> (check folder permissions)": `read_run` adds it to the "No FACTS run found" message
   and tries the next reader. Return a `Catalog` (defined in `src/facts_explorer/catalog.py`) when it is:
   - `root`: the folder that was read.
   - `format`: the name shown in the sidebar.
   - `series`: one `Series` for each plottable series: experiment, workflow, component, source (the module
     name), scale (`"global"` or `"local"`) and `files`. `files` must be a tuple, not a list: a `Series` is
     hashed, because the loader caches by it. If a series has several files, they are summed sample by
     sample before the percentiles are taken. Name the component of a total `"total"`: Lines, Bars and Map
     start on it.
   - `locations`: the `Location` list (ID, name, lat, lon) of each experiment, as a dict by experiment.
     Global series use the location ID `-1`: the `locations` coordinate of a global file must contain
     `-1`, because the loader looks that ID up in the file.
   - `warnings`: texts for the "N warnings" expander in the sidebar (a file that could not be read, and so on).
   - `workflow_order`: the workflow names that sort first, in that order. The Lines page also shows the
     Kopp et al. Table 2 reference when every workflow of the run is in this list. So set it only to
     workflows that Table 2 describes (the FACTS-1 reader sets it to `STANDARD_ORDER`). Otherwise leave it
     empty.
   - In `workflow`, use `BY_MODULE` for a component that no workflow claims and `OTHER` for a sea-level
     file you cannot classify (both are in `catalog.py`).
2. In `src/facts_explorer/readers/__init__.py`, import your module (as `facts1` is imported there), then
   add its `read` function to `READERS`. The first reader that returns a `Catalog` wins, so put it before a
   reader that would also accept the folder. The `UnrecognisedRun` message in that file is written for
   FACTS-1 ("Expected ... an output/ folder with FACTS .nc files"). Change it to cover the new format too.
3. The loader reads `sea_level_change` with dimensions `(samples, years, locations)` in mm. A file that does
   not match is reported with its name. If the new format stores the data differently, change the loader
   too, and keep that change small.
4. Add a synthetic generator for the new format next to `tests/synthetic.py` (it writes fake files with the
   right names and layout and deterministic values), and tests that read it. `tests/test_reader.py` and
   `tests/test_synthetic.py` show the pattern. Do not copy real output into the repository.

## Notes for a FACTS-2 reader

This is the state of FACTS-2 on 2026-10-22, taken from https://github.com/fact-sealevel. Check it again
before you start, because FACTS-2 is still changing.

- Output is still NetCDF, with the same `sea_level_change` variable, `(samples, years, locations)` and mm.
- Files sit in one folder per module, under `experiments/<name>/data/output/<module>/`, with free-form names
  (`AIS-gslr.nc`, `lslr.nc`, and so on).
- Totals are in `facts-total/<wf>_{global|local}_total.nc`. Workflow names are chosen by the user. There is
  one scenario per experiment.
- `experiment-config.yaml` (facts-experiment-builder v0.6.0 and later) describes the experiment. It should be
  the reader's map, the way `workflows.yml` is for FACTS-1.
- There is no formal output specification yet (`fact-sealevel/facts-outputs` is empty).
- A prototype (the `prototype` branch of grd-fingerprinting, facts-experiment-builder issue 90) may change
  the global output to `sea_level_change(sample, year, budget_term, source_region)`, CF-1.11. The loader
  would need to learn that shape.
