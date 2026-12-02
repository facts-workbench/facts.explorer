# FACTS Explorer

A dashboard for the output of a FACTS-1 run: Lines, Table, Bars and Map pages. It runs on your own computer and
nothing leaves it.

## Setup

You need git and Python 3.11 or 3.12.

1. Install:

   ```bash
   git clone https://github.com/facts-workbench/facts.explorer.git
   cd facts.explorer
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install . -c constraints.txt
   ```

2. Copy your run to your computer, for example from Amarel:

   ```bash
   rsync -a <netid>@amarel.rutgers.edu:/scratch/<netid>/<run-folder> ~/facts-runs/
   ```

3. Start:

   ```bash
   facts-explorer ~/facts-runs/<run-folder>
   ```

The browser opens at `http://localhost:8501`. Stop with Ctrl+C. Next time, run `source .venv/bin/activate` in
`facts.explorer`, then step 3.

Do not run it on a shared HPC node: other users of the node could open the page.

## Your run folder

A folder of experiment folders, or one experiment folder:

```
my-run/
  coupling.ssp585/
    output/          the .nc files (required)
    location.lst     station names (optional)
    workflows.yml    which files make each workflow (optional)
```

## Pages

| Page | Shows |
| --- | --- |
| [Lines](docs/img/lines.png) | Up to 7 time series with uncertainty bands |
| [Table](docs/img/table.png) | Components by scenario, for one workflow, year and location |
| [Bars](docs/img/bars.png) | Tide gauges compared across scenarios |
| [Map](docs/img/map.png) | One dot per location |

The pictures use made-up data.

Every page downloads Excel, PDF and Python. To redraw a chart yourself, click **Python**, edit the settings at the
top of the file, and run it with the environment active:

```bash
python ~/Downloads/<downloaded-file>.py
```

## Problems

| You see | Do this |
| --- | --- |
| `facts-explorer: command not found` | `source .venv/bin/activate` |
| `No FACTS run found` | Point at the folder that holds `coupling.*/output/*.nc`. In a downloaded script, edit `RUN_FOLDER` |
| `No module named 'facts_explorer'` | Run the script with the environment active |

## Developing

```bash
pip install -e ".[test]" -c constraints.txt
pytest -q
```

To read another output format, see [docs/adding-a-reader.md](docs/adding-a-reader.md).

## Credits

Tarun Theegela, Praveen Kumar and Bob Kopp. If you use FACTS results, cite Kopp et al. (2023), Geosci. Model Dev.,
16, https://doi.org/10.5194/gmd-16-7461-2023.
