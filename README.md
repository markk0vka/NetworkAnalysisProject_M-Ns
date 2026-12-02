# Tsunami Evacuation in Urban Honolulu — Network Analysis (ITU)

The Urban Honolulu road network: nodes = intersections, edges = road segments.
Research questions:

- **RQ1** — how to split the city into evacuation zones and where to place assembly points?
- **RQ2** — where do bottlenecks appear on the evacuation routes?

## Structure

```
data/
  honolulu/        raw node_list.csv, edge_list.csv (Harvard Dataverse)
  processed/       task outputs: zones.csv, assembly_points.csv, danger_nodes.csv, ...
src/               all scripts and shared functions (run from the project root)
notebooks/         step-by-step analysis, numbered in project order
results/
  figures/         figures for the report and presentation
  gephi/           export for Gephi
report/            final plan + project description (PDF)
```

## Setup and running

```
pip install -r requirements.txt
python src/step1_danger_zones.py         # Step 1 (task B): nodes inside the tsunami zone
python src/step2_describe_network.py     # Step 2: network statistics
python src/step3_zones.py                # Step 3 (task C): evacuation zones + assembly points
python src/step4_bottlenecks.py          # Step 4 (task D): routes, load, bottlenecks
```

## Notebooks (in step order)

The logic lives in `src/`; notebooks call those functions and show the results step by
step. Run the notebooks with the Anaconda Python (it has Jupyter).

| Notebook | Step | Status |
|---|---|---|
| `01_network_description.ipynb` | Step 0 + 2 | later |
| `02_danger_zone.ipynb` | Step 1 (task B) | later |
| `notebooks/03_evacuation_zones.ipynb` | Step 3 (task C) | done |
| `04_bottlenecks.ipynb` | Step 4 (task D) | later |
| `05_robustness.ipynb` | Step 5 | later |

## Scripts

Scripts are named by plan step, so the order is clear: `step0` → `step1` → ...

| Step | Script / file | What it does | Task |
|---|---|---|---|
| 0 | `data/processed/graph.graphml` | shared graph with `length`, `speed`, `travel_time`, `capacity` (file, no script) | A |
| 1 | `src/step1_danger_zones.py` | official tsunami zones → `data/processed/danger_nodes.csv` + map | B |
| 2 | `src/step2_describe_network.py` | descriptive statistics, degree distribution | — |
| 2 | `src/step2_map.py`, `src/step2_visualization.py` | network maps | — |
| 3 | `src/step3_zones.py` | Louvain zones, stability (NMI), assembly points | C |
| 4 | `src/step4_bottlenecks.py` | routes, load, bottleneck score | D |
| — | `src/util_md_to_pdf.py` | helper: notes .md → PDF | — |

Environment: the conda env `geotest` (has geopandas, networkx, scikit-learn, matplotlib).

## Conventions

- node id everywhere is `osmid`;
- graph: undirected, simple, largest connected component;
- shortest-path weight is `travel_time = length / speed` (after task A; `length` until then);
- each task writes its outputs to `data/processed/` in the agreed format
  (see `report/plan_week_2026-11-26.pdf`);
- all code, notebooks and figure text are in English.
