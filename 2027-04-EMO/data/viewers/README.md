# Multi-Objective Search Trajectory Networks Using Population and Archive Distances: All Supplementary Visualisations

Start with **[the main-study flat explorer](main_study/analysis/obn_flat_global.html)**, which contains the publication runs, or open **[index.html](index.html)** for all entry points.

## The two studies

| Study | Purpose and coverage | Main visualization |
| --- | --- | --- |
| `main_study` | Publication study using symmetric Chamfer distance: 126 problem settings and 7,560 runs. | [roundel network and STN explorer](main_study/analysis/obn_flat_global.html) |
| `pre_study` | Preliminary exploration of distance metrics, after which symmetric Chamfer was selected: 80 settings and 4,800 runs. | [roundel network and STN explorer](pre_study/analysis/obn_flat_global.html) |

Both studies compare A-CMA-ES, NSGA-II and MOEA/D, with 20 runs per problem/algorithm configuration and 50 recorded steps per run. Network views aggregate runs within each configuration. The studies differ in problem coverage and graph construction; their comparison does not isolate distance choice alone.

## What is included

The **flat views are the focus of the publication**. This package retains all core saved viewers, their selectors, precomputed variants, comparison figures and existing exports. Main-study views also retain internal-graph drill-downs and fitness-history popups.

Additional entry points:

- [Main-study threshold-sensitivity explorer](main_study/analysis/obn_threshold_sweep_global.html).
- [Main-study candidate co-occurrence explorer](main_study/analysis/candidate_cooccurrence_global.html).
- [Pre-study fancy explorer](pre_study/analysis/obn_fancy_global.html).
- [Pre-study graph-metric correlations](pre_study/analysis/algorithm_graph_metric_correlations.html).

Required JavaScript assets, embedded fonts and linked problem descriptions are included. Features vary between the original studies; the saved viewer files are preserved unchanged.

## How to view

Download/extract the **whole folder**, keep its directory structure intact, and open `index.html` in a modern desktop browser. The relative HTML links are intended for local browser use. No Python installation or experiment execution is required. Keep the asset folders: some PDF exports load their bundled libraries on demand. Third-party licence notices remain embedded in the supplied assets.


This readme was AI-generated.
