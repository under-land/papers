# Alice — research code

Alice reproducibility code snapshot accompanying **Multi-Objective Search Trajectory Networks Using Population and Archive Distances**.

## Included studies

| Data archive | Code configuration | Settings | Runs |
| --- | --- | ---: | ---: |
| `pre_study` | [`exp/emo_study_adv2`](exp/emo_study_adv2/README.md) | 80 | 4,800 |
| `main_study` | [`exp/emo_study_adv2_2`](exp/emo_study_adv2_2/README.md) | 126 | 7,560 |

These are the only runnable study configurations in this snapshot. Both compare A-CMA-ES, NSGA-II and MOEA/D using 20 runs per problem/algorithm setting and 50 recorded steps per run. The pre-study explores distance metrics; the publication study uses symmetric Chamfer distance. Read each study's `manifest.md` for its scientific specification.

The main study reuses the pre-study factories and a local `_coco.py` helper. The helper contains the required COCO constants and factory function bodies from the earlier implementation; no third study setup is needed. Optimiser parameters, benchmark definitions, seeds, budgets and analysis logic are preserved.

## Setup

Use **Python 3.12** to match the validation environment. The pinned jMetalPy release requires at least Python 3.11; the setup script checks that minimum and installs the declared dependencies in a local virtual environment:

```sh
./setup.sh
source .venv/bin/activate
```

Use `PYTHON=/path/to/python3.12 ./setup.sh` to select an interpreter. The included studies use `requirements.txt`; the removed D-Wave and LON dependency files are not needed. Several core numerical packages are not pinned in that file, so it is not a complete historical environment lock. Selected package versions used for snapshot validation are recorded in `SNAPSHOT.json`.

## Run experiments

Run either complete study:

```sh
./go.py ./exp/emo_study_adv2/
./go.py ./exp/emo_study_adv2_2/
```

These commands execute thousands of runs. A single setting/algorithm can be selected instead:

```sh
./go.py ./exp/emo_study_adv2_2/uf5_d10/nsga2/
```

An explicit path is required for execution; invoking the runner without one does not start a full study. Inspect the CLI and available components with:

```sh
./go.py --help
./go.py --list-problems
./go.py --list-solvers
```

Configured runs write their records under the selected study. `--no-analyzers` suppresses analysis for new runs; `--redo-analysis` recomputes configured analyses of saved results. `go_parallel.py` provides local parallel execution. Keep exact shared initial populations, seeds, benchmark instances and reference boxes with any scientific result.

## Analyse saved data

The separately distributed data archives contain the original observations, precomputed views and derived numerical artifacts. Extract a complete study before analysing it. Analysis-only plans add views without running optimisers; preview a plan first:

```sh
./analyze_existing.py /path/to/pre_study --re-setup exp/emo_study_adv2/re_setup_flat_global.py --dry-run
./analyze_existing.py /path/to/main_study --re-setup exp/emo_study_adv2_2/re_setup_candidate_cooccurrence.py --dry-run
./analyze_existing.py /path/to/main_study --re-setup exp/emo_study_adv2_2/re_setup_threshold_sweep.py --dry-run
```

Run these commands from the code snapshot root; replace `/path/to/pre_study` and `/path/to/main_study` with the extracted data directories, each containing its study `setup.py`, run folders and saved analysis. Use a working copy: execution writes analysis products there and can replace files with the same output names.

Remove `--dry-run` to execute the additive plan. Dry-run validates saved-run settings and builds the task plan; it does not execute analyzers or validate every numerical input artifact. The runner does not reconcile incompatible historical settings. The threshold-sensitivity plan requires the completed original distance matrices and reuses them read-only.

The main-study data release includes baseline full graphs, all 1,512 distance matrices and compact threshold-sweep viewer products. Full representative graph records from the completed threshold sweep were stored separately and are not in the locally packaged data. The supplied sweep plan can generate those records when its saved-input compatibility checks pass.

This is a **current code snapshot**, rather than a copy of every historical runtime used to create the data. The archived configuration JSON, observations and saved numerical products remain the record of those runs. The two studies differ in problem coverage and graph construction, so comparing them does not isolate distance choice alone.

## Code layout and tests

- `src/`: portable problems, optimisers, experiment runners, recording and analysis/rendering code.
- `exp/`: only the two studies above and their additive analysis plans.
- `tests/`: generic library tests and tests of the retained studies.

Run the retained tests from this directory after setup:

```sh
python -B -m unittest discover -s tests
```

Some generic-library tests cover optional backends beyond these studies and are skipped when those packages are unavailable. The recorded validation used an existing Python 3.12.14 environment; it checked 618 configurations and ran 245 tests (239 passed, 6 skipped). It did not reinstall dependencies in a fresh environment or regenerate either complete study.

General demos and help guides, source Git metadata, local environments, caches, generated results, agent instructions and draft paper notes are not part of this reproducibility snapshot. `SNAPSHOT.json` records the source revision and the small public-export adaptations; `SHA256SUMS` records file integrity. Bundled browser libraries and fonts retain their original third-party licence notices in `src/analyzers/vendor/` and `src/analyzers/fonts/`.
