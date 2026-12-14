# Study manifest: three optimizers on extended EMO problem families

## Scientific scope

The study setup imports its configuration by the fully qualified module name
`exp.emo_study_adv2.common`, so loading other studies in the same process cannot
substitute a different study's `common` module.

`emo_study_adv2` compares A-CMA-ES, pymoo NSGA-II, and pymoo MOEA/D under
matched initialization and evaluation budgets. It combines 60 deterministic
rho-MNK, DBMOPP and BBOB-pair settings with 20 CEC 2009 UF settings. The
primary outputs are the five canonical OBN/STN graph flavors, their graph
metrics, interactive fancy visualizations, and algorithm-conditioned
graph-metric/performance correlations.

The study has 80 problem lines and three algorithms per line: 240 experiment
configurations and 4,800 planned runs. Every configuration has 20 independent
runs, population size 20, and 50 recorded iterations. Population algorithms
therefore evaluate 20 initial candidates and 49 new populations of 20, for
1,000 objective evaluations per run.

## Problem design

The problem families are:

- **rho-MNK:** 20 binary, bi-objective settings crossing
  `k ∈ {1,2,5,8}` with `rho ∈ {-0.8,-0.4,0,0.4,0.8}` at dimension 18.
  Landscape seeds are `2026100000 + 100*k + rho_index`; both objectives are
  maximized.
- **DBMOPP:** 20 saved, bi-objective instances crossing local Pareto-region
  count `0..9` with dominance-resistance count `0..1` at dimension 10. The
  included JSON files are authoritative and record their generator settings,
  seeds and fixed objective bounds. Regeneration is optional and is not
  required to run the study.
- **BBOB pairs:** 20 fixed pairs of independently transformed IOH BBOB
  functions at dimension 8, including the same function IDs, affine maps,
  transform seeds, and bounded monotone objective normalization.
- **CEC 2009 UF:** UF1--UF10 at dimensions 10 and 30, yielding 20 deterministic
  settings. Alice delegates evaluation to jMetalPy 1.9.0 and maps normalized
  unit-cube decisions affinely to each problem's canonical heterogeneous
  domain. UF1--UF7 have two minimized objectives; UF8--UF10 have three. The
  source and domain transformation are documented in
  `src/problems/descriptions/cec2009_uf.md` and materialized with reports.

CEC 2009 defines ten functions rather than a numbered instance parameter. The
two declared dimensions are therefore the reproducible second design factor;
they are not presented as upstream UF instance IDs. UF5 and UF9 are included at
both dimensions.

## Algorithms and matched settings

- **A-CMA-ES:** population 20, parent count 10, nondominated-rank/crowding
  selection, and archive capacity 120. Initial sigma is 0.35 on rho-MNK and
  DBMOPP, 1.4 on BBOB pairs, and 0.175 on unit-cube UF domains (17.5% of the
  continuous box width).
- **pymoo NSGA-II 0.6.2:** population and offspring size 20, crossover
  probability 0.9, and mutation probability `1/n`. Binary rho-MNK uses
  representation-appropriate two-point/bit-flip operators; continuous families
  use SBX (`eta=15`) and polynomial mutation (`eta=20`).
- **pymoo MOEA/D 0.6.2:** population size 20, neighborhood size 10,
  neighborhood mating probability 0.9, automatic decomposition, and the same
  representation-appropriate crossover and mutation settings as NSGA-II.

Each problem line creates one deterministic initial population for each run
index and supplies that exact population to all three algorithms. Experiment
base seeds use the inherited ranges `62000`, `72000`, and `82000` for rho-MNK,
DBMOPP, and BBOB respectively. UF uses the separate range
`92000 + 10*setting_index + algorithm_index`. Algorithm indices follow the
declared stable order A-CMA-ES, NSGA-II, MOEA/D.

## OBN and visualization analysis

Every experiment generates five graph flavors:

1. population/genome;
2. archive/genome, using the unbounded nondominated history;
3. population/objective;
4. archive/objective; and
5. the standard decomposition-based MOO-STN with five Weighted-Tchebycheff
   subproblems, normalized decision-space merging epsilon `0.001`, per-vector
   trajectories, and graph union.

Population flavors use exact equal-mass Earth mover, minimum pairwise,
centroid, symmetric Chamfer, symmetric Hausdorff, and Sinkhorn distance.
Archive flavors omit exact Earth mover because archive cardinality varies. The
other five distances support unequal set sizes. Genome ground distance is
normalized Hamming for rho-MNK and domain-normalized L1 otherwise.

The fancy report consumes saved graph artifacts rather than reconstructing
networks. It exposes flavor and distance selectors, the interactive 3-D view,
data-backed sidebar explanations, fitness-scaling provenance, and base-plane
empty-grid, aggregate-heat, aggregate-fitness, and compatible objective-graph
views. Objective graphs are aligned to decision-space MDS positions through
saved run/generation observation membership; their nodes support click-to-focus
and detailed hover information.

Every completed run first writes `analysis/objective_bounds.json`, with finite
objective extrema across recorded populations or declared fixed bounds. The
study-level `FancyFitnessScaleStudyAnalyzer` reduces these artifacts into
`analysis/fancy_fitness_scales.json`. Declared objective boxes are recorded as
defaults. Problems without fixed bounds use one shared box per problem setting,
calibrated from objective extrema pooled across all three algorithms and all
recorded generations with a 5% margin on every side. Fancy views are rendered
once after reduction, instead of being regenerated serially after a provisional
render. On resume, completed runs lacking the new bounds artifact are
backfilled without redoing their other analyzers. A global fancy explorer
indexes all problem, algorithm, flavor, and compatible distance combinations.
Each problem line also writes its own algorithm-switching fancy report.

The optional additive plan `re_setup_flat_global.py` renders two-dimensional
flat views from these saved graphs and traces, then indexes them in a
study-wide setting/algorithm/flavor/distance selector. It uses the existing
study fitness boxes, does not rerun optimizers or rebuild networks, and writes
`analysis/obn_flat/`, `analysis/obn_flat.json`, and
`analysis/obn_flat_global.html` alongside the original analysis. The plan is
not part of the original study execution; it must be launched separately on
an already completed call.

## Performance analysis and limitations

Final nondominated-archive hypervolume is the scalar performance indicator for
compatible two-objective problems. Graph metrics and performance are
z-standardized within problem family before correlations are calculated.
Hypervolume uses declared objective bounds when available and otherwise uses
the matching reference box saved in `analysis/fancy_fitness_scales.json`.
UF8--UF10 still receive complete graph and fancy analysis, but their
three-objective results are omitted from the current correlation loader because
that loader supports two-objective performance hypervolume only.

The study compares fixed implementations and parameters, not optimally tuned
representatives of each algorithm family. A-CMA-ES on binary rho-MNK uses a
thresholded continuous latent distribution. The UF dimension crossing changes
problem dimensionality rather than an upstream stochastic instance. Study-wide
calibrated fitness boxes are valid for within-study visualization; comparisons
with future studies require reusing the saved artifact rather than silently
recalibrating a different box.

No run-level plots are generated. Complete traces are retained because graph
construction and study-level calibration consume them. All configuration,
problem provenance, seeds, graph parameters, and generated scaling artifacts
must be preserved with reported results.
