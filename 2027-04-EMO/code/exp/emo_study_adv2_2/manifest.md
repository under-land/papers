# Study manifest: symmetric-Chamfer-only flat OBN comparison

`emo_study_adv2.2` combines the 20 fixed, 10-dimensional DBMOPP instances and
the 14 bi-objective CEC 2009 UF settings (UF1--UF7 at dimensions 10 and 30)
from `emo_study_adv2` with all 92 COCO `bbob-biobj-ext` functions at dimension
10 and instance 1. DBMOPP and UF use the pre-study factories in
`exp/emo_study_adv2/common.py`; the COCO problem and optimiser factories are
included in this study's `_coco.py` helper. No third study configuration is
required. Saved DBMOPP geometries, the UF unit-cube-to-canonical-domain map,
COCO's `[-100,100]^10` sampling region, seeds and algorithm parameters are
preserved. COCO functions are evaluated by `coco-experiment==2.8.2`; UF by
jMetalPy 1.9.0.

There are 126 problem settings, each compared under A-CMA-ES, pymoo NSGA-II,
and pymoo MOEA/D: 378 experiment configurations and 7,560 intended runs.
Every configuration has 20 runs, population size 20, and 50 recorded
generations (nominally 1,000 evaluations per run). A problem line supplies the
same deterministic initial population to all three algorithms at a given run
index. A-CMA-ES has 10 parents, archive capacity 120, and initial sigma 0.35 for DBMOPP, 0.175 for UF and 35.0 for COCO. NSGA-II uses 20 offspring and MOEA/D
uses a neighbourhood of 10 with 0.9 neighbourhood-mating probability. On
continuous problems both use SBX crossover (mating probability 0.9,
`eta=15`) and polynomial mutation (per-variable probability `1/n`,
`eta=20`); pymoo's remaining operator defaults are unchanged. This is a
fixed-parameter comparison, not algorithm-specific tuning.

The analysis saves four OBN flavors---population/genome, archive/genome,
population/objective, archive/objective---and the five-weight-vector
decomposition-based MOO-STN baseline. Symmetric Chamfer is the **only** set
distance; there are no Earth mover, minimum-pairwise, centroid, Hausdorff, or
Sinkhorn graph variants. It averages the nearest-individual distance in each
direction, using SciPy's pairwise normalized-L1 ground costs. This
changes the OBN merging geometry relative to the earlier Sinkhorn plan, while
avoiding the iterative transport computation for every observation pair. The
cumulative non-dominated graph archive is unbounded but is reconstructed from
recorded survivor populations, so discarded evaluations do not enter that
archive. Retained evaluated samples also permit a separate best-evaluated-so-far
fitness history. STN locations use normalized decision-space epsilon
`0.001`. Run-level objective extrema are reduced into a per-setting reference
box across all three algorithms, retaining fixed bounds where declared and
otherwise adding a symmetric 5% margin to pooled observed extrema.

This study opts into `merging_rule="full_matrix"`; previous studies retain
their online nearest-representative rule. For each experiment and OBN flavor,
the complete matrix of pairwise distances between the 20 × 50 recorded
set-valued observations is saved as a separate, fingerprinted, resumable NPY
artifact under `analysis/obn_distances/`. Both graph thresholds reuse that
matrix. The implementation prepares each observation's numeric set once,
flushes incomplete matrices in 25-row batches (and on handled failures),
and verifies completed artifacts before reuse. Spots are the connected
components of all observation pairs with distance at most the threshold;
trajectory edges are not needed to establish
membership, and connected components can contain endpoints farther apart
than the threshold. `show_all_init` takes the largest 0.001 step strictly
below the minimum distance among initial run observations; `estimate_init`
divides their mean pairwise distance by their count. These are alternative
calibration rules, not statistically validated probability guarantees.
Despite its name, `show_all_init` only separates positive-distance initial
observations *pairwise* at calibration: zero-distance initial observations
cannot be separated, and later observations can connect others transitively
into the same full-matrix spot.
The per-view and global flat selectors expose both variants and initially
select `estimate_init`; internal-view popups use the same study default. A
manual threshold selection is retained when switching other selector controls
where that variant is available. Both graphs are still computed and available;
this default only changes which saved view is opened first. The STN baseline
remains unchanged.

For each threshold variant, the spot with the greatest `w_merged` (breaking
ties by observation count and ID) also has a separately saved internal OBN.
Its input consists only of that parent spot's recorded observations. True
run starts in that subset and entries from outside the parent spot serve as
its initial observations for the same two calibration rules. The effective
internal threshold is capped at half the parent threshold; both the raw
calibration and the cap are recorded. A parent threshold of zero cannot be
refined this way and is explicitly marked as degenerate. Internal graphs
reuse a submatrix of the parent distance artifact; their transitions only
join genuinely adjacent observations within the parent spot. A clickable
parent roundel opens the internal flat view. These extra graph and view files
do not replace the original graph artifacts.

The baseline study renders flat visualizations: each experiment writes eight OBN views
plus the STN baseline, two symmetric-Chamfer 2-by-2 comparisons, and nested
views for
the most merged spot of each OBN graph. The comparisons
HTML exports annotated and plain high-resolution PNGs and matching vector
SVGs and PDFs, using the current roundel/edge/colour settings. SVG embeds
Computer Modern regular/bold fonts; PDF converts those glyphs to vector
outlines, preserving appearance offline (PDF text is not searchable). The
three bundled browser libraries are bundled with their licenses; export
requires no network connection. The popup also scales all exported text from 1 to
3 times its default size in 0.25 increments, adding margin space at larger
sizes and retaining the choice while the viewer remains open. The study
produces one global flat selector for all
126 settings, three algorithms, and five flavors. No fancy HTML/JSON or graph
metric reports/correlations are generated; graph artifacts remain available
for later additive analyses. The historical name of
`FancyFitnessScaleStudyAnalyzer` denotes the bounds reducer, not a fancy-view
renderer. Layout and fitness calculations for flat views still use the shared
graph-to-view preparation code. Full fancy graph-metric reports remain disabled;
the flat sidebar computes only the basic topology summaries described below.

The accompanying `main_study` archive contains all 7,560 completed runs across
378 configurations. This code snapshot describes the current implementation
of that study design; the archived configurations and results document the
completed runs. Pre-study Sinkhorn views are a different analysis and should
not be interpreted as main-study Chamfer results. The full matrices require
499,500 distinct set-distance evaluations per 1,000-observation flavor
before rendering that flavor's graphs. This computational and storage cost
is part of the analysis budget. Empirical fitness boxes are
study-specific, especially for COCO and UF settings lacking fixed bounds,
and must be retained with exported figures. Comparisons across the previous
calls are not controlled tests of only the OBN distance, because the included
problem sets and domains differ.

Flat OBN and internal views also offer a fitness-history popup. Thin,
translucent curves show individual original runs; thick curves show an
equal-run-weight arithmetic mean per algorithm at exactly matching evaluation
and generation checkpoints, without interpolation. The global study analyzer
combines available algorithm histories for the same setting and requires an
identical reference box and objective directions. Current-population fitness
uses recorded populations; the observed archive accumulates those populations
without a size limit, matching the graph archive definition; the optional
best-evaluated history accumulates ordered evaluated samples, including
discarded candidates. These differ from an optimizer's bounded internal
archive. All three use dominated hypervolume divided by the saved box volume,
with larger values better and no clipping to [0, 1]. Histories are independent
of graph merging, distances and projections. Missing evaluation samples are
marked unavailable; benchmarks are not re-evaluated. Time axes represent
evaluations or recorded generations, not wall-clock time.

An optional additive analysis, `re_setup_candidate_cooccurrence.py`, renders
candidate co-occurrence views for all 378 configurations and a global selector.
It reads completed runs without rerunning optimizers or replacing OBN views.
Positions use individual normalized-L1 distances and deterministic classical
MDS with up to 256 landmarks, shared across all recorded generations within
each configuration. Larger candidate collections use landmark extension;
two-dimensional projection can distort distances. A dot represents an exact
decision encoding, with repeated occurrences retained in counts. At generation
J, an edge counts populations containing both distinct encodings, once per
population. A checkbox hides edges contained in only one population
at J by default; uncheck it to show all edges. Selection follows visible edges,
the summary reports shown versus total pairs, and the filter persists when changing J.
Multi-objective colours count strictly Pareto-dominating individual
occurrences across **all recorded generations and runs of that algorithm and
setting**. Repeated encodings count repeatedly; equal objective vectors do not
dominate each other. Objective directions are respected. Zero dominators is
bright red, the largest observed count is deep blue, and the linear colour
scale and candidate colours stay fixed while J changes. Tooltips show exact
encodings, objective vectors, and global dominance counts. These counts measure
the recorded survivor populations, not discarded evaluations, and depend on
the number of recorded runs and generations.

The candidate co-occurrence view also offers **All time · run archives**.
Each run contributes its set of all distinct candidates in recorded populations
as one population, connecting even candidates from different generations.
An edge counts the runs whose archives contain both endpoints, once per run;
repeated copies and generations do not amplify it. Individual occurrence counts
still include all recorded copies. Singleton edges remain hidden by default.
Positions, colours, zoom and pan stay fixed when switching time scope.

The flat sidebar additionally reports weakly connected components (including
isolated roundels), average and maximum unweighted **undirected** shortest-path
length, and mean normalised undirected node betweenness centrality. Path
statistics exclude self-pairs and unreachable pairs; their unit is an edge.
Maximum path length means the largest finite shortest-path distance, not a
longest simple path. Betweenness excludes endpoints, divides each node's score
by all potential other-node pairs, gives disconnected pairs zero contribution,
and averages across every node. It is zero for graphs with fewer than three
nodes. Path statistics are unavailable when no distinct pair is reachable.
Loops and repeated edges do not affect these summaries. Metrics describe the
complete saved graph and do not change when display controls hide edges. The
exact mean betweenness is obtained from the identity that summed node
betweenness equals the sum of (shortest-path distance − 1) over reachable
unordered pairs, including when shortest paths tie. This avoids computing
individual node scores. Components, paths and this mean centrality are
precomputed in bounded-memory sparse batches. GUI terminology uses “roundels”;
existing spot identifiers, data schemas and experiment logic retain their names.

The internal OBN popup also has graph-only PNG, SVG and PDF downloads in its
header. All three retain the current internal graph's threshold variant,
roundel and edge sizes, edge visibility and colour mode, with axes and colour
scale. They exclude the popup chrome, sidebar and parent graph. PNG uses a
threefold raster resolution; SVG and PDF retain vector geometry. These
single-view exports use the same bundled Computer Modern regular/bold fonts
as the 2×2 figures. A shared Figure font size control spans 1–3em in quarter-em
steps, with text sizes proportional to plot width in both figure types. Larger
text expands the margins without changing graph coordinates. The preview and
all download formats retain this setting across internal threshold changes.
PDF outlines the font glyphs using the existing jsPDF, svg2pdf.js and opentype.js
libraries, so its text is not searchable. Fonts and libraries are shared in the
per-experiment `obn_export_assets/` folder; retain that folder with the HTML
viewers for offline use. Internal graph
calculations and stored research data are unchanged.

Threshold controls and view labels annotate `estimate_init` with
$\overline{c}/n$ and `show_all_init` with $\min x_0 - x_0'$. Native
select options use equivalent Unicode text; adjacent MathML displays the
notation offline. These are presentation labels: the existing threshold
formulas, step rounding, saved rule identifiers and default remain unchanged.

A separate additive threshold sensitivity plan, `re_setup_threshold_sweep.py`,
selects COCO bbob-biobj F1, F35 and F85, UF5 in 30 decision variables, and
DBMOPP l=0,d=1 in 10 decision variables, for all three algorithms. It applies
factors 0.25, 0.5, 0.75, 1.25, 1.5, 1.75, 2, 3, 4 and 5 to each graph's
exact original `estimate_init` threshold, without extra rounding. Factor 1
reuses the existing baseline. Completed distance matrices are required and
opened read-only: a missing or incompatible matrix fails instead of triggering
new distance computations. New graph, internal graph, flat view and study
index paths use `obn_threshold_sweep` names; baseline products are retained.
Internal views retain both existing calibration rules and the half-parent-D
cap. Compact view JSON omits only redundant representative solution arrays;
full representatives remain in the graph artifacts. Fitness history HTML is
reused. The plan adds 600 main graphs, 1,200 internal views and 150 comparisons
across the 15 selected experiments, using the original 20 runs per experiment.


## Packaged-data scope

The data release retains the full baseline graph records, the original
completed distance matrices and the compact threshold-sweep viewers and view
JSON. Full representative graph records from the completed additive sweep
were stored separately and are not present in the locally packaged archive.
The included `re_setup_threshold_sweep.py` plan can generate sweep graphs from
the retained runs and compatible completed matrices without rerunning the
optimisers. A dry-run validates settings and task planning, not completion of
that numerical recomputation.
