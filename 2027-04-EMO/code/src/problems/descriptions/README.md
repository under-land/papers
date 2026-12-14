# Alice problem-domain descriptions

These Markdown files are the reusable, public descriptions shown by Alice's
interactive analysis reports. Each description states the decision domain,
objective direction, transformations applied by Alice, visualization semantics,
and upstream implementation or literature links where applicable. The two
included studies use the rho-MNK, DBMOPP, paired BBOB, COCO bi-objective and
CEC 2009 UF descriptions. Other descriptions remain because the snapshot
retains Alice's generic problem library; they do not introduce extra study
configurations.

| Artifact | Covered problem types |
|---|---|
| `analytic_scalar.md` | Sphere, Bohachevsky, H1, Schaffer, Rastrigin, Rosenbrock, Schwefel, Griewank, and normalized variants |
| `zdt.md` | ZDT1, ZDT2, ZDT3 |
| `dtlz2.md` | DTLZ2 |
| `wfg.md` | WFG1, WFG2, WFG3 |
| `cec2009_uf.md` | CEC 2009 UF1–UF10 through jMetalPy |
| `binary_landscapes.md` | Binary OneMax, Two Peaks, NK |
| `random_qubo.md` | Gaussian Random QUBO with zero diagonal |
| `qubo_dataset.md` | External fixed QUBO matrices and SATQUBOLIB conversions |
| `max3sat.md` | Direct Max-3SAT on archived formulas |
| `maxcut.md` | Fixed weighted MaxCut instances, datasets and exact QUBO translations |
| `rho_mnk.md` | Multi-objective rho-MNK |
| `ioh.md` | IOH real and integer problems |
| `bbob_pair.md` | Paired transformed IOH BBOB objectives |
| `bbob_biobj.md` | Official COCO bbob-biobj and bbob-biobj-ext suites, functions 1–92 |
| `dbmopp.md` | Saved DBMOPP instances |
| `room_walk.md` | Room Walk and Normalized Room Walk |
| `factory_routing.md` | Euclidean/Manhattan and non-Euclidean factory routing |
| `population.md` | PopulationProblem wrapper |
| `custom_function.md` | Legacy custom-function compatibility problem |

`src.problem_descriptions.PROBLEM_DESCRIPTION_CATALOG` maps concrete class names
to these artifacts. A coverage test checks every class in the public problem
registry and the additional composed/generated compatibility types. When a new
problem type is added, extend the catalog and either reuse an accurate family
artifact or add a new one.
