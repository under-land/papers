# Official COCO bbob-biobj domain

`BBOBBiobjProblem` exposes one function and instance from the official
[COCO bbob-biobj suite](https://coco-platform.org/testsuites/bbob-biobj/),
through the published [`coco-experiment` / `cocoex` Python package](https://pypi.org/project/coco-experiment/).
The base `bbob-biobj` suite has 55 two-objective functions; the
`bbob-biobj-ext` suite extends the numbered list through F92. Both are built
from pairs of BBOB objectives;
the function number is the suite's **bi-objective function ID**, not either
component's single-objective BBOB ID. The specific pair and its instance are
chosen by COCO and recorded in the problem metadata. Alice does not copy the
benchmark equations or construct the pair itself. See also the
[suite function definitions](https://numbbo.github.io/bbob-biobj/def.html) and
[COCO source](https://github.com/numbbo/coco-experiment).

The adapter accepts COCO's standard suite dimensions 2, 3, 5, 10, 20, and 40,
and a positive instance ID. The decision vector is passed unchanged to COCO.
Alice reads COCO's per-coordinate lower and upper region-of-interest values;
for this suite they are uniform and exposed as Alice's scalar bounds. In the
tested COCO 2.8.2 implementation this region is `[-100, 100]^n`. COCO notes
that a suite's reported lower and upper bounds are not always strict feasibility
bounds; Alice uses them as its sampling and accepted evaluation box. No
per-objective decision transformation is applied in Alice.

Both objectives are minimized. Alice returns the **raw COCO objective vector**:
there is no gap-to-optimum transform, normalization, or fixed hypervolume box.
For visualizations that need normalized hypervolume, the study should compute
and save a shared reference box across all algorithms and runs for the same
function, instance, and dimension. That analysis convention is separate from
the benchmark definition. In particular, this class is not interchangeable
with Alice's transformed, normalized `BBOBPairProblem`.

`suite_name`, `function_id`, `instance_id`, dimension, COCO problem ID/name, COCO package
version, and the selected decision region are serialized for reproducibility.
The adapter uses COCO without its observer/logger; Alice's run artifacts remain
the experiment record. COCO's own reference hypervolume data are available
only for the first 15 instances in the supported dimensions, and Alice does
not import those reference values here.
