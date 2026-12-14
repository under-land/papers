# pre_study

Preliminary distance-metric exploration over 80 settings and 4,800 runs.

See [manifest.md](manifest.md) for the design, seeds, algorithms and analyses.

Run from the snapshot root with:

```sh
./go.py ./exp/emo_study_adv2/
```

The complete study uses three optimisers and 20 runs per setting/algorithm. Use a nested setting/algorithm directory to select a single experiment.

The supplied `dbmopp_instances/` JSON files are the authoritative inputs; no DESDEO installation or regeneration is needed for these runs. `generate_dbmopp.py` is an optional regeneration tool. It requires a separate environment compatible with `desdeo-problem==1.5.0`, described by `dbmopp-generator-requirements.txt`, rather than the numerical environment used by the studies. It writes the instance files, so run it only in a separate working copy and compare its output with the supplied artifacts.
