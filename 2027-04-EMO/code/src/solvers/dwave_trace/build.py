"""Build a separately named observation extension; never patch an installation.

Run from Alice: python -B -m src.solvers.dwave_trace.build --destination /path/to/build
The destination must be outside the Alice source tree. The resulting package
is enabled only by adding its site directory to PYTHONPATH and choosing trace.
"""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from urllib.request import urlopen

VERSION = "1.8.0"
SOURCE_SHA256 = "d4bafd175544b2a17975d2818a49be2269bbae015528b6e0046be9e6631fa35f"
HERE = Path(__file__).resolve().parent


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Pinned source patch anchor changed: " + old[:100])
    return text.replace(old, new, 1)


def instrument_sa(text):
    text = '#include "trace_support.hpp"\n' + text
    text = replace_once(text, "    bool flip_spin;", """    bool flip_spin;
    double trace_energy = 0;
    if (alice_trace::sink.callback) {
        // Reporting-only initial energy; search arithmetic remains untouched.
        ++alice_trace::sink.reporting;
        for (int i=0; i<num_vars; ++i) {
            trace_energy += h[i]*state[i];
            for (int j=0; j<degrees[i]; ++j)
                trace_energy += 0.5*neighbour_couplings[i][j]*state[i]*state[neighbors[i][j]];
        }
        for (int i=0; i<num_vars; ++i)
            alice_trace::incremental_spins(state,num_vars,i,trace_energy+delta_energy[i]);
        alice_trace::kept_spins(state,num_vars,trace_energy);
    }""")
    text = replace_once(text, "                if (delta_energy[var] >= threshold) continue;", """                alice_trace::cached_spins(state,num_vars,var,trace_energy+delta_energy[var]);
                if (delta_energy[var] >= threshold) continue;""")
    text = replace_once(text, "                if (flip_spin) {", """                if (flip_spin) {
                    if (alice_trace::sink.callback) trace_energy += delta_energy[var];""")
    text = replace_once(text,"                    delta_energy[var] *= -1;", """                    delta_energy[var] *= -1;
                    if (alice_trace::sink.callback) {
                        for (int i=0; i<degrees[var]; ++i) {
                            int neighbor=neighbors[var][i];
                            alice_trace::incremental_spins(state,num_vars,neighbor,trace_energy+delta_energy[neighbor]);
                        }
                        alice_trace::incremental_spins(state,num_vars,var,trace_energy+delta_energy[var]);
                    }""")
    text = replace_once(text, "            }\n        }\n    }\n\n    free(delta_energy);", """            }
            if (beta_idx+1 < (int)beta_schedule.size() || sweep+1 < sweeps_per_beta)
                alice_trace::kept_spins(state,num_vars,trace_energy);
        }
    }

    free(delta_energy);""")
    text = replace_once(text, "    return energy;\n}", "    alice_trace::full_spins(state,h.size(),energy);\n    return energy;\n}")
    return replace_once(text, "\n        sample++;", "\n        alice_trace::kept_spins(state,num_vars,energies[sample]);\n        sample++;")


def instrument_tabu(text):
    text = '#include "trace_support.hpp"\n' + text
    text = replace_once(text, "    bqp.initialize(initSolution);", "    bqp.initialize(initSolution);\n    alice_trace::kept(bqp.solution,bqp.solutionQuality);")
    text = replace_once(text, "        bqp.solutionQuality = bqp.getObjective(bqp.solution);", "        bqp.solutionQuality = bqp.getObjective(bqp.solution);\n        alice_trace::kept(bqp.solution,bqp.solutionQuality);")
    text = replace_once(text,"        changeInObjective[i] = bqp.getChangeInObjective(starting, i);",
        "        changeInObjective[i] = bqp.getChangeInObjective(starting, i);\n"
        "        alice_trace::incremental(starting,i,startingObjective+changeInObjective[i]);")
    text = replace_once(text, "            cost = prevCost + changeInObjective[k];", "            cost = prevCost + changeInObjective[k];\n            alice_trace::cached(solution,k,cost);")
    text = replace_once(text,"        taboo[bestK] = tabooTenure;", """        if (alice_trace::sink.callback) {
            double energy = globalMinFound ? cost : localMinCost;
            for (int i=0; i<bqp.nVars; ++i)
                alice_trace::incremental(solution,i,energy+changeInObjective[i]);
            alice_trace::kept(solution,energy);
        }
        taboo[bestK] = tabooTenure;""")
    text = replace_once(text, "            if (changeInObjective[i] < 0) {", "            alice_trace::cached(bqp.solution,i,bqp.solutionQuality+changeInObjective[i]);\n            if (changeInObjective[i] < 0) {")
    return replace_once(text,"                }\n            }\n        }\n    } while(improved);", """                }
                if (alice_trace::sink.callback) {
                    for (int j=0; j<bqp.nVars; ++j)
                        alice_trace::incremental(bqp.solution,j,bqp.solutionQuality+changeInObjective[j]);
                    alice_trace::kept(bqp.solution,bqp.solutionQuality);
                }
            }
        }
    } while(improved);""")


def build(destination):
    destination = Path(destination).expanduser().resolve()
    source_root = HERE.parents[2]
    if destination == source_root or source_root in destination.parents:
        raise ValueError("Keep generated build artifacts outside Alice's source tree.")
    if destination.exists():
        raise FileExistsError("Use a fresh isolated build destination.")
    with urlopen(f"https://pypi.org/pypi/dwave-samplers/{VERSION}/json") as response:
        metadata = json.load(response)
    distribution = next(item for item in metadata["urls"] if item["packagetype"] == "sdist")
    with urlopen(distribution["url"]) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("Upstream source checksum mismatch.")
    destination.mkdir(parents=True)
    # Extract regular source files only, rejecting traversal and links.
    with tarfile.open(fileobj=BytesIO(data)) as archive:
        for member in archive.getmembers():
            if member.isfile():
                target = (destination / "upstream" / member.name).resolve()
                target.relative_to(destination / "upstream")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.extractfile(member).read())
    upstream = next((destination / "upstream").iterdir())
    package = destination / "alice_dwave_trace"
    package.mkdir()
    sources = upstream / "dwave/samplers"
    for directory in ("sa", "tabu"):
        shutil.copytree(sources / directory / "src", package / directory)
    sa = package / "sa/cpu_sa.cpp"
    sa.write_text(instrument_sa(sa.read_text()))
    tabu = package / "tabu/tabu_search.cpp"
    tabu.write_text(instrument_tabu(tabu.read_text()))
    bqp = package / "tabu/bqp.cpp"
    bqp.write_text(replace_once('#include "trace_support.hpp"\n'+bqp.read_text(),
                               "    return cost;", "    alice_trace::full(solution,cost);\n    return cost;"))
    shutil.copy2(HERE / "trace_support.hpp", package)
    (package / "trace_support.cpp").write_text('#include "trace_support.hpp"\nnamespace alice_trace { thread_local Sink sink; }\n')
    shutil.copy2(sources / "tabu/tabu.pxd", package / "tabu_defs.pxd")
    cython = (sources / "sa/simulated_annealing.pyx").read_text()
    cython += "\n" + (sources / "tabu/tabu_search.pyx").read_text().replace(
        "cimport dwave.samplers.tabu.tabu", "cimport alice_dwave_trace.tabu_defs as tabu_defs").replace(
        "dwave.samplers.tabu.tabu.TabuSearch", "tabu_defs.TabuSearch")
    (package / "_native.pyx").write_text(cython + "\n" + (HERE / "bridge.pyx").read_text())
    for family in ("sa", "tabu"):
        text = (sources / family / "sampler.py").read_text()
        text = text.replace("from dwave.samplers.sa.simulated_annealing import simulated_annealing",
                            "from alice_dwave_trace._native import simulated_annealing, record_python_full")
        text = text.replace("from dwave.samplers.tabu import TabuSearch",
                            "from alice_dwave_trace._native import TabuSearch, record_python_full")
        if family == "sa":
            text = replace_once(text,"        variable_order = parsed.initial_states.variables",
                "        record_python_full(initial_states_array, parsed.initial_states.record.energy-bqm.offset, spin=True)\n"
                "        variable_order = parsed.initial_states.variables")
        else:
            text = replace_once(text,"        qubo, varorder = self._bqm_to_tabu_qubo(bqm.binary)",
                "        record_python_full(parsed_initial_states, parsed.initial_states.record.energy-bqm.offset)\n"
                "        qubo, varorder = self._bqm_to_tabu_qubo(bqm.binary)")
            text = replace_once(text,
                "        return dimod.SampleSet.from_samples_bqm((samples, varorder), bqm=bqm, num_restarts=restarts)",
                "        result = dimod.SampleSet.from_samples_bqm((samples, varorder), bqm=bqm, num_restarts=restarts)\n"
                "        record_python_full(result.record.sample, result.record.energy-bqm.offset)\n        return result")
        (package / (family + "_sampler.py")).write_text(text)
    patch_sha256 = hashlib.sha256(Path(__file__).read_bytes()+(HERE/"bridge.pyx").read_bytes()+
                                  (HERE/"trace_support.hpp").read_bytes()).hexdigest()
    (package / "__init__.py").write_text(
        'from .sa_sampler import SimulatedAnnealingSampler\nfrom .tabu_sampler import TabuSampler\n'
        'from ._native import start_trace, finish_trace\n'
        'UPSTREAM_VERSION = "1.8.0"\nTRACE_API_VERSION = 1\n'+
        f'TRACE_PATCH_SHA256 = "{patch_sha256}"\n')
    licenses = list(upstream.glob("LICENSE*"))
    if not licenses:
        raise ValueError("Upstream license is missing.")
    for license in licenses:
        shutil.copy2(license, package / license.name)
    setup = '''from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy
from pathlib import Path
p=Path("alice_dwave_trace")
sources=[str(p/"_native.pyx"),str(p/"trace_support.cpp")]+[str(f) for d in ("sa","tabu") for f in (p/d).glob("*.cpp")]
setup(name="alice-dwave-trace",version="1.8.0.1",packages=["alice_dwave_trace"],
      ext_modules=cythonize([Extension("alice_dwave_trace._native",sources,language="c++",
          include_dirs=[numpy.get_include(),str(p),str(p/"sa"),str(p/"tabu")],
          extra_compile_args=["-std=c++17"])],compiler_directives={"language_level":3}))
'''
    (destination / "setup.py").write_text(setup)
    (destination / "source-receipt.json").write_text(json.dumps({
        "upstream_version": VERSION, "sdist_sha256": SOURCE_SHA256, "trace_api_version": 1,
        "patch_sha256": patch_sha256}, indent=2)+"\n")
    subprocess.run([sys.executable, "-B", "setup.py", "build_ext", "--inplace"], cwd=destination, check=True)
    print("Isolated backend built. Add the destination to PYTHONPATH; select backend='trace' explicitly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    build(parser.parse_args().destination)
