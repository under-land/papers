"""Deterministic QUBO representatives of satisfying SAT assignments."""
from __future__ import annotations

import numpy as np


SUPPORTED_TRANSFORMATIONS = ('NuessleinNMSAT', 'ChancellorSAT', 'ChoiSAT')


def encode_sat_solutions(clauses, assignments, transformation):
    """Return one minimum-energy QUBO encoding per complete SAT assignment.

    Ancillas are minimized independently with ties choosing zero. For Choi,
    select the first true literal in each SATQUBOLIB-normalized clause. These
    representatives do not enumerate the potentially exponential degeneracy of
    auxiliary/literal encodings of the same SAT assignment.
    """
    from satqubolib.formula import CNF
    from satqubolib import transformations

    if transformation not in SUPPORTED_TRANSFORMATIONS:
        raise ValueError('Unsupported SAT solution transformation.')
    models = np.asarray(assignments)
    if models.ndim != 2 or not np.issubdtype(models.dtype, np.integer):
        raise ValueError('Expected complete signed integer SAT assignments.')
    if not np.array_equal(np.abs(models), np.broadcast_to(np.arange(1, models.shape[1] + 1), models.shape)):
        raise ValueError('SAT assignments must list variables 1..N in order.')
    cnf = CNF(clauses)
    if not clauses or max(cnf.abs_var_list) > models.shape[1]:
        raise ValueError('Assignments do not cover the formula variables.')
    truth = models > 0
    for clause in cnf.clauses:
        if not np.all(np.any(truth[:, np.abs(clause) - 1] == (np.asarray(clause) > 0), axis=1)):
            raise ValueError('Cannot encode a non-satisfying SAT assignment.')
    conversion = getattr(transformations, transformation)(cnf)
    conversion.create_qubo()
    labels = sorted({label for pair in conversion.qubo for label in pair})
    indexes = {label: index for index, label in enumerate(labels)}
    vectors = np.zeros((len(models), len(labels)), dtype=np.uint8)
    if transformation == 'ChoiSAT':
        for index, clause in enumerate(cnf.clauses):
            satisfied = truth[:, np.abs(clause) - 1] == (np.asarray(clause) > 0)
            selected = np.argmax(satisfied, axis=1)
            for row, position in enumerate(selected):
                vectors[row, indexes[3 * index + int(position)]] = 1
        policy = 'first_true_literal_per_normalized_clause'
    else:
        maximum = max(cnf.abs_var_list)
        for label in labels:
            if label <= maximum:
                vectors[:, indexes[label]] = truth[:, label - 1]
        deltas = {label: np.zeros(len(models)) for label in conversion.ancilla_list}
        for (a, b), coefficient in conversion.qubo.items():
            if a in deltas and b in deltas:
                if a != b and coefficient:
                    raise ValueError('Ancilla variables must be independent for this encoding.')
                if a == b:
                    deltas[a] += coefficient
            elif a in deltas:
                deltas[a] += coefficient * truth[:, b - 1]
            elif b in deltas:
                deltas[b] += coefficient * truth[:, a - 1]
        for label, delta in deltas.items():
            vectors[:, indexes[label]] = delta < 0
        policy = 'minimum_energy_independent_ancillas_ties_zero'
    energies = np.zeros(len(models))
    for (a, b), coefficient in conversion.qubo.items():
        energies += coefficient * (vectors[:, indexes[a]].astype(float) * vectors[:, indexes[b]])
    if len(energies) and not np.allclose(energies, energies[0], atol=1e-9, rtol=0):
        raise ValueError('Satisfying assignments did not map to equal minimum energies.')
    return vectors, {'transformation': transformation, 'variable_labels': labels,
                     'representative_policy': policy, 'energies': energies.tolist(),
                     'sat_assignments': len(models),
                     'qubo_degeneracy_enumerated': False}
