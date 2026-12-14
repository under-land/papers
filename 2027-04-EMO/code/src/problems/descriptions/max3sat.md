# Direct Max-3SAT

The decision vector has one binary bit for each of the N declared variables of
an archived DIMACS 3CNF formula. Bit 1 means true. Declared variables absent from
all clauses remain in the search space. Each clause has three distinct variables.

The objective maximizes the number of satisfied clauses, counting duplicate
clauses separately. Every binary assignment is feasible. There are no auxiliary
variables. The number of clauses M is an upper bound, not a certified optimum;
this adapter does not assume that the formula is satisfiable.

The formula and its checksum are obtained through InstanceArchive. Experiment
setup does not generate or translate formulas. Recorded initial populations may
share their SAT-variable assignments with QUBO translations of the same formula;
auxiliary bits are separate random draws. Matching initial SAT assignments does
not imply equal objectives or subsequent GA trajectories across search spaces.
