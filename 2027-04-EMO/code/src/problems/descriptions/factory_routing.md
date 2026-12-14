# Factory robot routing domains

Factory Robot Route has a fixed task order and chooses one station for each
task, minimizing the travel cost through those choices. The Euclidean variant
derives edge costs from saved station coordinates and supports Euclidean or
Manhattan distance. The non-Euclidean variant instead reads an explicit
task-specific directed cost matrix, allowing asymmetric travel costs.

The vector of bounded integer station indices is the actual optimization
domain; numeric station coordinates are attached geometry, not freely
optimized continuous variables. Visualizations should therefore interpret
solution differences as changes in station choices rather than Euclidean
displacements of the encoded vector. These are Alice application examples and do not
delegate evaluation to an external benchmark library.
