# Room Walk domain

Room Walk represents a path as consecutive bounded two-dimensional step
displacements. The candidate vector therefore has an even number of continuous
coordinates. Starting from the configured point, valid steps move through the
unit room; steps that leave it or enter the obstacle receive a penalty, while
accepted positions in the target region receive a reward.

Alice's base Room Walk uses the serialized room-coordinate bounds directly.
`NormalizedRoomWalkProblem` retains exactly the same path domain and only
rescales the scalar objective, so decision-space visualization coordinates are
unchanged. Room Walk is an Alice demonstration problem rather than an adapter
to an external benchmark library.
