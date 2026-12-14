"""Extend a saved binary classical-MDS layout without refitting its axes."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def binary_mds_extension(landmarks, coordinates):
    """Recover the original distance-to-coordinate map, including its orientation.

    Older artifacts store landmark identities and coordinates but not the MDS
    eigenvectors. Solve B A = Y for those fixed coordinates instead of running
    another eigendecomposition (which can rotate or reflect degenerate axes).
    """
    landmarks = np.asarray(landmarks, dtype=float)
    coordinates = np.asarray(coordinates, dtype=float)
    if (landmarks.ndim != 2 or not len(landmarks) or landmarks.shape[1] == 0
            or not np.all(np.isin(landmarks, [0, 1]))
            or coordinates.shape != (len(landmarks), 2)
            or not np.all(np.isfinite(coordinates))):
        raise ValueError('Expected binary landmarks and their finite saved 2D coordinates.')
    squared = cdist(landmarks, landmarks, metric='hamming') ** 2
    row_mean = squared.mean(axis=0)
    grand_mean = float(squared.mean())
    gram = -.5 * (squared - row_mean[None, :] - row_mean[:, None] + grand_mean)
    axes = np.linalg.lstsq(gram, coordinates, rcond=1e-12)[0]
    if not np.allclose(gram @ axes, coordinates, atol=1e-9, rtol=1e-8):
        raise ValueError('Saved coordinates are incompatible with the landmark MDS geometry.')
    return {'axes': axes.tolist(), 'squared_distance_mean': row_mean.tolist(),
            'squared_distance_grand_mean': grand_mean,
            'individual_distance': 'normalized_hamming',
            'method': 'extension_of_fixed_saved_landmark_axes'}


def project_binary_mds(encodings, landmarks, extension):
    """Project new binary encodings into the original, unchanged MDS frame."""
    encodings, landmarks = np.asarray(encodings), np.asarray(landmarks)
    if (encodings.ndim != 2 or landmarks.ndim != 2
            or encodings.shape[1] != landmarks.shape[1]
            or not np.all(np.isin(encodings, [0, 1]))
            or not np.all(np.isin(landmarks, [0, 1]))):
        raise ValueError('New encodings must have the same binary dimension as the landmarks.')
    axes = np.asarray(extension['axes'])
    means = np.asarray(extension['squared_distance_mean'])
    coordinates = np.empty((len(encodings), 2))
    for start in range(0, len(encodings), 2048):
        squared = cdist(encodings[start:start + 2048], landmarks, metric='hamming') ** 2
        cross = -.5 * (squared - squared.mean(axis=1, keepdims=True) - means
                       + extension['squared_distance_grand_mean'])
        coordinates[start:start + len(squared)] = cross @ axes
    return coordinates
