"""Structural limits and decompositions of the target gate.

``block_bound`` gives the largest fidelity to a target that a propagator can reach when some
transitions between neighbouring levels are not driven, so that the levels separate into
blocks.  ``givens_decomposition`` factorizes a unitary into rotations of two neighbouring
levels, the sequential single-tone alternative to a multitone pulse.
"""
import numpy as np


def block_bound(G, missing):
    """Largest average gate fidelity to G of a unitary that is block diagonal across the missing links.

    ``missing`` lists the links k (between levels k and k+1) that are not driven.  For a
    block-diagonal unitary the trace overlap with G is maximised block by block by the
    unitary polar factor of each diagonal block of G, which gives the sum of its singular values.
    """
    d = len(G)
    cuts = [0] + [k + 1 for k in sorted(missing)] + [d]
    s = sum(np.linalg.svd(G[a:b, a:b], compute_uv=False).sum() for a, b in zip(cuts[:-1], cuts[1:]))
    return float((d + s ** 2) / (d * (d + 1)))


def givens_decomposition(G, tol=1e-12):
    """Reduce a unitary to a diagonal matrix with rotations between adjacent levels.

    Returns (steps, D).  ``steps`` is the list of (link k, rotation angle theta) with theta in
    [0, pi]: each step is a two-level rotation by theta between the levels k and k+1 about an
    axis in the xy plane (its phase is set by the phase of the tone).  ``D`` is the remaining
    diagonal unitary, so that R_n ... R_1 G = D.  The elimination order is that of a QR
    factorization with nearest-neighbour rotations.
    """
    U = np.array(G, complex)
    d = len(U)
    steps = []
    for col in range(d - 1):
        for row in range(d - 1, col, -1):
            a, b = U[row - 1, col], U[row, col]
            if abs(b) < tol:
                continue
            r = np.hypot(abs(a), abs(b))
            theta = 2 * np.arctan2(abs(b), abs(a))
            c = a / r
            s = b / r
            R = np.eye(d, dtype=complex)
            R[row - 1, row - 1] = np.conj(c)
            R[row - 1, row] = np.conj(s)
            R[row, row - 1] = -s
            R[row, row] = c
            U = R @ U
            steps.append((row - 1, float(theta)))
    return steps, U
