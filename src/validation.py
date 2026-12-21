"""Fixed cyclic design and an exact empirical-to-two-atom transport cost."""
import numpy as np
from src.trust import Graph


def cyclic_graph(m, k):
    """Use odd m so doubling offsets is invertible. No repeated pairs."""
    if not (isinstance(m, int) and isinstance(k, int) and m % 2 and 1 <= k <= m):
        raise ValueError("Expected odd positive m and 1 <= k <= m")
    j, offset = np.indices((m, k)).reshape(2, -1)
    return Graph(2*m, m, 2, np.column_stack((j, m+(j+offset) % m,
                                            2*m+(j+2*offset) % m)))


def two_atom_w1(points, atoms, first_mass):
    """Exact W1 from an equal-mass point cloud per run to two points in R².

    first_mass is scalar or one value per run. Sort by the change in
    Euclidean cost when reassigning mass from the second to the first atom.
    Fractional allocations allow odd sample sizes or arbitrary target weights.
    """
    points, atoms = np.asarray(points, float), np.asarray(atoms, float)
    if (points.ndim != 3 or points.shape[-1] != 2 or not points.shape[1]
            or atoms.shape != (2, 2) or not np.isfinite(points).all()
            or not np.isfinite(atoms).all()):
        raise ValueError("Expected finite point clouds and two target atoms")
    p = np.broadcast_to(first_mass, (len(points),))
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid probability")
    a, b = (np.linalg.norm(points-z, axis=-1) for z in atoms)
    n = points.shape[1]
    order = np.argsort(a-b, axis=1)
    alloc = np.clip(n*p[:, None]-np.arange(n), 0, 1)
    cost = alloc*np.take_along_axis(a, order, axis=1)
    cost += (1-alloc)*np.take_along_axis(b, order, axis=1)
    return cost.mean(axis=1)
