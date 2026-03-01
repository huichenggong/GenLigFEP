"""
genligdg.utils.geometry
========================
SE(3) geometry utilities.
"""

from __future__ import annotations

import torch
from torch import Tensor


def centre_of_mass(coords: Tensor, mask: Tensor | None = None) -> Tensor:
    """Compute centre of mass of a set of coordinates.

    Parameters
    ----------
    coords : (..., N, 3)
    mask   : (..., N) bool, True = valid atom.  If None, all atoms used.

    Returns
    -------
    com : (..., 3)
    """
    raise NotImplementedError


def shift_to_com(
    coords: Tensor,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Shift coordinates so their CoM is at the origin.

    Returns
    -------
    coords_shifted : (..., N, 3)
    com            : (..., 3)   the original CoM (for reverting)
    """
    raise NotImplementedError


def pairwise_distances(x: Tensor, y: Tensor | None = None) -> Tensor:
    """Compute pairwise Euclidean distances.

    Parameters
    ----------
    x : (B, N, 3)  or (N, 3)
    y : (B, M, 3)  or (M, 3)  optional; if None, computes x vs x.

    Returns
    -------
    D : (B, N, M)  or (N, M)
    """
    raise NotImplementedError


def rbf_expand(
    distances: Tensor,
    n_centers: int = 20,
    d_min: float = 0.0,
    d_max: float = 12.0,
) -> Tensor:
    """Expand scalar distances into Gaussian RBF features.

    Parameters
    ----------
    distances : (...,)

    Returns
    -------
    features : (..., n_centers)
    """
    raise NotImplementedError


def knn_graph(
    coords: Tensor,   # (N, 3)
    k: int = 32,
    max_dist: float = 12.0,
    self_loops: bool = False,
) -> Tensor:
    """Build a k-nearest-neighbour edge index.

    Returns
    -------
    edge_index : (2, E)  int64
    """
    raise NotImplementedError
