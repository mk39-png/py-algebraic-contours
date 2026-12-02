"""
Methods to compute the boundaries of a mesh
"""
import numpy as np

from pyalgcon.core.affine_manifold import AffineManifold
from pyalgcon.core.common import Index, MatrixNx3i
from pyalgcon.core.halfedge import Halfedge


def compute_face_boundary_edges_affine(affine_manifold: AffineManifold) -> list[tuple[int, int]]:
    """
    Given an affine_manifold, compute the edges on the boundary.

    :param affine_manifold: [in] affine manifold to retrieve halfedge from

    :return face_boundary_edges: edges of the triangles that are boundaries, indexed by face 
    and opposite corner local face vertex index
    :rtype: (list[tuple[int, int]])
    """

    # Build halfedge for the mesh
    halfedge: Halfedge = affine_manifold.halfedge
    he_to_corner: list[tuple[Index, Index]] = halfedge.he_to_corner

    # Get boundary halfedges
    boundary_halfedges: list[Index] = halfedge.build_boundary_halfedge_list()

    # Get boundary face corners opposite halfedge
    face_boundary_edges: list[tuple[int, int]] = [he_to_corner[boundary_halfedge]
                                                  for boundary_halfedge in boundary_halfedges]

    return face_boundary_edges


def compute_face_boundary_edges(F: MatrixNx3i) -> list[tuple[int, int]]:
    """
    Given a mesh, compute the edges on the boundary.

    :param F: [in] mesh faces to construct halfedge from scratch

    :return face_boundary_edges: edges of the triangles that are boundaries, indexed by face 
    and opposite corner local face vertex index
    :rtype: (list[tuple[int, int]])
    """
    assert F.dtype == np.int64

    # Build halfedge for the mesh
    halfedge: Halfedge = Halfedge(F)
    he_to_corner: list[tuple[Index, Index]] = halfedge.he_to_corner

    # Get boundary halfedges
    boundary_halfedges: list[Index] = halfedge.build_boundary_halfedge_list()

    # Get boundary face corners opposite halfedge
    face_boundary_edges: list[tuple[int, int]] = [he_to_corner[boundary_halfedge]
                                                  for boundary_halfedge in boundary_halfedges]

    return face_boundary_edges
