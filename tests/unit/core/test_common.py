"""
Test common methods
"""

import pathlib

import numpy as np
import numpy.linalg as LA
import numpy.testing as npt
import pytest

from pyalgcon.core.affine_manifold import AffineManifold
from pyalgcon.core.common import (ROWS, Matrix3x3f, MatrixNx3f,
                                  SpatialVector1d, Vector2f, Vector3f,
                                  angle_from_length, angle_from_positions,
                                  compute_point_cloud_bounding_box,
                                  convert_nested_vector_to_matrix,
                                  cross_product, float_equal,
                                  index_vector_complement)
from pyalgcon.core.common_c import cross_product as cross_product_c
from pyalgcon.core.halfedge import Halfedge
from pyalgcon.testing.debug import compare_eigen_numpy_matrix

# *******************
# Test Methods
# *******************


@pytest.mark.unit
def test_compute_point_cloud_bounding_box(parsed_control_mesh) -> None:
    """
    Test compute_point_cloud_bounding_box
    """
    # Retrieve parameters
    V: MatrixNx3f
    V, _, _, _ = parsed_control_mesh

    # Execute method
    min_point_test: Vector3f
    max_point_test: Vector3f
    min_point_test, max_point_test = compute_point_cloud_bounding_box(V)

    # Compare results
    # Values from testing with spot_control_mesh-cleaned_conf_simplified_with_uv.obj
    # and printing to terminal to get control points
    min_point_control: Vector3f = np.array([-0.585967, -0.871576, -0.865963])
    max_point_control: Vector3f = np.array([0.509437, 0.866886, 0.810781])
    npt.assert_allclose(min_point_test, min_point_control, atol=1e-7)
    npt.assert_allclose(max_point_test, max_point_control, atol=1e-7)


@pytest.mark.unit
def test_index_vector_complement(testing_fileinfo,
                                 parsed_control_mesh,
                                 initialize_affine_manifold) -> None:
    """
    Tests index_vector_complement() to initialize variable_vertices and variable_edges 
    for generate_optimized_twelve_split_position_data() for the spot_control mesh.
    NOTE: these values should be the same for the fit and full cases hessian cases.
    """
    # Retrieve parameters
    base_data_folderpath: pathlib.Path
    base_data_folderpath, _ = testing_fileinfo
    filepath: pathlib.Path = base_data_folderpath / "quadratic_spline_surface" / \
        "optimize_spline_surface" / "generate_optimized_twelve_split_position_data"
    V: np.ndarray
    V, _, _, _ = parsed_control_mesh
    affine_manifold: AffineManifold = initialize_affine_manifold
    halfedge: Halfedge = affine_manifold.halfedge
    num_vertices: int = V.shape[ROWS]
    num_edges: int = halfedge.num_edges

    # Execute method
    fixed_vertices: list[int] = []
    fixed_edges: list[int] = []
    variable_vertices: list[int] = index_vector_complement(fixed_vertices, num_vertices)
    variable_edges: list[int] = index_vector_complement(fixed_edges, num_edges)

    # Compare results
    compare_eigen_numpy_matrix(filepath / "variable_vertices.csv", np.array(variable_vertices))
    compare_eigen_numpy_matrix(filepath / "variable_edges.csv", np.array(variable_edges))


@pytest.mark.unit
@pytest.mark.oracle("numpy")
def test_cross_product() -> None:
    """
    Testing cross product functionality.
    """
    v: np.ndarray = np.array([1, 2, 3])
    w: np.ndarray = np.array([4, 5, 6])
    assert v.shape == (3, )
    assert w.shape == (3, )

    n_test = cross_product(v, w)
    n_numpy_control = np.cross(v, w, axis=0)

    assert np.array_equal(n_test, n_numpy_control)


@pytest.mark.regression
def test_cross_product_cython() -> None:
    """
    Testing cross product functionality with Cython equivalent.
    """
    num_cases = 10000
    v: Vector3f = np.random.uniform(-100, 100, size=(num_cases, 3))
    w: Vector3f = np.random.uniform(-100, 100, size=(num_cases, 3))

    for i in range(num_cases):
        n_control = cross_product(v[i], w[i])
        n_test = cross_product_c(v[i], w[i])

        assert np.array_equal(n_control, n_test)


@pytest.mark.unit
@pytest.mark.oracle("numpy")
def test_convert_nested_vector_to_matrix() -> None:
    """
    Testing if original C++ code is equivalent to NumPy operation
    """
    boundary_points: list[SpatialVector1d] = [np.array([0, 1, 2], dtype=np.float64),
                                              np.array([3, 4, 5], dtype=np.float64),
                                              np.array([6, 7, 8], dtype=np.float64)]
    matrix_test: Matrix3x3f = convert_nested_vector_to_matrix(boundary_points)
    matrix_control: Matrix3x3f = np.asarray(boundary_points)
    assert matrix_test.shape == (3, 3)
    assert matrix_control.shape == (3, 3)

    np.testing.assert_allclose(matrix_test, matrix_control)


@pytest.mark.unit
@pytest.mark.regression
def test_angle_from_positions() -> None:

    def angle_from_positions_control(angle_corner_position: Vector2f,
                                     second_corner_position: Vector2f,
                                     third_corner_position: Vector2f) -> float:
        assert angle_corner_position.shape == (2, )
        assert second_corner_position.shape == (2, )
        assert third_corner_position.shape == (2, )

        # TODO: double check that the below are going to be floats...
        l0: float = LA.norm(third_corner_position - second_corner_position)
        l1: float = LA.norm(second_corner_position - angle_corner_position)
        l2: float = LA.norm(third_corner_position - angle_corner_position)

        return angle_from_length(l0, l1, l2)

    num_data = 100
    data_1 = np.random.rand(num_data, 2) * 100
    data_2 = np.random.rand(num_data, 2) * 100
    data_3 = np.random.rand(num_data, 2) * 100

    for i in range(num_data):
        control = angle_from_positions_control(data_1[i], data_2[i], data_3[i])
        test = angle_from_positions(data_1[i], data_2[i], data_3[i])

        assert float_equal(control, test)
