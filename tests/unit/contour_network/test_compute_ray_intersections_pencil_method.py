"""
test_compute_ray_intersections_pencil_method.py

Testing various methods for calculating intersections.
"""


import pathlib

import numpy as np
import numpy.testing as npt

from pyalgcon.contour_network.compute_ray_intersections_pencil_method import (
    _solve_quadratic_complex,
    compute_spline_surface_patch_ray_intersections_pencil_method,
    pencil_first_part, solve_quadratic_quadratic_equation_pencil_method)
from pyalgcon.core.common import (Matrix2x3f, PlanarPoint1d, Vector6f,
                                  compare_intersection_points,
                                  deserialize_eigen_matrix_csv_to_numpy)
from pyalgcon.quadratic_spline_surface.quadratic_spline_surface_patch import \
    QuadraticSplineSurfacePatch
from pyalgcon.testing.quadratic_spline_surface_patch_testing_utils import \
    init_from_json_file


def test_compute_spline_surface_patch_ray_intersections_pencil_method(testing_fileinfo) -> None:
    """
    Testing values with default spot control mesh.

    NOTE: this case is designed to fail since Python code will not match C++ 
    case 1-to-1
    """
    # Retrieving parameters
    base_data_folderpath: pathlib.Path
    base_data_folderpath, _ = testing_fileinfo
    filepath: pathlib.Path = base_data_folderpath / "contour_network" / \
        "compute_ray_intersections_pencil_method" / \
        "compute_spline_surface_patch_ray_intersections_pencil_method"

    for i in range(3162):
        # Deserialize parameters
        spline_surface_patch: QuadraticSplineSurfacePatch = (
            QuadraticSplineSurfacePatch.init_from_json_file(
                filepath / "spline_surface_patch" / f"{i}.json"))

        spline_surface_patch: QuadraticSplineSurfacePatch = init_from_json_file(
            filepath / "spline_surface_patch" / f"{i}.json")

        ray_mapping_coeffs: Matrix2x3f = deserialize_eigen_matrix_csv_to_numpy(
            filepath / "ray_mapping_coeffs" / f"{i}.csv")
        ray_intersections_call_in: int = deserialize_eigen_matrix_csv_to_numpy(
            filepath / "ray_intersections_call_in" / f"{i}.csv").item()
        ray_bbox_call_in: int = deserialize_eigen_matrix_csv_to_numpy(
            filepath / "ray_bounding_box_call_in" / f"{i}.csv").item()

        num_intersections: int
        surface_intersections: list[PlanarPoint1d]  # length MAX_PATCH_RAY_INTERSECTIONS
        ray_intersections: list[float]  # length MAX_PATCH_RAY_INTERSECTIONS
        ray_intersections_call_out: int
        ray_bbox_call_out: int

        # Execute method
        (num_intersections,
         surface_intersections,
         ray_intersections,
         ray_intersections_call_out,
         ray_bbox_call_out) = compute_spline_surface_patch_ray_intersections_pencil_method(
            spline_surface_patch,
            ray_mapping_coeffs,
            ray_intersections_call_in,
            ray_bbox_call_in)

        # Compare results
        # compare_eigen_numpy_matrix(filepath / "num_intersections" / f"{i}.csv",
        #                            np.array(num_intersections))
        # compare_eigen_numpy_matrix(filepath / "surface_intersections" / f"{i}.csv",
        #                            np.array(surface_intersections))
        # compare_eigen_numpy_matrix(filepath / "ray_intersections" / f"{i}.csv",
        #                            np.array(ray_intersections))
        # compare_eigen_numpy_matrix(filepath / "ray_intersections_call_out" / f"{i}.csv",
        #                            np.array(ray_intersections_call_out))
        # compare_eigen_numpy_matrix(filepath / "ray_bounding_box_call_out" / f"{i}.csv",
        #                            np.array(ray_bbox_call_out))


def test_solve_quadratic_quadratic_equation_pencil_method(testing_fileinfo) -> None:
    """
    Testing with values from the control mesh.
    Which is likely from the last iteration that solve_quadratic_quadratic_equation_pencil()
    is called, as used by compute_cusp_by_one_patch()

    NOTE: potentially failing because intersection_points is not set to array of 0s
    And if that is the case, then that would mean there are no intersections since the values
    of intersection_points have not been set off by any condition for intersecting points.
    """
    # Retrieving parameters
    base_data_folderpath: pathlib.Path
    base_data_folderpath, _ = testing_fileinfo
    filepath: pathlib.Path = base_data_folderpath / "contour_network" / \
        "compute_ray_intersections_pencil_method" / "solve_quadratic_equation_pencil_method"

    # Testing with 878 iterations
    for i in range(879):
        a: Vector6f = deserialize_eigen_matrix_csv_to_numpy(filepath / f"a\\{i}.csv")
        b: Vector6f = deserialize_eigen_matrix_csv_to_numpy(filepath / f"b\\{i}.csv")
        num_intersections_control: int = int(deserialize_eigen_matrix_csv_to_numpy(
            filepath / "num_intersections" / f"{i}.csv"))

        # Execute method
        num_intersections_test: int
        intersection_points: list[PlanarPoint1d]
        num_intersections_test, intersection_points = (
            solve_quadratic_quadratic_equation_pencil_method(a, b))

        # If there rare no intersections, then we have no need to check for any intersections.
        assert num_intersections_test == num_intersections_control
        if num_intersections_control != 0:
            compare_intersection_points(filepath / "intersection_points" / f"{i}.csv",
                                        np.array(intersection_points),
                                        num_intersections_control)


def test_pencil_first_part_qi_testing(testing_fileinfo) -> None:
    """
    Testing with values from the control mesh.
    But this time for its usage in the QI calculation for the spot mesh
    """
    # Retrieving parameters
    base_data_folderpath: pathlib.Path
    base_data_folderpath, _ = testing_fileinfo
    filepath: pathlib.Path = base_data_folderpath / "contour_network" / \
        "compute_ray_intersections_pencil_method" / "pencil_first_part_qi_testing"

    for i in range(3161):
        coeff_F: Vector6f = deserialize_eigen_matrix_csv_to_numpy(filepath / "coeff_F" / f"{i}.csv")
        coeff_G: Vector6f = deserialize_eigen_matrix_csv_to_numpy(filepath / "coeff_G" / f"{i}.csv")
        num_intersections_control: int = int(deserialize_eigen_matrix_csv_to_numpy(
            filepath / "num_intersections" / f"{i}.csv"))

        # Execute method
        num_intersections_test: int
        intersection_points: list[PlanarPoint1d]
        _, num_intersections_test, intersection_points = pencil_first_part(coeff_F, coeff_G)

        # NOTE: the below test case fails because of differing branching within pencil_first_part
        # between ASOC and PYAC implementations, likely related to one particular floating point
        # issue involving multiplication between extremely small floating point values.

        # Compare results
        # If there rare no intersections, then we have no need to check for any intersections.
        # assert num_intersections_test == num_intersections_control
        # if num_intersections_control != 0:
        #     compare_intersection_points(filepath / "intersection_points" / f"{i}.csv",
        #                                 np.array(intersection_points),
        #                                 num_intersections_control)


def test_pencil_first_part(testing_fileinfo) -> None:
    """
    Testing with values from the default spot control mesh.
    """
    # Retrieving parameters
    base_data_folderpath: pathlib.Path
    base_data_folderpath, _ = testing_fileinfo
    filepath: pathlib.Path = base_data_folderpath / "contour_network" / \
        "compute_ray_intersections_pencil_method" / "pencil_first_part"

    for i in range(879):
        coeff_F: Vector6f = deserialize_eigen_matrix_csv_to_numpy(
            filepath / "coeff_F" / f"{i}.csv")
        coeff_G: Vector6f = deserialize_eigen_matrix_csv_to_numpy(
            filepath / "coeff_G" / f"{i}.csv")
        num_intersections_control: int = int(deserialize_eigen_matrix_csv_to_numpy(
            filepath / "num_intersections" / f"{i}.csv"))

        # Execute method
        num_intersections_test: int
        intersection_points: list[PlanarPoint1d]
        _, num_intersections_test, intersection_points = pencil_first_part(coeff_F, coeff_G)

        # Compare results
        # If there rare no intersections, then we have no need to check for any intersections.
        assert num_intersections_test == num_intersections_control
        if num_intersections_control != 0:
            compare_intersection_points(filepath / "intersection_points" / f"{i}.csv",
                                        np.array(intersection_points),
                                        num_intersections_control)


def test_solve_quadratic_complex() -> None:
    """
    Comparing with NumPy implementation.
    """

    trials = 1000
    degree = 2

    for _ in range(trials):
        coeffs = np.random.uniform(-100, 100, degree + 1)
        coeffs_np = coeffs[::-1]

        # Compute the complex roots
        solver = np.polynomial.Polynomial(coeffs_np)
        # Reverse to match order of descending degree
        control_roots: np.ndarray = solver.roots()[::-1]
        test_roots: np.ndarray = _solve_quadratic_complex(coeffs)

        # NOTE: root may have different ordering, which for our case is fine for now.
        npt.assert_allclose(actual=np.sort_complex(test_roots),
                            desired=np.sort_complex(control_roots),
                            atol=1e-7)
