import pathlib

import numpy as np

from pyalgcon.core.common import Matrix6x3f, Matrix6x3r, Vector3f
from pyalgcon.core.convex_polygon import ConvexPolygon
from pyalgcon.quadratic_spline_surface.quadratic_spline_surface_patch import \
    QuadraticSplineSurfacePatch
from pyalgcon.testing.debug import load_json


def init_from_json_file(filename: pathlib.Path) -> QuadraticSplineSurfacePatch:
    """
    Initializes QuadraticSplineSurfacePatch object from JSON file.
    Used for testing retrieving files from algebraic_contours/test/

    :param filename: name of file to deserialize from
    """
    spline_surface_patch_json: dict = load_json(filename)

    # FIXME: check if ok
    surface_mapping_coeffs: Matrix6x3f = np.array(
        spline_surface_patch_json.get("surface_mapping_coeffs"))

    domain_json: dict = spline_surface_patch_json.get("domain")

    # TODO: might have to flip ordering of vertices matrix
    domain: ConvexPolygon = ConvexPolygon(
        np.array(domain_json.get("boundary_segment_coeffs")).squeeze(),
        np.array(domain_json.get("vertices")).squeeze())
    normal_mapping_coeffs: Matrix6x3f = np.array(
        spline_surface_patch_json.get("normal_mapping_coeffs"))
    normalized_surface_mapping_coeffs: Matrix6x3f = np.array(
        spline_surface_patch_json.get("normalized_surface_mapping_coeffs"))
    bezier_points: Matrix6x3r = np.array(spline_surface_patch_json.get("bezier_points"))
    min_point: Vector3f = np.array(spline_surface_patch_json.get("min_point"))
    max_point: Vector3f = np.array(spline_surface_patch_json.get("max_point"))
    cone_index: int = spline_surface_patch_json.get("cone_index")

    return QuadraticSplineSurfacePatch(surface_mapping_coeffs,
                                       domain,
                                       normal_mapping_coeffs,
                                       normalized_surface_mapping_coeffs,
                                       bezier_points,
                                       min_point,
                                       max_point,
                                       cone_index)
