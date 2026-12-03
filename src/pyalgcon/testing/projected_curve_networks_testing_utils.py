from typing import Any

from pyalgcon.core.common import NodeIndex
import pathlib

from pyalgcon.testing.conic_testing_utils import compare_conics, deserialize_conic
from pyalgcon.testing.debug import load_json
from pyalgcon.testing.rational_function_testing_utils import compare_rational_functions, deserialize_rational_function
from pyalgcon.utils.projected_curve_networks_utils import GeometricData, NodeGeometry, SegmentGeometry


#
# Node Geometry -- Deserialization Methods
#
def _deserialize_node_geometry(node_geometry_intermediate: dict[str, int | str]) -> NodeGeometry:
    """
    Helper method.
    Reads in JSON representation of NodeGeometry and deserializes it to
    NodeGeometry object.
    """
    node_type_intermediate: str = node_geometry_intermediate.get("node_type")
    node_type_final: GeometricData
    if node_type_intermediate == "knot":
        node_type_final = GeometricData.KNOT
    elif node_type_intermediate == "marked_knot":
        node_type_final = GeometricData.MARKED_KNOT
    elif node_type_intermediate == "boundary_cusp":
        node_type_final = GeometricData.BOUNDARY_CUSP
    elif node_type_intermediate == "interior_cusp":
        node_type_final = GeometricData.INTERIOR_CUSP
    elif node_type_intermediate == "intersection":
        node_type_final = GeometricData.INTERSECTION
    elif node_type_intermediate == "path_end_node":
        node_type_final = GeometricData.PATH_END_NODE
    elif node_type_intermediate == "path_start_node":
        node_type_final = GeometricData.PATH_START_NODE
    else:
        raise ValueError(
            f"NodeGeometry deserialization error: node type {node_type_intermediate} invalid")

    quantitative_invisibility: int = node_geometry_intermediate.get("quantitative_invisibility")
    qi_set: bool = node_geometry_intermediate.get("qi_set")

    return NodeGeometry(node_type_final,
                        quantitative_invisibility,
                        qi_set)


def _deserialize_list_node_geometry(filepath: pathlib.Path) -> list[NodeGeometry]:
    """
    Helper method.
    Reads in JSON representation of vector NodeGeometry and deserializes it to
    list[NodeGeometry] object.
    """
    # TODO: fix type hint
    list_node_geometry_intermediate: list[dict[str, int]] = load_json(filepath)
    list_node_geometry_final: list[NodeGeometry] = []

    for node_geometry_intermediate in list_node_geometry_intermediate:
        node_geometry_final: NodeGeometry = _deserialize_node_geometry(node_geometry_intermediate)
        list_node_geometry_final.append(node_geometry_final)

    return list_node_geometry_final


#
# Node Geometry -- Comparison Methods
#

def _compare_node_geometry(node_test: NodeGeometry,
                           node_control: NodeGeometry) -> None:
    """
    Helper method.
    Does assertions between two NodeGeometry objects.
    """
    assert f"{node_test}" == f"{node_control}"
    assert (node_test.quantitative_invisibility ==
            node_control.quantitative_invisibility)
    assert (node_test.quantitative_invisibility_is_set() ==
            node_control.quantitative_invisibility_is_set())


def compare_list_node_geometry(filepath: pathlib.Path, nodes_test: list[NodeGeometry]) -> None:
    """
    Primary method.
    """
    nodes_control: list[NodeGeometry] = _deserialize_list_node_geometry(filepath)
    assert len(nodes_control) == len(nodes_test)
    num_nodes: NodeIndex = len(nodes_control)

    for i in range(num_nodes):
        _compare_node_geometry(nodes_control[i], nodes_test[i])

#
# Segment Geometry -- Deserialization Methods
#


def _deserialize_segment_geometry(segment_geometry_intermediate: dict[str, Any]
                                  ) -> SegmentGeometry:
    """
    Helper method.
    Deserializes segment_geometry dict[str, Any] to SegmentGeometry object.
    """
    parameter_curve: dict[str, Any] = segment_geometry_intermediate.get("parameter_curve")
    spatial_curve: dict[str, Any] = segment_geometry_intermediate.get("spatial_curve")
    planar_curve: dict[str, Any] = segment_geometry_intermediate.get("planar_curve")
    segment_labels: dict[str, int] = segment_geometry_intermediate.get(
        "segment_labels")  # already as dict[str, int]

    segment_geometry_final = SegmentGeometry(
        parameter_curve=deserialize_conic(parameter_curve),
        spatial_curve=deserialize_rational_function(spatial_curve),
        planar_curve=deserialize_rational_function(planar_curve),
        segment_labels=segment_labels,  # segment labels are already in the format we need.
    )

    # For case where quantitative invisibility is -1, then simply do not
    # set quantitative invisibility to avoid error.
    # When quantitative invisibility is -1, likely that QI has not been set.
    if segment_geometry_intermediate.get("quantitative_invisibility") != -1:
        segment_geometry_final.quantitative_invisibility = segment_geometry_intermediate.get(
            "quantitative_invisibility")

    return segment_geometry_final


def _deserialize_list_segment_geometry(filepath: pathlib.Path) -> list[SegmentGeometry]:
    """
    Reads in JSON representation of SegmentGeometry and deserializes it to
    SegmentGeometry object.
    """
    # TODO: fix type hint
    list_segment_geometry_intermediate: list[dict[str, int]] = load_json(filepath)
    list_segment_geometry_final: list[SegmentGeometry] = []

    for segment_geometry_intermediate in list_segment_geometry_intermediate:
        segment_geometry_final: SegmentGeometry = _deserialize_segment_geometry(
            segment_geometry_intermediate)
        list_segment_geometry_final.append(segment_geometry_final)

    return list_segment_geometry_final


#
# Segment Geometry -- Comparison Methods
#

def compare_segment_geometry(segment_test: SegmentGeometry,
                             segment_control: SegmentGeometry) -> None:
    """
    Helper method.
    Compares two given SegmetGeometry objects. 
    """

    # HACK: wrapping segment_test and segment_control into list to reuse function
    compare_rational_functions([segment_control.planar_curve], [segment_test.planar_curve])
    compare_rational_functions([segment_control.spatial_curve], [segment_test.spatial_curve])
    compare_conics([segment_control.parameter_curve], [segment_test.parameter_curve])

    # Comparing segment labels.
    assert len(segment_test.segment_labels) == len(segment_control.segment_labels)
    for key in segment_control.segment_labels:
        assert segment_test.segment_labels.get(key) == segment_control.segment_labels.get(key)


def compare_list_segment_geometry(filepath: pathlib.Path,
                                  segments_test: list[SegmentGeometry]) -> None:
    """
    Deserializes list of SegmentGeometry from provided filename and 
    compares two lists of segment geometry.
    """
    segments_control: list[SegmentGeometry] = _deserialize_list_segment_geometry(filepath)
    assert len(segments_control) == len(segments_test)
    num_segments: int = len(segments_control)
    for i in range(num_segments):
        compare_segment_geometry(segments_test[i], segments_control[i])


#
# Segment Labels -- Deserialization Methods
#


def deserialize_segment_labels(filepath: pathlib.Path) -> list[dict[str, int]]:
    """
    Simple deserialization of segment_labels.json.
    Since segment_labels used to be a vector<map<string, int>>
    """
    # TODO: fix type hint
    segment_labels_intermediate: list[dict[str, int]] = load_json(filepath)
    return segment_labels_intermediate


def compare_segment_labels(filepath: pathlib.Path, segment_labels_test: list[dict[str, int]]) -> None:
    """

    """
    segment_labels_control: list[dict[str, int]] = deserialize_segment_labels(filepath)
    assert len(segment_labels_control) == len(segment_labels_test)

    # Compare element by element
    for _, (control, test) in enumerate(zip(segment_labels_control, segment_labels_test)):
        assert control == test
