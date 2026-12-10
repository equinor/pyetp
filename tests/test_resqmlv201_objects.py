import dataclasses
import datetime

import numpy as np
import pytest
from lxml import etree
from xsdata.exceptions import ConverterError
from xsdata.models.datatype import XmlDateTime

import resqml_objects.v201 as ro
from pyetp._version import version
from rddms_io import RDDMSClient
from rddms_io.data_types import RDDMSModel
from resqml_objects.parsers import parse_resqml_v201_object
from resqml_objects.serializers import (
    RO201Obj,
    RO201SubObj,
    serialize_resqml_v201_object,
)
from resqml_objects.surface_helpers import RegularGridParameters


def compare_serialization_parsing_roundtrip(
    obj: RO201Obj | RO201SubObj,
) -> tuple[RO201Obj | RO201SubObj, bytes]:
    obj_b = serialize_resqml_v201_object(obj)
    ret_obj = parse_resqml_v201_object(obj_b)

    assert obj == ret_obj

    return ret_obj, obj_b


def test_default_citation() -> None:
    cit = ro.Citation(title="foo", originator="pyetp-tester")
    assert cit.format == f"equinor:pyetp:{version}"

    _, _ = compare_serialization_parsing_roundtrip(cit)

    now = datetime.datetime.now(tz=datetime.UTC)
    cit = ro.Citation(title="foo", originator="pyetp-tester", creation=now)

    assert isinstance(cit.creation, XmlDateTime)
    assert cit.creation.to_datetime() == now


def test_default_hdf5_epc_external_part_reference() -> None:
    cit = ro.Citation(title="foo", originator="pyetp-tester")

    epc = ro.EpcExternalPartReference(citation=cit)

    assert epc.schema_version == "2.0"
    assert epc.mime_type == "application/x-hdf5"

    obj_epc = ro.obj_EpcExternalPartReference(citation=cit, uuid=epc.uuid)

    assert dataclasses.asdict(epc) == dataclasses.asdict(obj_epc)

    _ret_epc, _epc_b = compare_serialization_parsing_roundtrip(epc)
    _ret_obj_epc, obj_epc_b = compare_serialization_parsing_roundtrip(obj_epc)

    xml_obj = etree.fromstring(obj_epc_b)
    xsi_type_key = "{http://www.w3.org/2001/XMLSchema-instance}type"

    assert xml_obj.get(xsi_type_key) == "eml:obj_EpcExternalPartReference"

    dor = ro.DataObjectReference.from_object(epc)
    obj_dor = ro.DataObjectReference.from_object(obj_epc)

    assert dor.uuid == epc.uuid == obj_dor.uuid
    assert dor.title == epc.citation.title == obj_dor.title
    assert (
        dor.content_type
        == "application/x-eml+xml;version=2.0;type=EpcExternalPartReference"
    )
    assert (
        obj_dor.content_type
        == "application/x-eml+xml;version=2.0;type=obj_EpcExternalPartReference"
    )

    dataspace_path = "bar/baz"

    assert RDDMSClient.get_data_object_reference_uri(dataspace_path, dor) == (
        f"eml:///dataspace('{dataspace_path}')/eml20.EpcExternalPartReference("
        f"{dor.uuid})"
    )
    assert RDDMSClient.get_data_object_reference_uri(dataspace_path, obj_dor) == (
        f"eml:///dataspace('{dataspace_path}')/eml20.obj_EpcExternalPartReference("
        f"{obj_dor.uuid})"
    )


def test_timestamp() -> None:
    now = datetime.datetime.now(tz=datetime.UTC)
    timestamp = ro.Timestamp(date_time=now)

    assert isinstance(timestamp.date_time, XmlDateTime)
    assert timestamp.date_time.to_datetime() == now
    assert timestamp.year_offset is None

    _, _ = compare_serialization_parsing_roundtrip(timestamp)


def test_datetime() -> None:
    now = datetime.datetime.now(tz=datetime.UTC)
    dt = ro.DateTime(value=now)

    assert isinstance(dt.value, XmlDateTime)
    assert dt.value.to_datetime() == now

    _, _ = compare_serialization_parsing_roundtrip(dt)


def test_local_depth_3d_crs() -> None:
    cit = ro.Citation(title="foo CRS", originator="pyetp-tester")

    crs = ro.obj_LocalDepth3dCrs(
        citation=cit,
        vertical_crs=ro.VerticalCrsEpsgCode(epsg_code=1234),
        projected_crs=ro.ProjectedCrsEpsgCode(epsg_code=23031),
    )

    assert crs.schema_version == "2.0.1"

    ret_crs, _crs_b = compare_serialization_parsing_roundtrip(crs)

    assert crs == ret_crs

    crs2 = ro.LocalDepth3dCrs(
        citation=cit,
        uuid=crs.uuid,
        vertical_crs=crs.vertical_crs,
        projected_crs=crs.projected_crs,
    )

    _, _ = compare_serialization_parsing_roundtrip(crs2)

    assert dataclasses.asdict(crs) == dataclasses.asdict(crs2)


def test_regular_grid_2d_representation() -> None:
    shape = tuple(np.random.randint(10, 123, size=2).tolist())

    x = np.linspace(0, 1, shape[0])
    y = np.linspace(1, 2, shape[1])

    origin = np.array([x[0], y[0]])
    spacing = np.array([x[1] - x[0], y[1] - y[0]])
    unit_vectors = np.eye(2)

    crs = ro.obj_LocalDepth3dCrs(
        citation=ro.Citation(title="Grid CRS", originator="pyetp-tester"),
        vertical_crs=ro.VerticalCrsEpsgCode(epsg_code=1234),
        projected_crs=ro.ProjectedCrsEpsgCode(epsg_code=23031),
    )

    epc = ro.obj_EpcExternalPartReference(
        citation=ro.Citation(title="Grid epc", originator="pyetp-tester"),
    )

    gri = ro.obj_Grid2dRepresentation.from_regular_surface(
        citation=ro.Citation(title="Grid", originator="pyetp-tester"),
        crs=crs,
        epc_external_part_reference=epc,
        shape=shape,
        origin=origin,
        spacing=spacing,
        unit_vec_1=unit_vectors[:, 0],
        unit_vec_2=unit_vectors[:, 1],
    )

    ret_gri, _ = compare_serialization_parsing_roundtrip(gri)
    assert isinstance(ret_gri, ro.obj_Grid2dRepresentation)

    dor = ro.DataObjectReference.from_object(gri)
    assert (
        dor.content_type
        == "application/x-resqml+xml;version=2.0.1;type=obj_Grid2dRepresentation"
    )
    assert dor.uuid == gri.uuid
    assert dor.title == gri.citation.title
    assert (
        RDDMSClient.get_data_object_reference_uri("eml:///", dor)
        == f"eml:///resqml20.obj_Grid2dRepresentation({gri.uuid})"
    )
    assert (
        RDDMSClient.get_data_object_reference_uri(None, dor)
        == f"eml:///resqml20.obj_Grid2dRepresentation({gri.uuid})"
    )
    assert (
        RDDMSClient.get_data_object_reference_uri("", dor)
        == f"eml:///dataspace('')/resqml20.obj_Grid2dRepresentation({gri.uuid})"
    )

    ret_shape = (
        ret_gri.grid2d_patch.slowest_axis_count,
        ret_gri.grid2d_patch.fastest_axis_count,
    )

    assert ret_shape == shape

    assert isinstance(ret_gri.grid2d_patch.geometry.points, ro.Point3dZValueArray)
    sg = ret_gri.grid2d_patch.geometry.points.supporting_geometry
    assert isinstance(sg, ro.Point3dLatticeArray)

    ret_origin = np.array(
        [
            sg.origin.coordinate1,
            sg.origin.coordinate2,
            sg.origin.coordinate3,
        ],
    )

    np.testing.assert_equal(ret_origin[:2], origin)
    np.testing.assert_equal(ret_origin[2], 0.0)

    assert isinstance(sg.offset[0].spacing, ro.DoubleConstantArray)
    assert isinstance(sg.offset[1].spacing, ro.DoubleConstantArray)

    ret_spacing = np.array(
        [
            sg.offset[0].spacing.value,
            sg.offset[1].spacing.value,
        ]
    )

    np.testing.assert_equal(ret_spacing, spacing)

    ret_spacing_count = (
        sg.offset[0].spacing.count,
        sg.offset[1].spacing.count,
    )

    assert tuple(rsc + 1 for rsc in ret_spacing_count) == shape

    assert sg.offset[0].offset.coordinate3 == 0.0
    assert sg.offset[1].offset.coordinate3 == 0.0

    ret_unit_vectors = np.array(
        [
            [sg.offset[0].offset.coordinate1, sg.offset[1].offset.coordinate1],
            [sg.offset[0].offset.coordinate2, sg.offset[1].offset.coordinate2],
        ],
    )

    np.testing.assert_equal(ret_unit_vectors, unit_vectors)

    X, Y = gri.get_xy_grid()

    assert X.shape == shape == Y.shape

    _X, _Y = np.meshgrid(x, y, indexing="ij")
    np.testing.assert_allclose(X, _X)
    np.testing.assert_allclose(Y, _Y)

    _X, _Y = gri.get_xy_grid(crs=crs)

    np.testing.assert_allclose(X, _X)
    np.testing.assert_allclose(Y, _Y)


def test_regular_grid_2d_representation_from_angle() -> None:
    shape = tuple(np.random.randint(10, 123, size=2).tolist())

    x = np.linspace(0, 1, shape[0])
    y = np.linspace(1, 2, shape[1])

    origin = np.array([x[0], y[0]])
    spacing = np.array([x[1] - x[0], y[1] - y[0]])
    angle = np.random.rand() * 2 * np.pi

    crs = ro.obj_LocalDepth3dCrs(
        citation=ro.Citation(title="Grid CRS", originator="pyetp-tester"),
        vertical_crs=ro.VerticalCrsEpsgCode(epsg_code=1234),
        projected_crs=ro.ProjectedCrsEpsgCode(epsg_code=23031),
    )

    epc = ro.obj_EpcExternalPartReference(
        citation=ro.Citation(title="Grid epc", originator="pyetp-tester"),
    )

    citation = ro.Citation(title="Grid", originator="pyetp-tester")

    # Create using from_regular_surface_angle
    gri = ro.obj_Grid2dRepresentation.from_regular_surface_angle(
        citation=citation,
        crs=crs,
        epc_external_part_reference=epc,
        shape=shape,
        origin=origin,
        spacing=spacing,
        angle=angle,
    )

    # Create using from_regular_surface with equivalent unit vectors
    unit_vec_1 = np.array([np.cos(angle), np.sin(angle)])
    unit_vec_2 = np.array([-np.sin(angle), np.cos(angle)])
    gri_ref = ro.obj_Grid2dRepresentation.from_regular_surface(
        citation=citation,
        crs=crs,
        epc_external_part_reference=epc,
        shape=shape,
        origin=origin,
        spacing=spacing,
        unit_vec_1=unit_vec_1,
        unit_vec_2=unit_vec_2,
        uuid=gri.uuid,
        path_in_hdf_file=gri.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file,  # type: ignore[attr-defined]
    )

    # Both should produce identical objects
    assert gri == gri_ref

    ret_gri, _ = compare_serialization_parsing_roundtrip(gri)
    assert isinstance(ret_gri, ro.obj_Grid2dRepresentation)

    ret_shape = (
        ret_gri.grid2d_patch.slowest_axis_count,
        ret_gri.grid2d_patch.fastest_axis_count,
    )
    assert ret_shape == shape

    assert isinstance(ret_gri.grid2d_patch.geometry.points, ro.Point3dZValueArray)
    sg = ret_gri.grid2d_patch.geometry.points.supporting_geometry
    assert isinstance(sg, ro.Point3dLatticeArray)

    # Verify unit vectors match the angle
    np.testing.assert_allclose(
        sg.offset[0].offset.coordinate1, np.cos(angle), atol=1e-10
    )
    np.testing.assert_allclose(
        sg.offset[0].offset.coordinate2, np.sin(angle), atol=1e-10
    )
    np.testing.assert_allclose(
        sg.offset[1].offset.coordinate1, -np.sin(angle), atol=1e-10
    )
    np.testing.assert_allclose(
        sg.offset[1].offset.coordinate2, np.cos(angle), atol=1e-10
    )

    # Test yflip attribute for left-handed supports
    gri_ref_left_handed = ro.obj_Grid2dRepresentation.from_regular_surface(
        citation=citation,
        crs=crs,
        epc_external_part_reference=epc,
        shape=shape,
        origin=origin,
        spacing=spacing,
        unit_vec_1=unit_vec_2,
        unit_vec_2=unit_vec_1,
        uuid=gri.uuid,
        path_in_hdf_file=gri.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file,  # type: ignore[attr-defined]
    )

    assert not gri_ref.get_regular_surface_parameters().yflip
    assert gri_ref_left_handed.get_regular_surface_parameters().yflip


def test_rotated_regular_grid_2d_representation() -> None:
    # Here we compare the results of a rotated surface in three different
    # CRS's:
    #
    #  1. The surface in the global CRS.
    #  2. The surface in a rotated and shifted local CRS.
    #  3. The surface in a surface aligned local CRS.
    #
    # All three cases should return the same surface when constructing the grid
    # in the global CRS.

    shape = tuple(np.random.randint(10, 123, size=2).tolist())

    x = np.linspace(0, 1, shape[0])
    y = np.linspace(0, 2, shape[1])

    origin = 2 * 20 * (np.random.random(2) - 0.5)
    spacing = np.array([x[1] - x[0], y[1] - y[0]])

    grid_angle = 2 * np.pi * (np.random.random() - 0.5)

    grid_unit_vectors = RegularGridParameters.angle_to_unit_vectors(grid_angle)

    crs_angle = 2 * np.pi * (np.random.random() - 0.5)
    crs_offset = 2 * 10 * (np.random.random(2) - 0.5)

    rt_origin = origin - crs_offset
    rt_angle = grid_angle - crs_angle

    rt_grid_unit_vectors = RegularGridParameters.angle_to_unit_vectors(rt_angle)

    # Case 1: An untransformed local CRS on top of the global CRS.
    uu_crs = ro.obj_LocalDepth3dCrs(
        citation=ro.Citation(
            title="Unrotated and untranslated CRS", originator="pyetp-tester"
        ),
        vertical_crs=ro.VerticalUnknownCrs(unknown="MSL"),
        projected_crs=ro.ProjectedCrsEpsgCode(epsg_code=12345),
    )

    # Case 2: An arbitrarily transformed local CRS on top of the global CRS.
    rt_crs = ro.obj_LocalDepth3dCrs(
        citation=ro.Citation(
            title="Rotated and translated CRS", originator="pyetp-tester"
        ),
        vertical_crs=ro.VerticalUnknownCrs(unknown="MSL"),
        projected_crs=ro.ProjectedCrsEpsgCode(epsg_code=12345),
        areal_rotation=ro.PlaneAngleMeasure(
            value=crs_angle,
            uom=ro.PlaneAngleUom.RAD,
        ),
        xoffset=float(crs_offset[0]),
        yoffset=float(crs_offset[1]),
    )

    # Case 3: A surface-aligned local CRS on top of the global CRS.
    aligned_crs = ro.obj_LocalDepth3dCrs(
        citation=ro.Citation(title="Surface-aligned CRS", originator="pyetp-tester"),
        vertical_crs=ro.VerticalUnknownCrs(unknown="MSL"),
        projected_crs=ro.ProjectedCrsEpsgCode(epsg_code=12345),
        areal_rotation=ro.PlaneAngleMeasure(
            value=grid_angle,
            uom=ro.PlaneAngleUom.RAD,
        ),
        xoffset=float(origin[0]),
        yoffset=float(origin[1]),
    )

    # We share the same epc-object across all grids.
    epc = ro.obj_EpcExternalPartReference(
        citation=ro.Citation(title="Grid epc", originator="pyetp-tester"),
    )

    uu_gri = ro.obj_Grid2dRepresentation.from_regular_surface(
        citation=ro.Citation(
            title="Grid in untransformed CRS", originator="pyetp-tester"
        ),
        crs=uu_crs,
        epc_external_part_reference=epc,
        shape=shape,
        origin=origin,
        spacing=spacing,
        unit_vec_1=grid_unit_vectors[:, 0],
        unit_vec_2=grid_unit_vectors[:, 1],
    )

    rt_gri = ro.obj_Grid2dRepresentation.from_regular_surface(
        citation=ro.Citation(
            title="Grid in transformed local CRS", originator="pyetp-tester"
        ),
        crs=rt_crs,
        epc_external_part_reference=epc,
        shape=shape,
        origin=rt_origin,
        spacing=spacing,
        unit_vec_1=rt_grid_unit_vectors[:, 0],
        unit_vec_2=rt_grid_unit_vectors[:, 1],
    )

    aligned_gri = ro.obj_Grid2dRepresentation.from_regular_surface(
        citation=ro.Citation(
            title="Grid in surface-aligned local CRS", originator="pyetp-tester"
        ),
        crs=aligned_crs,
        epc_external_part_reference=epc,
        shape=shape,
        origin=np.zeros_like(origin),
        spacing=spacing,
        unit_vec_1=np.array([1.0, 0.0]),
        unit_vec_2=np.array([0.0, 1.0]),
    )

    dor = ro.DataObjectReference.from_object(epc)

    assert isinstance(uu_gri.grid2d_patch.geometry.points, ro.Point3dZValueArray)
    assert isinstance(rt_gri.grid2d_patch.geometry.points, ro.Point3dZValueArray)
    assert isinstance(aligned_gri.grid2d_patch.geometry.points, ro.Point3dZValueArray)

    assert isinstance(uu_gri.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)
    assert isinstance(rt_gri.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)
    assert isinstance(
        aligned_gri.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array
    )

    assert uu_gri.grid2d_patch.geometry.points.zvalues.values.hdf_proxy == dor
    assert rt_gri.grid2d_patch.geometry.points.zvalues.values.hdf_proxy == dor
    assert aligned_gri.grid2d_patch.geometry.points.zvalues.values.hdf_proxy == dor

    # Check that all grids evaulate to the same global points, irrespective of
    # their local CRS.
    uu_X, uu_Y = uu_gri.get_xy_grid(crs=uu_crs)
    rt_X, rt_Y = rt_gri.get_xy_grid(crs=rt_crs)
    aligned_X, aligned_Y = aligned_gri.get_xy_grid(crs=aligned_crs)

    np.testing.assert_allclose(uu_X, rt_X)
    np.testing.assert_allclose(uu_X, aligned_X)
    np.testing.assert_allclose(uu_Y, rt_Y)
    np.testing.assert_allclose(uu_Y, aligned_Y)

    # Test that the untransformed crs does not alter the grid.
    _uu_X, _uu_Y = uu_gri.get_xy_grid()
    np.testing.assert_equal(uu_X, _uu_X)
    np.testing.assert_equal(uu_Y, _uu_Y)

    # Test that the grids from the transformed local CRS (in the local
    # reference system) have the expected origin and angle on the surface.
    rt_X, rt_Y = rt_gri.get_xy_grid()

    np.testing.assert_equal(np.array([rt_X[0, 0], rt_Y[0, 0]]), rt_origin)

    vec_1 = np.array([rt_X[1, 0] - rt_X[0, 0], rt_Y[1, 0] - rt_Y[0, 0]])
    vec_2 = np.array([rt_X[0, 1] - rt_X[0, 0], rt_Y[0, 1] - rt_Y[0, 0]])

    unit_vectors = np.column_stack([vec_1, vec_2])

    tot_angle = rt_angle

    # Force angle to be in the range [-pi, pi]
    if tot_angle < -np.pi:
        tot_angle += 2 * np.pi
    elif tot_angle > np.pi:
        tot_angle -= 2 * np.pi

    np.testing.assert_allclose(
        RegularGridParameters.unit_vectors_to_angle(unit_vectors), tot_angle
    )

    # Test that the grids in the surface-aligned local CRS correspond to
    # meshgrids from the `x` and `y` edges.
    aligned_X, aligned_Y = aligned_gri.get_xy_grid()

    X, Y = np.meshgrid(x, y, indexing="ij")

    np.testing.assert_allclose(aligned_X, X)
    np.testing.assert_allclose(aligned_Y, Y)


def test_point3d_from_representation_lattice_array() -> None:
    """Test that get_xy_grid and get_regular_surface_parameters work when the
    supporting geometry is a Point3dFromRepresentationLatticeArray, i.e., a
    reference to another Grid2dRepresentation's lattice."""

    shape = tuple(np.random.randint(10, 123, size=2).tolist())

    x = np.linspace(0, 1, shape[0])
    y = np.linspace(1, 2, shape[1])

    origin = np.array([x[0], y[0]])
    spacing = np.array([x[1] - x[0], y[1] - y[0]])
    unit_vectors = np.eye(2)

    crs = ro.obj_LocalDepth3dCrs(
        citation=ro.Citation(title="Test CRS", originator="pyetp-tester"),
        vertical_crs=ro.VerticalCrsEpsgCode(epsg_code=1234),
        projected_crs=ro.ProjectedCrsEpsgCode(epsg_code=23031),
    )

    epc = ro.obj_EpcExternalPartReference(
        citation=ro.Citation(title="Test epc", originator="pyetp-tester"),
    )

    # Create a "supporting" grid with Point3dLatticeArray.
    supporting_gri = ro.obj_Grid2dRepresentation.from_regular_surface(
        citation=ro.Citation(title="Supporting grid", originator="pyetp-tester"),
        crs=crs,
        epc_external_part_reference=epc,
        shape=shape,
        origin=origin,
        spacing=spacing,
        unit_vec_1=unit_vectors[:, 0],
        unit_vec_2=unit_vectors[:, 1],
    )

    # Get expected X, Y from the supporting grid directly.
    expected_X, expected_Y = supporting_gri.get_xy_grid()
    expected_params = supporting_gri.get_regular_surface_parameters()

    # Create a grid that references the supporting grid via
    # Point3dFromRepresentationLatticeArray.
    referencing_gri = ro.obj_Grid2dRepresentation(
        citation=ro.Citation(title="Referencing grid", originator="pyetp-tester"),
        surface_role=ro.SurfaceRole.MAP,
        grid2d_patch=ro.Grid2dPatch(
            patch_index=0,
            slowest_axis_count=shape[0],
            fastest_axis_count=shape[1],
            geometry=ro.PointGeometry(
                local_crs=ro.DataObjectReference.from_object(crs),
                points=ro.Point3dZValueArray(
                    supporting_geometry=ro.Point3dFromRepresentationLatticeArray(
                        node_indices_on_supporting_representation=ro.IntegerLatticeArray(
                            start_value=0,
                            offset=[
                                ro.IntegerConstantArray(value=1, count=shape[0] - 1),
                                ro.IntegerConstantArray(value=1, count=shape[1] - 1),
                            ],
                        ),
                        supporting_representation=ro.DataObjectReference.from_object(
                            supporting_gri
                        ),
                    ),
                    zvalues=ro.DoubleHdf5Array(
                        values=ro.Hdf5Dataset(
                            path_in_hdf_file="/RESQML/test/zvalues",
                            hdf_proxy=ro.DataObjectReference.from_object(epc),
                        ),
                    ),
                ),
            ),
        ),
    )

    # Verify that the supporting geometry is the expected type.
    points = referencing_gri.grid2d_patch.geometry.points
    assert isinstance(points, ro.Point3dZValueArray)
    assert isinstance(
        points.supporting_geometry, ro.Point3dFromRepresentationLatticeArray
    )

    # Without populate_data_references, get_xy_grid should raise ValueError
    # because the supporting_representation is still a DataObjectReference.
    with pytest.raises(ValueError, match="populate_data_references"):
        referencing_gri.get_xy_grid()

    with pytest.raises(ValueError, match="populate_data_references"):
        referencing_gri.get_regular_surface_parameters()

    # After populate_data_references, get_xy_grid should work without
    # any extra parameters because the DataObjectReference has been
    # replaced with the actual object.
    model = RDDMSModel(
        obj=referencing_gri,
        arrays={},
        linked_models=[RDDMSModel(obj=supporting_gri, arrays={}, linked_models=[])],
    )
    populated_obj = model.populate_data_references()
    assert isinstance(populated_obj, ro.obj_Grid2dRepresentation)

    X, Y = populated_obj.get_xy_grid()
    params = populated_obj.get_regular_surface_parameters()

    np.testing.assert_allclose(X, expected_X)
    np.testing.assert_allclose(Y, expected_Y)

    assert params.shape == expected_params.shape
    np.testing.assert_allclose(params.origin, expected_params.origin)
    np.testing.assert_allclose(params.spacing, expected_params.spacing)
    np.testing.assert_allclose(params.angle, expected_params.angle)


def test_is_supported_regular_surface() -> None:
    """`is_supported_regular_surface` should distinguish between:
    - A regular Z-value surface (supported).
    - A scaffold surface with no Z-values (not supported).
    - A surface with an unresolved Point3dFromRepresentationLatticeArray
      reference (not supported until populate_data_references is called).
    """
    shape = tuple(np.random.randint(10, 123, size=2).tolist())

    x = np.linspace(0, 1, shape[0])
    y = np.linspace(1, 2, shape[1])

    origin = np.array([x[0], y[0]])
    spacing = np.array([x[1] - x[0], y[1] - y[0]])
    unit_vectors = np.eye(2)

    crs = ro.obj_LocalDepth3dCrs(
        citation=ro.Citation(title="Test CRS", originator="pyetp-tester"),
        vertical_crs=ro.VerticalUnknownCrs(unknown="MSL"),
        projected_crs=ro.ProjectedCrsEpsgCode(epsg_code=23031),
    )
    epc = ro.obj_EpcExternalPartReference(
        citation=ro.Citation(title="Test EPC", originator="pyetp-tester"),
    )

    # Case 1: regular surface with Z-values — supported.
    regular_gri = ro.obj_Grid2dRepresentation.from_regular_surface(
        citation=ro.Citation(title="Regular surface", originator="pyetp-tester"),
        crs=crs,
        epc_external_part_reference=epc,
        shape=shape,
        origin=origin,
        spacing=spacing,
        unit_vec_1=unit_vectors[:, 0],
        unit_vec_2=unit_vectors[:, 1],
    )
    assert regular_gri.is_supported_regular_surface() is True

    # Case 2: scaffold — geometry.points is a bare Point3dLatticeArray, no zvalues.
    regular_points = regular_gri.grid2d_patch.geometry.points
    assert isinstance(regular_points, ro.Point3dZValueArray)
    scaffold_gri = ro.obj_Grid2dRepresentation(
        citation=ro.Citation(title="Scaffold", originator="pyetp-tester"),
        surface_role=ro.SurfaceRole.MAP,
        grid2d_patch=ro.Grid2dPatch(
            patch_index=0,
            slowest_axis_count=shape[0],
            fastest_axis_count=shape[1],
            geometry=ro.PointGeometry(
                local_crs=ro.DataObjectReference.from_object(crs),
                points=regular_points.supporting_geometry,
            ),
        ),
    )
    assert scaffold_gri.is_supported_regular_surface() is False

    # Case 3: unresolved Point3dFromRepresentationLatticeArray reference —
    # has zvalues but the supporting_representation is still a
    # DataObjectReference, so get_regular_surface_parameters would raise.
    referencing_gri = ro.obj_Grid2dRepresentation(
        citation=ro.Citation(title="Referencing", originator="pyetp-tester"),
        surface_role=ro.SurfaceRole.MAP,
        grid2d_patch=ro.Grid2dPatch(
            patch_index=0,
            slowest_axis_count=shape[0],
            fastest_axis_count=shape[1],
            geometry=ro.PointGeometry(
                local_crs=ro.DataObjectReference.from_object(crs),
                points=ro.Point3dZValueArray(
                    supporting_geometry=ro.Point3dFromRepresentationLatticeArray(
                        node_indices_on_supporting_representation=ro.IntegerLatticeArray(
                            start_value=0,
                            offset=[
                                ro.IntegerConstantArray(value=1, count=shape[0] - 1),
                                ro.IntegerConstantArray(value=1, count=shape[1] - 1),
                            ],
                        ),
                        supporting_representation=ro.DataObjectReference.from_object(
                            scaffold_gri
                        ),
                    ),
                    zvalues=ro.DoubleHdf5Array(
                        values=ro.Hdf5Dataset(
                            path_in_hdf_file="/RESQML/test/zvalues",
                            hdf_proxy=ro.DataObjectReference.from_object(epc),
                        ),
                    ),
                ),
            ),
        ),
    )
    assert referencing_gri.is_supported_regular_surface() is False

    # After populate_data_references, the reference is resolved → supported.
    model = RDDMSModel(
        obj=referencing_gri,
        arrays={},
        linked_models=[RDDMSModel(obj=scaffold_gri, arrays={}, linked_models=[])],
    )
    populated = model.populate_data_references()
    assert isinstance(populated, ro.obj_Grid2dRepresentation)
    assert populated.is_supported_regular_surface() is True


def test_polyline_set_representation() -> None:
    n_polylines = int(np.random.randint(2, 6))
    node_counts_in = [int(np.random.randint(2, 8)) for _ in range(n_polylines)]
    # Guarantee at least one differing length so node_count_per_polyline
    # becomes an IntegerHdf5Array (not an IntegerConstantArray). Without this
    # the test fails ~25% of the time when random gives uniform lengths.
    if all(n == node_counts_in[0] for n in node_counts_in):
        node_counts_in[0] = (
            node_counts_in[0] + 1 if node_counts_in[0] < 7 else node_counts_in[0] - 1
        )
    polylines = [
        np.random.rand(n, 3).astype(np.float64) * 1000.0 for n in node_counts_in
    ]
    closed_in = [bool(np.random.randint(0, 2)) for _ in range(n_polylines)]
    # Same trick — guarantee a differing flag so closed becomes a
    # BooleanHdf5Array (not a BooleanConstantArray).
    if all(c == closed_in[0] for c in closed_in):
        closed_in[0] = not closed_in[0]

    crs = ro.obj_LocalDepth3dCrs(
        citation=ro.Citation(title="Polyline CRS", originator="pyetp-tester"),
        vertical_crs=ro.VerticalCrsEpsgCode(epsg_code=5715),
        projected_crs=ro.ProjectedCrsEpsgCode(epsg_code=23031),
    )

    epc = ro.obj_EpcExternalPartReference(
        citation=ro.Citation(title="Polyline epc", originator="pyetp-tester"),
    )

    pls, data_arrays = ro.obj_PolylineSetRepresentation.from_polylines(
        citation=ro.Citation(title="Polyline-set", originator="pyetp-tester"),
        crs=crs,
        epc_external_part_reference=epc,
        polylines=polylines,
        closed=closed_in,
        line_role=ro.LineRole.INTERPRETATION_LINE,
    )

    ret_pls, _ = compare_serialization_parsing_roundtrip(pls)
    assert isinstance(ret_pls, ro.obj_PolylineSetRepresentation)

    dor = ro.DataObjectReference.from_object(pls)
    assert (
        dor.content_type
        == "application/x-resqml+xml;version=2.0.1;type=obj_PolylineSetRepresentation"
    )
    assert dor.uuid == pls.uuid
    assert dor.title == pls.citation.title
    assert (
        dor.get_etp_data_object_uri("")
        == f"eml:///resqml20.obj_PolylineSetRepresentation({pls.uuid})"
    )

    assert ret_pls.line_role == ro.LineRole.INTERPRETATION_LINE
    assert len(ret_pls.line_patch) == 1
    patch = ret_pls.line_patch[0]
    assert patch.patch_index == 0
    assert isinstance(patch.node_count_per_polyline, ro.IntegerHdf5Array)
    assert isinstance(patch.closed_polylines, ro.BooleanHdf5Array)
    assert isinstance(patch.geometry.points, ro.Point3dHdf5Array)

    points, node_counts, closed_out = patch.decode(data_arrays)
    np.testing.assert_allclose(points, np.concatenate(polylines, axis=0))
    assert node_counts.tolist() == node_counts_in
    assert closed_out.tolist() == closed_in


_MALFORMED_CITATION_XML = (
    b'<?xml version="1.0" encoding="UTF-8"?>'
    b"<eml:Citation"
    b' xmlns:eml="http://www.energistics.org/energyml/data/commonv2"'
    b' xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"'
    b' xsi:type="eml:Citation">'
    b'<eml:Title xsi:type="xsd:string">fault</eml:Title>'
    b'<eml:Originator xsi:type="xsd:string">test producer</eml:Originator>'
    b'<eml:Format xsi:type="xsd:string">RESQML v2.0</eml:Format>'
    b"</eml:Citation>"
)


def test_parser_auto_patches_missing_xsd_namespace_by_default() -> None:
    """The parser should tolerate malformed RESQML that uses `xsd:` without
    declaring `xmlns:xsd` — by injecting the declaration on the way in.
    """
    parsed = parse_resqml_v201_object(_MALFORMED_CITATION_XML)
    assert isinstance(parsed, ro.Citation)
    assert parsed.title == "fault"
    assert parsed.originator == "test producer"


def test_parser_can_be_made_strict_via_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setting `PYETP_PATCH_MISSING_XSD_NAMESPACE=0` (or any falsy value)
    disables the auto-patch — the strict xsdata behaviour returns and the
    same malformed payload raises ConverterError.
    """

    monkeypatch.setenv("PYETP_PATCH_MISSING_XSD_NAMESPACE", "0")
    with pytest.raises(ConverterError, match="Unknown namespace prefix"):
        parse_resqml_v201_object(_MALFORMED_CITATION_XML)
