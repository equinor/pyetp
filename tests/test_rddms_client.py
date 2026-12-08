import asyncio
import collections
import collections.abc
import math
import pathlib

import numpy as np
import numpy.typing as npt
import pytest

import resqml_objects.v201 as ro
from energistics.array_mapping import TransportArrayTypeMapping
from energistics.etp.v12.datatypes import ArrayOfInt, ArrayOfString
from energistics.uris import DataspaceURI
from pyetp.client import ETPError
from pyetp.errors import ETPTransactionFailure
from rddms_io.client import RDDMSClient, rddms_connect
from resqml_objects.epc_readers import (
    get_arrays_and_paths_in_hdf_file,
    get_resqml_v201_objects,
)
from resqml_objects.surface_helpers import RegularGridParameters
from tests.conftest import etp_server_url, skip_decorator


def get_random_surface() -> tuple[
    ro.obj_LocalDepth3dCrs,
    ro.obj_EpcExternalPartReference,
    ro.obj_Grid2dRepresentation,
    npt.NDArray[np.float64],
]:
    shape = tuple(np.random.randint(10, 123, size=2).tolist())

    x = np.linspace(
        -20 * (np.random.random() + 0.1), 20 * (np.random.random() + 0.1), shape[0]
    )
    y = np.linspace(
        -20 * (np.random.random() + 0.1), 20 * (np.random.random() + 0.1), shape[1]
    )
    Z = np.exp(
        -(np.linspace(-1, 1, shape[0])[:, None] ** 2)
        - np.linspace(-1, 1, shape[1]) ** 2
    )

    origin = np.array([x[0], y[0]])
    spacing = np.array([x[1] - x[0], y[1] - y[0]])

    grid_angle = 2 * np.pi * (np.random.random() - 0.5)
    grid_unit_vectors = RegularGridParameters.angle_to_unit_vectors(grid_angle)

    crs_angle = 2 * np.pi * (np.random.random() - 0.5)
    crs_offset = 2 * 10 * (np.random.random(2) - 0.5)

    crs = ro.obj_LocalDepth3dCrs(
        citation=ro.Citation(
            title="Random crs",
            originator="rddms-io-tester",
        ),
        vertical_crs=ro.VerticalUnknownCrs(unknown="MSL"),
        projected_crs=ro.ProjectedCrsEpsgCode(epsg_code=23031),
        areal_rotation=ro.PlaneAngleMeasure(
            value=crs_angle,
            uom=ro.PlaneAngleUom.RAD,
        ),
        xoffset=float(crs_offset[0]),
        yoffset=float(crs_offset[1]),
    )

    epc = ro.obj_EpcExternalPartReference(
        citation=ro.Citation(title="Random epc", originator="rddms-io-tester"),
    )

    gri = ro.obj_Grid2dRepresentation.from_regular_surface(
        citation=ro.Citation(title="Random grid", originator="rddms-io-tester"),
        crs=crs,
        epc_external_part_reference=epc,
        shape=shape,
        origin=origin,
        spacing=spacing,
        unit_vec_1=grid_unit_vectors[:, 0],
        unit_vec_2=grid_unit_vectors[:, 1],
    )

    return crs, epc, gri, Z


def get_random_regular_surface_arrays(
    crs_angle: float | np.float64 | None = None,
    crs_offset: npt.NDArray[np.float64] | None = None,
) -> tuple[RegularGridParameters[np.float64], npt.NDArray[np.float64]]:
    shape = tuple(np.random.randint(10, 123, size=2).tolist())

    x = np.linspace(
        -20 * (np.random.random() + 0.1), 20 * (np.random.random() + 0.1), shape[0]
    )
    y = np.linspace(
        -20 * (np.random.random() + 0.1), 20 * (np.random.random() + 0.1), shape[1]
    )
    Z = np.exp(
        -(np.linspace(-1, 1, shape[0])[:, None] ** 2)
        - np.linspace(-1, 1, shape[1]) ** 2
    )

    origin = np.array([x[0], y[0]])
    spacing = np.array([x[1] - x[0], y[1] - y[0]])

    grid_angle = 2 * np.pi * (np.random.random() - 0.5)
    grid_unit_vectors = RegularGridParameters.angle_to_unit_vectors(grid_angle)

    crs_angle = crs_angle or (2 * np.pi * (np.random.random() - 0.5))

    if crs_offset is None:
        crs_offset = 2 * 10 * (np.random.random(2) - 0.5)

    return RegularGridParameters(
        shape=shape,
        origin=origin,
        spacing=spacing,
        unit_vectors=grid_unit_vectors,
        crs_offset=crs_offset,
        crs_angle=crs_angle,
    ), Z


def get_random_surfaces_shared_crs() -> tuple[
    ro.obj_LocalDepth3dCrs,
    ro.obj_EpcExternalPartReference,
    ro.obj_Grid2dRepresentation,
    ro.obj_Grid2dRepresentation,
    collections.abc.Mapping[str, npt.NDArray[np.float64]],
]:

    reg_1, z_1 = get_random_regular_surface_arrays()
    reg_2, z_2 = get_random_regular_surface_arrays(
        crs_angle=reg_1.crs_angle, crs_offset=reg_1.crs_offset
    )
    assert reg_1.crs_angle == reg_2.crs_angle
    np.testing.assert_equal(reg_1.crs_offset, reg_2.crs_offset)

    crs = ro.obj_LocalDepth3dCrs(
        citation=ro.Citation(
            title="Random crs",
            originator="rddms-io-tester",
        ),
        vertical_crs=ro.VerticalUnknownCrs(unknown="MSL"),
        projected_crs=ro.ProjectedCrsEpsgCode(epsg_code=23031),
        areal_rotation=ro.PlaneAngleMeasure(
            value=reg_1.crs_angle,
            uom=ro.PlaneAngleUom.RAD,
        ),
        xoffset=float(reg_1.crs_offset[0]),
        yoffset=float(reg_1.crs_offset[1]),
    )

    epc = ro.obj_EpcExternalPartReference(
        citation=ro.Citation(title="Random epc", originator="rddms-io-tester"),
    )

    gri_1 = ro.obj_Grid2dRepresentation.from_regular_surface(
        citation=ro.Citation(title="Random grid 1", originator="rddms-io-tester"),
        crs=crs,
        epc_external_part_reference=epc,
        shape=reg_1.shape,
        origin=reg_1.origin,
        spacing=reg_1.spacing,
        unit_vec_1=reg_1.unit_vectors[:, 0],
        unit_vec_2=reg_1.unit_vectors[:, 1],
    )

    gri_2 = ro.obj_Grid2dRepresentation.from_regular_surface(
        citation=ro.Citation(title="Random grid 2", originator="rddms-io-tester"),
        crs=crs,
        epc_external_part_reference=epc,
        shape=reg_2.shape,
        origin=reg_2.origin,
        spacing=reg_2.spacing,
        unit_vec_1=reg_2.unit_vectors[:, 0],
        unit_vec_2=reg_2.unit_vectors[:, 1],
    )

    assert isinstance(gri_1.grid2d_patch.geometry.points, ro.Point3dZValueArray)
    assert isinstance(gri_1.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)
    assert isinstance(gri_2.grid2d_patch.geometry.points, ro.Point3dZValueArray)
    assert isinstance(gri_2.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)

    data_arrays = {
        gri_1.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file: z_1,
        gri_2.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file: z_2,
    }

    return crs, epc, gri_1, gri_2, data_arrays


@skip_decorator
@pytest.mark.asyncio
async def test_rddms_connect() -> None:
    async with rddms_connect(uri=etp_server_url) as rddms_client:
        pass

    counter = 0
    async for rddms_client in rddms_connect(uri=etp_server_url):
        if counter == 10:
            break

        counter += 1

    rddms_client = await rddms_connect(uri=etp_server_url)
    await rddms_client.close()


@skip_decorator
@pytest.mark.asyncio
async def test_create_and_delete_dataspaces() -> None:
    async with rddms_connect(uri=etp_server_url) as rddms_client:
        ds_1 = "rddms-io/test-1"

        await rddms_client.create_dataspace(ds_1, ignore_if_exists=True)
        await rddms_client.create_dataspace(ds_1, ignore_if_exists=True)

        with pytest.raises(ETPError):
            await rddms_client.create_dataspace(ds_1)

        with pytest.raises(ETPError):
            await rddms_client.create_dataspace(ds_1, ignore_if_exists=False)

        ds_2 = "rddms-io/test-2"
        await rddms_client.create_dataspace(
            ds_2,
            legal_tags=["foo"],
            other_relevant_data_countries=["bar"],
            owners=["baz"],
            viewers=["bor"],
            ignore_if_exists=True,
        )

        dataspaces = await rddms_client.list_dataspaces()

        assert ds_1 in [d.path for d in dataspaces]
        assert ds_2 in [d.path for d in dataspaces]

        with pytest.raises(ETPError):
            # Attempt to update ACLs. This currently does not (and might never)
            # work.
            await rddms_client.create_dataspace(
                ds_2,
                legal_tags=["foo", "foo2"],
                other_relevant_data_countries=["bar"],
                owners=["baz"],
                viewers=["bor"],
                ignore_if_exists=False,
            )

        await rddms_client.delete_dataspace(ds_1)
        await rddms_client.delete_dataspace(ds_2)


@skip_decorator
@pytest.mark.asyncio
async def test_dataspace_custom_data() -> None:
    async with rddms_connect(uri=etp_server_url) as rddms_client:
        ds_path = "rddms-io/test-dataspace-custom-data"
        legal_tags = ["foo"]
        other_relevant_data_countries = ["bar"]
        custom_data: dict[str, list[str] | bytes | float | npt.NDArray[np.int32]] = {
            "owners": ["baz"],
            "viewers": ["bor"],
            "legaltags": ["foobar"],
            "someOtherData": ["hello", "there"],
            "someBytes": b"foobytes",
            "nan": math.nan,
            "negativeInf": -math.inf,
            "someNumbers": np.arange(10).astype(np.int32),
        }

        await rddms_client.create_dataspace(
            ds_path,
            legal_tags=legal_tags,
            other_relevant_data_countries=other_relevant_data_countries,
            custom_data=custom_data,
            ignore_if_exists=True,
        )

        dataspaces = await rddms_client.list_dataspaces()
        dataspace = next(filter(lambda d: d.path == ds_path, dataspaces))

        assert isinstance(dataspace.custom_data["legaltags"].item, ArrayOfString)
        assert dataspace.custom_data["legaltags"].item.values.tolist() == legal_tags
        assert isinstance(
            dataspace.custom_data["otherRelevantDataCountries"].item, ArrayOfString
        )
        assert (
            dataspace.custom_data["otherRelevantDataCountries"].item.values.tolist()
            == other_relevant_data_countries
        )
        assert isinstance(dataspace.custom_data["owners"].item, ArrayOfString)
        assert (
            dataspace.custom_data["owners"].item.values.tolist()
            == custom_data["owners"]
        )
        assert isinstance(dataspace.custom_data["viewers"].item, ArrayOfString)
        assert (
            dataspace.custom_data["viewers"].item.values.tolist()
            == custom_data["viewers"]
        )
        assert isinstance(dataspace.custom_data["someOtherData"].item, ArrayOfString)
        assert (
            dataspace.custom_data["someOtherData"].item.values.tolist()
            == custom_data["someOtherData"]
        )
        assert isinstance(dataspace.custom_data["someBytes"].item, bytes)
        assert dataspace.custom_data["someBytes"].item == custom_data["someBytes"]
        assert isinstance(dataspace.custom_data["nan"].item, float)
        assert math.isnan(dataspace.custom_data["nan"].item)
        assert isinstance(dataspace.custom_data["negativeInf"].item, float)
        assert math.isinf(dataspace.custom_data["negativeInf"].item)
        assert isinstance(dataspace.custom_data["someNumbers"].item, ArrayOfInt)
        np.testing.assert_equal(
            dataspace.custom_data["someNumbers"].item.values, custom_data["someNumbers"]
        )

        await rddms_client.delete_dataspace(ds_path)


@skip_decorator
@pytest.mark.asyncio
async def test_upload_and_download_model() -> None:
    crs, epc, gri, Z = get_random_surface()

    dataspace_path = "rddms-io/test-upload-and-download-model"
    dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_path))

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        await rddms_client.create_dataspace(dataspace_path, ignore_if_exists=True)

        assert isinstance(gri.grid2d_patch.geometry.points, ro.Point3dZValueArray)
        assert isinstance(gri.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)
        crs_uri, epc_uri, gri_uri = await rddms_client.upload_model(
            dataspace_uri=dataspace_uri,
            ml_objects=[crs, epc, gri],
            data_arrays={
                gri.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file: Z,
            },
        )

        assert type(crs).__name__ in crs_uri
        assert type(epc).__name__ in epc_uri
        assert type(gri).__name__ in gri_uri

        assert crs_uri == rddms_client.get_etp_data_object_uri(
            dataspace_uri, crs, crs.uuid
        )
        assert epc_uri == rddms_client.get_etp_data_object_uri(
            dataspace_path, epc, epc.uuid
        )
        assert gri_uri == RDDMSClient.get_etp_data_object_uri(
            dataspace_path, gri, gri.uuid
        )

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        ret_models = await rddms_client.download_models(
            ml_uris=[crs_uri, epc_uri, gri_uri],
            download_arrays=True,
        )

    ret_crs = ret_models[0].obj
    ret_epc = ret_models[1].obj
    ret_gri = ret_models[2].obj
    assert isinstance(ret_gri, ro.obj_Grid2dRepresentation)

    assert ret_crs == crs
    assert ret_epc == epc
    assert ret_gri == gri
    assert not ret_models[0].arrays
    assert not ret_models[0].linked_models
    assert not ret_models[1].arrays
    assert not ret_models[1].linked_models
    assert not ret_models[2].linked_models

    ret_Z = ret_models[2].arrays

    assert isinstance(ret_gri.grid2d_patch.geometry.points, ro.Point3dZValueArray)
    assert isinstance(ret_gri.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)
    np.testing.assert_equal(
        ret_Z[ret_gri.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file], Z
    )

    # Test downloading linked objects.
    async with rddms_connect(uri=etp_server_url) as rddms_client:
        ret_models = await rddms_client.download_models(
            ml_uris=[gri_uri],
            download_arrays=True,
            download_linked_objects=True,
        )

    assert len(ret_models) == 1

    ret_model = ret_models[0]

    assert len(ret_model.linked_models) == 1
    assert len(ret_model.arrays) == 1

    ret_gri = ret_model.obj
    ret_crs = ret_model.linked_models[0].obj
    assert isinstance(ret_gri, ro.obj_Grid2dRepresentation)

    assert ret_crs == crs
    assert ret_gri == gri

    ret_Z = ret_model.arrays
    assert isinstance(ret_gri.grid2d_patch.geometry.points, ro.Point3dZValueArray)
    assert isinstance(ret_gri.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)
    np.testing.assert_equal(
        ret_Z[ret_gri.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file], Z
    )

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        # List all objects under the dataspace. The server adds two extra
        # objects to the three that we upload, and we need to include these if
        # we wish to delete all the objects under the dataspace.
        resources = await rddms_client.list_objects_under_dataspace(dataspace_uri)
        uris = [r.uri for r in resources]

        assert crs_uri in uris
        assert epc_uri in uris
        assert gri_uri in uris

        # Delete all objects under the dataspace.
        await rddms_client.delete_model(uris)

        # Verify that the dataspace is now empty.
        resources = await rddms_client.list_objects_under_dataspace(dataspace_uri)
        assert len(resources) == 0

        # Delete the dataspace.
        await rddms_client.delete_dataspace(dataspace_uri)


@skip_decorator
@pytest.mark.asyncio
async def test_list_linked_objects() -> None:
    crs, epc, gri, Z = get_random_surface()

    dataspace_path = "rddms-io/test-list-linked-objects"
    dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_path))

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        await rddms_client.create_dataspace(dataspace_path, ignore_if_exists=True)

        assert isinstance(gri.grid2d_patch.geometry.points, ro.Point3dZValueArray)
        assert isinstance(gri.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)
        crs_uri, epc_uri, gri_uri = await rddms_client.upload_model(
            dataspace_uri=dataspace_uri,
            ml_objects=[crs, epc, gri],
            data_arrays={
                gri.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file: Z,
            },
        )

        gri_lo = await rddms_client.list_linked_objects(
            start_uri=gri_uri,
        )

        assert gri_uri == gri_lo.start_uri

        assert gri_lo.self_resource is not None
        assert gri_uri == gri_lo.self_resource.uri
        assert crs_uri in [r.uri for r in gri_lo.target_resources]
        assert gri_uri in [e.source_uri for e in gri_lo.target_edges]
        assert crs_uri in [e.target_uri for e in gri_lo.target_edges]

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        # List all objects under the dataspace. The server adds two extra
        # objects to the three that we upload, and we need to include these if
        # we wish to delete all the objects under the dataspace.
        resources = await rddms_client.list_objects_under_dataspace(dataspace_uri)
        uris = [r.uri for r in resources]

        assert crs_uri in uris
        assert epc_uri in uris
        assert gri_uri in uris

        # Delete all objects under the dataspace.
        await rddms_client.delete_model(uris)

        # Verify that the dataspace is now empty.
        resources = await rddms_client.list_objects_under_dataspace(dataspace_uri)
        assert len(resources) == 0

        # Delete the dataspace.
        await rddms_client.delete_dataspace(dataspace_uri)


@skip_decorator
@pytest.mark.asyncio
async def test_list_linked_objects_self_populated_when_type_filter_excludes_self() -> (
    None
):
    """`list_linked_objects` must always populate `self_resource`, even when the
    `data_object_types` filter excludes the start object's own type.

    The start object is fetched with a dedicated, unfiltered `SELF`-scoped
    query, so a filter that only matches the linked objects (here the CRS) does
    not drop self. This also used to crash with `RuntimeError: coroutine raised
    StopIteration` before the start object was fetched separately.
    """
    crs, epc, gri, Z = get_random_surface()

    dataspace_path = "rddms-io/test-list-linked-objects-type-filter"
    dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_path))

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        await rddms_client.create_dataspace(dataspace_path, ignore_if_exists=True)

        assert isinstance(gri.grid2d_patch.geometry.points, ro.Point3dZValueArray)
        assert isinstance(gri.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)
        crs_uri, _, gri_uri = await rddms_client.upload_model(
            dataspace_uri=dataspace_uri,
            ml_objects=[crs, epc, gri],
            data_arrays={
                gri.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file: Z,
            },
        )

        gri_lo = await rddms_client.list_linked_objects(
            start_uri=gri_uri,
            data_object_types=[ro.obj_LocalDepth3dCrs],
        )

        # Self is fetched separately, so it is populated despite the filter
        # excluding the grid's own type.
        assert gri_lo.self_resource is not None
        assert gri_lo.self_resource.uri == gri_uri
        # The linked CRS still comes through as a target.
        assert crs_uri in [r.uri for r in gri_lo.target_resources]

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        resources = await rddms_client.list_objects_under_dataspace(dataspace_uri)
        await rddms_client.delete_model([r.uri for r in resources])
        await rddms_client.delete_dataspace(dataspace_uri)


@skip_decorator
@pytest.mark.asyncio
async def test_list_linked_objects_type_filter_including_self() -> None:
    crs, epc, gri, Z = get_random_surface()

    dataspace_path = "rddms-io/test-list-linked-objects-type-filter-including-self"
    dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_path))

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        await rddms_client.create_dataspace(dataspace_path, ignore_if_exists=True)

        assert isinstance(gri.grid2d_patch.geometry.points, ro.Point3dZValueArray)
        assert isinstance(gri.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)
        crs_uri, _, gri_uri = await rddms_client.upload_model(
            dataspace_uri=dataspace_uri,
            ml_objects=[crs, epc, gri],
            data_arrays={
                gri.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file: Z,
            },
        )

        gri_lo = await rddms_client.list_linked_objects(
            start_uri=gri_uri,
            data_object_types=[ro.obj_Grid2dRepresentation, ro.obj_Activity],
        )

        # Grid type is in the filter, so self_resource is populated.
        assert gri_lo.self_resource is not None
        assert gri_lo.self_resource.uri == gri_uri
        # The Activity is a source of the grid, so it comes through as a source.
        assert any("obj_Activity" in r.uri for r in gri_lo.source_resources)
        # The CRS is a different type, so it's excluded from the results.
        assert crs_uri not in [r.uri for r in gri_lo.target_resources]

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        resources = await rddms_client.list_objects_under_dataspace(dataspace_uri)
        await rddms_client.delete_model([r.uri for r in resources])
        await rddms_client.delete_dataspace(dataspace_uri)


@skip_decorator
@pytest.mark.asyncio
async def test_list_array_metadata() -> None:
    crs, epc, gri_1, Z = get_random_surface()

    shape = (
        gri_1.grid2d_patch.slowest_axis_count,
        gri_1.grid2d_patch.fastest_axis_count,
    )

    assert isinstance(gri_1.grid2d_patch.geometry.points, ro.Point3dZValueArray)
    assert isinstance(gri_1.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)

    sg = gri_1.grid2d_patch.geometry.points.supporting_geometry

    assert isinstance(sg, ro.Point3dLatticeArray)
    assert isinstance(sg.offset[0].spacing, ro.DoubleConstantArray)
    assert isinstance(sg.offset[1].spacing, ro.DoubleConstantArray)

    origin = np.array([sg.origin.coordinate1, sg.origin.coordinate2])
    spacing = np.array([sg.offset[0].spacing.value, sg.offset[1].spacing.value])
    unit_vec_1 = np.array(
        [sg.offset[0].offset.coordinate1, sg.offset[0].offset.coordinate2]
    )
    unit_vec_2 = np.array(
        [sg.offset[1].offset.coordinate1, sg.offset[1].offset.coordinate2]
    )

    gri_2 = ro.obj_Grid2dRepresentation.from_regular_surface(
        citation=ro.Citation(title="Random grid 2", originator="rddms-io-tester"),
        crs=crs,
        epc_external_part_reference=epc,
        shape=shape,
        origin=origin,
        spacing=spacing,
        unit_vec_1=unit_vec_1,
        unit_vec_2=unit_vec_2,
    )

    dataspace_path = "rddms-io/test-list-array-metadata"
    dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_path))

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        await rddms_client.create_dataspace(dataspace_path, ignore_if_exists=True)

        assert isinstance(gri_1.grid2d_patch.geometry.points, ro.Point3dZValueArray)
        assert isinstance(
            gri_1.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array
        )
        assert isinstance(gri_2.grid2d_patch.geometry.points, ro.Point3dZValueArray)
        assert isinstance(
            gri_2.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array
        )
        crs_uri, epc_uri, gri_1_uri, gri_2_uri = await rddms_client.upload_model(
            dataspace_uri=dataspace_uri,
            ml_objects=[crs, epc, gri_1, gri_2],
            data_arrays={
                gri_1.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file: Z,
                gri_2.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file: Z,
            },
        )

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        ret_crs, ret_epc, _ret_gri_1, _ret_gri_2 = await rddms_client.download_models(
            ml_uris=[crs_uri, epc_uri, gri_1_uri, gri_2_uri],
            download_arrays=False,
        )

        assert (
            len(
                await rddms_client.list_object_array_metadata(
                    dataspace_uri=dataspace_uri,
                    ml_objects=[ret_crs.obj, ret_epc.obj],
                )
            )
            == 0
        )
        metadata = await rddms_client.list_array_metadata(
            ml_uris=[gri_1_uri, gri_2_uri]
        )
        ometadata = await rddms_client.list_object_array_metadata(
            dataspace_uri=dataspace_uri,
            ml_objects=[gri_1, gri_2],
        )
        assert metadata == ometadata
        assert gri_1_uri in metadata
        assert gri_2_uri in metadata

        m_1 = metadata[gri_1_uri]
        m_2 = metadata[gri_2_uri]

        pir_1 = gri_1.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file
        pir_2 = gri_2.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file

        assert len(m_1) == len(m_2) == 1
        assert pir_1 in m_1
        assert pir_2 in m_2
        assert tuple(m_1[pir_1].dimensions) == Z.shape
        assert tuple(m_2[pir_2].dimensions) == Z.shape

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        # List all objects under the dataspace. The server adds two extra
        # objects to the three that we upload, and we need to include these if
        # we wish to delete all the objects under the dataspace.
        resources = await rddms_client.list_objects_under_dataspace(dataspace_uri)
        uris = [r.uri for r in resources]

        assert crs_uri in uris
        assert epc_uri in uris
        assert gri_1_uri in uris
        assert gri_2_uri in uris

        # Delete all objects under the dataspace.
        await rddms_client.delete_model(uris)

        # Verify that the dataspace is now empty.
        resources = await rddms_client.list_objects_under_dataspace(dataspace_uri)
        assert len(resources) == 0

        # Delete the dataspace.
        await rddms_client.delete_dataspace(dataspace_uri)


@skip_decorator
@pytest.mark.asyncio
async def test_partial_deletion() -> None:
    crs, epc, gri_1, Z = get_random_surface()

    shape = (
        gri_1.grid2d_patch.slowest_axis_count,
        gri_1.grid2d_patch.fastest_axis_count,
    )

    assert isinstance(gri_1.grid2d_patch.geometry.points, ro.Point3dZValueArray)
    assert isinstance(gri_1.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)

    sg = gri_1.grid2d_patch.geometry.points.supporting_geometry

    assert isinstance(sg, ro.Point3dLatticeArray)
    assert isinstance(sg.offset[0].spacing, ro.DoubleConstantArray)
    assert isinstance(sg.offset[1].spacing, ro.DoubleConstantArray)

    origin = np.array([sg.origin.coordinate1, sg.origin.coordinate2])
    spacing = np.array([sg.offset[0].spacing.value, sg.offset[1].spacing.value])
    unit_vec_1 = np.array(
        [sg.offset[0].offset.coordinate1, sg.offset[0].offset.coordinate2]
    )
    unit_vec_2 = np.array(
        [sg.offset[1].offset.coordinate1, sg.offset[1].offset.coordinate2]
    )

    gri_2 = ro.obj_Grid2dRepresentation.from_regular_surface(
        citation=ro.Citation(title="Random grid 2", originator="rddms-io-tester"),
        crs=crs,
        epc_external_part_reference=epc,
        shape=shape,
        origin=origin,
        spacing=spacing,
        unit_vec_1=unit_vec_1,
        unit_vec_2=unit_vec_2,
    )
    gri_1_pir = gri_1.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file

    assert isinstance(gri_2.grid2d_patch.geometry.points, ro.Point3dZValueArray)
    assert isinstance(gri_2.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)
    gri_2_pir = gri_2.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file

    dataspace_path = "rddms-io/test-partial-deletion"
    dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_path))

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        await rddms_client.create_dataspace(dataspace_path, ignore_if_exists=True)

        crs_uri, epc_uri, gri_1_uri, gri_2_uri = await rddms_client.upload_model(
            dataspace_uri=dataspace_uri,
            ml_objects=[crs, epc, gri_1, gri_2],
            data_arrays={
                gri_1_pir: Z,
                gri_2_pir: Z,
            },
        )

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        # Confirm that we are unable to delete the local coordinate system (it
        # is referenced by the two grids). Note that we run this test in a
        # separate client as the failed deletion will break the rest of the
        # session.
        with pytest.raises(ETPTransactionFailure):
            await rddms_client.delete_model(
                ml_uris=[crs_uri],
            )

        # NOTE: The failed deletion above leaves a dangling transaction. Thus
        # we need to drop the connection and start a new session to attempt a
        # new deletion.

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        # We start by deleting the `obj_EpcExternalPartReference`-object. This
        # is not referenced by anything as seen by the open-etp-server (it is
        # referenced from the `Hdf5Dataset`-object, but not linked as a target
        # on server).
        await rddms_client.delete_model(
            ml_uris=[epc_uri],
        )

        # Verify that the object has been deleted.
        with pytest.raises(ETPError):
            try:
                await rddms_client.download_models(
                    ml_uris=[epc_uri],
                    download_arrays=False,
                )
            except ETPError as e:
                # An ETP Error code of 11 corresponds to `ENOT_FOUND`.
                assert e.code == 11
                # Re-raise to trigger the test.
                raise

        # Check that we can still download the array (both directly and via the
        # `download_models`-method), even if the `obj_EpcExternalPartReference`
        # is gone.
        gri_1_array = await rddms_client.download_array(
            epc_uri=epc_uri,
            path_in_resource=gri_1_pir,
        )
        np.testing.assert_equal(gri_1_array, Z)
        ret_models = await rddms_client.download_models(
            ml_uris=[gri_1_uri],
            download_arrays=True,
        )

        assert len(ret_models) == 1
        ret_model = ret_models[0]
        ret_arrays = ret_model.arrays

        np.testing.assert_equal(
            Z,
            ret_arrays[gri_1_pir],
        )

        # Find linked objects to the first grid.
        gri_1_lo = await rddms_client.list_linked_objects(
            start_uri=gri_1_uri,
        )

        # Sort out source uris for the first grid.
        source_uris = [r.uri for r in gri_1_lo.source_resources]
        assert len(source_uris) == 1

        # Delete the first grid and the sources pointing to the grid.
        await rddms_client.delete_model(
            ml_uris=[gri_1_lo.start_uri, *source_uris],
        )
        resources = await rddms_client.list_objects_under_dataspace(dataspace_path)

        resource_uris = [r.uri for r in resources]

        # Verify that all source objects (including the grid) has been deleted.
        assert all(su not in resource_uris for su in source_uris)

        gri_2_lo = await rddms_client.list_linked_objects(
            start_uri=gri_2_uri,
        )

        # Verify that there are no sources left.
        assert len(gri_2_lo.source_resources) == 0

        # Delete the second grid.
        await rddms_client.delete_model(
            ml_uris=[gri_2_uri],
        )

        resources = await rddms_client.list_objects_under_dataspace(dataspace_path)

        # Verify that the second grid is no longer stored.
        assert gri_2_uri not in [r.uri for r in resources]

        # Confirm that the array no longer exists on the server.
        with pytest.raises(ETPError):
            try:
                await rddms_client.download_array(
                    epc_uri=epc_uri,
                    path_in_resource=gri_2_pir,
                )
            except ETPError as e:
                # Corresponds to ETP Error code ENOT_FOUND.
                assert e.code == 11
                raise

        crs_lo = await rddms_client.list_linked_objects(
            start_uri=crs_uri,
        )

        # Confirm that the crs no longer has any sources attached to it.
        assert len(crs_lo.source_resources) == 0

        # Delete the crs.
        await rddms_client.delete_model(
            ml_uris=[crs_uri],
        )

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        # Clean-up code. Remove all objects, arrays and the dataspace.
        resources = await rddms_client.list_objects_under_dataspace(dataspace_uri)
        await rddms_client.delete_model([r.uri for r in resources])
        # Only the `obj_ActivityTemplate`-object is left.
        assert len(resources) == 1

        # Delete the dataspace.
        await rddms_client.delete_dataspace(dataspace_uri)


@skip_decorator
@pytest.mark.asyncio
async def test_debouncing() -> None:
    dataspace_path = "rddms-io/test-debouncing"
    dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_path))

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        await rddms_client.create_dataspace(dataspace_path, ignore_if_exists=True)

    async def task(debounce: bool | float, sleep_time: float) -> None:
        async with rddms_connect(uri=etp_server_url) as rddms_client:
            transaction_uuid = await rddms_client.start_transaction(
                dataspace_uri=dataspace_uri,
                read_only=False,
                debounce=debounce,
            )
            await asyncio.sleep(sleep_time)
            await rddms_client.commit_transaction(transaction_uuid=transaction_uuid)

    # Test a transaction failure when two tasks tries to start a transaction
    # for writing on the same dataspace, and then going to sleep.
    task_1 = asyncio.create_task(task(debounce=False, sleep_time=1))
    task_2 = asyncio.create_task(task(debounce=False, sleep_time=1))

    with pytest.raises(ETPError):
        try:
            # The gather-call will incur an error from one of the tasks, but it
            # will not cancel the remaining task.
            await asyncio.gather(task_1, task_2)
        except ETPError as e:
            # Check that either `task_1` or `task_2` has completed (but not
            # both!).
            assert task_1.done() != task_2.done()

            # Cancel both tasks, one of them should have generated the
            # `ETPError`, and the other is still sleeping and needs to be
            # stopped so that it frees up the dataspace for new transactions.
            task_1.cancel()
            task_2.cancel()
            # Check that we get a `EMAX_TRANSACTIONS_EXCEEDED` error code.
            assert e.code == 15
            raise

    # Test a transaction failure when the debouncing time is too short.
    task_1 = asyncio.create_task(task(debounce=1.0, sleep_time=10))
    task_2 = asyncio.create_task(task(debounce=1.0, sleep_time=10))

    # This raises an `ETPTransactionFailure` instead of an `ETPError`.
    with pytest.raises(ETPTransactionFailure):
        await asyncio.gather(task_1, task_2)

    # Check that either `task_1` or `task_2` has completed (but not both!).
    assert task_1.done() != task_2.done()

    # Cancel the tasks to free up the dataspace.
    task_1.cancel()
    task_2.cancel()

    # Test working debouncing.
    task_1 = asyncio.create_task(task(debounce=True, sleep_time=1.0))
    task_2 = asyncio.create_task(task(debounce=True, sleep_time=1.0))

    await asyncio.gather(task_1, task_2)

    # Check that both tasks completed successfully.
    assert task_1.done() and task_2.done()

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        # Clean-up code. Remove all objects, arrays and the dataspace.
        resources = await rddms_client.list_objects_under_dataspace(dataspace_uri)
        await rddms_client.delete_model([r.uri for r in resources])

        # Delete the dataspace.
        await rddms_client.delete_dataspace(dataspace_uri)


@skip_decorator
@pytest.mark.asyncio
async def test_debouncing_on_upload() -> None:
    crs_1, epc_1, gri_1, Z_1 = get_random_surface()
    crs_2, epc_2, gri_2, Z_2 = get_random_surface()
    crs_3, epc_3, gri_3, Z_3 = get_random_surface()

    dataspace_path = "rddms-io/test-debouncing-on-upload"
    dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_path))

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        await rddms_client.create_dataspace(dataspace_path, ignore_if_exists=True)

    async def task(
        crs: ro.obj_LocalDepth3dCrs,
        epc: ro.obj_EpcExternalPartReference,
        gri: ro.obj_Grid2dRepresentation,
        Z: npt.NDArray[np.float64],
    ) -> None:
        assert isinstance(gri.grid2d_patch.geometry.points, ro.Point3dZValueArray)
        assert isinstance(gri.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)

        data_arrays = {
            gri.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file: Z,
        }
        async with rddms_connect(uri=etp_server_url) as rddms_client:
            await rddms_client.upload_model(
                dataspace_uri=dataspace_uri,
                ml_objects=[crs, epc, gri],
                data_arrays=data_arrays,
                debounce=True,
            )

    task_1 = asyncio.create_task(task(crs=crs_1, epc=epc_1, gri=gri_1, Z=Z_1))
    task_2 = asyncio.create_task(task(crs=crs_2, epc=epc_2, gri=gri_2, Z=Z_2))
    task_3 = asyncio.create_task(task(crs=crs_3, epc=epc_3, gri=gri_3, Z=Z_3))

    await asyncio.gather(task_1, task_2, task_3)

    assert task_1.done() and task_2.done() and task_3.done()

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        # Clean-up code. Remove all objects, arrays and the dataspace.
        resources = await rddms_client.list_objects_under_dataspace(dataspace_uri)
        uris = [r.uri for r in resources]

        # Check that all objects were successfully uploaded.
        assert (
            rddms_client.get_etp_data_object_uri(dataspace_uri, crs_1, crs_1.uuid)
            in uris
        )
        assert (
            rddms_client.get_etp_data_object_uri(dataspace_uri, crs_2, crs_2.uuid)
            in uris
        )
        assert (
            rddms_client.get_etp_data_object_uri(dataspace_uri, crs_3, crs_3.uuid)
            in uris
        )

        assert (
            rddms_client.get_etp_data_object_uri(dataspace_uri, epc_1, epc_1.uuid)
            in uris
        )
        assert (
            rddms_client.get_etp_data_object_uri(dataspace_uri, epc_2, epc_2.uuid)
            in uris
        )
        assert (
            rddms_client.get_etp_data_object_uri(dataspace_uri, epc_3, epc_3.uuid)
            in uris
        )

        assert (
            rddms_client.get_etp_data_object_uri(dataspace_uri, gri_1, gri_1.uuid)
            in uris
        )
        assert (
            rddms_client.get_etp_data_object_uri(dataspace_uri, gri_2, gri_2.uuid)
            in uris
        )
        assert (
            rddms_client.get_etp_data_object_uri(dataspace_uri, gri_3, gri_3.uuid)
            in uris
        )

        await rddms_client.delete_model(uris)

        # Delete the dataspace.
        await rddms_client.delete_dataspace(dataspace_uri)


@skip_decorator
@pytest.mark.parametrize(
    "input_mesh_file",
    [
        pathlib.Path("data") / "model_hexa_0.epc",
        pathlib.Path("data") / "model_hexa_ts_0_new.epc",
    ],
)
@pytest.mark.asyncio
async def test_epc_file_roundtrip(input_mesh_file: pathlib.Path) -> None:
    epc_file_objects = get_resqml_v201_objects(input_mesh_file)
    ml_objects: list[ro.AbstractCitedDataObject] = []

    for eo in epc_file_objects:
        assert isinstance(eo, ro.AbstractCitedDataObject)
        ml_objects.append(eo)

    input_hdf_file = input_mesh_file.with_suffix(".h5")
    data_arrays = get_arrays_and_paths_in_hdf_file(input_hdf_file)

    dataspace_path = "rddms-io/test-epc-file-roundtrip"
    dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_path))

    # Cast array data types to valid transport array types. This is needed as
    # the open-etp-server does not currently support the use of the logical
    # array types.
    original_dtypes = {}
    casted_data_arrays = {}
    for k, v in data_arrays.items():
        original_dtypes[k] = v.dtype
        casted_data_arrays[k] = v.astype(
            TransportArrayTypeMapping.get_valid_dtype_cast(v)
        )

    # We set an upper limit on the `max_message_size` and turn off compression
    # to trigger chunking.
    async with rddms_connect(
        uri=etp_server_url, max_message_size=5000, use_compression=False
    ) as rddms_client:
        await rddms_client.create_dataspace(dataspace_path, ignore_if_exists=True)

        ml_uris = await rddms_client.upload_model(
            dataspace_uri=dataspace_uri,
            ml_objects=ml_objects,
            data_arrays=casted_data_arrays,
        )

    # We set an upper limit on the `max_message_size` and turn off compression
    # to trigger chunking.
    # Currently the server does not seem to handle returning messages of the
    # same size that we are able to use when uploading. Hence, the
    # `max_message_size` in this connection is higher than in the uploading
    # part above.
    async with rddms_connect(
        uri=etp_server_url,
        max_message_size=10000,
        use_compression=False,
    ) as rddms_client:
        ret_models = await rddms_client.download_models(
            ml_uris=ml_uris,
            download_arrays=True,
            download_linked_objects=False,
        )

    ret_ml_objects = [rm.obj for rm in ret_models]
    ret_data_arrays = collections.ChainMap(*[rm.arrays for rm in ret_models])

    assert ml_objects == ret_ml_objects
    assert sorted(ret_data_arrays) == sorted(casted_data_arrays)

    casted_ret_data_arrays = {
        k: v.astype(original_dtypes[k]) for k, v in ret_data_arrays.items()
    }

    for k, crda in casted_ret_data_arrays.items():
        np.testing.assert_equal(crda, casted_data_arrays[k])

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        # Clean-up code. Remove all objects, arrays and the dataspace.
        await rddms_client.delete_dataspace_content(dataspace_uri)

        # Verify that all objects have been deleted
        resources = await rddms_client.list_objects_under_dataspace(dataspace_uri)
        assert len(resources) == 0

        # Delete the dataspace.
        await rddms_client.delete_dataspace(dataspace_uri)


@skip_decorator
@pytest.mark.asyncio
async def test_delete_model_from_node() -> None:
    dataspace_path = "test/delete-model-from-node"

    crs, epc, gri, array = get_random_surface()

    assert isinstance(gri.grid2d_patch.geometry.points, ro.Point3dZValueArray)
    assert isinstance(gri.grid2d_patch.geometry.points.zvalues, ro.DoubleHdf5Array)

    path_in_resource = gri.grid2d_patch.geometry.points.zvalues.values.path_in_hdf_file
    data_arrays = {path_in_resource: array}

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        await rddms_client.create_dataspace(dataspace_path, ignore_if_exists=True)

        crs_uri, epc_uri, gri_uri = await rddms_client.upload_model(
            dataspace_uri=dataspace_path,
            ml_objects=[crs, epc, gri],
            data_arrays=data_arrays,
        )

    assert type(gri).__name__ in gri_uri
    assert type(crs).__name__ in crs_uri
    assert type(epc).__name__ in epc_uri

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        deleted_uris = await rddms_client.delete_model_from_node(
            start_uri=crs_uri,
        )
        assert gri_uri in deleted_uris
        assert crs_uri in deleted_uris

        remaining_resources = await rddms_client.list_objects_under_dataspace(
            dataspace_uri=dataspace_path
        )
        remaining_uris = [rr.uri for rr in remaining_resources]

        assert all(du not in remaining_uris for du in deleted_uris)

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        await rddms_client.delete_dataspace(dataspace_uri=dataspace_path)


@skip_decorator
@pytest.mark.asyncio
async def test_delete_model_from_node_shared_crs() -> None:
    dataspace_path = "test/delete-model-from-node-shared-crs"

    crs, epc, gri_1, gri_2, data_arrays = get_random_surfaces_shared_crs()

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        await rddms_client.create_dataspace(dataspace_path, ignore_if_exists=True)

        crs_uri, epc_uri, gri_1_uri, gri_2_uri = await rddms_client.upload_model(
            dataspace_uri=dataspace_path,
            ml_objects=[crs, epc, gri_1, gri_2],
            data_arrays=data_arrays,
        )

    assert type(gri_1).__name__ in gri_1_uri
    assert type(gri_2).__name__ in gri_2_uri
    assert type(crs).__name__ in crs_uri
    assert type(epc).__name__ in epc_uri

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        with pytest.raises(ETPTransactionFailure):
            # Verify that deleting both targets and sources will fail (the crs
            # is the target of another grid and can not be deleted).
            deleted_uris = await rddms_client.delete_model_from_node(
                start_uri=gri_1_uri,
            )

        # We have to close the connection for the server to drop the failed
        # transaction.

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        deleted_uris = await rddms_client.delete_model_from_node(
            start_uri=gri_1_uri,
            only_self_and_sources=True,
        )

        assert gri_1_uri in deleted_uris
        assert crs_uri not in deleted_uris
        assert gri_2_uri not in deleted_uris

        remaining_resources = await rddms_client.list_objects_under_dataspace(
            dataspace_uri=dataspace_path
        )
        remaining_uris = [rr.uri for rr in remaining_resources]

        assert all(du not in remaining_uris for du in deleted_uris)

        # As `gri_1` has been deleted we can now delete both `gri_2` and `crs`.
        deleted_uris = await rddms_client.delete_model_from_node(
            start_uri=gri_2_uri,
        )

        assert crs_uri in deleted_uris
        assert gri_2_uri in deleted_uris

        remaining_resources = await rddms_client.list_objects_under_dataspace(
            dataspace_uri=dataspace_path
        )
        remaining_uris = [rr.uri for rr in remaining_resources]

        assert crs_uri not in remaining_uris
        assert gri_1_uri not in remaining_uris
        assert gri_2_uri not in remaining_uris

    async with rddms_connect(uri=etp_server_url) as rddms_client:
        await rddms_client.delete_dataspace(dataspace_uri=dataspace_path)
