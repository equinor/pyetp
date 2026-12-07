import asyncio
import concurrent.futures
import datetime
import typing
import uuid
from collections.abc import Coroutine, Mapping, Sequence

import numpy.typing as npt
from pydantic import SecretStr

import resqml_objects.v201 as ro
from energistics.etp.v12.datatypes.data_array_types import (
    DataArrayMetadata,
)
from energistics.etp.v12.datatypes.data_value import DataValue, ItemFromPythonType
from energistics.etp.v12.datatypes.object import (
    Dataspace,
    Resource,
)
from energistics.types import ETPNumpyArrayType
from energistics.uris import DataObjectURI, DataspaceURI
from rddms_io.client import RDDMSClient, rddms_connect
from rddms_io.data_types import LinkedObjects, RDDMSModel

T = typing.TypeVar("T")


def run_coroutine_sync(coro: Coroutine[typing.Any, typing.Any, T]) -> T:
    # Start a new thread.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        # Submit the coroutine to run via `asyncio.run` in the new thread.
        future: concurrent.futures.Future[T] = executor.submit(asyncio.run, coro)
        # Wait for the thread to finish, and return the results.
        return future.result()


class RDDMSClientSync:
    """
    Synchronized version of the [`RDDMSClient`][rddms_io.client.RDDMSClient].
    The purpose of this client is to serve the same high-level endpoints
    towards the RDDMS server as `RDDMSClient`, but without the need to use
    `async` and `await`. Only the methods (and parameters) that can be wrapped
    in a single call are included in `RDDMSClientSync`. The client works by
    passing in the same parameters as
    [`rddms_connect`][rddms_io.client.rddms_connect] to the constructor, and
    then calling the methods without using `await`. The parameters to
    `RDDMSClientSync` are the same as to `rddms_connect`.

    Parameters
    ----------
    uri
        The uri to the RDDMS server. This should be the uri to a websockets
        endpoint to an ETP server.
    data_partition_id
        The data partition id used when connecting to the OSDU open-etp-server
        in multi-partition mode. Default is `""`.
    authorization
        Bearer token used for authenticating to the RDDMS server. This token
        should be on the form `"Bearer 1234..."`. Default is `""`.
    etp_timeout
        The timeout in seconds for when to stop waiting for a message from the
        server. Setting it to `None` will persist the connection indefinetly.
        Default is `None`.
    max_message_size
        The maximum number of bytes for a single websockets message. Default is
        `2**20` corresponding to `1` MiB.
    use_compression
        Flag to toggle if compression of the messages should be applied. So far
        the client (and the server) only supports compression with gzip.
        Default is `True` and compression is applied.



    Notes
    -----
    The `authorization`-token (if using, e.g.,
    [`msal`](https://learn.microsoft.com/en-us/entra/msal/python)` will have an
    expiration time. If this expiration time is met, the client needs to be
    updated with a fresh token.

    Whenever you call one of the methods of this client, it will set up a new
    ETP session, call the relevant method from the asynchronous client, and
    then tear down the connection. If you find yourself repeatedly calling
    multiple methods in a succesive fashion, consider switching to the
    asynchronous client as this will be much faster.

    See Also
    --------
    [`RDDMSClient`][rddms_io.client.RDDMSClient]:
        The asynchronous driver class which `RDDMSClientSync` wraps.

    [`rddms_connect`][rddms_io.client.rddms_connect]:
        The connection class to set up the asynchronous `RDDMSClient`.
    """

    def __init__(
        self,
        uri: str,
        data_partition_id: str = "",
        authorization: str | SecretStr = "",
        etp_timeout: float | None = None,
        max_message_size: int = 2**20,
        use_compression: bool = True,
    ) -> None:
        if not isinstance(authorization, SecretStr):
            authorization = SecretStr(authorization)

        class ConnectionArguments(typing.TypedDict):
            uri: str
            data_partition_id: str
            authorization: SecretStr
            etp_timeout: float | None
            max_message_size: int
            use_compression: bool

        self.connection_args = ConnectionArguments(
            uri=uri,
            data_partition_id=data_partition_id,
            authorization=authorization,
            etp_timeout=etp_timeout,
            max_message_size=max_message_size,
            use_compression=use_compression,
        )

    def create_dataspace(
        self,
        dataspace_uri: str | DataspaceURI,
        legal_tags: list[str] | None = None,
        other_relevant_data_countries: list[str] | None = None,
        owners: list[str] | None = None,
        viewers: list[str] | None = None,
        ignore_if_exists: bool = False,
        custom_data: Mapping[str, DataValue | ItemFromPythonType] | None = None,
    ) -> None:
        """
        Method creating a new dataspace on the ETP server. This function is
        limited to creating a single dataspace with optional access-control
        list (ACL) information.

        Parameters
        ----------
        dataspace_uri
            The ETP dataspace uri, or path, to create. If it is a dataspace
            path (on the form `'foo/bar'`) it will be converted to the
            dataspace uri `"eml:///dataspace('foo/bar')"`.
        legal_tags
            List of legal tag strings for the ACL. The default is `None`
            resulting in an empty list.
        other_relevant_data_countries
            List of data countries for the ACL. The default is `None` resulting
            in an empty list.
        owners
            List of owners ACL. The default is `None` resulting in an empty
            list.
        viewers
            List of viewers ACL. The default is `None` resulting in an empty
            list.
        ignore_if_exists
            When `True` the method silently ignores any `ETPError` with error
            code `5` (`EINVALID_ARGUMENT`). This error occurs if the dataspace
            already exists on the server. Otherwise, all errors are raised.
            Default is `False`.
        custom_data
            A key-value mapping for custom data that can be put on the ETP
            dataspace. If an ACL (`"legaltags"`,
            `"otherRelevantDataCountries"`, `"owners"` or `"viewers"`) occurs
            in both `custom_data` and as one of the keyword arguments, the
            keyword argument one is used. Default is `None`.

        See Also
        --------
        [`RDDMSClient.create_dataspace`][rddms_io.client.RDDMSClient.create_dataspace]:
            The asynchronous counterpart.
        """

        async def create_dataspace() -> None:
            async with rddms_connect(**self.connection_args) as rddms_client:
                return await rddms_client.create_dataspace(
                    dataspace_uri=dataspace_uri,
                    legal_tags=legal_tags,
                    other_relevant_data_countries=other_relevant_data_countries,
                    owners=owners,
                    viewers=viewers,
                    ignore_if_exists=ignore_if_exists,
                    custom_data=custom_data,
                )

        return run_coroutine_sync(create_dataspace())

    def delete_dataspace(self, dataspace_uri: DataspaceURI | str) -> None:
        """
        Method deleting a dataspace.

        Parameters
        ----------
        dataspace_uri
            The ETP dataspace uri, or path, for the dataspace to delete. If it
            is a dataspace path (on the form `'foo/bar'`) it will be converted
            to the dataspace uri `"eml:///dataspace('foo/bar')"`.

        See Also
        --------
        [`RDDMSClient.delete_dataspace`][rddms_io.client.RDDMSClient.delete_dataspace]:
            The asynchronous version of this method.
        """

        async def delete_dataspace() -> None:
            async with rddms_connect(**self.connection_args) as rddms_client:
                return await rddms_client.delete_dataspace(dataspace_uri=dataspace_uri)

        return run_coroutine_sync(delete_dataspace())

    def list_dataspaces(
        self, store_last_write_filter: datetime.datetime | int | None = None
    ) -> list[Dataspace]:
        """
        Method used to list all dataspaces on the ETP-server.

        Parameters
        ----------
        store_last_write_filter
            A parameter that can be used to limit the results to only include
            dataspaces that were written to after the time specified in the
            filter. The default is `None`, meaning all dataspaces will be
            included.

        Returns
        -------
        list[Dataspace]
            A list of ETP `Dataspace`-data objects. See section 23.43.10 of the
            ETP v1.2 standards documentation for an accurate description of the
            different fields.

        See Also
        --------
        [`RDDMSClient.list_dataspaces`][rddms_io.client.RDDMSClient.list_dataspaces]:
            The asynchronous version of this method.
        """

        async def list_dataspaces() -> list[Dataspace]:
            async with rddms_connect(**self.connection_args) as rddms_client:
                return await rddms_client.list_dataspaces(
                    store_last_write_filter=store_last_write_filter
                )

        return run_coroutine_sync(list_dataspaces())

    def list_objects_under_dataspace(
        self,
        dataspace_uri: DataspaceURI | str,
        data_object_types: Sequence[str | type[ro.AbstractCitedDataObject]] = [],
        count_objects: bool = True,
        store_last_write_filter: int | None = None,
    ) -> list[Resource]:
        """
        This method will list all objects under a given dataspace.

        Parameters
        ----------
        dataspace_uri
            The uri of the dataspace to list objects.
        data_object_types
            Object types to look for. This can either be a list of strings,
            e.g., `["eml20.*", "resqml20.obj_Grid2dRepresentation"]` to query
            all Energistic Common version 2.0-objects and
            `obj_Grid2dRepresentation`-objects from RESQML v2.0.1, or it can be
            a list of objects from `resqml_objects.v201`, e.g.,
            `[ro.obj_Grid2dRepresentation, ro.obj_LocalDepth3dCrs]`. Default is
            `[]`, i.e., an empty list which means that all data object types
            will be returned.
        count_objects
            Toggle if the number of target and source objects should be
            counted. Default is `True`.
        store_last_write_filter
            Filter to only include objects that are written after the provided
            datetime or timestamp. Default is `None`, meaning no filter is
            applied. Note that the timestamp should be in microsecond
            resolution.

        Returns
        -------
        list[Resource]
            A list of
            [`Resource`][energistics.etp.v12.datatypes.object.Resource]-objects.

        See Also
        --------
        [`RDDMSClient.list_objects_under_dataspace`][rddms_io.client.RDDMSClient.list_objects_under_dataspace]:
            The asynchronous version of this method.
        """

        async def list_objects_under_dataspace() -> list[Resource]:
            async with rddms_connect(**self.connection_args) as rddms_client:
                return await rddms_client.list_objects_under_dataspace(
                    dataspace_uri=dataspace_uri,
                    data_object_types=data_object_types,
                    count_objects=count_objects,
                    store_last_write_filter=store_last_write_filter,
                )

        return run_coroutine_sync(list_objects_under_dataspace())

    def list_linked_objects(
        self,
        start_uri: DataObjectURI | str,
        data_object_types: Sequence[str | type[ro.AbstractCitedDataObject]] = [],
        store_last_write_filter: datetime.datetime | int | None = None,
        depth: int = 1,
    ) -> LinkedObjects:
        """
        Method listing all objects that are linked to the provided object uri.
        That is, starting from the object indexed by the uri `start_uri` it
        finds all objects (sources) that links to it, and all objects (targets)
        it links to.

        Parameters
        ----------
        start_uri
            An ETP data object uri to start the query from.
        data_object_types
            A filter to limit which types of objects to include in the results.
            As a string it is on the form `eml20.obj_EpcExternalPartReference`
            for a specific object, or `eml20.*` for all Energistics Common
            objects. For the RESQML v2.0.1 objects it is similarlarly
            `resqml20.*`, or a specific type instead of the wildcard `*`. This
            can also be classes from `resqml_objects.v201`, in which case the
            filter will be constructed. Default is `[]`, meaning no filter is
            applied.
        store_last_write_filter
            Filter to only include objects that are written after the provided
            datetime or timestamp. Default is `None`, meaning no filter is
            applied. Note that the timestamp should be in microsecond
            resolution.
        depth
            The number of links to return. Setting `depth = 1` will only return
            targets and sources that are directly linked to the start object.
            With `depth = 2` we get links to objects that linkes to the targets
            and sources of the start object. Default is `1`.

        Returns
        -------
        LinkedObjects
            A container (`NamedTuple`) with resources and edges for the sources
            and targets of the start-object.

        See Also
        --------
        [`RDDMSClient.list_linked_objects`][rddms_io.client.RDDMSClient.list_linked_objects]:
            The asynchronous version of this method.
        """

        async def list_linked_objects() -> LinkedObjects:
            async with rddms_connect(**self.connection_args) as rddms_client:
                return await rddms_client.list_linked_objects(
                    start_uri=start_uri,
                    data_object_types=data_object_types,
                    store_last_write_filter=store_last_write_filter,
                    depth=depth,
                )

        return run_coroutine_sync(list_linked_objects())

    def list_array_metadata(
        self,
        ml_uris: Sequence[str | DataObjectURI],
    ) -> dict[str, dict[str, DataArrayMetadata]]:
        """
        Method used for listing array metadata for all connected arrays to the
        provided data object uris. This method downloads the data objects from
        the uris, and calls `RDDMSClient.list_object_array_metadata` to get the
        actual metadata. If the objects have already been downloaded, then
        using `RDDMSClientSync.list_object_array_metadata` will be more
        efficient.

        The purpose of this method is to provide a more convenient way of
        exploring an RDDMS server without needing to handle data objects. It is
        recommended to use `RDDMSClientSync.list_object_array_metadata` if the
        objects have already been downloaded.

        Parameters
        ----------
        ml_uris
            A list of ETP data object uris.

        Returns
        -------
        dict[str, dict[str, DataArrayMetadata]]
            A dictionary indexed by the data object uri, containing a new
            dictionary with the path in resource as the key and the metadata
            (the ETP datatype `DataArrayMetadata`) as the value. Note that if
            there is no array connected to a data object uri, there will be no
            entry in the returned dict for this uri.

        See Also
        --------
        [`RDDMSClient.list_array_metadata`][rddms_io.client.RDDMSClient.list_array_metadata]:
            The asynchronous version of this method.

        [`RDDMSClientSync.list_object_array_metadata`][rddms_io.sync_client.RDDMSClientSync.list_object_array_metadata]:
            A similar method that fetches the metadata from the objects
            themselves along with a dataspace uri. It is recommended to use
            `list_object_array_metadata` if you already have the objects in
            memory.
        """

        async def list_array_metadata() -> dict[str, dict[str, DataArrayMetadata]]:
            async with rddms_connect(**self.connection_args) as rddms_client:
                return await rddms_client.list_array_metadata(ml_uris=ml_uris)

        return run_coroutine_sync(list_array_metadata())

    def list_object_array_metadata(
        self,
        dataspace_uri: str | DataspaceURI,
        ml_objects: Sequence[ro.AbstractCitedDataObject],
    ) -> dict[str, dict[str, DataArrayMetadata]]:
        """
        Method used for listing array metadata for all connected arrays to the
        provided RESQML-objects. This method works by taking in a dataspace uri
        and the objects themselves (instead of their uris) as they would need
        to be downloaded to look up which arrays they link to.

        Parameters
        ----------
        dataspace_uri: str | DataspaceURI
            The ETP dataspace uri where the objects are located.
        ml_objects: Sequence[ro.AbstractCitedDataObject]
            A list (or any sequence) of objects that links to arrays.

        Returns
        -------
        dict[str, dict[str, DataArrayMetadata]]
            A dictionary indexed by the data object uri, containing a new
            dictionary with the path in resource as the key and the metadata
            (the ETP datatype `DataArrayMetadata`) as the value.

        See Also
        --------
        [`RDDMSClient.list_object_array_metadata`][rddms_io.client.RDDMSClient.list_object_array_metadata]:
            The asynchronous version of this method.

        [`RDDMSClientSync.list_array_metadata`][rddms_io.sync_client.RDDMSClientSync.list_array_metadata]:
            A similar method that looks up array metadata needing only the uris
            of the objects.
        """

        async def list_object_array_metadata() -> dict[
            str, dict[str, DataArrayMetadata]
        ]:
            async with rddms_connect(**self.connection_args) as rddms_client:
                return await rddms_client.list_object_array_metadata(
                    dataspace_uri=dataspace_uri, ml_objects=ml_objects
                )

        return run_coroutine_sync(list_object_array_metadata())

    def delete_model(
        self,
        ml_uris: Sequence[str | DataObjectURI],
        prune_contained_objects: bool = False,
        debounce: bool | float = False,
    ) -> None:
        """
        Method used for deleting a set of objects on an ETP server. In order
        for the deletion to be successful the objects to be deleted can not
        leave any dangling source-objects. That is, there can be no objects
        left on the ETP server that references the deleted objects.

        Parameters
        ----------
        ml_uris
            A list of ETP data object uris to delete.
        prune_contained_objects
            See section 9.3.4 in the ETP v1.2 standards documentation for an
            accurate description of this parameter. Default is `False` meaning
            no pruning is done.
        debounce
            Parameter to decide if `RDDMSClient.delete_model` should retry
            starting a transaction if it initially fails. See
            `RDDMSClient.start_transaction` for a more in-depth explanation of
            the parameter. Default is `False`, i.e., no debouncing will occur
            and the method will fail if it is unable to start a transaction.

        See Also
        --------
        [`RDDMSClient.delete_model`][rddms_io.client.RDDMSClient.delete_model]:
            The asynchronous version of this method.
        """

        async def delete_model() -> None:
            async with rddms_connect(**self.connection_args) as rddms_client:
                return await rddms_client.delete_model(
                    ml_uris=ml_uris,
                    prune_contained_objects=prune_contained_objects,
                    handle_transaction=True,
                    debounce=debounce,
                )

        return run_coroutine_sync(delete_model())

    def delete_model_from_node(
        self,
        start_uri: str | DataObjectURI,
        prune_contained_objects: bool = True,
        debounce: bool | float = False,
        max_depth: int = 10,
        only_self_and_sources: bool = False,
    ) -> Sequence[str]:
        """
        Method used for deleting a model starting from a single uri
        `start_uri`. This method starts from `start_uri`, lists all targets and
        sources (up to a `max_depth`), and tries to delete them in one go. The
        purpose is to make it easier to start from "anywhere" in a model graph
        and remove everything connected to it.

        !!! Warning "Wide scope"

            Take care when using this method. It can potentially delete the
            head of a graph in order to remove a single branch. In this case
            other branches will still live on, but will now have lost the top
            node.

        !!! Warning "Stability"

            If the `max_depth`-parameter does not cover the full depth, or if
            any of the source objects have targets that are not directly linked
            to the start object, this method will fail. If so, a more manual
            and thorough search must be done to find all connected pieces.

        !!! Note "Hidden objects"

            There are (at least) two objects, the
            `obj_EpcExternalPartReference` and `obj_ActivityTemplate`, that
            will not be picked up when searching for linked objects. This means
            that they will not be deleted from the server (unless they are
            explicitly listed via their uris).

        Parameters
        ----------
        start_uri
            An ETP data object uri to the node object where the deletion will
            start.
        prune_contained_objects
            See section 9.3.4 in the ETP v1.2 standards documentation for an
            accurate description of this parameter. Default is `False` meaning
            no pruning is done.
        debounce
            Parameter to decide if `RDDMSClient.delete_model` should retry
            starting a transaction if it initially fails. See
            `RDDMSClient.start_transaction` for a more in-depth explanation of
            the parameter. Default is `False`, i.e., no debouncing will occur
            and the method will fail if it is unable to start a transaction.
        max_depth
            This parameter is passed to the
            [`RDDMSClient.list_linked_objects`][rddms_io.client.RDDMSClient.list_linked_objects]
            as the `depth`-parameter. If there are targets beyond the maximum
            depth, the deletion will fail. Default is `10`, which should cover
            somewhat large models.

        only_self_and_sources
            Flag to toggle if targets (objects that are referenced from the
            `start_uri`-object) should be deleted. If a target object is the
            target of multiple objects, e.g., two independent
            `obj_Grid2dRepresentation`-objects point to the same
            `obj_LocalDepth3dCrs`, that target cannot be deleted as it would
            leave a source object with a reference to a non-existent object (it
            is enforced by the server). Setting `only_self_and_sources = True`
            this method will only attempt to delete the `start_uri`-object and
            its sources. The default is `False`, i.e., delete both sources and
            targets (and self).

        Returns
        -------
        Sequence[str]
            A list of ETP data object uris to the objects that were deleted.

        Raises
        ------
        ETPTransactionFailure
            Failed deletion will trigger an `ETPTransactionFailure`-exception.
            Typically this occurs if the deleted objects will leave dangling
            references behind.

        See Also
        --------
        [`RDDMSClient.delete_model_from_node`][rddms_io.client.RDDMSClient.delete_model_from_node]:
            The asynchronous version of this method.
        """

        async def delete_model_from_node() -> Sequence[str]:
            async with rddms_connect(**self.connection_args) as rddms_client:
                return await rddms_client.delete_model_from_node(
                    start_uri=start_uri,
                    prune_contained_objects=prune_contained_objects,
                    handle_transaction=True,
                    debounce=debounce,
                    max_depth=max_depth,
                    only_self_and_sources=only_self_and_sources,
                )

        return run_coroutine_sync(delete_model_from_node())

    def delete_dataspace_content(
        self,
        dataspace_uri: DataspaceURI | str,
        debounce: bool | float = False,
    ) -> None:
        """
        Method deleting all objects under a dataspace. This is meant to empty
        out a dataspace before optionally calling
        `RDDMSClientSync.delete_dataspace`. The method is equivalent to listing
        all objects under a dataspace by calling
        `RDDMSClientSync.list_objects_under_dataspace` and then passing in all
        uris to `RDDMSClientSync.delete_model`.

        Parameters
        ----------
        dataspace_uri
            The ETP dataspace uri, or path, for the dataspace to empty. If it
            is a dataspace path (on the form `'foo/bar'`) it will be converted
            to the dataspace uri `"eml:///dataspace('foo/bar')"`.
        debounce
            Parameter to decide if `RDDMSClientSync.delete_dataspace_content`
            should retry starting a transaction if it initially fails. See
            `RDDMSClient.start_transaction` for a more in-depth explanation of
            the parameter. Default is `False`, i.e., no debouncing will occur
            and the method will fail if it is unable to start a transaction.
        """

        async def delete_dataspace_content() -> None:
            async with rddms_connect(**self.connection_args) as rddms_client:
                return await rddms_client.delete_dataspace_content(
                    dataspace_uri=dataspace_uri,
                    debounce=debounce,
                )

        return run_coroutine_sync(delete_dataspace_content())

    def upload_model(
        self,
        dataspace_uri: str | DataspaceURI,
        ml_objects: Sequence[ro.AbstractCitedDataObject],
        data_arrays: Mapping[str, npt.NDArray[ETPNumpyArrayType]] = {},
        debounce: bool | float = False,
    ) -> list[str]:
        """
        Method for uploading data to an ETP server. This method takes in a
        dataspace uri (for uploading to multiple dataspaces you need to call
        `RDDMSClient.upload_model` multiple times), a set of RESQML-objects,
        and a mapping of data arrays that are indexed by their path in resource
        (which is found in the RESQML-objects as well).

        Parameters
        ----------
        dataspace_uri
            An ETP dataspace uri.
        ml_objects
            A sequence of RESQML v2.0.1-objects.
        data_arrays
            A mapping, e.g., a dictionary, of data arrays where the path in
            resources (found in the RESQML-objects) are the keys. Default is
            `{}`, meaning that only the RESQML-objects will be uploaded.
        debounce
            Parameter to decide if `RDDMSClient.upload_model` should retry
            starting a transaction if it initially fails. See
            `RDDMSClient.start_transaction` for a more in-depth explanation of
            the parameter. Default is `False`, i.e., no debouncing will occur
            and the method will fail if it is unable to start a transaction.

        Returns
        -------
        list[str]
            A list of ETP data object uris to the uploaded objects.

        See Also
        --------
        [`RDDMSClient.upload_model`][rddms_io.client.RDDMSClient.upload_model]:
            The asynchronous version of this method.

        [`RDDMSClientSync.download_models`][rddms_io.sync_client.RDDMSClientSync.download_models]:
            The reverse operation.
        """

        async def upload_model() -> list[str]:
            async with rddms_connect(**self.connection_args) as rddms_client:
                return await rddms_client.upload_model(
                    dataspace_uri=dataspace_uri,
                    ml_objects=ml_objects,
                    data_arrays=data_arrays,
                    handle_transaction=True,
                    debounce=debounce,
                )

        return run_coroutine_sync(upload_model())

    def download_models(
        self,
        ml_uris: Sequence[str | DataObjectURI],
        download_arrays: bool = False,
        download_linked_objects: bool = False,
        populate_linked_references: bool = False,
    ) -> list[RDDMSModel]:
        """
        Download RESQML-models from the RDDMS server. A model in this sense is
        a RESQML-object (with a given uri) and possibly with any connected
        arrays and referenced objects.

        Parameters
        ----------
        ml_uris
            A list of ETP data object uris.
        download_arrays
            A flag to toggle if any referenced arrays should be download
            alongside the RESQML-objects. Setting to `True` will populate
            [`RDDMSModel.arrays`][rddms_io.data_types.RDDMSModel.arrays]-field
            with a dictionary with the `path_in_hdf_file` as the key, and the
            arrays as the values. If the flag is set to `False` no arrays will
            be downloaded, and the corresponding field will be empty. Default
            is `False`.
        download_linked_objects
            Flag to toggle if linked objects (target-objects), i.e., objects
            referenced by objects from `ml_uris`. For example, setting the flag
            to `True` and passing in a single `obj_Grid2dRepresentation`-uri in
            the `ml_uris` will try to download any linked coordinate systems or
            any other referenced objects. The linked objects will be added to
            [`RDDMSModel.linked_models`][rddms_io.data_types.RDDMSModel.linked_models],
            along with arrays if `download_arrays=True`.
            Note that if any of the linked objects are already in `ml_uris`
            they will be included both as a top-level `RDDMSModel`, and as a
            linked-model under a model that references it. The method only
            looks for objects linked one level down (corresponding to `depth =
            1` in `GetResources`), and it will ignore
            `obj_EpcExternalPartReference`- and
            `EpcExternalPartReference`-objects.  Default is `False` meaning no
            linked objects will be downloaded.
        populate_linked_references
            When set to `True` (requires `download_linked_objects=True`),
            the ``DataObjectReference`` fields in each model's ``obj`` are
            replaced with the actual objects from ``linked_models`` via
            [`RDDMSModel.populate_data_references`][rddms_io.data_types.RDDMSModel.populate_data_references].
            Default is `False`.

        Returns
        -------
        list[RDDMSModel]
            A list of [`RDDMSModel`][rddms_io.data_types.RDDMSModel]-objects.

        See Also
        --------
        [`RDDMSClient.download_models`][rddms_io.client.RDDMSClient.download_models]:
            The asynchronous version of this method.
        """

        async def download_models() -> list[RDDMSModel]:
            async with rddms_connect(**self.connection_args) as rddms_client:
                return await rddms_client.download_models(
                    ml_uris=ml_uris,
                    download_arrays=download_arrays,
                    download_linked_objects=download_linked_objects,
                    populate_linked_references=populate_linked_references,
                )

        return run_coroutine_sync(download_models())

    @staticmethod
    def get_etp_data_object_uri(
        dataspace_uri: DataspaceURI | str,
        ml_object: ro.AbstractCitedDataObject | type[ro.AbstractCitedDataObject],
        object_uuid: str | uuid.UUID,
        object_version: str | None = None,
    ) -> str:
        """
        Method to set up an ETP data object uri given a dataspace, a
        RESQML-object type, and an object uuid (and an optional object
        version).

        Parameters
        ----------
        dataspace_uri
            A valid ETP dataspace uri, a string that can be made into a
            valid ETP dataspace uri, or `None` for the default namespace.
        ml_object
            Either an instance or a class of a RESQML-object.
        object_uuid
            A valid uuid as either a string or a `uuid.UUID`-object from the
            Python standard library.
        object_version
            An optional string with the object version of the RESQML-object. If
            `ml_object` is an instance it can be picked up from
            `ml_object.object_version`. Default is `None`.

        Returns
        -------
        str
            A valid ETP v1.2 data object uri as a string.

        See Also
        --------
        [`RDDMSClient.get_etp_data_object_uri`][rddms_io.client.RDDMSClient.get_etp_data_object_uri]:
            The underlying method on the asynchronous client.
        """
        return RDDMSClient.get_etp_data_object_uri(
            dataspace_uri=dataspace_uri,
            ml_object=ml_object,
            object_uuid=object_uuid,
            object_version=object_version,
        )

    @staticmethod
    def get_data_object_reference_uri(
        dataspace_uri: DataspaceURI | str | None,
        data_object_reference: ro.DataObjectReference,
    ) -> str:
        """
        Method for setting up an ETP data object uri from a RESQML
        `DataObjectReference`-object. The purpose is to make it easer to find
        referenced objects on a remote server.

        Parameters
        ----------
        dataspace_uri
            A valid ETP dataspace uri, a string that can be made into a
            valid ETP dataspace uri, or `None` for the default namespace.
        data_object_reference
            An instance of a RESQML v2.0.1 `DataObjectReference`.

        Returns
        -------
        str
            A valid ETP v1.2 data object uri as a string.

        See Also
        --------
        [`RDDMSClient.get_data_object_reference_uri`][rddms_io.client.RDDMSClient.get_data_object_reference_uri]:
            The underlying method on the asynchronous client.
        """
        return RDDMSClient.get_data_object_reference_uri(
            dataspace_uri=dataspace_uri,
            data_object_reference=data_object_reference,
        )
